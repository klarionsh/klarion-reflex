//! Compact, checksummed `.kref` binary artifact format for Klarion Reflex models.
//!
//! Supports both lossless `f32` and compact symmetric `i8` quantized weight
//! encodings with schema fingerprint validation and trailing IEEE CRC32 integrity.

use crate::features::{DENSE_DIM, FEATURE_DIM};
use crate::model::{ModelError, ReflexEngine, Tier0Cascade};
use crate::schema::{HeadKind, HeadSpec, Schema, SchemaError};
use crate::simd::{crc32_ieee, quantize_i8_symmetric};

pub const KREF_MAGIC: [u8; 4] = *b"KREF";
pub const KREF_VERSION: u16 = 1;

const FLAG_HAS_TIER0: u16 = 1 << 0;
const FLAG_INT8_WEIGHTS: u16 = 1 << 1;

/// Encoding precision for serialized `.kref` weight bundles.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightEncoding {
    /// Lossless IEEE-754 `f32` little-endian weights.
    Float32,
    /// Per-row symmetric `i8` quantized weights (~3.7x smaller on the wire).
    Int8Symmetric,
}

#[derive(Clone, Debug, PartialEq)]
pub enum FormatError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u16),
    ChecksumMismatch { expected: u32, actual: u32 },
    InvalidUtf8,
    InvalidHeadKind(u8),
    IncompatibleDimensions,
    SchemaFingerprintMismatch { expected: u64, actual: u64 },
    Schema(SchemaError),
    Model(ModelError),
}

impl core::fmt::Display for FormatError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Truncated => write!(f, "unexpected end of .kref buffer"),
            Self::BadMagic => write!(f, "invalid .kref magic bytes (expected KREF)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .kref version {v}"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    ".kref CRC32 mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
                )
            }
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 string in .kref schema"),
            Self::InvalidHeadKind(k) => write!(f, "unknown head kind tag {k}"),
            Self::IncompatibleDimensions => {
                write!(f, ".kref feature dimensions do not match this runtime")
            }
            Self::SchemaFingerprintMismatch { expected, actual } => {
                write!(
                    f,
                    "schema fingerprint mismatch (header 0x{expected:016x}, computed 0x{actual:016x})"
                )
            }
            Self::Schema(e) => write!(f, "schema error: {e}"),
            Self::Model(e) => write!(f, "model error: {e}"),
        }
    }
}

impl std::error::Error for FormatError {}

impl ReflexEngine {
    /// Serialize this engine into a self-contained `.kref` byte buffer.
    pub fn to_kref_bytes(&self, encoding: WeightEncoding) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.weight_bytes() + 512);
        let mut flags = 0u16;
        if self.tier0.is_some() {
            flags |= FLAG_HAS_TIER0;
        }
        if encoding == WeightEncoding::Int8Symmetric {
            flags |= FLAG_INT8_WEIGHTS;
        }

        // Header
        buf.extend_from_slice(&KREF_MAGIC);
        write_u16(&mut buf, KREF_VERSION);
        write_u16(&mut buf, flags);
        write_u64(&mut buf, self.schema.fingerprint);
        write_u16(&mut buf, FEATURE_DIM as u16);
        write_u16(&mut buf, DENSE_DIM as u16);
        write_u16(&mut buf, self.hidden_dim as u16);
        write_u16(&mut buf, self.schema.heads.len() as u16);
        write_f32(&mut buf, self.escalation_threshold);

        // Schema metadata
        write_str(&mut buf, &self.schema.name);
        for (i, h) in self.schema.heads.iter().enumerate() {
            buf.push(h.kind as u8);
            write_str(&mut buf, &h.name);
            write_f32(&mut buf, h.threshold);
            write_f32(&mut buf, self.temperatures[i]);
            write_u16(&mut buf, h.labels.len() as u16);
            for label in &h.labels {
                write_str(&mut buf, label);
            }
        }

        // Weights: trunk + fused head bank
        let latent_dim = DENSE_DIM + self.hidden_dim;
        write_matrix(&mut buf, &self.trunk_w, self.hidden_dim, FEATURE_DIM, encoding);
        write_f32_slice(&mut buf, &self.trunk_b);
        write_matrix(
            &mut buf,
            &self.head_w,
            self.total_logits,
            latent_dim,
            encoding,
        );
        write_f32_slice(&mut buf, &self.head_b);

        // Optional Tier-0 cascade
        if let Some(ref t0) = self.tier0 {
            write_f32(&mut buf, t0.exit_confidence);
            write_f32_slice(&mut buf, &t0.temperatures);
            write_matrix(
                &mut buf,
                &t0.weights,
                self.total_logits,
                FEATURE_DIM,
                encoding,
            );
            write_f32_slice(&mut buf, &t0.bias);
        }

        // Trailing IEEE CRC32 checksum
        let crc = crc32_ieee(&buf);
        write_u32(&mut buf, crc);
        buf
    }

    /// Deserialize and verify a `.kref` binary bundle.
    pub fn from_kref_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        if bytes.len() < 32 {
            return Err(FormatError::Truncated);
        }
        let payload = &bytes[..bytes.len() - 4];
        let expected_crc = u32::from_le_bytes(
            bytes[bytes.len() - 4..]
                .try_into()
                .map_err(|_| FormatError::Truncated)?,
        );
        let actual_crc = crc32_ieee(payload);
        if expected_crc != actual_crc {
            return Err(FormatError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let mut r = Reader::new(payload);
        let magic = r.take(4)?;
        if magic != KREF_MAGIC {
            return Err(FormatError::BadMagic);
        }
        let version = r.read_u16()?;
        if version != KREF_VERSION {
            return Err(FormatError::UnsupportedVersion(version));
        }
        let flags = r.read_u16()?;
        let has_tier0 = (flags & FLAG_HAS_TIER0) != 0;
        let encoding = if (flags & FLAG_INT8_WEIGHTS) != 0 {
            WeightEncoding::Int8Symmetric
        } else {
            WeightEncoding::Float32
        };

        let header_fp = r.read_u64()?;
        let input_dim = r.read_u16()? as usize;
        let dense_dim = r.read_u16()? as usize;
        let hidden_dim = r.read_u16()? as usize;
        let head_count = r.read_u16()? as usize;
        let escalation_threshold = r.read_f32()?;

        if input_dim != FEATURE_DIM || dense_dim != DENSE_DIM {
            return Err(FormatError::IncompatibleDimensions);
        }

        let schema_name = r.read_str()?;
        let mut heads = Vec::with_capacity(head_count);
        let mut temperatures = Vec::with_capacity(head_count);
        for _ in 0..head_count {
            let kind_tag = r.read_u8()?;
            let kind = HeadKind::from_u8(kind_tag).ok_or(FormatError::InvalidHeadKind(kind_tag))?;
            let name = r.read_str()?;
            let threshold = r.read_f32()?;
            let temp = r.read_f32()?;
            let label_count = r.read_u16()? as usize;
            let mut labels = Vec::with_capacity(label_count);
            for _ in 0..label_count {
                labels.push(r.read_str()?);
            }
            heads.push(HeadSpec {
                name,
                kind,
                labels,
                threshold,
            });
            temperatures.push(temp);
        }

        let schema = Schema::from_parts(schema_name, heads).map_err(FormatError::Schema)?;
        if schema.fingerprint != header_fp {
            return Err(FormatError::SchemaFingerprintMismatch {
                expected: header_fp,
                actual: schema.fingerprint,
            });
        }

        let total_logits = schema.total_logits();
        let latent_dim = DENSE_DIM + hidden_dim;

        let trunk_w = read_matrix(&mut r, hidden_dim, FEATURE_DIM, encoding)?;
        let trunk_b = r.read_f32_vec(hidden_dim)?;
        let head_w = read_matrix(&mut r, total_logits, latent_dim, encoding)?;
        let head_b = r.read_f32_vec(total_logits)?;

        let tier0 = if has_tier0 {
            let exit_confidence = r.read_f32()?;
            let t0_temps = r.read_f32_vec(head_count)?;
            let weights = read_matrix(&mut r, total_logits, FEATURE_DIM, encoding)?;
            let bias = r.read_f32_vec(total_logits)?;
            Some(Tier0Cascade {
                weights,
                bias,
                temperatures: t0_temps,
                exit_confidence,
            })
        } else {
            None
        };

        Self::from_weights(
            schema,
            hidden_dim,
            trunk_w,
            trunk_b,
            head_w,
            head_b,
            temperatures,
            tier0,
            escalation_threshold,
        )
        .map_err(FormatError::Model)
    }
}

fn write_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_u16(buf, s.len() as u16);
    buf.extend_from_slice(s.as_bytes());
}

fn write_f32_slice(buf: &mut Vec<u8>, slice: &[f32]) {
    for &v in slice {
        write_f32(buf, v);
    }
}

fn write_matrix(buf: &mut Vec<u8>, data: &[f32], rows: usize, cols: usize, enc: WeightEncoding) {
    match enc {
        WeightEncoding::Float32 => write_f32_slice(buf, data),
        WeightEncoding::Int8Symmetric => {
            let mut qrow = vec![0i8; cols];
            for r in 0..rows {
                let row = &data[r * cols..(r + 1) * cols];
                let scale = quantize_i8_symmetric(row, &mut qrow);
                write_f32(buf, scale);
                for &q in &qrow {
                    buf.push(q as u8);
                }
            }
        }
    }
}

fn read_matrix(
    r: &mut Reader<'_>,
    rows: usize,
    cols: usize,
    enc: WeightEncoding,
) -> Result<Vec<f32>, FormatError> {
    match enc {
        WeightEncoding::Float32 => r.read_f32_vec(rows * cols),
        WeightEncoding::Int8Symmetric => {
            let mut out = Vec::with_capacity(rows * cols);
            for _ in 0..rows {
                let scale = r.read_f32()?;
                let raw = r.take(cols)?;
                for &b in raw {
                    out.push((b as i8 as f32) * scale);
                }
            }
            Ok(out)
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], FormatError> {
        if self.pos + n > self.bytes.len() {
            return Err(FormatError::Truncated);
        }
        let slice = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, FormatError> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, FormatError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u64(&mut self) -> Result<u64, FormatError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32, FormatError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_str(&mut self) -> Result<String, FormatError> {
        let len = self.read_u16()? as usize;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|_| FormatError::InvalidUtf8)
    }

    fn read_f32_vec(&mut self, n: usize) -> Result<Vec<f32>, FormatError> {
        let raw = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }
}
