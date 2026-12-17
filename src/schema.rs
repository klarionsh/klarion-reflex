//! Declarative multi-head decision schemas with deterministic fingerprinting.

use crate::primitives::{MAX_CLASSES, MAX_HEADS};

/// Kind of decision head in a [`Schema`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HeadKind {
    Noul = 1,
    Choice = 2,
    Score = 3,
}

impl HeadKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Noul),
            2 => Some(Self::Choice),
            3 => Some(Self::Score),
            _ => None,
        }
    }
}

/// Specification of a single typed decision head.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadSpec {
    pub name: String,
    pub kind: HeadKind,
    /// Option/rubric labels (`["no", "yes"]` for Noul, `K` labels for Choice/Score).
    pub labels: Vec<String>,
    /// Trigger threshold for `Noul` heads (default `0.5`).
    pub threshold: f32,
}

impl HeadSpec {
    /// Number of raw logit rows produced by this head (`1` for Noul, `K` for Choice/Score).
    #[inline]
    pub fn logit_dim(&self) -> usize {
        match self.kind {
            HeadKind::Noul => 1,
            HeadKind::Choice | HeadKind::Score => self.labels.len(),
        }
    }
}

/// Error returned while constructing or validating a [`Schema`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SchemaError {
    EmptySchema,
    TooManyHeads { max: usize },
    DuplicateHead(String),
    InvalidClassCount { head: String, count: usize, max: usize },
    InvalidThreshold { head: String },
}

impl core::fmt::Display for SchemaError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptySchema => write!(f, "schema must contain at least one decision head"),
            Self::TooManyHeads { max } => write!(f, "schema exceeds maximum of {max} heads"),
            Self::DuplicateHead(name) => write!(f, "duplicate decision head name `{name}`"),
            Self::InvalidClassCount { head, count, max } => {
                write!(f, "head `{head}` has {count} classes (must be in 2..={max})")
            }
            Self::InvalidThreshold { head } => {
                write!(f, "noul head `{head}` threshold must be in (0.0, 1.0)")
            }
        }
    }
}

impl std::error::Error for SchemaError {}

/// Immutable, fingerprinted multi-head decision schema.
#[derive(Clone, Debug, PartialEq)]
pub struct Schema {
    pub name: String,
    pub heads: Vec<HeadSpec>,
    pub fingerprint: u64,
}

impl Schema {
    pub fn builder(name: impl Into<String>) -> SchemaBuilder {
        SchemaBuilder {
            name: name.into(),
            heads: Vec::new(),
        }
    }

    pub fn from_parts(name: String, heads: Vec<HeadSpec>) -> Result<Self, SchemaError> {
        if heads.is_empty() {
            return Err(SchemaError::EmptySchema);
        }
        if heads.len() > MAX_HEADS {
            return Err(SchemaError::TooManyHeads { max: MAX_HEADS });
        }
        for (i, h) in heads.iter().enumerate() {
            for prev in &heads[..i] {
                if prev.name == h.name {
                    return Err(SchemaError::DuplicateHead(h.name.clone()));
                }
            }
            match h.kind {
                HeadKind::Noul => {
                    if !(0.0..1.0).contains(&h.threshold) || !h.threshold.is_finite() {
                        return Err(SchemaError::InvalidThreshold {
                            head: h.name.clone(),
                        });
                    }
                }
                HeadKind::Choice | HeadKind::Score => {
                    let c = h.labels.len();
                    if c < 2 || c > MAX_CLASSES {
                        return Err(SchemaError::InvalidClassCount {
                            head: h.name.clone(),
                            count: c,
                            max: MAX_CLASSES,
                        });
                    }
                }
            }
        }

        let fingerprint = compute_schema_fingerprint(&name, &heads);
        Ok(Self {
            name,
            heads,
            fingerprint,
        })
    }

    /// Look up a head index by name (resolve once at startup for O(1) hot-path indexing).
    #[inline]
    pub fn head_index(&self, name: &str) -> Option<usize> {
        self.heads.iter().position(|h| h.name == name)
    }

    /// Total number of output logits across all heads combined.
    #[inline]
    pub fn total_logits(&self) -> usize {
        self.heads.iter().map(HeadSpec::logit_dim).sum()
    }
}

/// Fluent builder for Jev-style typed decision schemas.
pub struct SchemaBuilder {
    name: String,
    heads: Vec<HeadSpec>,
}

impl SchemaBuilder {
    /// Add a binary `Noul` proposition head with calibrated trigger threshold.
    pub fn noul(mut self, name: impl Into<String>, threshold: f32) -> Self {
        self.heads.push(HeadSpec {
            name: name.into(),
            kind: HeadKind::Noul,
            labels: vec!["no".to_string(), "yes".to_string()],
            threshold,
        });
        self
    }

    /// Add a mutually exclusive categorical `Choice` head.
    pub fn choice(mut self, name: impl Into<String>, options: &[&str]) -> Self {
        self.heads.push(HeadSpec {
            name: name.into(),
            kind: HeadKind::Choice,
            labels: options.iter().map(|s| (*s).to_string()).collect(),
            threshold: 0.5,
        });
        self
    }

    /// Add an ordered ordinal rubric `Score` head (`0 .. levels.len()-1`).
    pub fn score(mut self, name: impl Into<String>, levels: &[&str]) -> Self {
        self.heads.push(HeadSpec {
            name: name.into(),
            kind: HeadKind::Score,
            labels: levels.iter().map(|s| (*s).to_string()).collect(),
            threshold: 0.5,
        });
        self
    }

    pub fn build(self) -> Result<Schema, SchemaError> {
        Schema::from_parts(self.name, self.heads)
    }
}

/// Deterministic FNV-1a 64-bit schema fingerprint.
pub fn compute_schema_fingerprint(name: &str, heads: &[HeadSpec]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |hash: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *hash ^= b as u64;
            *hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
        *hash ^= 0xFF;
        *hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    };

    mix(&mut h, name.as_bytes());
    for head in heads {
        mix(&mut h, &[head.kind as u8]);
        mix(&mut h, head.name.as_bytes());
        for label in &head.labels {
            mix(&mut h, label.as_bytes());
        }
    }
    h
}
