//! Single-pass, multi-head System-1 inference engine with 2-tier reflexive cascade.
//!
//! Architecture overview:
//! 1. **Tier-0 Fast Reflex (optional)**: direct L1-resident linear projection from
//!    `SignalFrame` to all head logits. If every head's calibrated confidence
//!    exceeds `tier0_exit_confidence`, inference terminates early.
//! 2. **Tier-1 Shared Non-Linear Trunk**: computes `h = HardSwish(W_trunk * x + b_trunk)`,
//!    forms the Wide+Deep latent `z = [x_dense ; h]`, and runs a single fused
//!    SIMD GEMV across all `Noul`, `Choice`, and `Score` heads simultaneously.
//! 3. **Per-Head Temperature Calibration**: converts logits into calibrated
//!    probabilities and sets `needs_escalation` if minimum head confidence falls
//!    below `escalation_threshold`.

use std::sync::{Arc, RwLock};

use crate::features::{
    encode_record, encode_request, encode_text, RecordView, RequestView, SignalFrame, DENSE_DIM,
    FEATURE_DIM,
};
use crate::primitives::{
    summarize_distribution, CascadeTier, DecisionFrame, HeadOutput, NoulAnswer, MAX_CLASSES,
};
use crate::schema::{HeadKind, Schema};
use crate::simd::{fast_sigmoid, gemv_f32_add_bias, gemv_f32_hard_swish, softmax_temp};

/// Maximum hidden trunk width supported on the zero-allocation stack path.
pub const MAX_HIDDEN: usize = 128;

/// Maximum latent dimension (`DENSE_DIM + MAX_HIDDEN`).
pub const MAX_LATENT: usize = DENSE_DIM + MAX_HIDDEN;

/// Maximum total logits across all heads combined on the stack path.
pub const MAX_TOTAL_LOGITS: usize = 128;

/// Stack-allocated scratchpad enabling strictly zero-allocation hot-path inference.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct EvalScratch {
    pub signal: SignalFrame,
    pub hidden: [f32; MAX_HIDDEN],
    pub latent: [f32; MAX_LATENT],
    pub logits: [f32; MAX_TOTAL_LOGITS],
}

impl Default for EvalScratch {
    fn default() -> Self {
        Self {
            signal: SignalFrame::default(),
            hidden: [0.0; MAX_HIDDEN],
            latent: [0.0; MAX_LATENT],
            logits: [0.0; MAX_TOTAL_LOGITS],
        }
    }
}

/// Precomputed flat head descriptor for branch-minimal hot-path decoding.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompiledHead {
    pub kind: HeadKind,
    pub logit_offset: usize,
    pub logit_len: usize,
    pub threshold: f32,
    pub temperature: f32,
}

/// Optional Tier-0 direct linear cascade weights (`total_logits x FEATURE_DIM`).
#[derive(Clone, Debug)]
pub struct Tier0Cascade {
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
    pub temperatures: Vec<f32>,
    /// Minimum calibrated confidence across all heads required to early-exit at Tier-0.
    pub exit_confidence: f32,
}

/// Immutable compiled System-1 multi-head classifier.
///
/// Safe to share across threads (`Arc<ReflexEngine>`) with zero lock contention.
#[derive(Clone, Debug)]
pub struct ReflexEngine {
    pub(crate) schema: Schema,
    pub(crate) hidden_dim: usize,
    pub(crate) total_logits: usize,
    /// Shared trunk weights: `[hidden_dim x FEATURE_DIM]`, row-major.
    pub(crate) trunk_w: Vec<f32>,
    /// Shared trunk bias: `[hidden_dim]`.
    pub(crate) trunk_b: Vec<f32>,
    /// Fused multi-head bank weights: `[total_logits x (DENSE_DIM + hidden_dim)]`, row-major.
    pub(crate) head_w: Vec<f32>,
    /// Fused multi-head bank bias: `[total_logits]`.
    pub(crate) head_b: Vec<f32>,
    /// Per-head temperature calibration scalars (`len == schema.heads.len()`).
    pub(crate) temperatures: Vec<f32>,
    /// Compiled flat descriptors matching `schema.heads`.
    pub(crate) compiled_heads: Vec<CompiledHead>,
    /// Optional Tier-0 early-exit linear cascade.
    pub(crate) tier0: Option<Tier0Cascade>,
    /// Below this minimum calibrated confidence, `DecisionFrame::needs_escalation` is set.
    pub(crate) escalation_threshold: f32,
}

/// Error returned when validating or assembling a [`ReflexEngine`].
#[derive(Clone, Debug, PartialEq)]
pub enum ModelError {
    InvalidHiddenDim { got: usize, max: usize },
    TooManyLogits { got: usize, max: usize },
    DimensionMismatch(&'static str),
}

impl core::fmt::Display for ModelError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidHiddenDim { got, max } => {
                write!(f, "hidden_dim {got} must be in 1..={max}")
            }
            Self::TooManyLogits { got, max } => {
                write!(f, "total logits {got} exceeds stack limit {max}")
            }
            Self::DimensionMismatch(msg) => write!(f, "model dimension mismatch: {msg}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl ReflexEngine {
    /// Construct a validated [`ReflexEngine`] from raw tensors and calibration parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        schema: Schema,
        hidden_dim: usize,
        trunk_w: Vec<f32>,
        trunk_b: Vec<f32>,
        head_w: Vec<f32>,
        head_b: Vec<f32>,
        temperatures: Vec<f32>,
        tier0: Option<Tier0Cascade>,
        escalation_threshold: f32,
    ) -> Result<Self, ModelError> {
        if hidden_dim == 0 || hidden_dim > MAX_HIDDEN {
            return Err(ModelError::InvalidHiddenDim {
                got: hidden_dim,
                max: MAX_HIDDEN,
            });
        }
        let total_logits = schema.total_logits();
        if total_logits == 0 || total_logits > MAX_TOTAL_LOGITS {
            return Err(ModelError::TooManyLogits {
                got: total_logits,
                max: MAX_TOTAL_LOGITS,
            });
        }
        let latent_dim = DENSE_DIM + hidden_dim;
        if trunk_w.len() != hidden_dim * FEATURE_DIM {
            return Err(ModelError::DimensionMismatch("trunk_w"));
        }
        if trunk_b.len() != hidden_dim {
            return Err(ModelError::DimensionMismatch("trunk_b"));
        }
        if head_w.len() != total_logits * latent_dim {
            return Err(ModelError::DimensionMismatch("head_w"));
        }
        if head_b.len() != total_logits {
            return Err(ModelError::DimensionMismatch("head_b"));
        }
        if temperatures.len() != schema.heads.len() {
            return Err(ModelError::DimensionMismatch("temperatures"));
        }
        if let Some(ref t0) = tier0 {
            if t0.weights.len() != total_logits * FEATURE_DIM
                || t0.bias.len() != total_logits
                || t0.temperatures.len() != schema.heads.len()
            {
                return Err(ModelError::DimensionMismatch("tier0"));
            }
        }

        let mut compiled_heads = Vec::with_capacity(schema.heads.len());
        let mut offset = 0usize;
        for (i, spec) in schema.heads.iter().enumerate() {
            let len = spec.logit_dim();
            compiled_heads.push(CompiledHead {
                kind: spec.kind,
                logit_offset: offset,
                logit_len: len,
                threshold: spec.threshold,
                temperature: temperatures[i].max(1e-4),
            });
            offset += len;
        }

        Ok(Self {
            schema,
            hidden_dim,
            total_logits,
            trunk_w,
            trunk_b,
            head_w,
            head_b,
            temperatures,
            compiled_heads,
            tier0,
            escalation_threshold: escalation_threshold.clamp(0.0, 1.0),
        })
    }

    #[inline]
    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[inline]
    pub fn total_logits(&self) -> usize {
        self.total_logits
    }

    #[inline]
    pub fn escalation_threshold(&self) -> f32 {
        self.escalation_threshold
    }

    #[inline]
    pub fn trunk_weights(&self) -> (&[f32], &[f32]) {
        (&self.trunk_w, &self.trunk_b)
    }

    #[inline]
    pub fn head_weights(&self) -> (&[f32], &[f32]) {
        (&self.head_w, &self.head_b)
    }

    #[inline]
    pub fn temperatures(&self) -> &[f32] {
        &self.temperatures
    }

    /// Return a copy of this engine with Tier-0 early-exit disabled so every
    /// request runs through the full Tier-1 Wide+Deep shared trunk.
    pub fn without_tier0(&self) -> Self {
        let mut cloned = self.clone();
        cloned.tier0 = None;
        cloned
    }

    /// Total multiply-accumulate operations executed on the Tier-1 path.
    #[inline]
    pub fn tier1_macs(&self) -> usize {
        self.hidden_dim * FEATURE_DIM + self.total_logits * (DENSE_DIM + self.hidden_dim)
    }

    /// Total multiply-accumulate operations executed on the Tier-0 fast reflex path.
    #[inline]
    pub fn tier0_macs(&self) -> usize {
        self.total_logits * FEATURE_DIM
    }

    /// Approximate resident weight memory footprint in bytes.
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        let base =
            (self.trunk_w.len() + self.trunk_b.len() + self.head_w.len() + self.head_b.len()) * 4;
        let t0 = self
            .tier0
            .as_ref()
            .map_or(0, |t| (t.weights.len() + t.bias.len()) * 4);
        base + t0
    }

    /// Classify a [`RequestView`] and return a stack-allocated [`DecisionFrame`].
    ///
    /// Performs **zero heap allocations**.
    #[inline]
    pub fn classify(&self, req: &RequestView<'_>) -> DecisionFrame {
        let mut scratch = EvalScratch::default();
        let mut out = DecisionFrame::default();
        self.classify_into(req, &mut scratch, &mut out);
        out
    }

    /// Classify arbitrary UTF-8 text (support ticket, prompt, log line, JSON)
    /// in a single allocation-free pass.
    #[inline]
    pub fn classify_text(&self, text: &str) -> DecisionFrame {
        let mut scratch = EvalScratch::default();
        let mut out = DecisionFrame::default();
        self.classify_text_into(text, &mut scratch, &mut out);
        out
    }

    /// Zero-allocation text classification reusing caller scratch buffers.
    #[inline]
    pub fn classify_text_into(
        &self,
        text: &str,
        scratch: &mut EvalScratch,
        out: &mut DecisionFrame,
    ) {
        encode_text(text, &mut scratch.signal);
        let signal = scratch.signal;
        self.classify_frame_into(&signal, scratch, out);
    }

    /// Classify a general-purpose [`RecordView`] (text + key/value fields + numerics).
    #[inline]
    pub fn classify_record(&self, rec: &RecordView<'_>) -> DecisionFrame {
        let mut scratch = EvalScratch::default();
        let mut out = DecisionFrame::default();
        self.classify_record_into(rec, &mut scratch, &mut out);
        out
    }

    /// Zero-allocation structured record classification reusing caller scratch buffers.
    #[inline]
    pub fn classify_record_into(
        &self,
        rec: &RecordView<'_>,
        scratch: &mut EvalScratch,
        out: &mut DecisionFrame,
    ) {
        encode_record(rec, &mut scratch.signal);
        let signal = scratch.signal;
        self.classify_frame_into(&signal, scratch, out);
    }

    /// Zero-allocation hot-path classification reusing caller-owned scratch and output buffers.
    #[inline]
    pub fn classify_into(
        &self,
        req: &RequestView<'_>,
        scratch: &mut EvalScratch,
        out: &mut DecisionFrame,
    ) {
        encode_request(req, &mut scratch.signal);
        let signal = scratch.signal;
        self.classify_frame_into(&signal, scratch, out);
    }

    /// Classify a pre-extracted [`SignalFrame`] directly (skips HTTP scanning).
    #[inline]
    pub fn classify_frame(&self, signal: &SignalFrame) -> DecisionFrame {
        let mut scratch = EvalScratch::default();
        let mut out = DecisionFrame::default();
        self.classify_frame_into(signal, &mut scratch, &mut out);
        out
    }

    /// Strictly zero-allocation classification over a pre-extracted [`SignalFrame`].
    #[inline]
    pub fn classify_frame_into(
        &self,
        signal: &SignalFrame,
        scratch: &mut EvalScratch,
        out: &mut DecisionFrame,
    ) {
        out.ja4h_hash = signal.ja4h_hash;
        out.fast_flags = signal.fast_flags;
        out.head_count = self.compiled_heads.len();

        // ------------------------------------------------------------------
        // Tier-0 Fast Reflex Cascade (single linear GEMV + early exit)
        // ------------------------------------------------------------------
        if let Some(ref t0) = self.tier0 {
            gemv_f32_add_bias(
                &t0.weights,
                self.total_logits,
                FEATURE_DIM,
                &signal.features,
                &t0.bias,
                &mut scratch.logits,
            );
            let min_conf = self.decode_heads(&scratch.logits, Some(&t0.temperatures), out);
            if min_conf >= t0.exit_confidence {
                out.tier = CascadeTier::Tier0FastReflex;
                out.min_confidence = min_conf;
                out.needs_escalation = min_conf < self.escalation_threshold;
                return;
            }
        }

        // ------------------------------------------------------------------
        // Tier-1 Shared Non-Linear Trunk + Fused Parallel Head Bank
        // ------------------------------------------------------------------
        let h_dim = self.hidden_dim;
        let latent_dim = DENSE_DIM + h_dim;

        // 1. Shared factorized hidden layer: h = HardSwish(W_trunk * x + b_trunk)
        gemv_f32_hard_swish(
            &self.trunk_w,
            h_dim,
            FEATURE_DIM,
            &signal.features,
            &self.trunk_b,
            &mut scratch.hidden,
        );

        // 2. Wide+Deep concatenation: z = [x_dense ; h]
        scratch.latent[..DENSE_DIM].copy_from_slice(&signal.features[..DENSE_DIM]);
        scratch.latent[DENSE_DIM..latent_dim].copy_from_slice(&scratch.hidden[..h_dim]);

        // 3. Single fused GEMV computes all logits for all heads simultaneously
        gemv_f32_add_bias(
            &self.head_w,
            self.total_logits,
            latent_dim,
            &scratch.latent[..latent_dim],
            &self.head_b,
            &mut scratch.logits,
        );

        // 4. Calibrated decoding into typed Choice / Score / Noul heads
        let min_conf = self.decode_heads(&scratch.logits, None, out);
        out.tier = CascadeTier::Tier1SharedTrunk;
        out.min_confidence = min_conf;
        out.needs_escalation = min_conf < self.escalation_threshold;
    }

    /// Classify a batch of requests reusing a single stack scratchpad.
    pub fn classify_batch(&self, requests: &[RequestView<'_>], outputs: &mut [DecisionFrame]) {
        let mut scratch = EvalScratch::default();
        let n = requests.len().min(outputs.len());
        for i in 0..n {
            self.classify_into(&requests[i], &mut scratch, &mut outputs[i]);
        }
    }

    /// Look up a head output by name (convenience API; for hottest loops, cache
    /// `engine.schema().head_index(name)` once at startup and index `frame.heads[idx]`).
    #[inline]
    pub fn head_output<'a>(&self, frame: &'a DecisionFrame, name: &str) -> Option<&'a HeadOutput> {
        let idx = self.schema.head_index(name)?;
        frame.get(idx)
    }

    #[inline(always)]
    fn decode_heads(
        &self,
        logits: &[f32],
        override_temps: Option<&[f32]>,
        out: &mut DecisionFrame,
    ) -> f32 {
        let mut min_conf = 1.0f32;
        for (i, head) in self.compiled_heads.iter().enumerate() {
            let temp = match override_temps {
                Some(t) => t[i].max(1e-4),
                None => head.temperature,
            };
            let slice = &logits[head.logit_offset..head.logit_offset + head.logit_len];
            let decoded = match head.kind {
                HeadKind::Noul => {
                    let p = fast_sigmoid(slice[0] / temp);
                    let ans = NoulAnswer::new(p, head.threshold);
                    if ans.confidence < min_conf {
                        min_conf = ans.confidence;
                    }
                    HeadOutput::Noul(ans)
                }
                HeadKind::Choice => {
                    let mut probs = [0.0f32; MAX_CLASSES];
                    softmax_temp(slice, temp, &mut probs[..head.logit_len]);
                    let (index, margin, confidence) =
                        summarize_distribution(&probs[..head.logit_len]);
                    if confidence < min_conf {
                        min_conf = confidence;
                    }
                    HeadOutput::Choice {
                        index,
                        len: head.logit_len,
                        probs,
                        confidence,
                        margin,
                    }
                }
                HeadKind::Score => {
                    let mut probs = [0.0f32; MAX_CLASSES];
                    softmax_temp(slice, temp, &mut probs[..head.logit_len]);
                    let (level, _margin, confidence) =
                        summarize_distribution(&probs[..head.logit_len]);
                    let mut expected = 0.0f32;
                    for (lv, &p) in probs[..head.logit_len].iter().enumerate() {
                        expected = (lv as f32).mul_add(p, expected);
                    }
                    if confidence < min_conf {
                        min_conf = confidence;
                    }
                    HeadOutput::Score {
                        expected,
                        level,
                        len: head.logit_len,
                        probs,
                        confidence,
                    }
                }
            };
            out.heads[i] = decoded;
        }
        min_conf
    }
}

/// Thread-safe, atomically hot-swappable handle to a [`ReflexEngine`].
///
/// Allows edge proxies to push newly calibrated `.kref` weight bundles live
/// without restarting workers or dropping in-flight classifications.
#[derive(Clone, Debug)]
pub struct LiveReflex {
    inner: Arc<RwLock<Arc<ReflexEngine>>>,
}

impl LiveReflex {
    pub fn new(engine: ReflexEngine) -> Self {
        Self {
            inner: Arc::new(RwLock::new(Arc::new(engine))),
        }
    }

    /// Obtain a cheap `Arc` snapshot of the currently active engine.
    #[inline]
    pub fn snapshot(&self) -> Arc<ReflexEngine> {
        self.inner
            .read()
            .expect("LiveReflex lock poisoned")
            .clone()
    }

    /// Atomically replace the active model with a new calibrated bundle.
    pub fn swap(&self, next: ReflexEngine) -> Arc<ReflexEngine> {
        let mut guard = self.inner.write().expect("LiveReflex lock poisoned");
        std::mem::replace(&mut *guard, Arc::new(next))
    }

    #[inline]
    pub fn classify(&self, req: &RequestView<'_>) -> DecisionFrame {
        let engine = self.snapshot();
        engine.classify(req)
    }
}
