//! Core System-1 typed decision primitives: `Noul`, `Choice`, `Score`, and `DecisionFrame`.
//!
//! Every primitive produces mathematically calibrated probabilities in a single
//! forward pass with zero heap allocations on the inference hot path.

/// Maximum number of classes or rubric levels supported inline without heap allocation.
pub const MAX_CLASSES: usize = 16;

/// Maximum number of parallel decision heads supported inline in a [`DecisionFrame`].
pub const MAX_HEADS: usize = 32;

/// Trait implemented by compile-time typed enums generated via [`crate::define_choice!`].
pub trait ChoiceEnum: Copy + Eq + core::fmt::Debug {
    const COUNT: usize;
    const LABELS: &'static [&'static str];
    fn from_index(index: usize) -> Option<Self>;
    fn to_index(self) -> usize;
    fn as_str(self) -> &'static str;
}

/// Binary proposition output (`Noul`: calibrated yes/no probability in `[0.0, 1.0]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NoulAnswer {
    /// Calibrated probability that the proposition is true (`0.0` = no, `1.0` = yes).
    pub prob: f32,
    /// Decision threshold configured on this head (default `0.5`).
    pub threshold: f32,
    /// Distance-from-uncertainty confidence in `[0.0, 1.0]` (`|2p - 1|`).
    pub confidence: f32,
}

impl NoulAnswer {
    #[inline(always)]
    pub fn new(prob: f32, threshold: f32) -> Self {
        let p = prob.clamp(0.0, 1.0);
        Self {
            prob: p,
            threshold,
            confidence: (2.0 * p - 1.0).abs(),
        }
    }

    /// Returns `true` when `prob >= threshold`.
    #[inline(always)]
    pub fn triggered(&self) -> bool {
        self.prob >= self.threshold
    }

    /// Returns `true` when the probability sits inside `[threshold - band, threshold + band]`.
    #[inline(always)]
    pub fn is_borderline(&self, band: f32) -> bool {
        (self.prob - self.threshold).abs() <= band
    }
}

/// Categorical decision output over `K` mutually exclusive options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChoiceAnswer<const K: usize> {
    /// Index of the highest-probability option.
    pub index: usize,
    /// Full calibrated probability distribution summing to `1.0`.
    pub probs: [f32; K],
    /// Normalized certainty (`1 - H(p) / ln(K)`), in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Margin between top-1 and top-2 probabilities (`p_1 - p_2`).
    pub margin: f32,
}

/// Strongly-typed categorical output wrapping a [`ChoiceEnum`] variant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TypedChoice<E: ChoiceEnum, const K: usize> {
    pub choice: E,
    pub probs: [f32; K],
    pub confidence: f32,
    pub margin: f32,
}

impl<E: ChoiceEnum, const K: usize> TypedChoice<E, K> {
    #[inline(always)]
    pub fn prob_of(&self, variant: E) -> f32 {
        let idx = variant.to_index();
        if idx < K {
            self.probs[idx]
        } else {
            0.0
        }
    }
}

/// Ordered ordinal rubric score over `L` discrete levels (`0 .. L-1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreAnswer<const L: usize> {
    /// Expected continuous score `sum_{i=0}^{L-1} i * probs[i]`.
    pub expected: f32,
    /// Most likely discrete rubric level.
    pub level: usize,
    /// Calibrated probability per rubric level.
    pub probs: [f32; L],
    /// Normalized certainty (`1 - H(p) / ln(L)`), in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Inline, stack-allocated output for any dynamically configured decision head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HeadOutput {
    Noul(NoulAnswer),
    Choice {
        index: usize,
        len: usize,
        probs: [f32; MAX_CLASSES],
        confidence: f32,
        margin: f32,
    },
    Score {
        expected: f32,
        level: usize,
        len: usize,
        probs: [f32; MAX_CLASSES],
        confidence: f32,
    },
}

impl Default for HeadOutput {
    fn default() -> Self {
        Self::Noul(NoulAnswer::default())
    }
}

impl HeadOutput {
    #[inline(always)]
    pub fn as_noul(&self) -> Option<NoulAnswer> {
        match *self {
            Self::Noul(n) => Some(n),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn choice_index(&self) -> Option<usize> {
        match *self {
            Self::Choice { index, .. } => Some(index),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn choice_probs(&self) -> Option<&[f32]> {
        match self {
            Self::Choice { probs, len, .. } => Some(&probs[..*len]),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn score_expected(&self) -> Option<f32> {
        match *self {
            Self::Score { expected, .. } => Some(expected),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn score_level(&self) -> Option<usize> {
        match *self {
            Self::Score { level, .. } => Some(level),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn confidence(&self) -> f32 {
        match *self {
            Self::Noul(n) => n.confidence,
            Self::Choice { confidence, .. } => confidence,
            Self::Score { confidence, .. } => confidence,
        }
    }

    /// Convert a dynamic `Choice` head output into a strongly typed [`TypedChoice`].
    #[inline(always)]
    pub fn into_typed_choice<E: ChoiceEnum, const K: usize>(&self) -> Option<TypedChoice<E, K>> {
        match *self {
            Self::Choice {
                index,
                len,
                probs,
                confidence,
                margin,
            } if len == K && K == E::COUNT => {
                let choice = E::from_index(index)?;
                let mut fixed = [0.0f32; K];
                fixed.copy_from_slice(&probs[..K]);
                Some(TypedChoice {
                    choice,
                    probs: fixed,
                    confidence,
                    margin,
                })
            }
            _ => None,
        }
    }

    /// Convert a dynamic `Score` head output into a fixed-size [`ScoreAnswer`].
    #[inline(always)]
    pub fn into_score<const L: usize>(&self) -> Option<ScoreAnswer<L>> {
        match *self {
            Self::Score {
                expected,
                level,
                len,
                probs,
                confidence,
            } if len == L => {
                let mut fixed = [0.0f32; L];
                fixed.copy_from_slice(&probs[..L]);
                Some(ScoreAnswer {
                    expected,
                    level,
                    probs: fixed,
                    confidence,
                })
            }
            _ => None,
        }
    }
}

/// Which cascade tier produced a [`DecisionFrame`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CascadeTier {
    /// Decided in Tier-0 linear/int8 fast reflex path without running the non-linear trunk.
    Tier0FastReflex = 0,
    /// Decided in Tier-1 shared non-linear trunk + full parallel head bank.
    #[default]
    Tier1SharedTrunk = 1,
}

/// Zero-allocation stack-resident output container holding all head answers from
/// a single forward pass.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct DecisionFrame {
    pub heads: [HeadOutput; MAX_HEADS],
    pub head_count: usize,
    pub tier: CascadeTier,
    /// Minimum calibrated confidence across all evaluated heads.
    pub min_confidence: f32,
    /// True when calibrated confidence falls below the model's System-2 escalation threshold.
    pub needs_escalation: bool,
    /// Deterministic JA4H-style request fingerprint computed during feature extraction.
    pub ja4h_hash: u64,
    /// Fast reflex telemetry bitmask (`features::FLAG_*`).
    pub fast_flags: u32,
}

impl Default for DecisionFrame {
    fn default() -> Self {
        Self {
            heads: [HeadOutput::default(); MAX_HEADS],
            head_count: 0,
            tier: CascadeTier::Tier1SharedTrunk,
            min_confidence: 1.0,
            needs_escalation: false,
            ja4h_hash: 0,
            fast_flags: 0,
        }
    }
}

impl DecisionFrame {
    #[inline(always)]
    pub fn get(&self, index: usize) -> Option<&HeadOutput> {
        if index < self.head_count {
            Some(&self.heads[index])
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn slice(&self) -> &[HeadOutput] {
        &self.heads[..self.head_count]
    }
}

/// Compute `(argmax, top1 - top2 margin, normalized_confidence)` over a probability slice.
#[inline(always)]
pub fn summarize_distribution(probs: &[f32]) -> (usize, f32, f32) {
    let k = probs.len();
    if k <= 1 {
        return (0, 1.0, 1.0);
    }

    let mut best_idx = 0usize;
    let mut best_p = -1.0f32;
    let mut second_p = -1.0f32;
    let mut entropy = 0.0f32;

    for (i, &p) in probs.iter().enumerate() {
        if p > best_p {
            second_p = best_p;
            best_p = p;
            best_idx = i;
        } else if p > second_p {
            second_p = p;
        }
        if p > 1e-7 {
            entropy -= p * crate::simd::fast_ln(p);
        }
    }

    // Precomputed 1 / ln(K) avoids calling `ln()` on every request for common K.
    let inv_max_entropy = match k {
        2 => 1.0 / core::f32::consts::LN_2,
        3 => 1.0 / 1.098_612_3,
        4 => 1.0 / 1.386_294_4,
        5 => 1.0 / 1.609_438,
        6 => 1.0 / 1.791_759_5,
        8 => 1.0 / 2.079_441_5,
        _ => 1.0 / crate::simd::fast_ln(k as f32).max(1e-6),
    };
    let confidence = (1.0 - entropy * inv_max_entropy).clamp(0.0, 1.0);
    let margin = (best_p - second_p.max(0.0)).clamp(0.0, 1.0);
    (best_idx, margin, confidence)
}
