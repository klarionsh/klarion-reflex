//! Pure-Rust, zero-dependency multi-head trainer and probability calibrator.
//!
//! Trains a shared Wide+Deep [`ReflexEngine`] across mixed `Noul`, `Choice`,
//! and `Score` heads simultaneously, optionally fits the Tier-0 fast reflex
//! cascade, and optimizes per-head temperature scaling on a validation split
//! to minimize Negative Log-Likelihood (NLL) and Expected Calibration Error (ECE).

use crate::features::{
    encode_record, encode_request, encode_text, RecordView, RequestView, SignalFrame, DENSE_DIM,
    FEATURE_DIM,
};
use crate::model::{ModelError, ReflexEngine, Tier0Cascade};
use crate::schema::{HeadKind, Schema};
use crate::simd::{exact_sigmoid, hard_swish, hard_swish_grad};

/// Supervised label for a single head on one training example.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HeadTarget {
    /// Binary label (`0.0` or `1.0`, or soft probability target in `[0, 1]`).
    Noul(f32),
    /// Discrete class index (`0 .. K-1`).
    Choice(usize),
    /// Discrete ordinal rubric level (`0 .. L-1`).
    Score(usize),
    /// Mask out this head on this example (partial supervision).
    Ignore,
}

/// One labeled training/validation example.
#[derive(Clone, Debug)]
pub struct TrainingSample {
    pub signal: SignalFrame,
    pub targets: Vec<HeadTarget>,
    pub weight: f32,
}

impl TrainingSample {
    /// Build a training sample from an HTTP [`RequestView`].
    pub fn from_request(req: &RequestView<'_>, targets: Vec<HeadTarget>) -> Self {
        let mut signal = SignalFrame::default();
        encode_request(req, &mut signal);
        Self {
            signal,
            targets,
            weight: 1.0,
        }
    }

    /// Build a training sample from arbitrary free-form text (support tickets,
    /// agent prompts, logs, emails, JSON payloads).
    pub fn from_text(text: &str, targets: Vec<HeadTarget>) -> Self {
        let mut signal = SignalFrame::default();
        encode_text(text, &mut signal);
        Self {
            signal,
            targets,
            weight: 1.0,
        }
    }

    /// Build a training sample from a structured [`RecordView`].
    pub fn from_record(rec: &RecordView<'_>, targets: Vec<HeadTarget>) -> Self {
        let mut signal = SignalFrame::default();
        encode_record(rec, &mut signal);
        Self {
            signal,
            targets,
            weight: 1.0,
        }
    }

    /// Build a training sample directly from a pre-extracted [`SignalFrame`].
    pub fn from_signal(signal: SignalFrame, targets: Vec<HeadTarget>) -> Self {
        Self {
            signal,
            targets,
            weight: 1.0,
        }
    }

    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }
}

/// Hyperparameters for [`train_reflex`].
#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub hidden_dim: usize,
    pub epochs: usize,
    pub learning_rate: f32,
    pub l2_decay: f32,
    pub seed: u64,
    /// Fit a Tier-0 linear fast-reflex cascade alongside the Tier-1 trunk.
    pub enable_tier0: bool,
    pub tier0_exit_confidence: f32,
    pub escalation_threshold: f32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 32,
            epochs: 60,
            learning_rate: 0.035,
            l2_decay: 5e-4,
            seed: 0x4B4C_4152_494F_4E01,
            enable_tier0: true,
            tier0_exit_confidence: 0.94,
            escalation_threshold: 0.45,
        }
    }
}

/// Per-head validation metrics reported after training and calibration.
#[derive(Clone, Debug)]
pub struct HeadCalibrationReport {
    pub head_name: String,
    pub temperature: f32,
    pub accuracy: f32,
    pub ece: f32,
    pub brier: f32,
    pub nll: f32,
}

/// Summary of a completed training + calibration run.
#[derive(Clone, Debug)]
pub struct TrainReport {
    pub final_train_loss: f32,
    pub head_reports: Vec<HeadCalibrationReport>,
}

/// Train and temperature-calibrate a [`ReflexEngine`] from labeled samples.
pub fn train_reflex(
    schema: Schema,
    train_samples: &[TrainingSample],
    val_samples: &[TrainingSample],
    cfg: &TrainConfig,
) -> Result<(ReflexEngine, TrainReport), ModelError> {
    let h_dim = cfg.hidden_dim;
    let latent_dim = DENSE_DIM + h_dim;
    let total_logits = schema.total_logits();
    let head_count = schema.heads.len();

    let mut rng = SplitMix64::new(cfg.seed);

    // Xavier/He-scaled deterministic initialization
    let trunk_scale = (2.0 / FEATURE_DIM as f32).sqrt() * 0.5;
    let head_scale = (1.0 / latent_dim as f32).sqrt() * 0.5;

    let mut trunk_w: Vec<f32> = (0..h_dim * FEATURE_DIM)
        .map(|_| rng.next_signed() * trunk_scale)
        .collect();
    let mut trunk_b = vec![0.0f32; h_dim];
    let mut head_w: Vec<f32> = (0..total_logits * latent_dim)
        .map(|_| rng.next_signed() * head_scale)
        .collect();
    let mut head_b = vec![0.0f32; total_logits];

    // Momentum buffers
    let mut v_trunk_w = vec![0.0f32; trunk_w.len()];
    let mut v_trunk_b = vec![0.0f32; trunk_b.len()];
    let mut v_head_w = vec![0.0f32; head_w.len()];
    let mut v_head_b = vec![0.0f32; head_b.len()];

    let mut offsets = Vec::with_capacity(head_count);
    let mut off = 0usize;
    for h in &schema.heads {
        offsets.push((off, h.logit_dim(), h.kind));
        off += h.logit_dim();
    }

    let mut pre_h = vec![0.0f32; h_dim];
    let mut latent = vec![0.0f32; latent_dim];
    let mut logits = vec![0.0f32; total_logits];
    let mut d_logits = vec![0.0f32; total_logits];
    let mut d_hidden = vec![0.0f32; h_dim];

    let mut order: Vec<usize> = (0..train_samples.len()).collect();
    let mut final_loss = 0.0f32;
    let momentum = 0.85f32;

    for epoch in 0..cfg.epochs {
        // Cosine learning-rate decay
        let progress = epoch as f32 / cfg.epochs.max(1) as f32;
        let lr = cfg.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + (core::f32::consts::PI * progress).cos()));

        // Fisher-Yates shuffle
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }

        let mut epoch_loss = 0.0f32;
        let mut active_count = 0.0f32;

        for &idx in &order {
            let sample = &train_samples[idx];
            let x = &sample.signal.features;

            // Forward: trunk
            for r in 0..h_dim {
                let row = &trunk_w[r * FEATURE_DIM..(r + 1) * FEATURE_DIM];
                let mut sum = trunk_b[r];
                for c in 0..FEATURE_DIM {
                    sum = row[c].mul_add(x[c], sum);
                }
                pre_h[r] = sum;
                latent[DENSE_DIM + r] = hard_swish(sum);
            }
            latent[..DENSE_DIM].copy_from_slice(&x[..DENSE_DIM]);

            // Forward: parallel head bank
            for r in 0..total_logits {
                let row = &head_w[r * latent_dim..(r + 1) * latent_dim];
                let mut sum = head_b[r];
                for c in 0..latent_dim {
                    sum = row[c].mul_add(latent[c], sum);
                }
                logits[r] = sum;
                d_logits[r] = 0.0;
            }

            // Multi-head loss & logit gradients
            let sample_w = sample.weight;
            for (hi, &(offset, dim, kind)) in offsets.iter().enumerate() {
                let target = sample
                    .targets
                    .get(hi)
                    .copied()
                    .unwrap_or(HeadTarget::Ignore);
                match (kind, target) {
                    (HeadKind::Noul, HeadTarget::Noul(y)) => {
                        let p = exact_sigmoid(logits[offset]);
                        let y = y.clamp(0.0, 1.0);
                        let eps = 1e-6f32;
                        epoch_loss +=
                            -sample_w * (y * (p + eps).ln() + (1.0 - y) * (1.0 - p + eps).ln());
                        d_logits[offset] = sample_w * (p - y);
                        active_count += sample_w;
                    }
                    (HeadKind::Choice, HeadTarget::Choice(cls)) if cls < dim => {
                        let (loss, _) = softmax_ce_grad(
                            &logits[offset..offset + dim],
                            cls,
                            sample_w,
                            &mut d_logits[offset..offset + dim],
                        );
                        epoch_loss += loss;
                        active_count += sample_w;
                    }
                    (HeadKind::Score, HeadTarget::Score(lv)) if lv < dim => {
                        // Soft ordinal cross-entropy (Gaussian neighborhood target smoothing)
                        let (loss, _) = ordinal_soft_ce_grad(
                            &logits[offset..offset + dim],
                            lv,
                            sample_w,
                            &mut d_logits[offset..offset + dim],
                        );
                        epoch_loss += loss;
                        active_count += sample_w;
                    }
                    _ => {}
                }
            }

            // Backprop into hidden layer
            for v in d_hidden.iter_mut() {
                *v = 0.0;
            }
            for r in 0..total_logits {
                let g = d_logits[r];
                if g == 0.0 {
                    continue;
                }
                let row_off = r * latent_dim;
                for h in 0..h_dim {
                    d_hidden[h] += g * head_w[row_off + DENSE_DIM + h];
                }
                // Update head weights & bias with momentum + L2
                v_head_b[r] = momentum * v_head_b[r] + g;
                head_b[r] -= lr * v_head_b[r];
                for c in 0..latent_dim {
                    let grad = g * latent[c] + cfg.l2_decay * head_w[row_off + c];
                    v_head_w[row_off + c] = momentum * v_head_w[row_off + c] + grad;
                    head_w[row_off + c] -= lr * v_head_w[row_off + c];
                }
            }

            // Update trunk weights & bias
            for h in 0..h_dim {
                let g = d_hidden[h] * hard_swish_grad(pre_h[h]);
                if g == 0.0 {
                    continue;
                }
                v_trunk_b[h] = momentum * v_trunk_b[h] + g;
                trunk_b[h] -= lr * v_trunk_b[h];
                let row_off = h * FEATURE_DIM;
                for c in 0..FEATURE_DIM {
                    let grad = g * x[c] + cfg.l2_decay * trunk_w[row_off + c];
                    v_trunk_w[row_off + c] = momentum * v_trunk_w[row_off + c] + grad;
                    trunk_w[row_off + c] -= lr * v_trunk_w[row_off + c];
                }
            }
        }

        final_loss = if active_count > 0.0 {
            epoch_loss / active_count
        } else {
            0.0
        };
    }

    let eval_set = if val_samples.is_empty() {
        train_samples
    } else {
        val_samples
    };

    // Fit per-head calibrated temperatures on validation split
    let (temperatures, head_reports) = calibrate_trunk_heads(
        &schema,
        h_dim,
        &trunk_w,
        &trunk_b,
        &head_w,
        &head_b,
        eval_set,
    );

    // Optionally train Tier-0 direct linear cascade
    let tier0 = if cfg.enable_tier0 {
        Some(train_tier0_cascade(
            &schema,
            train_samples,
            eval_set,
            cfg,
        ))
    } else {
        None
    };

    let engine = ReflexEngine::from_weights(
        schema,
        h_dim,
        trunk_w,
        trunk_b,
        head_w,
        head_b,
        temperatures,
        tier0,
        cfg.escalation_threshold,
    )?;

    Ok((
        engine,
        TrainReport {
            final_train_loss: final_loss,
            head_reports,
        },
    ))
}

fn train_tier0_cascade(
    schema: &Schema,
    train_samples: &[TrainingSample],
    val_samples: &[TrainingSample],
    cfg: &TrainConfig,
) -> Tier0Cascade {
    let total_logits = schema.total_logits();
    let head_count = schema.heads.len();
    let mut w = vec![0.0f32; total_logits * FEATURE_DIM];
    let mut b = vec![0.0f32; total_logits];
    let mut logits = vec![0.0f32; total_logits];
    let mut d_logits = vec![0.0f32; total_logits];

    let mut offsets = Vec::with_capacity(head_count);
    let mut off = 0usize;
    for h in &schema.heads {
        offsets.push((off, h.logit_dim(), h.kind));
        off += h.logit_dim();
    }

    let epochs = (cfg.epochs / 2).max(20);
    for epoch in 0..epochs {
        let lr = cfg.learning_rate * (1.0 - 0.7 * (epoch as f32 / epochs as f32));
        for sample in train_samples {
            let x = &sample.signal.features;
            for r in 0..total_logits {
                let row = &w[r * FEATURE_DIM..(r + 1) * FEATURE_DIM];
                let mut sum = b[r];
                for c in 0..FEATURE_DIM {
                    sum = row[c].mul_add(x[c], sum);
                }
                logits[r] = sum;
                d_logits[r] = 0.0;
            }

            for (hi, &(offset, dim, kind)) in offsets.iter().enumerate() {
                let target = sample
                    .targets
                    .get(hi)
                    .copied()
                    .unwrap_or(HeadTarget::Ignore);
                match (kind, target) {
                    (HeadKind::Noul, HeadTarget::Noul(y)) => {
                        let p = exact_sigmoid(logits[offset]);
                        d_logits[offset] = sample.weight * (p - y.clamp(0.0, 1.0));
                    }
                    (HeadKind::Choice, HeadTarget::Choice(cls)) if cls < dim => {
                        let _ = softmax_ce_grad(
                            &logits[offset..offset + dim],
                            cls,
                            sample.weight,
                            &mut d_logits[offset..offset + dim],
                        );
                    }
                    (HeadKind::Score, HeadTarget::Score(lv)) if lv < dim => {
                        let _ = ordinal_soft_ce_grad(
                            &logits[offset..offset + dim],
                            lv,
                            sample.weight,
                            &mut d_logits[offset..offset + dim],
                        );
                    }
                    _ => {}
                }
            }

            for r in 0..total_logits {
                let g = d_logits[r];
                if g == 0.0 {
                    continue;
                }
                b[r] -= lr * g;
                let row_off = r * FEATURE_DIM;
                for c in 0..FEATURE_DIM {
                    w[row_off + c] -= lr * (g * x[c] + cfg.l2_decay * w[row_off + c]);
                }
            }
        }
    }

    // Calibrate Tier-0 temperatures
    let mut temps = vec![1.0f32; head_count];
    let mut val_logits: Vec<Vec<f32>> = Vec::with_capacity(val_samples.len());
    for sample in val_samples {
        let x = &sample.signal.features;
        let mut l = vec![0.0f32; total_logits];
        for r in 0..total_logits {
            let row = &w[r * FEATURE_DIM..(r + 1) * FEATURE_DIM];
            let mut sum = b[r];
            for c in 0..FEATURE_DIM {
                sum = row[c].mul_add(x[c], sum);
            }
            l[r] = sum;
        }
        val_logits.push(l);
    }

    for (hi, &(offset, dim, kind)) in offsets.iter().enumerate() {
        let (best_t, _) = find_optimal_temperature(&val_logits, val_samples, hi, offset, dim, kind);
        temps[hi] = best_t;
    }

    Tier0Cascade {
        weights: w,
        bias: b,
        temperatures: temps,
        exit_confidence: cfg.tier0_exit_confidence.clamp(0.5, 0.999),
    }
}

fn calibrate_trunk_heads(
    schema: &Schema,
    h_dim: usize,
    trunk_w: &[f32],
    trunk_b: &[f32],
    head_w: &[f32],
    head_b: &[f32],
    val_samples: &[TrainingSample],
) -> (Vec<f32>, Vec<HeadCalibrationReport>) {
    let latent_dim = DENSE_DIM + h_dim;
    let total_logits = schema.total_logits();
    let mut all_logits: Vec<Vec<f32>> = Vec::with_capacity(val_samples.len());

    let mut latent = vec![0.0f32; latent_dim];
    for sample in val_samples {
        let x = &sample.signal.features;
        latent[..DENSE_DIM].copy_from_slice(&x[..DENSE_DIM]);
        for r in 0..h_dim {
            let row = &trunk_w[r * FEATURE_DIM..(r + 1) * FEATURE_DIM];
            let mut sum = trunk_b[r];
            for c in 0..FEATURE_DIM {
                sum = row[c].mul_add(x[c], sum);
            }
            latent[DENSE_DIM + r] = hard_swish(sum);
        }
        let mut l = vec![0.0f32; total_logits];
        for r in 0..total_logits {
            let row = &head_w[r * latent_dim..(r + 1) * latent_dim];
            let mut sum = head_b[r];
            for c in 0..latent_dim {
                sum = row[c].mul_add(latent[c], sum);
            }
            l[r] = sum;
        }
        all_logits.push(l);
    }

    let mut temps = Vec::with_capacity(schema.heads.len());
    let mut reports = Vec::with_capacity(schema.heads.len());
    let mut offset = 0usize;
    for (hi, spec) in schema.heads.iter().enumerate() {
        let dim = spec.logit_dim();
        let (best_t, metrics) =
            find_optimal_temperature(&all_logits, val_samples, hi, offset, dim, spec.kind);
        temps.push(best_t);
        reports.push(HeadCalibrationReport {
            head_name: spec.name.clone(),
            temperature: best_t,
            accuracy: metrics.accuracy,
            ece: metrics.ece,
            brier: metrics.brier,
            nll: metrics.nll,
        });
        offset += dim;
    }
    (temps, reports)
}

#[derive(Clone, Copy, Default)]
struct CalMetrics {
    accuracy: f32,
    ece: f32,
    brier: f32,
    nll: f32,
}

/// Grid + local refinement search for NLL-optimal post-hoc temperature scaling.
fn find_optimal_temperature(
    all_logits: &[Vec<f32>],
    samples: &[TrainingSample],
    head_idx: usize,
    offset: usize,
    dim: usize,
    kind: HeadKind,
) -> (f32, CalMetrics) {
    let mut best_t = 1.0f32;
    let mut best_nll = f32::INFINITY;

    // Coarse log-spaced scan over [0.3, 3.5]
    for step in 0..=40 {
        let t = 0.3 * (3.5f32 / 0.3f32).powf(step as f32 / 40.0);
        let m = evaluate_head_calibration(all_logits, samples, head_idx, offset, dim, kind, t);
        if m.nll < best_nll {
            best_nll = m.nll;
            best_t = t;
        }
    }

    // Fine scan around best_t
    let lo = (best_t * 0.85).max(0.25);
    let hi = (best_t * 1.15).min(4.0);
    for step in 0..=20 {
        let t = lo + (hi - lo) * (step as f32 / 20.0);
        let m = evaluate_head_calibration(all_logits, samples, head_idx, offset, dim, kind, t);
        if m.nll < best_nll {
            best_nll = m.nll;
            best_t = t;
        }
    }

    let final_m =
        evaluate_head_calibration(all_logits, samples, head_idx, offset, dim, kind, best_t);
    (best_t, final_m)
}

/// Computes accuracy, Brier score, NLL, and 10-bin Expected Calibration Error (ECE).
fn evaluate_head_calibration(
    all_logits: &[Vec<f32>],
    samples: &[TrainingSample],
    head_idx: usize,
    offset: usize,
    dim: usize,
    kind: HeadKind,
    temp: f32,
) -> CalMetrics {
    const BINS: usize = 10;
    let mut bin_count = [0u32; BINS];
    let mut bin_conf = [0.0f32; BINS];
    let mut bin_acc = [0.0f32; BINS];

    let mut total = 0u32;
    let mut correct = 0u32;
    let mut nll = 0.0f32;
    let mut brier = 0.0f32;

    let inv_t = 1.0 / temp.max(1e-4);

    for (logits, sample) in all_logits.iter().zip(samples.iter()) {
        let target = sample
            .targets
            .get(head_idx)
            .copied()
            .unwrap_or(HeadTarget::Ignore);
        match (kind, target) {
            (HeadKind::Noul, HeadTarget::Noul(y)) => {
                let p = exact_sigmoid(logits[offset] * inv_t);
                let y_bin = if y >= 0.5 { 1.0 } else { 0.0 };
                let pred_pos = p >= 0.5;
                let ok = (pred_pos && y_bin > 0.5) || (!pred_pos && y_bin < 0.5);
                let conf = if pred_pos { p } else { 1.0 - p };
                let eps = 1e-6f32;
                nll += -(y_bin * (p + eps).ln() + (1.0 - y_bin) * (1.0 - p + eps).ln());
                brier += (p - y_bin) * (p - y_bin);
                total += 1;
                if ok {
                    correct += 1;
                }
                let b = ((conf * BINS as f32) as usize).min(BINS - 1);
                bin_count[b] += 1;
                bin_conf[b] += conf;
                bin_acc[b] += if ok { 1.0 } else { 0.0 };
            }
            (HeadKind::Choice, HeadTarget::Choice(cls))
            | (HeadKind::Score, HeadTarget::Score(cls))
                if cls < dim =>
            {
                let slice = &logits[offset..offset + dim];
                let mut max_v = f32::NEG_INFINITY;
                for &v in slice {
                    max_v = max_v.max(v * inv_t);
                }
                let mut probs = [0.0f32; 16];
                let mut sum = 0.0f32;
                for i in 0..dim {
                    let e = (slice[i] * inv_t - max_v).exp();
                    probs[i] = e;
                    sum += e;
                }
                let mut best_i = 0usize;
                let mut best_p = -1.0f32;
                for i in 0..dim {
                    probs[i] /= sum.max(1e-30);
                    if probs[i] > best_p {
                        best_p = probs[i];
                        best_i = i;
                    }
                }
                let ok = best_i == cls;
                nll += -(probs[cls] + 1e-6).ln();
                for i in 0..dim {
                    let y = if i == cls { 1.0 } else { 0.0 };
                    brier += (probs[i] - y) * (probs[i] - y);
                }
                total += 1;
                if ok {
                    correct += 1;
                }
                let b = ((best_p * BINS as f32) as usize).min(BINS - 1);
                bin_count[b] += 1;
                bin_conf[b] += best_p;
                bin_acc[b] += if ok { 1.0 } else { 0.0 };
            }
            _ => {}
        }
    }

    if total == 0 {
        return CalMetrics::default();
    }

    let inv_total = 1.0 / total as f32;
    let mut ece = 0.0f32;
    for b in 0..BINS {
        if bin_count[b] > 0 {
            let avg_conf = bin_conf[b] / bin_count[b] as f32;
            let avg_acc = bin_acc[b] / bin_count[b] as f32;
            ece += (bin_count[b] as f32 * inv_total) * (avg_conf - avg_acc).abs();
        }
    }

    CalMetrics {
        accuracy: correct as f32 * inv_total,
        ece,
        brier: brier * inv_total,
        nll: nll * inv_total,
    }
}

fn softmax_ce_grad(logits: &[f32], target: usize, weight: f32, grad_out: &mut [f32]) -> (f32, f32) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        max_v = max_v.max(v);
    }
    let mut sum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let e = (v - max_v).exp();
        grad_out[i] = e;
        sum += e;
    }
    let inv_sum = 1.0 / sum.max(1e-30);
    let mut target_p = 1e-6f32;
    for (i, g) in grad_out.iter_mut().enumerate() {
        let p = *g * inv_sum;
        if i == target {
            target_p = p;
            *g = weight * (p - 1.0);
        } else {
            *g = weight * p;
        }
    }
    (-weight * (target_p + 1e-6).ln(), target_p)
}

/// Ordinal-aware soft target cross-entropy for `Score` heads so adjacent levels
/// receive smooth probability mass instead of brittle one-hot spikes.
fn ordinal_soft_ce_grad(
    logits: &[f32],
    target_level: usize,
    weight: f32,
    grad_out: &mut [f32],
) -> (f32, f32) {
    let k = logits.len();
    let mut q = [0.0f32; 16];
    let mut q_sum = 0.0f32;
    for i in 0..k {
        let d = (i as f32 - target_level as f32).abs();
        // Sharp unimodal kernel centered at target_level
        let w = (-2.2 * d * d).exp();
        q[i] = w;
        q_sum += w;
    }
    for i in 0..k {
        q[i] /= q_sum;
    }

    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        max_v = max_v.max(v);
    }
    let mut sum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let e = (v - max_v).exp();
        grad_out[i] = e;
        sum += e;
    }
    let inv_sum = 1.0 / sum.max(1e-30);
    let mut loss = 0.0f32;
    for (i, g) in grad_out.iter_mut().enumerate() {
        let p = *g * inv_sum;
        loss -= weight * q[i] * (p + 1e-6).ln();
        *g = weight * (p - q[i]);
    }
    (loss, q[target_level])
}

/// Deterministic SplitMix64 PRNG (zero external dependencies).
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    #[inline]
    pub fn next_signed(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}
