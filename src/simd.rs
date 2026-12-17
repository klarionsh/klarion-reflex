//! Hand-rolled SIMD kernels and fast math for L1-resident inference.
//!
//! Nothing fancy or magical here: just keeping vectors 64-byte aligned, tiling
//! GEMV 4 output rows at a time so `x` stays in registers instead of thrashing
//! L1 load ports, and avoiding `libm` calls on the hot path with a range-reduced
//! polynomial `fast_exp`. Falls back cleanly to 4-way unrolled scalar code on
//! targets without NEON or AVX2+FMA.

#![allow(clippy::needless_range_loop)]

/// 64-byte cache-line aligned wrapper for fixed-size arrays and buffers.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aligned64<T>(pub T);

impl<T> std::ops::Deref for Aligned64<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> std::ops::DerefMut for Aligned64<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Returns the active SIMD backend name compiled/detected on this CPU.
pub fn active_simd_backend() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        "aarch64-neon-fma"
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return "x86_64-avx2-fma";
        }
        "x86_64-scalar-autovec"
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "scalar-autovec"
    }
}

/// Fast SIMD dot product over two equal-length `f32` slices.
#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        unsafe { dot_f32_neon(a, b) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime feature check guarantees AVX2 + FMA.
            return unsafe { dot_f32_avx2(a, b) };
        }
        dot_f32_scalar(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_f32_scalar(a, b)
    }
}

/// Portable 4-accumulator scalar dot product (also used for parity verification).
#[inline(always)]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = n / 4;
    let mut i = 0;
    while i < chunks * 4 {
        s0 = a[i].mul_add(b[i], s0);
        s1 = a[i + 1].mul_add(b[i + 1], s1);
        s2 = a[i + 2].mul_add(b[i + 2], s2);
        s3 = a[i + 3].mul_add(b[i + 3], s3);
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum = a[i].mul_add(b[i], sum);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = vld1q_f32(ap.add(i));
        let b0 = vld1q_f32(bp.add(i));
        let a1 = vld1q_f32(ap.add(i + 4));
        let b1 = vld1q_f32(bp.add(i + 4));
        let a2 = vld1q_f32(ap.add(i + 8));
        let b2 = vld1q_f32(bp.add(i + 8));
        let a3 = vld1q_f32(ap.add(i + 12));
        let b3 = vld1q_f32(bp.add(i + 12));

        acc0 = vfmaq_f32(acc0, a0, b0);
        acc1 = vfmaq_f32(acc1, a1, b1);
        acc2 = vfmaq_f32(acc2, a2, b2);
        acc3 = vfmaq_f32(acc3, a3, b3);
        i += 16;
    }
    while i + 4 <= n {
        let av = vld1q_f32(ap.add(i));
        let bv = vld1q_f32(bp.add(i));
        acc0 = vfmaq_f32(acc0, av, bv);
        i += 4;
    }

    let sum01 = vaddq_f32(acc0, acc1);
    let sum23 = vaddq_f32(acc2, acc3);
    let mut total = vaddvq_f32(vaddq_f32(sum01, sum23));

    while i < n {
        total = (*ap.add(i)).mul_add(*bp.add(i), total);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 32 <= n {
        let a0 = _mm256_loadu_ps(ap.add(i));
        let b0 = _mm256_loadu_ps(bp.add(i));
        let a1 = _mm256_loadu_ps(ap.add(i + 8));
        let b1 = _mm256_loadu_ps(bp.add(i + 8));
        let a2 = _mm256_loadu_ps(ap.add(i + 16));
        let b2 = _mm256_loadu_ps(bp.add(i + 16));
        let a3 = _mm256_loadu_ps(ap.add(i + 24));
        let b3 = _mm256_loadu_ps(bp.add(i + 24));

        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        acc2 = _mm256_fmadd_ps(a2, b2, acc2);
        acc3 = _mm256_fmadd_ps(a3, b3, acc3);
        i += 32;
    }
    while i + 8 <= n {
        let av = _mm256_loadu_ps(ap.add(i));
        let bv = _mm256_loadu_ps(bp.add(i));
        acc0 = _mm256_fmadd_ps(av, bv, acc0);
        i += 8;
    }

    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let sum = _mm256_add_ps(sum01, sum23);

    let hi = _mm256_extractf128_ps(sum, 1);
    let lo = _mm256_castps256_ps128(sum);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

    while i < n {
        total = (*ap.add(i)).mul_add(*bp.add(i), total);
        i += 1;
    }
    total
}

/// Quantized `i8` dot product for L1-resident Tier-0 weights.
#[inline(always)]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Baseline NEON is always available on aarch64.
        unsafe { dot_i8_neon(a, b) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dot_i8_scalar(a, b)
    }
}

#[inline(always)]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let mut sum = 0i32;
    let mut i = 0;
    while i < n {
        sum += (a[i] as i32) * (b[i] as i32);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= n {
        let av = vld1q_s8(ap.add(i));
        let bv = vld1q_s8(bp.add(i));
        let prod_lo = vmull_s8(vget_low_s8(av), vget_low_s8(bv));
        let prod_hi = vmull_high_s8(av, bv);
        acc = vpadalq_s16(acc, prod_lo);
        acc = vpadalq_s16(acc, prod_hi);
        i += 16;
    }
    let mut total = vaddvq_s32(acc);
    while i < n {
        total += (*ap.add(i) as i32) * (*bp.add(i) as i32);
        i += 1;
    }
    total
}

/// Fused 4-row-tiled matrix-vector multiply + bias:
/// `out[r] = dot(weights[r*cols..(r+1)*cols], x) + bias[r]`
///
/// Keeping `x` resident in vector registers across 4 output rows reduces memory
/// bandwidth by 4x on the shared trunk and multi-head projection layers.
#[inline(always)]
pub fn gemv_f32_add_bias(
    weights: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    debug_assert_eq!(weights.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(bias.len(), rows);
    debug_assert!(out.len() >= rows);

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe {
            gemv_f32_neon_4x(weights, rows, cols, x, bias, out);
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for r in 0..rows {
            let row = &weights[r * cols..(r + 1) * cols];
            out[r] = dot_f32(row, x) + bias[r];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn gemv_f32_neon_4x(
    weights: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let wp = weights.as_ptr();
    let xp = x.as_ptr();
    let mut r = 0usize;

    while r + 4 <= rows {
        let r0 = wp.add(r * cols);
        let r1 = wp.add((r + 1) * cols);
        let r2 = wp.add((r + 2) * cols);
        let r3 = wp.add((r + 3) * cols);

        // Two accumulators per row break the 3-cycle FMA dependency chain on
        // Apple Silicon / Neoverse so all 4 NEON FMA pipes stay saturated.
        let mut a0_0 = vdupq_n_f32(0.0);
        let mut a0_1 = vdupq_n_f32(0.0);
        let mut a1_0 = vdupq_n_f32(0.0);
        let mut a1_1 = vdupq_n_f32(0.0);
        let mut a2_0 = vdupq_n_f32(0.0);
        let mut a2_1 = vdupq_n_f32(0.0);
        let mut a3_0 = vdupq_n_f32(0.0);
        let mut a3_1 = vdupq_n_f32(0.0);

        let mut c = 0usize;
        while c + 8 <= cols {
            let x0 = vld1q_f32(xp.add(c));
            let x1 = vld1q_f32(xp.add(c + 4));

            a0_0 = vfmaq_f32(a0_0, vld1q_f32(r0.add(c)), x0);
            a0_1 = vfmaq_f32(a0_1, vld1q_f32(r0.add(c + 4)), x1);
            a1_0 = vfmaq_f32(a1_0, vld1q_f32(r1.add(c)), x0);
            a1_1 = vfmaq_f32(a1_1, vld1q_f32(r1.add(c + 4)), x1);
            a2_0 = vfmaq_f32(a2_0, vld1q_f32(r2.add(c)), x0);
            a2_1 = vfmaq_f32(a2_1, vld1q_f32(r2.add(c + 4)), x1);
            a3_0 = vfmaq_f32(a3_0, vld1q_f32(r3.add(c)), x0);
            a3_1 = vfmaq_f32(a3_1, vld1q_f32(r3.add(c + 4)), x1);
            c += 8;
        }
        while c + 4 <= cols {
            let xv = vld1q_f32(xp.add(c));
            a0_0 = vfmaq_f32(a0_0, vld1q_f32(r0.add(c)), xv);
            a1_0 = vfmaq_f32(a1_0, vld1q_f32(r1.add(c)), xv);
            a2_0 = vfmaq_f32(a2_0, vld1q_f32(r2.add(c)), xv);
            a3_0 = vfmaq_f32(a3_0, vld1q_f32(r3.add(c)), xv);
            c += 4;
        }

        let mut s0 = vaddvq_f32(vaddq_f32(a0_0, a0_1)) + bias[r];
        let mut s1 = vaddvq_f32(vaddq_f32(a1_0, a1_1)) + bias[r + 1];
        let mut s2 = vaddvq_f32(vaddq_f32(a2_0, a2_1)) + bias[r + 2];
        let mut s3 = vaddvq_f32(vaddq_f32(a3_0, a3_1)) + bias[r + 3];

        while c < cols {
            let xv = *xp.add(c);
            s0 = (*r0.add(c)).mul_add(xv, s0);
            s1 = (*r1.add(c)).mul_add(xv, s1);
            s2 = (*r2.add(c)).mul_add(xv, s2);
            s3 = (*r3.add(c)).mul_add(xv, s3);
            c += 1;
        }

        out[r] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
        r += 4;
    }

    while r < rows {
        let row = &weights[r * cols..(r + 1) * cols];
        out[r] = dot_f32_neon(row, x) + bias[r];
        r += 1;
    }
}

/// Fused 4-row-tiled GEMV with HardSwish activation:
/// `out[r] = hard_swish(dot(weights[r], x) + bias[r])`.
#[inline(always)]
pub fn gemv_f32_hard_swish(
    weights: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    gemv_f32_add_bias(weights, rows, cols, x, bias, out);
    hard_swish_inplace(&mut out[..rows]);
}

/// Branchless HardSwish activation: `x * clamp(x + 3, 0, 6) / 6`.
#[inline(always)]
pub fn hard_swish(x: f32) -> f32 {
    let clamped = (x + 3.0).clamp(0.0, 6.0);
    x * clamped * (1.0 / 6.0)
}

/// Derivative of HardSwish for training backpropagation.
#[inline(always)]
pub fn hard_swish_grad(x: f32) -> f32 {
    if x <= -3.0 {
        0.0
    } else if x >= 3.0 {
        1.0
    } else {
        (2.0 * x + 3.0) * (1.0 / 6.0)
    }
}

#[inline(always)]
pub fn hard_swish_inplace(v: &mut [f32]) {
    for val in v.iter_mut() {
        *val = hard_swish(*val);
    }
}

/// Fast range-reduced `exp(x)` with relative error `< 5e-6` across `[-20, 20]`.
///
/// Splits `x = k*ln(2) + f` with `|f| <= ln(2)/2`, evaluates `exp(f)` with a
/// 5th-order Horner polynomial, and scales by `2^k` straight into the IEEE-754
/// exponent bits. We clamp `x` to `[-80, 80]` first so the exponent shift can
/// never underflow into subnormals or overflow into NaN.
#[inline(always)]
pub fn fast_exp(x: f32) -> f32 {
    let x = x.clamp(-80.0, 80.0);
    const LOG2E: f32 = core::f32::consts::LOG2_E;
    const LN2: f32 = core::f32::consts::LN_2;

    let z = x * LOG2E;
    let k = z.round();
    let f = x - k * LN2;

    // Degree-5 Horner Taylor polynomial on [-ln(2)/2, ln(2)/2] (max rel err < 5e-6)
    let poly = 1.0
        + f * (1.0
            + f * (0.5
                + f * (0.166_666_67 + f * (0.041_666_668 + f * 0.008_333_334))));

    // Exact 2^k via IEEE-754 exponent bit manipulation
    let ki = k as i32;
    let pow2 = f32::from_bits(((ki + 127) as u32) << 23);
    poly * pow2
}

/// Fast range-reduced `ln(x)` for positive `f32` values (`< 3e-5` max error).
///
/// Extracts the IEEE-754 exponent `e` and normalized mantissa `m` shifted into
/// `[sqrt(0.5), sqrt(2))`, then evaluates the odd rational series
/// `ln(m) ≈ 2*t*(1 + t^2/3 + t^4/5)` where `t = (m - 1)/(m + 1)`.
/// Avoids `libm::logf` calls inside the per-head entropy calculation.
#[inline(always)]
pub fn fast_ln(x: f32) -> f32 {
    debug_assert!(x > 0.0);
    let bits = x.to_bits();
    // Bias by sqrt(0.5) so mantissa lands cleanly inside [0.7071, 1.4142)
    let adjusted = bits.wrapping_add(0x3f80_0000 - 0x3f35_04f3);
    let exp = ((adjusted >> 23) as i32) - 127;
    let m = f32::from_bits((adjusted & 0x007f_ffff) + 0x3f35_04f3);
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let ln_m = 2.0 * t * (1.0 + t2 * (0.333_333_34 + t2 * 0.2));
    (exp as f32).mul_add(core::f32::consts::LN_2, ln_m)
}

/// Fast calibrated sigmoid using `fast_exp`.
#[inline(always)]
pub fn fast_sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + fast_exp(-clamped))
}

/// Exact IEEE `f32::exp` sigmoid for calibration/training passes.
#[inline(always)]
pub fn exact_sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-clamped).exp())
}

/// Numerically stable temperature-scaled softmax written in-place into `out`.
#[inline(always)]
pub fn softmax_temp(logits: &[f32], temperature: f32, out: &mut [f32]) {
    let k = logits.len();
    debug_assert!(k > 0 && out.len() >= k);
    let inv_t = 1.0 / temperature.max(1e-4);

    let mut max_v = f32::NEG_INFINITY;
    for i in 0..k {
        let v = logits[i] * inv_t;
        if v > max_v {
            max_v = v;
        }
    }

    let mut sum = 0.0f32;
    for i in 0..k {
        let e = fast_exp(logits[i] * inv_t - max_v);
        out[i] = e;
        sum += e;
    }

    let inv_sum = 1.0 / sum.max(1e-30);
    for i in 0..k {
        out[i] *= inv_sum;
    }
}

/// Quantize an `f32` slice into symmetric `i8` plus scale factor (`x ≈ q * scale`).
pub fn quantize_i8_symmetric(src: &[f32], dst: &mut [i8]) -> f32 {
    debug_assert_eq!(src.len(), dst.len());
    let mut max_abs = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-12 {
        for q in dst.iter_mut() {
            *q = 0;
        }
        return 1.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = (s * inv_scale).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Pure-Rust IEEE 802.3 CRC32 for `.kref` artifact integrity checks.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_dot_matches_scalar() {
        let a: Vec<f32> = (0..131).map(|i| ((i as f32) * 0.137).sin()).collect();
        let b: Vec<f32> = (0..131).map(|i| ((i as f32) * 0.291).cos()).collect();
        let fast = dot_f32(&a, &b);
        let ref_v = dot_f32_scalar(&a, &b);
        assert!(
            (fast - ref_v).abs() < 1e-4,
            "simd={fast} scalar={ref_v} diff={}",
            (fast - ref_v).abs()
        );
    }

    #[test]
    fn simd_dot_i8_matches_scalar() {
        let a: Vec<i8> = (0..128).map(|i| ((i * 37) % 251) as i8).collect();
        let b: Vec<i8> = (0..128).map(|i| ((i * 53) % 241) as i8).collect();
        assert_eq!(dot_i8(&a, &b), dot_i8_scalar(&a, &b));
    }

    #[test]
    fn fast_exp_accuracy() {
        for i in -2000..=2000 {
            let x = (i as f32) * 0.01;
            let exact = x.exp();
            let approx = fast_exp(x);
            let rel = (exact - approx).abs() / exact.max(1e-30);
            assert!(rel < 5e-6, "x={x} exact={exact} approx={approx} rel={rel}");
        }
    }

    #[test]
    fn fast_ln_accuracy() {
        for i in 1..=200 {
            let x = (i as f32) * 0.005;
            let exact = x.ln();
            let approx = fast_ln(x);
            assert!(
                (exact - approx).abs() < 1e-4,
                "x={x} exact={exact} approx={approx}"
            );
        }
        let tiny = 1e-6f32;
        assert!((tiny.ln() - fast_ln(tiny)).abs() < 1e-4);
    }

    #[test]
    fn gemv_4x_matches_dot() {
        let rows = 11;
        let cols = 128;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.031).sin())
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.071).cos()).collect();
        let bias: Vec<f32> = (0..rows).map(|i| (i as f32) * 0.05).collect();
        let mut out = vec![0.0f32; rows];
        gemv_f32_add_bias(&weights, rows, cols, &x, &bias, &mut out);
        for r in 0..rows {
            let expected = dot_f32_scalar(&weights[r * cols..(r + 1) * cols], &x) + bias[r];
            assert!((out[r] - expected).abs() < 1e-4);
        }
    }
}
