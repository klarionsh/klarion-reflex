//! Reproducible, audit-verified evaluation suite for the Klarion Reflex paper.
//!
//! Runs:
//!   1. Hardware kernel ablations (apples-to-apples scalar vs NEON vs fast_math)
//!   2. Multi-head amortization (measured shared trunk vs actual M independent engines)
//!   3. CSIC 2010 HTTP (true stratified 70/10/20 split, zero-alloc single-request timing,
//!      feature/architecture ablation, real 3-head joint benchmark, full 9-point Tier-0
//!      cascade sweep, selective escalation, and real 2-stage D=128 -> D=1024 cascade)
//!   4. Multi-core scaling (barrier-synchronized, rotating 4,096 real CSIC requests,
//!      Arc<ReflexEngine> vs LiveReflex RwLock)
//!   5. AG News (UTF-8 safe CSV parser, shuffled 110k/10k split, single-request timing)
//!   6. L1d-to-L2 cache cliff & sketch scaling (D=128..4096, exact Wide+Deep architecture,
//!      same encoder, active working-set KiB per tier, plus same-hardware D=4096 linear baseline)
//!   7. SST-5 5-seed ordinal vs one-hot ablation (mean +/- std + exact .kref sizes)
//!
//! Usage:
//!   cargo run --release --bin paper-eval -- /path/to/datasets /path/to/paper/results

use std::env;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use klarion_reflex::features::{
    encode_request, encode_request_into_slice, encode_text_into_slice, HttpMethod, RequestView,
    SignalFrame, DENSE_DIM, FEATURE_DIM,
};
use klarion_reflex::model::{EvalScratch, LiveReflex, ReflexEngine};
use klarion_reflex::preset::default_klarion_engine;
use klarion_reflex::primitives::{CascadeTier, DecisionFrame};
use klarion_reflex::simd::{
    active_simd_backend, dot_f32, dot_f32_scalar, exact_sigmoid, fast_sigmoid, gemv_f32_add_bias,
    gemv_f32_hard_swish, hard_swish, hard_swish_grad, softmax_temp,
};
use klarion_reflex::{
    train_reflex, HeadTarget, Schema, TrainConfig, TrainingSample, WeightEncoding,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    let data_dir = args.get(1).map(String::as_str).unwrap_or("./datasets");
    let out_dir = args.get(2).map(String::as_str).unwrap_or("./paper/results");
    fs::create_dir_all(out_dir).expect("create out_dir");

    println!("==================================================================");
    println!("Klarion Reflex Audit-Verified Paper Evaluation Suite");
    println!("SIMD backend: {}", active_simd_backend());
    println!("Datasets dir: {data_dir}");
    println!("Results dir : {out_dir}");
    println!("==================================================================\n");

    // 1. Hardware kernel ablations & multi-head amortization
    run_kernel_ablations(out_dir);
    run_multihead_amortization(out_dir);

    // 2. Real Public Dataset: CSIC 2010 HTTP
    let csic_reqs = load_csic2010(data_dir);
    let csic_split = if !csic_reqs.is_empty() {
        Some(stratified_csic_split(&csic_reqs))
    } else {
        println!("[WARN] CSIC 2010 dataset files not found in {data_dir}");
        None
    };

    let csic_engine = if let Some(ref split) = csic_split {
        let eng = run_csic2010_eval(&csic_reqs, split, out_dir);
        run_csic2010_feature_ablation(&csic_reqs, split, out_dir);
        run_csic2010_multihead_eval(&csic_reqs, split, out_dir);
        run_multicore_scaling(&csic_reqs, &split.test_idx, &eng, out_dir);
        Some(eng)
    } else {
        None
    };

    // 3. Real Public Dataset: AG News + L1d-to-L2 cache cliff + linear baselines
    let (ag_train, ag_test) = load_ag_news(data_dir);
    if !ag_train.is_empty() && !ag_test.is_empty() {
        run_ag_news_eval(&ag_train, &ag_test, out_dir);
        run_sketch_scaling_study(
            &ag_train,
            &ag_test,
            &csic_reqs,
            csic_split.as_ref(),
            csic_engine.as_ref(),
            out_dir,
        );
    } else {
        println!("[WARN] AG News files not found in {data_dir}");
    }

    // 4. Real Public Dataset: SST-5 (5-seed ordinal vs one-hot ablation)
    let (sst_train, sst_val, sst_test) = load_sst5(data_dir);
    if !sst_train.is_empty() && !sst_test.is_empty() {
        run_sst5_eval(&sst_train, &sst_val, &sst_test, out_dir);
    } else {
        println!("[WARN] SST-5 files not found in {data_dir}");
    }

    println!("\nDone. All CSV tables written to {out_dir}.");
}

// ============================================================================
// 1. Hardware Kernel Ablations (Apples-to-Apples Scalar vs NEON vs fast_math)
// ============================================================================

fn run_kernel_ablations(out_dir: &str) {
    println!("--- [Exp 1] Hardware Kernel Ablations (4 heads / 12 logits, D=128, H=32) ---");
    let engine = default_klarion_engine();
    let tier1 = engine.without_tier0();

    let req = RequestView::get("/api/v1/projects?page=2&limit=20")
        .header(
            "User-Agent",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        )
        .header("Accept-Language", "en-US,en;q=0.9")
        .header("Accept-Encoding", "gzip, br")
        .header("Sec-Fetch-Site", "same-origin")
        .header("Sec-Ch-Ua", "\"Chromium\";v=\"131\"")
        .with_verified_identity(true);
    let mut frame = SignalFrame::default();
    encode_request(&req, &mut frame);

    let amb_req = RequestView::get("/api/v1/docs/openapi")
        .header("User-Agent", "CustomSDK/1.4")
        .header("Accept", "application/json")
        .with_burst_rpm(35);
    let mut amb_frame = SignalFrame::default();
    encode_request(&amb_req, &mut amb_frame);

    let mut scratch = EvalScratch::default();
    let mut out = DecisionFrame::default();

    let h_dim = engine.hidden_dim();
    let total_logits = engine.total_logits();
    let latent_dim = DENSE_DIM + h_dim;
    let (trunk_w, trunk_b) = engine.trunk_weights();
    let (head_w, head_b) = engine.head_weights();
    let temps_slice = engine.temperatures();
    let temps = [temps_slice[0], temps_slice[1], temps_slice[2], temps_slice[3]];

    let iters = 1_000_000usize;
    let mut hidden = [0.0f32; 32];
    let mut latent = [0.0f32; 64];
    let mut logits = [0.0f32; 12];

    // Brief warm-up on the exact same frame & weights used across all variants
    for _ in 0..10_000 {
        tier1.classify_frame_into(black_box(&frame), &mut scratch, &mut out);
        black_box(out.min_confidence);
    }

    // Variant A: Scalar dot + libm exp/ln (full parity: Choice<5> + Score<5> expected + 2 Noul)
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..iters {
        let x = black_box(&frame.features);
        for r in 0..h_dim {
            let v =
                dot_f32_scalar(&trunk_w[r * FEATURE_DIM..(r + 1) * FEATURE_DIM], x) + trunk_b[r];
            hidden[r] = hard_swish(v);
        }
        latent[..DENSE_DIM].copy_from_slice(&x[..DENSE_DIM]);
        latent[DENSE_DIM..].copy_from_slice(&hidden);
        for r in 0..total_logits {
            logits[r] = dot_f32_scalar(&head_w[r * latent_dim..(r + 1) * latent_dim], &latent)
                + head_b[r];
        }
        sink += decode_libm_parity(&logits, &temps);
    }
    let ns_scalar_libm = t0.elapsed().as_nanos() as f64 / iters as f64;
    black_box(sink);

    // Variant B: NEON 4x-tiled GEMV + libm exp/ln (exact same weights, frame, & decode work)
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..iters {
        let x = black_box(&frame.features);
        gemv_f32_hard_swish(trunk_w, h_dim, FEATURE_DIM, x, trunk_b, &mut hidden);
        latent[..DENSE_DIM].copy_from_slice(&x[..DENSE_DIM]);
        latent[DENSE_DIM..].copy_from_slice(&hidden);
        gemv_f32_add_bias(head_w, total_logits, latent_dim, &latent, head_b, &mut logits);
        sink += decode_libm_parity(&logits, &temps);
    }
    let ns_neon_libm = t0.elapsed().as_nanos() as f64 / iters as f64;
    black_box(sink);

    // Variant C: NEON 4x-tiled GEMV + portable polynomial fast_exp/fast_ln (exact same decode work)
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..iters {
        let x = black_box(&frame.features);
        gemv_f32_hard_swish(trunk_w, h_dim, FEATURE_DIM, x, trunk_b, &mut hidden);
        latent[..DENSE_DIM].copy_from_slice(&x[..DENSE_DIM]);
        latent[DENSE_DIM..].copy_from_slice(&hidden);
        gemv_f32_add_bias(head_w, total_logits, latent_dim, &latent, head_b, &mut logits);
        sink += decode_fast_parity(&logits, &temps);
    }
    let ns_neon_fast_kernel = t0.elapsed().as_nanos() as f64 / iters as f64;
    black_box(sink);

    // Variant D: Full ReflexEngine::classify_frame_into (Tier-1 only)
    let t0 = Instant::now();
    for _ in 0..iters {
        tier1.classify_frame_into(black_box(&frame), &mut scratch, &mut out);
        black_box(out.min_confidence);
    }
    let ns_api_tier1 = t0.elapsed().as_nanos() as f64 / iters as f64;

    // Variant E: Full ReflexEngine::classify_frame_into (Tier-0 early exit)
    let t0 = Instant::now();
    for _ in 0..iters {
        engine.classify_frame_into(black_box(&frame), &mut scratch, &mut out);
        black_box(out.min_confidence);
    }
    let ns_api_tier0 = t0.elapsed().as_nanos() as f64 / iters as f64;

    // Variant F: Tier-0 miss + Tier-1 fallback (force miss with exit_confidence = 1.01)
    let miss_eng = rebuild_with_tier0_exit(engine, 1.01);
    let t0 = Instant::now();
    for _ in 0..iters {
        miss_eng.classify_frame_into(black_box(&amb_frame), &mut scratch, &mut out);
        black_box(out.min_confidence);
    }
    let ns_api_miss = t0.elapsed().as_nanos() as f64 / iters as f64;

    // 64-call batched window percentiles for sub-microsecond frame paths
    let p_t0 = measure_window_percentiles(4096, 64, || {
        engine.classify_frame_into(black_box(&frame), &mut scratch, &mut out);
        black_box(out.min_confidence);
    });
    let p_t1 = measure_window_percentiles(4096, 64, || {
        tier1.classify_frame_into(black_box(&frame), &mut scratch, &mut out);
        black_box(out.min_confidence);
    });
    let p_miss = measure_window_percentiles(4096, 64, || {
        miss_eng.classify_frame_into(black_box(&amb_frame), &mut scratch, &mut out);
        black_box(out.min_confidence);
    });

    println!(
        "  Scalar dot + libm (bare Tier-1)     : {:6.1} ns/req ({:5.1} ps/MAC) [1.00x]",
        ns_scalar_libm,
        ns_scalar_libm * 1000.0 / engine.tier1_macs() as f64
    );
    println!(
        "  NEON 4x-tiled + libm (bare Tier-1)  : {:6.1} ns/req ({:5.1} ps/MAC) [{:.2}x]",
        ns_neon_libm,
        ns_neon_libm * 1000.0 / engine.tier1_macs() as f64,
        ns_scalar_libm / ns_neon_libm
    );
    println!(
        "  NEON 4x-tiled + fast_math (bare T1) : {:6.1} ns/req ({:5.1} ps/MAC) [{:.2}x]",
        ns_neon_fast_kernel,
        ns_neon_fast_kernel * 1000.0 / engine.tier1_macs() as f64,
        ns_scalar_libm / ns_neon_fast_kernel
    );
    println!(
        "  Full ReflexEngine API (Tier-1)      : {:6.1} ns/req ({:5.1} ps/MAC) [{:.2}x] | w64 p50={:.1} p95={:.1} p99={:.1} p99.9={:.1}",
        ns_api_tier1,
        ns_api_tier1 * 1000.0 / engine.tier1_macs() as f64,
        ns_scalar_libm / ns_api_tier1,
        p_t1.0, p_t1.1, p_t1.2, p_t1.3
    );
    println!(
        "  Full ReflexEngine API (Tier-0 hit)  : {:6.1} ns/req ({:5.1} ps/MAC) | w64 p50={:.1} p95={:.1} p99={:.1} p99.9={:.1}",
        ns_api_tier0,
        ns_api_tier0 * 1000.0 / engine.tier0_macs() as f64,
        p_t0.0, p_t0.1, p_t0.2, p_t0.3
    );
    println!(
        "  Full ReflexEngine API (Tier-0 miss) : {:6.1} ns/req ({:5.1} ps/MAC) | w64 p50={:.1} p95={:.1} p99={:.1} p99.9={:.1}",
        ns_api_miss,
        ns_api_miss * 1000.0 / (engine.tier0_macs() + engine.tier1_macs()) as f64,
        p_miss.0, p_miss.1, p_miss.2, p_miss.3
    );

    let mut f = File::create(format!("{out_dir}/kernel_ablations.csv")).unwrap();
    writeln!(f, "variant,macs,ns_per_req,ps_per_mac,speedup_vs_scalar_t1,w64_p50_ns,w64_p95_ns,w64_p99_ns,w64_p999_ns").unwrap();
    writeln!(
        f,
        "scalar_libm,{},{:.2},{:.2},1.00,,,,",
        engine.tier1_macs(),
        ns_scalar_libm,
        ns_scalar_libm * 1000.0 / engine.tier1_macs() as f64
    )
    .unwrap();
    writeln!(
        f,
        "neon_libm,{},{:.2},{:.2},{:.2},,,,",
        engine.tier1_macs(),
        ns_neon_libm,
        ns_neon_libm * 1000.0 / engine.tier1_macs() as f64,
        ns_scalar_libm / ns_neon_libm
    )
    .unwrap();
    writeln!(
        f,
        "neon_fast_bare,{},{:.2},{:.2},{:.2},,,,",
        engine.tier1_macs(),
        ns_neon_fast_kernel,
        ns_neon_fast_kernel * 1000.0 / engine.tier1_macs() as f64,
        ns_scalar_libm / ns_neon_fast_kernel
    )
    .unwrap();
    writeln!(
        f,
        "reflex_api_tier1,{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
        engine.tier1_macs(),
        ns_api_tier1,
        ns_api_tier1 * 1000.0 / engine.tier1_macs() as f64,
        ns_scalar_libm / ns_api_tier1,
        p_t1.0, p_t1.1, p_t1.2, p_t1.3
    )
    .unwrap();
    writeln!(
        f,
        "reflex_api_tier0_hit,{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
        engine.tier0_macs(),
        ns_api_tier0,
        ns_api_tier0 * 1000.0 / engine.tier0_macs() as f64,
        ns_scalar_libm / ns_api_tier0,
        p_t0.0, p_t0.1, p_t0.2, p_t0.3
    )
    .unwrap();
    writeln!(
        f,
        "reflex_api_tier0_miss,{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
        engine.tier0_macs() + engine.tier1_macs(),
        ns_api_miss,
        ns_api_miss * 1000.0 / (engine.tier0_macs() + engine.tier1_macs()) as f64,
        ns_scalar_libm / ns_api_miss,
        p_miss.0, p_miss.1, p_miss.2, p_miss.3
    )
    .unwrap();
}

#[inline(always)]
fn decode_libm_parity(logits: &[f32; 12], temps: &[f32; 4]) -> f32 {
    let mut min_conf = 1.0f32;
    let mut acc = 0.0f32;
    for (hi, start) in [0usize, 5usize].into_iter().enumerate() {
        let inv_t = 1.0 / temps[hi].max(1e-4);
        let mut max_v = f32::NEG_INFINITY;
        for i in 0..5 {
            max_v = max_v.max(logits[start + i] * inv_t);
        }
        let mut probs = [0.0f32; 5];
        let mut sum = 0.0f32;
        for i in 0..5 {
            let e = (logits[start + i] * inv_t - max_v).exp();
            probs[i] = e;
            sum += e;
        }
        let inv_sum = 1.0 / sum.max(1e-30);
        let mut best_idx = 0usize;
        let mut best_p = -1.0f32;
        let mut second_p = -1.0f32;
        let mut ent = 0.0f32;
        let mut expected = 0.0f32;
        for (i, p) in probs.iter_mut().enumerate() {
            *p *= inv_sum;
            let pv = *p;
            if hi == 1 {
                expected += (i as f32) * pv;
            }
            if pv > best_p {
                second_p = best_p;
                best_p = pv;
                best_idx = i;
            } else if pv > second_p {
                second_p = pv;
            }
            if pv > 1e-7 {
                ent -= pv * pv.ln();
            }
        }
        let conf = (1.0 - ent / 1.609_438).clamp(0.0, 1.0);
        let margin = (best_p - second_p.max(0.0)).clamp(0.0, 1.0);
        acc += margin + expected + (best_idx as f32) * 1e-4;
        if conf < min_conf {
            min_conf = conf;
        }
    }
    for hi in 0..2 {
        let p = exact_sigmoid(logits[10 + hi] / temps[2 + hi]).clamp(0.0, 1.0);
        let c = (2.0 * p - 1.0).abs();
        acc += p;
        if c < min_conf {
            min_conf = c;
        }
    }
    min_conf + acc * 1e-4
}

#[inline(always)]
fn decode_fast_parity(logits: &[f32; 12], temps: &[f32; 4]) -> f32 {
    let mut min_conf = 1.0f32;
    let mut acc = 0.0f32;
    for (hi, start) in [0usize, 5usize].into_iter().enumerate() {
        let mut probs = [0.0f32; 5];
        softmax_temp(&logits[start..start + 5], temps[hi], &mut probs);
        let (best_idx, margin, conf) = klarion_reflex::primitives::summarize_distribution(&probs);
        let mut expected = 0.0f32;
        if hi == 1 {
            for (i, &pv) in probs.iter().enumerate() {
                expected += (i as f32) * pv;
            }
        }
        acc += margin + expected + (best_idx as f32) * 1e-4;
        if conf < min_conf {
            min_conf = conf;
        }
    }
    for hi in 0..2 {
        let p = fast_sigmoid(logits[10 + hi] / temps[2 + hi]).clamp(0.0, 1.0);
        let c = (2.0 * p - 1.0).abs();
        acc += p;
        if c < min_conf {
            min_conf = c;
        }
    }
    min_conf + acc * 1e-4
}

// ============================================================================
// 2. Multi-Head Amortization (Measured Shared vs Measured M Independent Engines)
// ============================================================================

fn run_multihead_amortization(out_dir: &str) {
    println!("\n--- [Exp 2] Multi-Head Amortization (Measured Shared vs Independent) ---");
    let mut f = File::create(format!("{out_dir}/multihead_amortization.csv")).unwrap();
    writeln!(
        f,
        "heads,total_logits,shared_ns,independent_measured_ns,speedup,ns_per_head,shared_weight_kib,indep_weight_kib"
    )
    .unwrap();

    let signal = SignalFrame::from_features([0.15; FEATURE_DIM]);
    let mut scratch = EvalScratch::default();
    let mut out = DecisionFrame::default();
    let h_dim = 32usize;

    for &n_heads in &[1usize, 2, 4, 8, 12] {
        // Build shared engine
        let mut sb = Schema::builder("amort-shared");
        let mut indep_engines = Vec::with_capacity(n_heads);
        for i in 0..n_heads {
            let single_schema = match i % 3 {
                0 => {
                    sb = sb.choice(format!("c{i}"), &["a", "b", "c", "d"]);
                    Schema::builder(format!("s{i}"))
                        .choice("c", &["a", "b", "c", "d"])
                        .build()
                        .unwrap()
                }
                1 => {
                    sb = sb.score(format!("s{i}"), &["0", "1", "2", "3"]);
                    Schema::builder(format!("s{i}"))
                        .score("s", &["0", "1", "2", "3"])
                        .build()
                        .unwrap()
                }
                _ => {
                    sb = sb.noul(format!("n{i}"), 0.5);
                    Schema::builder(format!("s{i}"))
                        .noul("n", 0.5)
                        .build()
                        .unwrap()
                }
            };
            let stot = single_schema.total_logits();
            indep_engines.push(
                ReflexEngine::from_weights(
                    single_schema,
                    h_dim,
                    vec![0.02; h_dim * FEATURE_DIM],
                    vec![0.0; h_dim],
                    vec![0.02; stot * (DENSE_DIM + h_dim)],
                    vec![0.0; stot],
                    vec![1.0],
                    None,
                    0.4,
                )
                .unwrap(),
            );
        }

        let schema = sb.build().unwrap();
        let tot = schema.total_logits();
        let shared = ReflexEngine::from_weights(
            schema,
            h_dim,
            vec![0.02; h_dim * FEATURE_DIM],
            vec![0.0; h_dim],
            vec![0.02; tot * (DENSE_DIM + h_dim)],
            vec![0.0; tot],
            vec![1.0; n_heads],
            None,
            0.4,
        )
        .unwrap();

        // Warmup
        for _ in 0..10_000 {
            shared.classify_frame_into(black_box(&signal), &mut scratch, &mut out);
        }
        let iters = 400_000usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            shared.classify_frame_into(black_box(&signal), &mut scratch, &mut out);
            black_box(out.min_confidence);
        }
        let shared_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        // Measure ACTUAL sequential execution of the matching M independent engines
        let indep_iters = (200_000usize / n_heads).max(20_000);
        for _ in 0..2_000 {
            for eng in &indep_engines {
                eng.classify_frame_into(black_box(&signal), &mut scratch, &mut out);
            }
        }
        let t1 = Instant::now();
        for _ in 0..indep_iters {
            let mut acc = 0.0f32;
            for eng in &indep_engines {
                eng.classify_frame_into(black_box(&signal), &mut scratch, &mut out);
                acc += out.min_confidence;
            }
            black_box(acc);
        }
        let indep_ns = t1.elapsed().as_nanos() as f64 / indep_iters as f64;

        let shared_kib = shared.weight_bytes() as f64 / 1024.0;
        let indep_kib: f64 = indep_engines
            .iter()
            .map(|e| e.weight_bytes() as f64 / 1024.0)
            .sum();
        let speedup = indep_ns / shared_ns;
        println!(
            "  {:2} heads ({:2} logits): {:6.1} ns shared ({:5.1} ns/head) vs {:7.1} ns indep ({:.2}x) | {:.1} vs {:.1} KiB",
            n_heads,
            tot,
            shared_ns,
            shared_ns / n_heads as f64,
            indep_ns,
            speedup,
            shared_kib,
            indep_kib
        );
        writeln!(
            f,
            "{n_heads},{tot},{shared_ns:.2},{indep_ns:.2},{speedup:.3},{:.2},{shared_kib:.2},{indep_kib:.2}",
            shared_ns / n_heads as f64
        )
        .unwrap();
    }
}

// ============================================================================
// 3. CSIC 2010 HTTP Dataset Evaluation (Stratified, Zero-Alloc, Ablations, 3-Head)
// ============================================================================

struct OwnedHttpReq {
    method: HttpMethod,
    path: String,
    query: String,
    http_version: u8,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    is_anomalous: bool,
}

struct CsicSplit {
    train_idx: Vec<usize>,
    val_idx: Vec<usize>,
    test_idx: Vec<usize>,
}

fn load_csic2010(data_dir: &str) -> Vec<OwnedHttpReq> {
    let mut all = Vec::new();
    for (fname, anomalous) in [
        ("csic_normal_train.txt", false),
        ("csic_normal_test.txt", false),
        ("csic_anomalous_test.txt", true),
    ] {
        let path = Path::new(data_dir).join(fname);
        if !path.exists() {
            continue;
        }
        let content = fs::read_to_string(&path).unwrap_or_default();
        parse_csic_file(&content, anomalous, &mut all);
    }
    all
}

fn parse_csic_file(text: &str, anomalous: bool, out: &mut Vec<OwnedHttpReq>) {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i].trim_end_matches('\r');
        if line.is_empty() {
            i += 1;
            continue;
        }
        let mut parts = line.split_whitespace();
        let method_s = match parts.next() {
            Some(m) if matches!(m, "GET" | "POST" | "PUT" | "DELETE" | "HEAD" | "OPTIONS") => m,
            _ => {
                i += 1;
                continue;
            }
        };
        let raw_target = parts.next().unwrap_or("/");
        let ver_s = parts.next().unwrap_or("HTTP/1.1");
        let http_version = if ver_s.contains("1.0") { 10 } else { 11 };

        let target = raw_target
            .strip_prefix("http://localhost:8080")
            .or_else(|| raw_target.strip_prefix("http://127.0.0.1:8080"))
            .unwrap_or(raw_target);
        let (path, query) = match target.split_once('?') {
            Some((p, q)) => (p.to_string(), q.to_string()),
            None => (target.to_string(), String::new()),
        };

        i += 1;
        let mut headers = Vec::new();
        while i < lines.len() {
            let hl = lines[i].trim_end_matches('\r');
            i += 1;
            if hl.is_empty() {
                break;
            }
            if let Some((k, v)) = hl.split_once(':') {
                headers.push((k.trim().to_string(), v.trim().to_string()));
            }
        }

        let mut body = Vec::new();
        if matches!(method_s, "POST" | "PUT") && i < lines.len() {
            let bl = lines[i].trim_end_matches('\r');
            if !bl.is_empty()
                && !bl.starts_with("GET ")
                && !bl.starts_with("POST ")
                && !bl.starts_with("PUT ")
            {
                body = bl.as_bytes().to_vec();
                i += 1;
            }
        }

        out.push(OwnedHttpReq {
            method: HttpMethod::from_bytes(method_s.as_bytes()),
            path,
            query,
            http_version,
            headers,
            body,
            is_anomalous: anomalous,
        });
    }
}

/// True deterministic stratified 70/10/20 split over normal and anomalous indices.
fn stratified_csic_split(reqs: &[OwnedHttpReq]) -> CsicSplit {
    let mut rng = Rng::new(0xC51C_2010);
    let mut norm: Vec<usize> = Vec::new();
    let mut anom: Vec<usize> = Vec::new();
    for (i, r) in reqs.iter().enumerate() {
        if r.is_anomalous {
            anom.push(i);
        } else {
            norm.push(i);
        }
    }
    shuffle_usize(&mut norm, &mut rng);
    shuffle_usize(&mut anom, &mut rng);

    fn split_class(v: &[usize]) -> (&[usize], &[usize], &[usize]) {
        let tr = (v.len() * 70) / 100;
        let va = (v.len() * 10) / 100;
        (&v[..tr], &v[tr..tr + va], &v[tr + va..])
    }
    let (n_tr, n_va, n_te) = split_class(&norm);
    let (a_tr, a_va, a_te) = split_class(&anom);

    let mut train_idx = [n_tr, a_tr].concat();
    let mut val_idx = [n_va, a_va].concat();
    let mut test_idx = [n_te, a_te].concat();
    shuffle_usize(&mut train_idx, &mut rng);
    shuffle_usize(&mut val_idx, &mut rng);
    shuffle_usize(&mut test_idx, &mut rng);

    CsicSplit {
        train_idx,
        val_idx,
        test_idx,
    }
}

fn encode_csic_samples(reqs: &[OwnedHttpReq], indices: &[usize]) -> Vec<TrainingSample> {
    let mut out = Vec::with_capacity(indices.len());
    for &idx in indices {
        let r = &reqs[idx];
        let hdrs: Vec<(&str, &str)> = r
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let mut rv = RequestView::new(r.method, &r.path)
            .with_http_version(r.http_version)
            .with_headers(&hdrs)
            .with_body(&r.body);
        rv.query = &r.query;
        out.push(TrainingSample::from_request(
            &rv,
            vec![HeadTarget::Noul(if r.is_anomalous { 1.0 } else { 0.0 })],
        ));
    }
    out
}

fn run_csic2010_eval(reqs: &[OwnedHttpReq], split: &CsicSplit, out_dir: &str) -> ReflexEngine {
    let n_anom = reqs.iter().filter(|r| r.is_anomalous).count();
    let n_norm = reqs.len() - n_anom;
    println!(
        "\n--- [Exp 3] CSIC 2010 HTTP ({} total: {} normal, {} anomalous | split {}/{}/{}) ---",
        reqs.len(),
        n_norm,
        n_anom,
        split.train_idx.len(),
        split.val_idx.len(),
        split.test_idx.len()
    );

    let train_s = encode_csic_samples(reqs, &split.train_idx);
    let val_s = encode_csic_samples(reqs, &split.val_idx);
    let test_s = encode_csic_samples(reqs, &split.test_idx);

    let schema = Schema::builder("csic2010-http-guard")
        .noul("is_anomalous", 0.50)
        .build()
        .unwrap();

    let cfg = TrainConfig {
        hidden_dim: 32,
        epochs: 22,
        learning_rate: 0.025,
        l2_decay: 2e-4,
        seed: 0xC51C_0001,
        enable_tier0: true,
        tier0_exit_confidence: 0.85,
        escalation_threshold: 0.50,
    };

    let t_train = Instant::now();
    let (engine, report) = train_reflex(schema, &train_s, &val_s, &cfg).unwrap();
    let train_secs = t_train.elapsed().as_secs_f64();
    let best_t = report.head_reports[0].temperature;

    let tier1 = engine.without_tier0();
    let uncal_tier1 = rebuild_with_temperature(&tier1, 1.0);
    let m_uncal = eval_binary_noul(&uncal_tier1, &test_s);
    let m_cal = eval_binary_noul(&tier1, &test_s);

    let f32_bytes = engine.to_kref_bytes(WeightEncoding::Float32);
    let i8_bytes = engine.to_kref_bytes(WeightEncoding::Int8Symmetric);
    let engine_i8 = ReflexEngine::from_kref_bytes(&i8_bytes).unwrap();
    let m_i8 = eval_binary_noul(&engine_i8.without_tier0(), &test_s);

    println!(
        "  Trained in {:.2}s | val T*={:.3} | f32={} B ({:.2} KiB) | int8={} B ({:.2} KiB)",
        train_secs,
        best_t,
        f32_bytes.len(),
        f32_bytes.len() as f64 / 1024.0,
        i8_bytes.len(),
        i8_bytes.len() as f64 / 1024.0,
    );
    println!(
        "  [Tier-1 Uncal T=1.00] Acc={:.2}% P={:.2}% R={:.2}% F1={:.2}% AUC={:.4} ECE={:.4} Brier={:.4} NLL={:.4}",
        m_uncal.acc * 100.0, m_uncal.prec * 100.0, m_uncal.rec * 100.0, m_uncal.f1 * 100.0,
        m_uncal.auc, m_uncal.ece, m_uncal.brier, m_uncal.nll
    );
    println!(
        "  [Tier-1 Cal T*={:.2}] Acc={:.2}% P={:.2}% R={:.2}% F1={:.2}% AUC={:.4} ECE={:.4} Brier={:.4} NLL={:.4}",
        best_t,
        m_cal.acc * 100.0, m_cal.prec * 100.0, m_cal.rec * 100.0, m_cal.f1 * 100.0,
        m_cal.auc, m_cal.ece, m_cal.brier, m_cal.nll
    );
    println!(
        "  [Tier-1 Int8 .kref ] Acc={:.2}% P={:.2}% R={:.2}% F1={:.2}% AUC={:.4} ECE={:.4} Brier={:.4} NLL={:.4}",
        m_i8.acc * 100.0, m_i8.prec * 100.0, m_i8.rec * 100.0, m_i8.f1 * 100.0,
        m_i8.auc, m_i8.ece, m_i8.brier, m_i8.nll
    );

    // Pre-build borrowed header slices OUTSIDE the timed loop (strictly zero-alloc timing!)
    let sample_n = split.test_idx.len().min(8192);
    let pre_hdrs: Vec<Vec<(&str, &str)>> = split.test_idx[..sample_n]
        .iter()
        .map(|&idx| {
            reqs[idx]
                .headers
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect()
        })
        .collect();
    let pre_views: Vec<RequestView<'_>> = split.test_idx[..sample_n]
        .iter()
        .enumerate()
        .map(|(i, &idx)| {
            let r = &reqs[idx];
            let mut rv = RequestView::new(r.method, &r.path)
                .with_http_version(r.http_version)
                .with_headers(&pre_hdrs[i])
                .with_body(&r.body);
            rv.query = &r.query;
            rv
        })
        .collect();

    // Measure TRUE single-request per-call percentiles on tier1 (matches Table 2 row!)
    let mut scratch = EvalScratch::default();
    let mut frame_out = DecisionFrame::default();
    let mut cursor = 0usize;
    let p_tier1 = measure_single_percentiles(10_000, || {
        let rv = &pre_views[cursor % sample_n];
        cursor += 1;
        tier1.classify_into(black_box(rv), &mut scratch, &mut frame_out);
        black_box(frame_out.min_confidence);
    });
    println!(
        "  [Zero-Alloc Single-Req CSIC HTTP (Tier-1)] mean={:.0} ns | p50={:.0} ns | p95={:.0} ns | p99={:.0} ns | p99.9={:.0} ns",
        p_tier1.4, p_tier1.0, p_tier1.1, p_tier1.2, p_tier1.3
    );

    let mut f = File::create(format!("{out_dir}/csic2010_metrics.csv")).unwrap();
    writeln!(f, "model,temp,n_test,acc,precision,recall,f1,auc,ece,brier,nll,bytes,kib,mean_ns,p50_ns,p95_ns,p99_ns,p999_ns").unwrap();
    writeln!(
        f,
        "tier1_uncalibrated,1.000,{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.5},{:.5},{:.5},{},{:.2},,,,,",
        test_s.len(), m_uncal.acc, m_uncal.prec, m_uncal.rec, m_uncal.f1, m_uncal.auc, m_uncal.ece, m_uncal.brier, m_uncal.nll,
        f32_bytes.len(), f32_bytes.len() as f64 / 1024.0
    ).unwrap();
    writeln!(
        f,
        "tier1_calibrated,{:.3},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.5},{:.5},{:.5},{},{:.2},{:.1},{:.1},{:.1},{:.1},{:.1}",
        best_t, test_s.len(), m_cal.acc, m_cal.prec, m_cal.rec, m_cal.f1, m_cal.auc, m_cal.ece, m_cal.brier, m_cal.nll,
        f32_bytes.len(), f32_bytes.len() as f64 / 1024.0,
        p_tier1.4, p_tier1.0, p_tier1.1, p_tier1.2, p_tier1.3
    ).unwrap();
    writeln!(
        f,
        "tier1_int8,{:.3},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.5},{:.5},{:.5},{},{:.2},,,,,",
        best_t, test_s.len(), m_i8.acc, m_i8.prec, m_i8.rec, m_i8.f1, m_i8.auc, m_i8.ece, m_i8.brier, m_i8.nll,
        i8_bytes.len(), i8_bytes.len() as f64 / 1024.0
    ).unwrap();

    // Report recall at 1% and 5% FPR to contextualize the p>=0.50 operating point under 74/26 imbalance
    let mut fpr_scores: Vec<(f32, bool)> = Vec::with_capacity(test_s.len());
    let mut sc_fpr = EvalScratch::default();
    let mut out_fpr = DecisionFrame::default();
    let (mut n_pos, mut n_neg) = (0usize, 0usize);
    for s in &test_s {
        tier1.classify_frame_into(&s.signal, &mut sc_fpr, &mut out_fpr);
        let p = out_fpr.heads[0].as_noul().unwrap().prob;
        let truth = matches!(s.targets[0], HeadTarget::Noul(y) if y >= 0.5);
        if truth { n_pos += 1; } else { n_neg += 1; }
        fpr_scores.push((p, truth));
    }
    fpr_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    let recall_at_fpr = |max_fpr: f64| -> f64 {
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut best_rec = 0.0f64;
        for &(_, truth) in &fpr_scores {
            if truth { tp += 1; } else { fp += 1; }
            if (fp as f64 / n_neg.max(1) as f64) <= max_fpr {
                best_rec = tp as f64 / n_pos.max(1) as f64;
            } else {
                break;
            }
        }
        best_rec
    };
    println!(
        "  [CSIC Operating Points] Recall@1%FPR={:.2}% | Recall@5%FPR={:.2}%",
        recall_at_fpr(0.01) * 100.0,
        recall_at_fpr(0.05) * 100.0
    );

    // Full 8-threshold Tier-0 cascade sweep + Tier-1-only baseline
    let mut fc = File::create(format!("{out_dir}/csic2010_cascade_sweep.csv")).unwrap();
    writeln!(fc, "tau_exit,tier0_pct,acc,f1,mean_frame_ns").unwrap();
    println!("  [Cascade Sweep: ALL 9 Tier-0 exit thresholds on CSIC 2010]");
    for &tau in &[0.0f32, 0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 1.01] {
        let (t0_pct, acc, f1, mean_ns) = eval_csic_cascade(&engine, &test_s, tau);
        println!(
            "    tau_exit={:.2} -> tier0_exit={:5.1}% | acc={:.2}% | f1={:.2}% | frame_ns={:5.1} ns",
            tau, t0_pct * 100.0, acc * 100.0, f1 * 100.0, mean_ns
        );
        writeln!(fc, "{tau:.2},{:.4},{:.4},{:.4},{:.2}", t0_pct, acc, f1, mean_ns).unwrap();
    }

    // Selective classification curve
    let mut fe = File::create(format!("{out_dir}/csic2010_escalation_curve.csv")).unwrap();
    writeln!(fe, "tau_esc,local_coverage,escalated_pct,local_acc,local_f1").unwrap();
    println!("  [Selective Classification: System-2 Escalation on CSIC 2010]");
    for &tau_esc in &[0.0f32, 0.30, 0.50, 0.65, 0.75, 0.85, 0.92, 0.96] {
        let (cov, local_acc, local_f1) = eval_binary_selective(&tier1, &test_s, tau_esc);
        println!(
            "    tau_esc={:.2} -> local={:5.1}% (esc={:4.1}%) | local_acc={:.2}% | local_f1={:.2}%",
            tau_esc, cov * 100.0, (1.0 - cov) * 100.0, local_acc * 100.0, local_f1 * 100.0
        );
        writeln!(
            fe,
            "{tau_esc:.2},{:.4},{:.4},{:.4},{:.4}",
            cov, 1.0 - cov, local_acc, local_f1
        )
        .unwrap();
    }

    tier1
}

/// Feature & architecture ablation on CSIC 2010: Dense-only vs Sketch-only vs Linear vs Wide+Deep.
fn run_csic2010_feature_ablation(reqs: &[OwnedHttpReq], split: &CsicSplit, out_dir: &str) {
    println!("\n--- [Exp 3b] CSIC 2010 Feature & Architecture Ablation ---");
    let full_tr = encode_csic_samples(reqs, &split.train_idx);
    let full_va = encode_csic_samples(reqs, &split.val_idx);
    let full_te = encode_csic_samples(reqs, &split.test_idx);

    let mask = |src: &[TrainingSample], keep_dense: bool, keep_sketch: bool| -> Vec<TrainingSample> {
        src.iter()
            .map(|s| {
                let mut c = s.clone();
                if !keep_dense {
                    c.signal.features[..DENSE_DIM].fill(0.0);
                }
                if !keep_sketch {
                    c.signal.features[DENSE_DIM..].fill(0.0);
                }
                c
            })
            .collect()
    };

    let schema = Schema::builder("csic-ablation")
        .noul("is_anomalous", 0.50)
        .build()
        .unwrap();
    let cfg = TrainConfig {
        hidden_dim: 32,
        epochs: 22,
        learning_rate: 0.025,
        l2_decay: 2e-4,
        seed: 0xC51C_0001,
        enable_tier0: true,
        tier0_exit_confidence: 0.85,
        escalation_threshold: 0.50,
    };

    let (eng_dense, _) = train_reflex(
        schema.clone(),
        &mask(&full_tr, true, false),
        &mask(&full_va, true, false),
        &cfg,
    )
    .unwrap();
    let m_dense = eval_binary_noul(&eng_dense.without_tier0(), &mask(&full_te, true, false));

    let (eng_sketch, _) = train_reflex(
        schema.clone(),
        &mask(&full_tr, false, true),
        &mask(&full_va, false, true),
        &cfg,
    )
    .unwrap();
    let m_sketch = eval_binary_noul(&eng_sketch.without_tier0(), &mask(&full_te, false, true));

    let (eng_full, _) = train_reflex(schema, &full_tr, &full_va, &cfg).unwrap();
    let m_linear = eval_binary_noul(&rebuild_with_tier0_exit(&eng_full, 0.0), &full_te);
    let m_full = eval_binary_noul(&eng_full.without_tier0(), &full_te);

    println!(
        "  Dense-only (32 HTTP features)  : Acc={:.2}% P={:.2}% R={:.2}% F1={:.2}% AUC={:.4} ECE={:.4}",
        m_dense.acc * 100.0, m_dense.prec * 100.0, m_dense.rec * 100.0, m_dense.f1 * 100.0, m_dense.auc, m_dense.ece
    );
    println!(
        "  Sketch-only (96 n-gram lanes)  : Acc={:.2}% P={:.2}% R={:.2}% F1={:.2}% AUC={:.4} ECE={:.4}",
        m_sketch.acc * 100.0, m_sketch.prec * 100.0, m_sketch.rec * 100.0, m_sketch.f1 * 100.0, m_sketch.auc, m_sketch.ece
    );
    println!(
        "  Linear-only (Tier-0, 128-dim)  : Acc={:.2}% P={:.2}% R={:.2}% F1={:.2}% AUC={:.4} ECE={:.4}",
        m_linear.acc * 100.0, m_linear.prec * 100.0, m_linear.rec * 100.0, m_linear.f1 * 100.0, m_linear.auc, m_linear.ece
    );
    println!(
        "  Full Wide+Deep (32+96, Tier-1) : Acc={:.2}% P={:.2}% R={:.2}% F1={:.2}% AUC={:.4} ECE={:.4}",
        m_full.acc * 100.0, m_full.prec * 100.0, m_full.rec * 100.0, m_full.f1 * 100.0, m_full.auc, m_full.ece
    );

    let mut f = File::create(format!("{out_dir}/csic2010_feature_ablation.csv")).unwrap();
    writeln!(f, "variant,acc,precision,recall,f1,auc,ece").unwrap();
    for (name, m) in [
        ("dense_only_32", &m_dense),
        ("sketch_only_96", &m_sketch),
        ("linear_tier0_128", &m_linear),
        ("widedeep_tier1_128", &m_full),
    ] {
        writeln!(
            f,
            "{name},{:.4},{:.4},{:.4},{:.4},{:.4},{:.5}",
            m.acc, m.prec, m.rec, m.f1, m.auc, m.ece
        )
        .unwrap();
    }
}

/// Real multi-head joint benchmark on CSIC 2010 (Choice + Score + Noul simultaneously)
/// vs. 3 independent single-head models on the exact same 97,065 HTTP requests.
fn run_csic2010_multihead_eval(reqs: &[OwnedHttpReq], split: &CsicSplit, out_dir: &str) {
    println!("\n--- [Exp 3c] Real 3-Head Joint Benchmark on CSIC 2010 (Noul + Choice<3> + Score<4>) ---");

    let build_mh = |indices: &[usize]| -> Vec<TrainingSample> {
        let mut out = Vec::with_capacity(indices.len());
        for &idx in indices {
            let r = &reqs[idx];
            let hdrs: Vec<(&str, &str)> = r
                .headers
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect();
            let mut rv = RequestView::new(r.method, &r.path)
                .with_http_version(r.http_version)
                .with_headers(&hdrs)
                .with_body(&r.body);
            rv.query = &r.query;

            // Head 0 (Noul): is_anomalous
            let y_anom = if r.is_anomalous { 1.0 } else { 0.0 };
            // Head 1 (Choice<3>): endpoint surface category from URL path
            let p_low = r.path.to_ascii_lowercase();
            let y_surface = if p_low.contains("autenticar")
                || p_low.contains("registro")
                || p_low.contains("miembros")
                || p_low.contains("pagar")
            {
                0 // auth_checkout
            } else if p_low.contains("anadir")
                || p_low.contains("carro")
                || p_low.contains("vaciar")
                || p_low.contains("tienda")
            {
                1 // catalog_cart
            } else {
                2 // static_other
            };
            // Head 2 (Score<4>): ordinal parameter/payload complexity tier (0..3)
            let param_len = r.query.len() + r.body.len();
            let y_tier = if param_len == 0 {
                0
            } else if param_len <= 64 {
                1
            } else if param_len <= 160 {
                2
            } else {
                3
            };

            out.push(TrainingSample::from_request(
                &rv,
                vec![
                    HeadTarget::Noul(y_anom),
                    HeadTarget::Choice(y_surface),
                    HeadTarget::Score(y_tier),
                ],
            ));
        }
        out
    };

    let tr = build_mh(&split.train_idx);
    let va = build_mh(&split.val_idx);
    let te = build_mh(&split.test_idx);

    let seeds = [0x3333_0001u64, 0x3333_0002, 0x3333_0003, 0x3333_0004, 0x3333_0005];
    let slice_head = |src: &[TrainingSample], hi: usize| -> Vec<TrainingSample> {
        src.iter()
            .map(|s| TrainingSample {
                signal: s.signal,
                targets: vec![s.targets[hi]],
                weight: s.weight,
            })
            .collect()
    };
    let tr0 = slice_head(&tr, 0);
    let va0 = slice_head(&va, 0);
    let tr1 = slice_head(&tr, 1);
    let va1 = slice_head(&va, 1);
    let tr2 = slice_head(&tr, 2);
    let va2 = slice_head(&va, 2);

    let f1_fn = |tp: usize, fp: usize, fn_: usize| {
        let p = tp as f64 / (tp + fp).max(1) as f64;
        let r = tp as f64 / (tp + fn_).max(1) as f64;
        if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 }
    };

    let mut j_runs: Vec<(f64, f64, f64, f64)> = Vec::new();
    let mut i_runs: Vec<(f64, f64, f64, f64)> = Vec::new();
    let mut delta_f1s: Vec<f64> = Vec::new();
    let (mut joint_ns, mut indep_ns, mut j_kib, mut i_kib) = (0.0, 0.0, 0.0, 0.0);

    for (si, &seed) in seeds.iter().enumerate() {
        let cfg = TrainConfig {
            hidden_dim: 32,
            epochs: 20,
            learning_rate: 0.025,
            l2_decay: 2e-4,
            seed,
            enable_tier0: false,
            tier0_exit_confidence: 0.90,
            escalation_threshold: 0.50,
        };

        let joint_schema = Schema::builder("csic-3head-joint")
            .noul("is_anomalous", 0.50)
            .choice("surface", &["auth_checkout", "catalog_cart", "static_other"])
            .score("payload_tier", &["none", "small", "medium", "large"])
            .build()
            .unwrap();
        let (joint_eng, _) = train_reflex(joint_schema, &tr, &va, &cfg).unwrap();

        let s0 = Schema::builder("indep-anom").noul("is_anomalous", 0.50).build().unwrap();
        let s1 = Schema::builder("indep-surf")
            .choice("surface", &["auth_checkout", "catalog_cart", "static_other"])
            .build()
            .unwrap();
        let s2 = Schema::builder("indep-tier")
            .score("payload_tier", &["none", "small", "medium", "large"])
            .build()
            .unwrap();
        let (ind0, _) = train_reflex(s0, &tr0, &va0, &cfg).unwrap();
        let (ind1, _) = train_reflex(s1, &tr1, &va1, &cfg).unwrap();
        let (ind2, _) = train_reflex(s2, &tr2, &va2, &cfg).unwrap();

        let mut sc = EvalScratch::default();
        let mut out = DecisionFrame::default();
        let (mut j_h0_ok, mut j_h1_ok, mut j_h2_ok) = (0usize, 0usize, 0usize);
        let (mut i_h0_ok, mut i_h1_ok, mut i_h2_ok) = (0usize, 0usize, 0usize);
        let (mut j_tp, mut j_fp, mut j_fn) = (0usize, 0usize, 0usize);
        let (mut i_tp, mut i_fp, mut i_fn) = (0usize, 0usize, 0usize);

        for s in &te {
            let t0 = matches!(s.targets[0], HeadTarget::Noul(y) if y >= 0.5);
            let HeadTarget::Choice(t1) = s.targets[1] else { continue };
            let HeadTarget::Score(t2) = s.targets[2] else { continue };

            joint_eng.classify_frame_into(&s.signal, &mut sc, &mut out);
            let p0 = out.heads[0].as_noul().unwrap().triggered();
            if p0 == t0 { j_h0_ok += 1; }
            match (p0, t0) { (true, true) => j_tp += 1, (true, false) => j_fp += 1, (false, true) => j_fn += 1, _ => {} }
            if out.heads[1].choice_index() == Some(t1) { j_h1_ok += 1; }
            if out.heads[2].score_level() == Some(t2) { j_h2_ok += 1; }

            ind0.classify_frame_into(&s.signal, &mut sc, &mut out);
            let ip0 = out.heads[0].as_noul().unwrap().triggered();
            if ip0 == t0 { i_h0_ok += 1; }
            match (ip0, t0) { (true, true) => i_tp += 1, (true, false) => i_fp += 1, (false, true) => i_fn += 1, _ => {} }
            ind1.classify_frame_into(&s.signal, &mut sc, &mut out);
            if out.heads[0].choice_index() == Some(t1) { i_h1_ok += 1; }
            ind2.classify_frame_into(&s.signal, &mut sc, &mut out);
            if out.heads[0].score_level() == Some(t2) { i_h2_ok += 1; }
        }

        let n = te.len() as f64;
        let j_f1 = f1_fn(j_tp, j_fp, j_fn);
        let i_f1 = f1_fn(i_tp, i_fp, i_fn);
        j_runs.push((j_h0_ok as f64 / n, j_f1, j_h1_ok as f64 / n, j_h2_ok as f64 / n));
        i_runs.push((i_h0_ok as f64 / n, i_f1, i_h1_ok as f64 / n, i_h2_ok as f64 / n));
        delta_f1s.push(j_f1 - i_f1);

        if si == 0 {
            let reps = 150_000usize;
            let sig = &te[0].signal;
            let mut j_trials = Vec::new();
            let mut i_trials = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                for _ in 0..reps {
                    joint_eng.classify_frame_into(black_box(sig), &mut sc, &mut out);
                    black_box(out.min_confidence);
                }
                j_trials.push(t0.elapsed().as_nanos() as f64 / reps as f64);

                let t1 = Instant::now();
                for _ in 0..reps {
                    ind0.classify_frame_into(black_box(sig), &mut sc, &mut out);
                    let a = out.min_confidence;
                    ind1.classify_frame_into(black_box(sig), &mut sc, &mut out);
                    let b = out.min_confidence;
                    ind2.classify_frame_into(black_box(sig), &mut sc, &mut out);
                    black_box(a + b + out.min_confidence);
                }
                i_trials.push(t1.elapsed().as_nanos() as f64 / reps as f64);
            }
            j_trials.sort_by(|a, b| a.total_cmp(b));
            i_trials.sort_by(|a, b| a.total_cmp(b));
            joint_ns = j_trials[2];
            indep_ns = i_trials[2];
            j_kib = joint_eng.weight_bytes() as f64 / 1024.0;
            i_kib = (ind0.weight_bytes() + ind1.weight_bytes() + ind2.weight_bytes()) as f64 / 1024.0;
        }
    }

    let sample_stats = |vals: &[f64]| -> (f64, f64) {
        let n = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
        (mean, var.sqrt())
    };
    let (jm_acc, js_acc) = sample_stats(&j_runs.iter().map(|r| r.0).collect::<Vec<_>>());
    let (jm_f1, js_f1) = sample_stats(&j_runs.iter().map(|r| r.1).collect::<Vec<_>>());
    let (jm_surf, js_surf) = sample_stats(&j_runs.iter().map(|r| r.2).collect::<Vec<_>>());
    let (jm_tier, js_tier) = sample_stats(&j_runs.iter().map(|r| r.3).collect::<Vec<_>>());

    let (im_acc, is_acc) = sample_stats(&i_runs.iter().map(|r| r.0).collect::<Vec<_>>());
    let (im_f1, is_f1) = sample_stats(&i_runs.iter().map(|r| r.1).collect::<Vec<_>>());
    let (im_surf, is_surf) = sample_stats(&i_runs.iter().map(|r| r.2).collect::<Vec<_>>());
    let (im_tier, is_tier) = sample_stats(&i_runs.iter().map(|r| r.3).collect::<Vec<_>>());
    let (dm_f1, ds_f1) = sample_stats(&delta_f1s);

    println!(
        "  Joint 3-head 5-seed ({:.2} KiB, {:.1} ns) : Anom={:.2}+/-{:.2}% (F1={:.2}+/-{:.2}%) | Surface={:.2}+/-{:.2}% | Tier={:.2}+/-{:.2}%",
        j_kib, joint_ns, jm_acc * 100.0, js_acc * 100.0, jm_f1 * 100.0, js_f1 * 100.0,
        jm_surf * 100.0, js_surf * 100.0, jm_tier * 100.0, js_tier * 100.0
    );
    println!(
        "  3 Independent 5-seed ({:.2} KiB, {:.1} ns): Anom={:.2}+/-{:.2}% (F1={:.2}+/-{:.2}%) | Surface={:.2}+/-{:.2}% | Tier={:.2}+/-{:.2}% | speedup={:.2}x | paired dF1={:+.2}+/-{:.2}pp",
        i_kib, indep_ns, im_acc * 100.0, is_acc * 100.0, im_f1 * 100.0, is_f1 * 100.0,
        im_surf * 100.0, is_surf * 100.0, im_tier * 100.0, is_tier * 100.0,
        indep_ns / joint_ns, dm_f1 * 100.0, ds_f1 * 100.0
    );

    let mut f = File::create(format!("{out_dir}/csic2010_multihead.csv")).unwrap();
    writeln!(f, "mode,anom_acc_mean,anom_acc_std,anom_f1_mean,anom_f1_std,surface_acc_mean,surface_acc_std,tier_acc_mean,tier_acc_std,frame_ns,weight_kib,paired_df1_mean,paired_df1_std").unwrap();
    writeln!(
        f,
        "joint_3head,{jm_acc:.4},{js_acc:.4},{jm_f1:.4},{js_f1:.4},{jm_surf:.4},{js_surf:.4},{jm_tier:.4},{js_tier:.4},{joint_ns:.2},{j_kib:.2},{dm_f1:.4},{ds_f1:.4}"
    ).unwrap();
    writeln!(
        f,
        "independent_3x,{im_acc:.4},{is_acc:.4},{im_f1:.4},{is_f1:.4},{im_surf:.4},{is_surf:.4},{im_tier:.4},{is_tier:.4},{indep_ns:.2},{i_kib:.2},,"
    ).unwrap();
}

fn eval_csic_cascade(
    engine: &ReflexEngine,
    test_s: &[TrainingSample],
    tau_exit: f32,
) -> (f64, f64, f64, f64) {
    let tier1 = engine.without_tier0();
    let engine_tau = if tau_exit > 1.0 {
        tier1
    } else {
        rebuild_with_tier0_exit(engine, tau_exit.max(0.0))
    };

    let mut scratch = EvalScratch::default();
    let mut out = DecisionFrame::default();
    let mut t0_count = 0usize;
    let (mut tp, mut fp, mut fn_, mut tn) = (0usize, 0usize, 0usize, 0usize);

    for s in test_s {
        engine_tau.classify_frame_into(&s.signal, &mut scratch, &mut out);
        if out.tier == CascadeTier::Tier0FastReflex {
            t0_count += 1;
        }
        let pred = out.heads[0].as_noul().unwrap().triggered();
        let truth = matches!(s.targets[0], HeadTarget::Noul(y) if y >= 0.5);
        match (pred, truth) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_ += 1,
            (false, false) => tn += 1,
        }
    }

    let sample_n = test_s.len().min(4096);
    let reps = 20usize;
    let t0 = Instant::now();
    for _ in 0..reps {
        for s in &test_s[..sample_n] {
            engine_tau.classify_frame_into(black_box(&s.signal), &mut scratch, &mut out);
            black_box(out.min_confidence);
        }
    }
    let mean_ns = t0.elapsed().as_nanos() as f64 / (reps * sample_n) as f64;
    let t0_frac = t0_count as f64 / test_s.len() as f64;
    let acc = (tp + tn) as f64 / test_s.len() as f64;
    let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let rec = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
    let f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
    (t0_frac, acc, f1, mean_ns)
}

fn rebuild_with_tier0_exit(engine: &ReflexEngine, exit_conf: f32) -> ReflexEngine {
    let mut bytes = engine.to_kref_bytes(WeightEncoding::Float32);
    let mut pos = 28usize;
    let name_len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
    pos += 2 + name_len;
    let head_count = engine.schema().heads.len();
    for _ in 0..head_count {
        pos += 1;
        let hlen = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        pos += 2 + hlen + 8;
        let lcount = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        pos += 2;
        for _ in 0..lcount {
            let llen = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
            pos += 2 + llen;
        }
    }
    let h_dim = engine.hidden_dim();
    let tot = engine.total_logits();
    let latent_dim = DENSE_DIM + h_dim;
    pos += (h_dim * FEATURE_DIM + h_dim + tot * latent_dim + tot) * 4;
    bytes[pos..pos + 4].copy_from_slice(&exit_conf.to_le_bytes());
    let payload_len = bytes.len() - 4;
    let crc = klarion_reflex::simd::crc32_ieee(&bytes[..payload_len]);
    bytes[payload_len..].copy_from_slice(&crc.to_le_bytes());
    ReflexEngine::from_kref_bytes(&bytes).expect("valid patched tier0 kref")
}

// ============================================================================
// 4. Multi-Core Scaling (Barrier-Synced, Rotating 4,096 Real CSIC Requests, Arc vs LiveReflex)
// ============================================================================

fn run_multicore_scaling(
    reqs: &[OwnedHttpReq],
    test_idx: &[usize],
    csic_tier1: &ReflexEngine,
    out_dir: &str,
) {
    println!("\n--- [Exp 4] Multi-Core Scaling (Barrier-Synced, 4,096 Distinct CSIC Requests) ---");
    let max_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let engine = Arc::new(csic_tier1.clone());
    let live = LiveReflex::new(csic_tier1.clone());

    let corpus_n = test_idx.len().min(4096);
    // Clone 4,096 distinct real CSIC requests + pre-encoded frames
    let corpus: Arc<Vec<(HttpMethod, String, String, u8, Vec<(String, String)>, Vec<u8>)>> =
        Arc::new(
            test_idx[..corpus_n]
                .iter()
                .map(|&idx| {
                    let r = &reqs[idx];
                    (
                        r.method,
                        r.path.clone(),
                        r.query.clone(),
                        r.http_version,
                        r.headers.clone(),
                        r.body.clone(),
                    )
                })
                .collect(),
        );
    let frames: Arc<Vec<SignalFrame>> = Arc::new(
        corpus
            .iter()
            .map(|(m, p, q, v, hs, b)| {
                let h: Vec<(&str, &str)> = hs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                let mut rv = RequestView::new(*m, p)
                    .with_http_version(*v)
                    .with_headers(&h)
                    .with_body(b);
                rv.query = q;
                let mut sf = SignalFrame::default();
                encode_request(&rv, &mut sf);
                sf
            })
            .collect(),
    );

    let mut f = File::create(format!("{out_dir}/multicore_scaling.csv")).unwrap();
    writeln!(
        f,
        "threads,frame_mrps,http_arc_mrps,http_live_mrps,frame_speedup,http_arc_speedup,http_live_speedup"
    )
    .unwrap();

    let (mut base_frame, mut base_http, mut base_live) = (0.0f64, 0.0f64, 0.0f64);
    let trial_dur = Duration::from_millis(350);
    let n_trials = 5usize;

    let median = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };

    for &t in &[1usize, 2, 4, 6, 8, 10] {
        if t > max_threads {
            continue;
        }
        // Fixed wall-clock trials avoid heterogeneous 6P+4E barrier straggler skew;
        // report median across 5 trials after 1 warm-up pass.
        let mut frame_trials = Vec::with_capacity(n_trials);
        let mut arc_trials = Vec::with_capacity(n_trials);
        let mut live_trials = Vec::with_capacity(n_trials);

        for trial in 0..(n_trials + 1) {
            // A) SignalFrame scaling over rotating 4,096 real CSIC frames
            let start_b = Arc::new(Barrier::new(t + 1));
            let stop = Arc::new(AtomicBool::new(false));
            let mut handles = Vec::new();
            for tid in 0..t {
                let eng = Arc::clone(&engine);
                let fr = Arc::clone(&frames);
                let sb = Arc::clone(&start_b);
                let st = Arc::clone(&stop);
                handles.push(thread::spawn(move || {
                    let mut sc = EvalScratch::default();
                    let mut out = DecisionFrame::default();
                    let mut idx = tid * 131;
                    let mut count = 0u64;
                    let mut acc = 0.0f32;
                    sb.wait();
                    while !st.load(Ordering::Relaxed) {
                        for _ in 0..256 {
                            eng.classify_frame_into(black_box(&fr[idx % fr.len()]), &mut sc, &mut out);
                            acc += out.min_confidence;
                            idx += 1;
                        }
                        count += 256;
                    }
                    black_box(acc);
                    count
                }));
            }
            start_b.wait();
            let t0 = Instant::now();
            thread::sleep(trial_dur);
            stop.store(true, Ordering::Relaxed);
            let mut total = 0u64;
            for h in handles {
                total += h.join().unwrap_or(0);
            }
            let mrps = total as f64 / t0.elapsed().as_secs_f64() / 1e6;
            if trial > 0 {
                frame_trials.push(mrps);
            }

            // B) End-to-end real rotating CSIC HTTP via immutable Arc<ReflexEngine>
            let start_b = Arc::new(Barrier::new(t + 1));
            let stop = Arc::new(AtomicBool::new(false));
            let mut handles = Vec::new();
            for tid in 0..t {
                let eng = Arc::clone(&engine);
                let corp = Arc::clone(&corpus);
                let sb = Arc::clone(&start_b);
                let st = Arc::clone(&stop);
                handles.push(thread::spawn(move || {
                    let local_hdrs: Vec<Vec<(&str, &str)>> = corp
                        .iter()
                        .map(|(_, _, _, _, hs, _)| hs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect())
                        .collect();
                    let local_views: Vec<RequestView<'_>> = corp
                        .iter()
                        .enumerate()
                        .map(|(i, (m, p, q, v, _, b))| {
                            let mut rv = RequestView::new(*m, p)
                                .with_http_version(*v)
                                .with_headers(&local_hdrs[i])
                                .with_body(b);
                            rv.query = q;
                            rv
                        })
                        .collect();
                    let mut sc = EvalScratch::default();
                    let mut out = DecisionFrame::default();
                    let mut idx = tid * 131;
                    let mut count = 0u64;
                    let mut acc = 0u64;
                    sb.wait();
                    while !st.load(Ordering::Relaxed) {
                        for _ in 0..64 {
                            eng.classify_into(black_box(&local_views[idx % local_views.len()]), &mut sc, &mut out);
                            acc = acc.wrapping_add(out.ja4h_hash);
                            idx += 1;
                        }
                        count += 64;
                    }
                    black_box(acc);
                    count
                }));
            }
            start_b.wait();
            let t0 = Instant::now();
            thread::sleep(trial_dur);
            stop.store(true, Ordering::Relaxed);
            let mut total = 0u64;
            for h in handles {
                total += h.join().unwrap_or(0);
            }
            let mrps = total as f64 / t0.elapsed().as_secs_f64() / 1e6;
            if trial > 0 {
                arc_trials.push(mrps);
            }

            // C) End-to-end real rotating CSIC HTTP via LiveReflex (RwLock snapshot per request)
            let start_b = Arc::new(Barrier::new(t + 1));
            let stop = Arc::new(AtomicBool::new(false));
            let mut handles = Vec::new();
            for tid in 0..t {
                let lv = live.clone();
                let corp = Arc::clone(&corpus);
                let sb = Arc::clone(&start_b);
                let st = Arc::clone(&stop);
                handles.push(thread::spawn(move || {
                    let local_hdrs: Vec<Vec<(&str, &str)>> = corp
                        .iter()
                        .map(|(_, _, _, _, hs, _)| hs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect())
                        .collect();
                    let local_views: Vec<RequestView<'_>> = corp
                        .iter()
                        .enumerate()
                        .map(|(i, (m, p, q, v, _, b))| {
                            let mut rv = RequestView::new(*m, p)
                                .with_http_version(*v)
                                .with_headers(&local_hdrs[i])
                                .with_body(b);
                            rv.query = q;
                            rv
                        })
                        .collect();
                    let mut sc = EvalScratch::default();
                    let mut out = DecisionFrame::default();
                    let mut idx = tid * 131;
                    let mut count = 0u64;
                    let mut acc = 0u64;
                    sb.wait();
                    while !st.load(Ordering::Relaxed) {
                        for _ in 0..64 {
                            let snap = lv.snapshot();
                            snap.classify_into(black_box(&local_views[idx % local_views.len()]), &mut sc, &mut out);
                            acc = acc.wrapping_add(out.ja4h_hash);
                            idx += 1;
                        }
                        count += 64;
                    }
                    black_box(acc);
                    count
                }));
            }
            start_b.wait();
            let t0 = Instant::now();
            thread::sleep(trial_dur);
            stop.store(true, Ordering::Relaxed);
            let mut total = 0u64;
            for h in handles {
                total += h.join().unwrap_or(0);
            }
            let mrps = total as f64 / t0.elapsed().as_secs_f64() / 1e6;
            if trial > 0 {
                live_trials.push(mrps);
            }
        }

        let frame_mrps = median(&mut frame_trials);
        let http_arc_mrps = median(&mut arc_trials);
        let http_live_mrps = median(&mut live_trials);

        if t == 1 {
            base_frame = frame_mrps;
            base_http = http_arc_mrps;
            base_live = http_live_mrps;
        }
        println!(
            "  {:2}T -> Frame: {:5.2} M/s ({:.2}x) | HTTP Arc: {:5.2} M/s ({:.2}x) | HTTP LiveReflex: {:5.2} M/s ({:.2}x)",
            t,
            frame_mrps, frame_mrps / base_frame,
            http_arc_mrps, http_arc_mrps / base_http,
            http_live_mrps, http_live_mrps / base_live
        );
        writeln!(
            f,
            "{t},{frame_mrps:.3},{http_arc_mrps:.3},{http_live_mrps:.3},{:.3},{:.3},{:.3}",
            frame_mrps / base_frame,
            http_arc_mrps / base_http,
            http_live_mrps / base_live
        )
        .unwrap();
    }
}

// ============================================================================
// 5. AG News General-Purpose Text Classification (UTF-8 safe, shuffled val)
// ============================================================================

struct TextItem {
    text: String,
    label: usize,
}

fn load_ag_news(data_dir: &str) -> (Vec<TextItem>, Vec<TextItem>) {
    let train_p = Path::new(data_dir).join("ag_news_train.csv");
    let test_p = Path::new(data_dir).join("ag_news_test.csv");
    if !train_p.exists() || !test_p.exists() {
        return (Vec::new(), Vec::new());
    }
    (parse_ag_csv(&train_p), parse_ag_csv(&test_p))
}

fn parse_ag_csv(path: &Path) -> Vec<TextItem> {
    let file = File::open(path).unwrap();
    let reader = BufReader::new(file);
    let mut items = Vec::new();
    for line in reader.lines().map_while(Result::ok) {
        let cols = split_csv_3_utf8(&line);
        if cols.len() == 3 {
            if let Ok(cls) = cols[0].parse::<usize>() {
                if (1..=4).contains(&cls) {
                    items.push(TextItem {
                        text: format!("{} {}", cols[1], cols[2]),
                        label: cls - 1,
                    });
                }
            }
        }
    }
    items
}

/// UTF-8 safe RFC-4180 3-column CSV splitter (never casts raw bytes to `char`).
fn split_csv_3_utf8(line: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(3);
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_quotes && chars.peek() == Some(&'"') {
                cur.push('"');
                chars.next();
                continue;
            }
            in_quotes = !in_quotes;
        } else if c == ',' && !in_quotes {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    out.push(cur);
    out
}

fn run_ag_news_eval(train: &[TextItem], test: &[TextItem], out_dir: &str) {
    println!(
        "\n--- [Exp 5] AG News General Text (train={}, test={}) ---",
        train.len(),
        test.len()
    );
    // Deterministic shuffle before 110k train / 10k val split
    let mut rng = Rng::new(0xA600_1234);
    let mut idx: Vec<usize> = (0..train.len()).collect();
    shuffle_usize(&mut idx, &mut rng);
    let val_n = 10_000usize.min(train.len() / 10);
    let tr_idx = &idx[..train.len() - val_n];
    let va_idx = &idx[train.len() - val_n..];

    let train_s: Vec<TrainingSample> = tr_idx
        .iter()
        .map(|&i| TrainingSample::from_text(&train[i].text, vec![HeadTarget::Choice(train[i].label)]))
        .collect();
    let val_s: Vec<TrainingSample> = va_idx
        .iter()
        .map(|&i| TrainingSample::from_text(&train[i].text, vec![HeadTarget::Choice(train[i].label)]))
        .collect();
    let test_s: Vec<TrainingSample> = test
        .iter()
        .map(|it| TrainingSample::from_text(&it.text, vec![HeadTarget::Choice(it.label)]))
        .collect();

    let schema = Schema::builder("ag-news-4class")
        .choice("topic", &["world", "sports", "business", "sci_tech"])
        .build()
        .unwrap();

    let cfg = TrainConfig {
        hidden_dim: 32,
        epochs: 15,
        learning_rate: 0.02,
        l2_decay: 1e-4,
        seed: 0xA600_4444,
        enable_tier0: true,
        tier0_exit_confidence: 0.90,
        escalation_threshold: 0.55,
    };

    let (engine, report) = train_reflex(schema, &train_s, &val_s, &cfg).unwrap();
    let best_t = report.head_reports[0].temperature;
    let tier1 = engine.without_tier0();
    let uncal = rebuild_with_temperature(&tier1, 1.0);

    let m_uncal = eval_multiclass(&uncal, &test_s, 4);
    let m_cal = eval_multiclass(&tier1, &test_s, 4);
    let f32_bytes = engine.to_kref_bytes(WeightEncoding::Float32);
    let i8_bytes = engine.to_kref_bytes(WeightEncoding::Int8Symmetric);
    let engine_i8 = ReflexEngine::from_kref_bytes(&i8_bytes).unwrap();
    let m_i8 = eval_multiclass(&engine_i8.without_tier0(), &test_s, 4);

    // True single-request per-call timing across all 7,600 real AG News test articles
    let mut scratch = EvalScratch::default();
    let mut out = DecisionFrame::default();
    let mut cur = 0usize;
    let p_text = measure_single_percentiles(7_600, || {
        let s = &test[cur % test.len()].text;
        cur += 1;
        tier1.classify_text_into(black_box(s), &mut scratch, &mut out);
        black_box(out.min_confidence);
    });

    println!(
        "  f32={} B ({:.2} KiB) | int8={} B ({:.2} KiB) | T*={:.3}",
        f32_bytes.len(),
        f32_bytes.len() as f64 / 1024.0,
        i8_bytes.len(),
        i8_bytes.len() as f64 / 1024.0,
        best_t
    );
    println!(
        "  [D=128 Uncal T=1.00] Acc={:.2}% MacroF1={:.2}% ECE={:.4} Brier={:.4} NLL={:.4}",
        m_uncal.acc * 100.0, m_uncal.macro_f1 * 100.0, m_uncal.ece, m_uncal.brier, m_uncal.nll
    );
    println!(
        "  [D=128 Cal T*={:.2}] Acc={:.2}% MacroF1={:.2}% ECE={:.4} Brier={:.4} NLL={:.4}",
        best_t, m_cal.acc * 100.0, m_cal.macro_f1 * 100.0, m_cal.ece, m_cal.brier, m_cal.nll
    );
    println!(
        "  [D=128 Int8 .kref ] Acc={:.2}% MacroF1={:.2}% ECE={:.4} Brier={:.4}",
        m_i8.acc * 100.0, m_i8.macro_f1 * 100.0, m_i8.ece, m_i8.brier
    );
    println!(
        "  [Single-Req AG News Text] mean={:.0} ns | p50={:.0} ns | p95={:.0} ns | p99={:.0} ns | p99.9={:.0} ns",
        p_text.4, p_text.0, p_text.1, p_text.2, p_text.3
    );

    let mut f = File::create(format!("{out_dir}/ag_news_d128.csv")).unwrap();
    writeln!(f, "variant,temp,acc,macro_f1,ece,brier,nll,bytes,kib,mean_ns,p50_ns,p95_ns,p99_ns,p999_ns").unwrap();
    writeln!(
        f,
        "uncalibrated,1.000,{:.4},{:.4},{:.5},{:.5},{:.5},{},{:.2},,,,,",
        m_uncal.acc, m_uncal.macro_f1, m_uncal.ece, m_uncal.brier, m_uncal.nll,
        f32_bytes.len(), f32_bytes.len() as f64 / 1024.0
    ).unwrap();
    writeln!(
        f,
        "calibrated,{:.3},{:.4},{:.4},{:.5},{:.5},{:.5},{},{:.2},{:.1},{:.1},{:.1},{:.1},{:.1}",
        best_t, m_cal.acc, m_cal.macro_f1, m_cal.ece, m_cal.brier, m_cal.nll,
        f32_bytes.len(), f32_bytes.len() as f64 / 1024.0,
        p_text.4, p_text.0, p_text.1, p_text.2, p_text.3
    ).unwrap();
    writeln!(
        f,
        "int8,{:.3},{:.4},{:.4},{:.5},{:.5},{:.5},{},{:.2},,,,,",
        best_t, m_i8.acc, m_i8.macro_f1, m_i8.ece, m_i8.brier, m_i8.nll,
        i8_bytes.len(), i8_bytes.len() as f64 / 1024.0
    ).unwrap();
}

// ============================================================================
// 6. L1d-to-L2 Cache Cliff (128 KiB P-core L1d) + Consistent Wide+Deep Scaling
//    + Same-Hardware D=4096 Linear Baseline + Real 2-Stage D=128 -> D=1024 Cascade
// ============================================================================

fn run_sketch_scaling_study(
    ag_train: &[TextItem],
    ag_test: &[TextItem],
    csic_reqs: &[OwnedHttpReq],
    csic_split: Option<&CsicSplit>,
    csic_d128_tier1: Option<&ReflexEngine>,
    out_dir: &str,
) {
    println!("\n--- [Exp 6] True 128 KiB P-Core L1d Cache Cliff & Sketch Scaling (Exact Wide+Deep) ---");
    let mut f = File::create(format!("{out_dir}/sketch_cache_cliff.csv")).unwrap();
    writeln!(
        f,
        "dim,t0_active_kib,t1_active_kib,combined_kib,tier0_ns,tier1_ns,ag_acc,ag_ece,csic_acc,csic_f1,csic_auc"
    )
    .unwrap();

    // Shuffled 60k AG News train + 5k val (consistent across all D, no undocumented wide_w!)
    let mut rng = Rng::new(0x5CA1_E001);
    let mut ag_perm: Vec<usize> = (0..ag_train.len()).collect();
    shuffle_usize(&mut ag_perm, &mut rng);
    let ag_tr_idx = &ag_perm[..ag_train.len().min(60_000)];
    let ag_va_idx = &ag_perm[60_000..ag_train.len().min(65_000)];

    // Stratified CSIC train/test from the exact same split as Table 2 (consistent D=128!)
    let (csic_tr_idx, csic_te_idx): (&[usize], &[usize]) = match csic_split {
        Some(sp) => (&sp.train_idx[..], &sp.test_idx[..]),
        None => (&[], &[]),
    };

    // Pre-borrow CSIC headers once so zero per-request Vec allocations occur in any sweep or timed loop
    let all_csic_hdrs: Vec<Vec<(&str, &str)>> = csic_reqs
        .iter()
        .map(|r| r.headers.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect())
        .collect();
    let all_csic_views: Vec<RequestView<'_>> = csic_reqs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut rv = RequestView::new(r.method, &r.path)
                .with_http_version(r.http_version)
                .with_headers(&all_csic_hdrs[i])
                .with_body(&r.body);
            rv.query = &r.query;
            rv
        })
        .collect();

    for &dim in &[128usize, 256, 512, 1024, 2048, 4096] {
        let h_dim = 32usize;
        let latent_dim = DENSE_DIM + h_dim;
        // Exact active working-set KiB per tier (for a 4-head / 12-logit model)
        let t0_active_kib = ((12 * dim + 12 + dim) * 4) as f64 / 1024.0;
        let t1_active_kib = ((h_dim * dim + h_dim + 12 * latent_dim + 12 + dim) * 4) as f64 / 1024.0;
        let combined_kib =
            ((h_dim * dim + h_dim + 12 * latent_dim + 12 + 12 * dim + 12) * 4) as f64 / 1024.0;

        let w_t0 = vec![0.01f32; 12 * dim];
        let b_t0 = vec![0.0f32; 12];
        let w_tr = vec![0.01f32; h_dim * dim];
        let b_tr = vec![0.0f32; h_dim];
        let w_hd = vec![0.01f32; 12 * latent_dim];
        let b_hd = vec![0.0f32; 12];
        let x = vec![0.1f32; dim];
        let mut h = [0.0f32; 32];
        let mut z = [0.0f32; 64];
        let mut logits = [0.0f32; 12];

        // Warm-up + median of 5 trials to avoid single-run scheduling jitter
        let iters = 200_000usize;
        let mut t0_trials = Vec::with_capacity(5);
        let mut t1_trials = Vec::with_capacity(5);
        for tr_i in 0..6 {
            let t0 = Instant::now();
            for _ in 0..iters {
                gemv_f32_add_bias(&w_t0, 12, dim, black_box(&x), &b_t0, &mut logits);
                black_box(logits[0]);
            }
            let ns0 = t0.elapsed().as_nanos() as f64 / iters as f64;
            if tr_i > 0 {
                t0_trials.push(ns0);
            }

            let t1 = Instant::now();
            for _ in 0..iters {
                gemv_f32_hard_swish(&w_tr, h_dim, dim, black_box(&x), &b_tr, &mut h);
                z[..DENSE_DIM].copy_from_slice(&x[..DENSE_DIM]);
                z[DENSE_DIM..].copy_from_slice(&h);
                gemv_f32_add_bias(&w_hd, 12, latent_dim, &z, &b_hd, &mut logits);
                black_box(logits[0]);
            }
            let ns1 = t1.elapsed().as_nanos() as f64 / iters as f64;
            if tr_i > 0 {
                t1_trials.push(ns1);
            }
        }
        t0_trials.sort_by(|a, b| a.total_cmp(b));
        t1_trials.sort_by(|a, b| a.total_cmp(b));
        let tier0_ns = t0_trials[2];
        let tier1_ns = t1_trials[2];

        // Exact Wide+Deep (NO wide_w!) on AG News (shuffled momentum SGD, single-pass encoder)
        let (ag_acc, ag_ece, _ag_e2e_ns) =
            train_eval_exact_widedeep_ag(ag_train, ag_tr_idx, ag_va_idx, ag_test, dim, h_dim);

        // Exact Wide+Deep (NO wide_w!) on CSIC 2010 (single-pass encoder & stratified test split)
        let (csic_acc, csic_f1, csic_auc, _) = if !csic_te_idx.is_empty() {
            let (a, f1, auc, _model) = train_eval_exact_widedeep_csic(
                csic_reqs,
                &all_csic_views,
                csic_tr_idx,
                csic_te_idx,
                dim,
                h_dim,
                30_000,
                10,
            );
            (a, f1, auc, 0.0)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        println!(
            "  D={:4} | T0_act={:5.1}K ({:6.1}ns) | T1_act={:5.1}K ({:7.1}ns) | AG Acc={:5.2}% ECE={:.4} | CSIC Acc={:5.2}% F1={:5.2}% AUC={:.4}",
            dim, t0_active_kib, tier0_ns, t1_active_kib, tier1_ns,
            ag_acc * 100.0, ag_ece, csic_acc * 100.0, csic_f1 * 100.0, csic_auc
        );
        writeln!(
            f,
            "{dim},{t0_active_kib:.2},{t1_active_kib:.2},{combined_kib:.2},{tier0_ns:.2},{tier1_ns:.2},{ag_acc:.4},{ag_ece:.5},{csic_acc:.4},{csic_f1:.4},{csic_auc:.4}"
        )
        .unwrap();
    }

    // Same-hardware direct baselines: D=4096 hashed linear classifier (matched momentum SGD + cosine LR)
    // AND actual measured E2E D=4096 Wide+Deep text latency!
    run_same_hardware_baselines(
        ag_train,
        ag_tr_idx,
        ag_test,
        csic_reqs,
        &all_csic_views,
        csic_tr_idx,
        csic_te_idx,
        out_dir,
    );

    // Real 2-stage end-to-end cascade: train D=1024 Tier-2 on the SAME full 67,945 CSIC training split
    // and actually time the live 2-stage cascade over pre-borrowed RequestViews!
    if let Some(d128_eng) = csic_d128_tier1 {
        let (_a, _f1, _auc, d1024_model) = train_eval_exact_widedeep_csic(
            csic_reqs,
            &all_csic_views,
            csic_tr_idx,
            csic_te_idx,
            1024,
            32,
            csic_tr_idx.len(),
            16,
        );
        run_real_two_stage_cascade(csic_reqs, &all_csic_views, csic_te_idx, d128_eng, &d1024_model, out_dir);
    }
}

struct VarWideDeepBinary {
    dim: usize,
    h_dim: usize,
    tw: Vec<f32>,
    tb: Vec<f32>,
    hw: Vec<f32>,
    hb: f32,
}

/// Exact single-pass encoder matching `src/features.rs::encode_text` with zero double-encoding.
#[inline]
fn encode_text_exact_var_dim(text: &str, dim: usize, out: &mut [f32]) {
    encode_text_into_slice(text, &mut out[..dim]);
}

/// Exact single-pass HTTP encoder matching `src/features.rs::encode_request` with zero double-encoding
/// and zero per-request heap allocations.
#[inline]
fn encode_csic_exact_var_dim(rv: &RequestView<'_>, dim: usize, out: &mut [f32]) {
    encode_request_into_slice(rv, &mut out[..dim]);
}

/// Exact Wide+Deep (`z = [x_dense; h]`, NO `wide_w`) with shuffled momentum SGD on AG News.
fn train_eval_exact_widedeep_ag(
    train: &[TextItem],
    tr_idx: &[usize],
    va_idx: &[usize],
    test: &[TextItem],
    dim: usize,
    h_dim: usize,
) -> (f64, f64, f64) {
    let k = 4usize;
    let latent_dim = DENSE_DIM + h_dim;
    let mut rng = Rng::new(0xA612_0000 ^ dim as u64);
    let t_scale = (2.0 / dim as f32).sqrt() * 0.5;
    let h_scale = (1.0 / latent_dim as f32).sqrt() * 0.5;

    let mut tw: Vec<f32> = (0..h_dim * dim).map(|_| rng.next_signed() * t_scale).collect();
    let mut tb = vec![0.0f32; h_dim];
    let mut hw: Vec<f32> = (0..k * latent_dim).map(|_| rng.next_signed() * h_scale).collect();
    let mut hb = vec![0.0f32; k];
    let mut v_tw = vec![0.0f32; tw.len()];
    let mut v_tb = vec![0.0f32; tb.len()];
    let mut v_hw = vec![0.0f32; hw.len()];
    let mut v_hb = vec![0.0f32; hb.len()];

    let mut x = vec![0.0f32; dim];
    let mut pre_h = vec![0.0f32; h_dim];
    let mut latent = vec![0.0f32; latent_dim];
    let mut logits = [0.0f32; 4];
    let mut probs = [0.0f32; 4];
    let mut d_h = vec![0.0f32; h_dim];
    let mut order = tr_idx.to_vec();

    let epochs = 8usize;
    let momentum = 0.85f32;
    for ep in 0..epochs {
        let progress = ep as f32 / epochs as f32;
        let lr = 0.025 * (0.1 + 0.9 * 0.5 * (1.0 + (core::f32::consts::PI * progress).cos()));
        shuffle_usize(&mut order, &mut rng);
        for &i in &order {
            let item = &train[i];
            encode_text_exact_var_dim(&item.text, dim, &mut x);
            gemv_f32_add_bias(&tw, h_dim, dim, &x, &tb, &mut pre_h);
            latent[..DENSE_DIM].copy_from_slice(&x[..DENSE_DIM]);
            for h in 0..h_dim {
                latent[DENSE_DIM + h] = hard_swish(pre_h[h]);
            }
            gemv_f32_add_bias(&hw, k, latent_dim, &latent, &hb, &mut logits);
            softmax_temp(&logits, 1.0, &mut probs);

            d_h.fill(0.0);
            for c in 0..k {
                let g = probs[c] - if c == item.label { 1.0 } else { 0.0 };
                v_hb[c] = momentum * v_hb[c] + g;
                hb[c] -= lr * v_hb[c];
                let hoff = c * latent_dim;
                for j in 0..h_dim {
                    d_h[j] += g * hw[hoff + DENSE_DIM + j];
                }
                for j in 0..latent_dim {
                    let grad = g * latent[j] + 1e-4 * hw[hoff + j];
                    v_hw[hoff + j] = momentum * v_hw[hoff + j] + grad;
                    hw[hoff + j] -= lr * v_hw[hoff + j];
                }
            }
            for h in 0..h_dim {
                let gh = d_h[h] * hard_swish_grad(pre_h[h]);
                v_tb[h] = momentum * v_tb[h] + gh;
                tb[h] -= lr * v_tb[h];
                let toff = h * dim;
                for j in 0..dim {
                    let grad = gh * x[j] + 1e-4 * tw[toff + j];
                    v_tw[toff + j] = momentum * v_tw[toff + j] + grad;
                    tw[toff + j] -= lr * v_tw[toff + j];
                }
            }
        }
    }

    let eval_slice = |items: &[TextItem], indices: Option<&[usize]>| -> Vec<([f32; 4], usize)> {
        let mut x = vec![0.0f32; dim];
        let mut pre_h = vec![0.0f32; h_dim];
        let mut latent = vec![0.0f32; latent_dim];
        let mut out = Vec::new();
        let run_one = |it: &TextItem, x: &mut [f32], pre_h: &mut [f32], latent: &mut [f32]| {
            encode_text_exact_var_dim(&it.text, dim, x);
            gemv_f32_add_bias(&tw, h_dim, dim, x, &tb, pre_h);
            latent[..DENSE_DIM].copy_from_slice(&x[..DENSE_DIM]);
            for h in 0..h_dim {
                latent[DENSE_DIM + h] = hard_swish(pre_h[h]);
            }
            let mut l = [0.0f32; 4];
            gemv_f32_add_bias(&hw, k, latent_dim, latent, &hb, &mut l);
            (l, it.label)
        };
        if let Some(idxs) = indices {
            for &i in idxs {
                out.push(run_one(&items[i], &mut x, &mut pre_h, &mut latent));
            }
        } else {
            for it in items {
                out.push(run_one(it, &mut x, &mut pre_h, &mut latent));
            }
        }
        out
    };

    let val_l = eval_slice(train, Some(va_idx));
    let mut best_t = 1.0f32;
    let mut best_nll = f32::INFINITY;
    for step in 0..=30 {
        let t = 0.35 + (step as f32) * 0.08;
        let (_, _, nll) = score_4class_logits(&val_l, t);
        if nll < best_nll {
            best_nll = nll;
            best_t = t;
        }
    }

    // Measure actual E2E AG News text latency at this dim
    let mut tx = vec![0.0f32; dim];
    let mut tpre = vec![0.0f32; h_dim];
    let mut tlat = vec![0.0f32; latent_dim];
    let mut tlog = [0.0f32; 4];
    let mut tprob = [0.0f32; 4];
    let t_start = Instant::now();
    for it in test.iter().take(2000) {
        encode_text_exact_var_dim(black_box(&it.text), dim, &mut tx);
        gemv_f32_add_bias(&tw, h_dim, dim, &tx, &tb, &mut tpre);
        tlat[..DENSE_DIM].copy_from_slice(&tx[..DENSE_DIM]);
        for h in 0..h_dim {
            tlat[DENSE_DIM + h] = hard_swish(tpre[h]);
        }
        gemv_f32_add_bias(&hw, k, latent_dim, &tlat, &hb, &mut tlog);
        softmax_temp(&tlog, best_t, &mut tprob);
        black_box(tprob[0]);
    }
    let e2e_ns = t_start.elapsed().as_nanos() as f64 / 2000.0;

    let test_l = eval_slice(test, None);
    let (acc, ece, _) = score_4class_logits(&test_l, best_t);
    (acc as f64, ece as f64, e2e_ns)
}

/// Exact Wide+Deep (`z = [x_dense; h]`, NO `wide_w`) on CSIC 2010 using single-pass encoder & stratified test split.
fn train_eval_exact_widedeep_csic(
    reqs: &[OwnedHttpReq],
    views: &[RequestView<'_>],
    train_idx: &[usize],
    test_idx: &[usize],
    dim: usize,
    h_dim: usize,
    max_train: usize,
    epochs: usize,
) -> (f64, f64, f64, VarWideDeepBinary) {
    let latent_dim = DENSE_DIM + h_dim;
    let mut rng = Rng::new(0xC51C_D100 ^ dim as u64);
    let t_scale = (2.0 / dim as f32).sqrt() * 0.5;
    let h_scale = (1.0 / latent_dim as f32).sqrt() * 0.5;

    let mut tw: Vec<f32> = (0..h_dim * dim).map(|_| rng.next_signed() * t_scale).collect();
    let mut tb = vec![0.0f32; h_dim];
    let mut hw: Vec<f32> = (0..latent_dim).map(|_| rng.next_signed() * h_scale).collect();
    let mut hb = 0.0f32;
    let mut v_tw = vec![0.0f32; tw.len()];
    let mut v_tb = vec![0.0f32; tb.len()];
    let mut v_hw = vec![0.0f32; hw.len()];
    let mut v_hb = 0.0f32;

    let tr_use = &train_idx[..train_idx.len().min(max_train)];
    let mut order: Vec<usize> = (0..tr_use.len()).collect();
    let mut x = vec![0.0f32; dim];
    let mut pre_h = vec![0.0f32; h_dim];
    let mut latent = vec![0.0f32; latent_dim];
    let mut d_h = vec![0.0f32; h_dim];

    let momentum = 0.85f32;
    for ep in 0..epochs {
        let progress = ep as f32 / epochs as f32;
        let lr = 0.025 * (0.1 + 0.9 * 0.5 * (1.0 + (core::f32::consts::PI * progress).cos()));
        shuffle_usize(&mut order, &mut rng);
        for &oi in &order {
            let idx = tr_use[oi];
            let r = &reqs[idx];
            encode_csic_exact_var_dim(&views[idx], dim, &mut x);
            gemv_f32_add_bias(&tw, h_dim, dim, &x, &tb, &mut pre_h);
            latent[..DENSE_DIM].copy_from_slice(&x[..DENSE_DIM]);
            for h in 0..h_dim {
                latent[DENSE_DIM + h] = hard_swish(pre_h[h]);
            }
            let logit = dot_f32(&hw, &latent) + hb;
            let p = exact_sigmoid(logit);
            let y = if r.is_anomalous { 1.0 } else { 0.0 };
            let g = p - y;

            // Compute trunk gradients BEFORE updating hw (exact backprop ordering)
            for h in 0..h_dim {
                d_h[h] = g * hw[DENSE_DIM + h] * hard_swish_grad(pre_h[h]);
            }

            v_hb = momentum * v_hb + g;
            hb -= lr * v_hb;
            for j in 0..latent_dim {
                let grad = g * latent[j] + 2e-4 * hw[j];
                v_hw[j] = momentum * v_hw[j] + grad;
                hw[j] -= lr * v_hw[j];
            }
            for h in 0..h_dim {
                let gh = d_h[h];
                v_tb[h] = momentum * v_tb[h] + gh;
                tb[h] -= lr * v_tb[h];
                let off = h * dim;
                for j in 0..dim {
                    let grad = gh * x[j] + 2e-4 * tw[off + j];
                    v_tw[off + j] = momentum * v_tw[off + j] + grad;
                    tw[off + j] -= lr * v_tw[off + j];
                }
            }
        }
    }

    // Evaluate on FULL stratified test set
    let mut scores = Vec::with_capacity(test_idx.len());
    let (mut tp, mut fp, mut fn_, mut tn) = (0usize, 0usize, 0usize, 0usize);
    for &idx in test_idx {
        let r = &reqs[idx];
        encode_csic_exact_var_dim(&views[idx], dim, &mut x);
        gemv_f32_add_bias(&tw, h_dim, dim, &x, &tb, &mut pre_h);
        latent[..DENSE_DIM].copy_from_slice(&x[..DENSE_DIM]);
        for h in 0..h_dim {
            latent[DENSE_DIM + h] = hard_swish(pre_h[h]);
        }
        let p = fast_sigmoid(dot_f32(&hw, &latent) + hb);
        scores.push((p, r.is_anomalous));
        match (p >= 0.5, r.is_anomalous) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_ += 1,
            (false, false) => tn += 1,
        }
    }
    let acc = (tp + tn) as f64 / test_idx.len().max(1) as f64;
    let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let rec = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
    let f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
    let auc = compute_roc_auc_tie_aware(&mut scores);
    (
        acc,
        f1,
        auc,
        VarWideDeepBinary {
            dim,
            h_dim,
            tw,
            tb,
            hw,
            hb,
        },
    )
}

/// Direct same-hardware baselines: D=4096 hashed linear classifier (matched momentum SGD + cosine LR)
/// on AG News & CSIC, plus actual measured E2E D=4096 Wide+Deep AG News text latency.
fn run_same_hardware_baselines(
    ag_train: &[TextItem],
    ag_tr_idx: &[usize],
    ag_test: &[TextItem],
    csic_reqs: &[OwnedHttpReq],
    csic_views: &[RequestView<'_>],
    csic_tr_idx: &[usize],
    csic_te_idx: &[usize],
    out_dir: &str,
) {
    println!("\n--- [Exp 6b] Same-Hardware Direct Baselines (D=4096 Linear Hashed vs Wide+Deep, Matched Optimizer) ---");
    let dim = 4096usize;
    let momentum = 0.85f32;
    let mut rng = Rng::new(0xBA5E_4096);

    // 1. D=4096 Hashed Linear Softmax on AG News (same 60k train -> 7.6k test, matched momentum SGD + cosine LR)
    let mut w_ag = vec![0.0f32; 4 * dim];
    let mut b_ag = [0.0f32; 4];
    let mut v_wag = vec![0.0f32; 4 * dim];
    let mut v_bag = [0.0f32; 4];
    let mut x = vec![0.0f32; dim];
    let mut logits = [0.0f32; 4];
    let mut probs = [0.0f32; 4];
    let mut order = ag_tr_idx.to_vec();
    for ep in 0..8 {
        let progress = ep as f32 / 8.0;
        let lr = 0.025 * (0.1 + 0.9 * 0.5 * (1.0 + (core::f32::consts::PI * progress).cos()));
        shuffle_usize(&mut order, &mut rng);
        for &i in &order {
            let it = &ag_train[i];
            encode_text_exact_var_dim(&it.text, dim, &mut x);
            gemv_f32_add_bias(&w_ag, 4, dim, &x, &b_ag, &mut logits);
            softmax_temp(&logits, 1.0, &mut probs);
            for c in 0..4 {
                let g = probs[c] - if c == it.label { 1.0 } else { 0.0 };
                v_bag[c] = momentum * v_bag[c] + g;
                b_ag[c] -= lr * v_bag[c];
                let off = c * dim;
                for j in 0..dim {
                    let grad = g * x[j] + 1e-4 * w_ag[off + j];
                    v_wag[off + j] = momentum * v_wag[off + j] + grad;
                    w_ag[off + j] -= lr * v_wag[off + j];
                }
            }
        }
    }
    let mut ok = 0usize;
    let t_ag = Instant::now();
    for it in ag_test {
        encode_text_exact_var_dim(black_box(&it.text), dim, &mut x);
        gemv_f32_add_bias(&w_ag, 4, dim, &x, &b_ag, &mut logits);
        let mut bi = 0;
        let mut best = f32::NEG_INFINITY;
        for c in 0..4 {
            if logits[c] > best {
                best = logits[c];
                bi = c;
            }
        }
        if bi == it.label {
            ok += 1;
        }
    }
    let ag_lin_ns = t_ag.elapsed().as_nanos() as f64 / ag_test.len() as f64;
    let ag_lin_acc = ok as f64 / ag_test.len() as f64;
    let ag_lin_kib = ((4 * dim + 4) * 4) as f64 / 1024.0;

    // Measure actual D=4096 Wide+Deep E2E AG News text latency (single-pass encode + 32x4096 + 4x64)
    let w_tr = vec![0.01f32; 32 * dim];
    let b_tr = vec![0.0f32; 32];
    let w_hd = vec![0.01f32; 4 * 64];
    let b_hd = vec![0.0f32; 4];
    let mut h = [0.0f32; 32];
    let mut z = [0.0f32; 64];
    let t_wd = Instant::now();
    for it in ag_test {
        encode_text_exact_var_dim(black_box(&it.text), dim, &mut x);
        gemv_f32_hard_swish(&w_tr, 32, dim, &x, &b_tr, &mut h);
        z[..DENSE_DIM].copy_from_slice(&x[..DENSE_DIM]);
        z[DENSE_DIM..].copy_from_slice(&h);
        gemv_f32_add_bias(&w_hd, 4, 64, &z, &b_hd, &mut logits);
        softmax_temp(&logits, 1.0, &mut probs);
        black_box(probs[0]);
    }
    let ag_wd4096_ns = t_wd.elapsed().as_nanos() as f64 / ag_test.len() as f64;

    // 2. D=4096 Hashed Linear Logistic Regression on CSIC 2010 (matched 30k train, 10 ep, momentum SGD + cosine LR)
    let mut w_cs = vec![0.0f32; dim];
    let mut v_wcs = vec![0.0f32; dim];
    let mut b_cs = 0.0f32;
    let mut v_bcs = 0.0f32;
    let tr_use = &csic_tr_idx[..csic_tr_idx.len().min(30_000)];
    let mut c_ord: Vec<usize> = (0..tr_use.len()).collect();
    for ep in 0..10 {
        let progress = ep as f32 / 10.0;
        let lr = 0.025 * (0.1 + 0.9 * 0.5 * (1.0 + (core::f32::consts::PI * progress).cos()));
        shuffle_usize(&mut c_ord, &mut rng);
        for &oi in &c_ord {
            let idx = tr_use[oi];
            let r = &csic_reqs[idx];
            encode_csic_exact_var_dim(&csic_views[idx], dim, &mut x);
            let p = exact_sigmoid(dot_f32(&w_cs, &x) + b_cs);
            let y = if r.is_anomalous { 1.0 } else { 0.0 };
            let g = p - y;
            v_bcs = momentum * v_bcs + g;
            b_cs -= lr * v_bcs;
            for j in 0..dim {
                let grad = g * x[j] + 2e-4 * w_cs[j];
                v_wcs[j] = momentum * v_wcs[j] + grad;
                w_cs[j] -= lr * v_wcs[j];
            }
        }
    }
    let (mut tp, mut fp, mut fn_, mut tn) = (0usize, 0usize, 0usize, 0usize);
    let t_cs = Instant::now();
    for &idx in csic_te_idx {
        let r = &csic_reqs[idx];
        encode_csic_exact_var_dim(&csic_views[idx], dim, &mut x);
        let pred = fast_sigmoid(dot_f32(&w_cs, &x) + b_cs) >= 0.5;
        match (pred, r.is_anomalous) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_ += 1,
            (false, false) => tn += 1,
        }
    }
    let cs_lin_ns = t_cs.elapsed().as_nanos() as f64 / csic_te_idx.len().max(1) as f64;
    let cs_lin_acc = (tp + tn) as f64 / csic_te_idx.len().max(1) as f64;
    let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let rec = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
    let cs_lin_f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
    let cs_lin_kib = ((dim + 1) * 4) as f64 / 1024.0;

    println!(
        "  D=4096 Linear Hashed AG News   : Acc={:.2}% | E2E={:.1} us | {:.1} KiB",
        ag_lin_acc * 100.0, ag_lin_ns / 1000.0, ag_lin_kib
    );
    println!(
        "  D=4096 Wide+Deep E2E AG News   : E2E={:.1} us | {:.1} KiB (1-head/4-logit)",
        ag_wd4096_ns / 1000.0,
        ((32 * dim + 32 + 4 * 64 + 4) * 4) as f64 / 1024.0
    );
    println!(
        "  D=4096 Linear Hashed CSIC 2010 : Acc={:.2}% F1={:.2}% | E2E={:.1} us | {:.1} KiB",
        cs_lin_acc * 100.0, cs_lin_f1 * 100.0, cs_lin_ns / 1000.0, cs_lin_kib
    );

    let mut f = File::create(format!("{out_dir}/same_hw_baselines.csv")).unwrap();
    writeln!(f, "baseline,dataset,acc,f1,e2e_us,weight_kib").unwrap();
    writeln!(f, "linear_hashed_d4096,ag_news,{ag_lin_acc:.4},,{:.2},{ag_lin_kib:.2}", ag_lin_ns / 1000.0).unwrap();
    writeln!(
        f,
        "widedeep_d4096_e2e,ag_news,,,{:.2},{:.2}",
        ag_wd4096_ns / 1000.0,
        ((32 * dim + 32 + 4 * 64 + 4) * 4) as f64 / 1024.0
    ).unwrap();
    writeln!(f, "linear_hashed_d4096,csic2010,{cs_lin_acc:.4},{cs_lin_f1:.4},{:.2},{cs_lin_kib:.2}", cs_lin_ns / 1000.0).unwrap();
}

/// Real live-timed two-stage local end-to-end cascade: D=128 Tier-1 escalating low-confidence
/// requests to a full-split local D=1024 Tier-2 Wide+Deep model (measured E2E loop, zero hardcoded latencies).
fn run_real_two_stage_cascade(
    reqs: &[OwnedHttpReq],
    views: &[RequestView<'_>],
    test_idx: &[usize],
    d128_tier1: &ReflexEngine,
    d1024: &VarWideDeepBinary,
    out_dir: &str,
) {
    println!("\n--- [Exp 6c] Live-Timed End-to-End 2-Stage Cascade (D=128 Tier-1 -> Full-Split Local D=1024 Tier-2) ---");
    let mut sc = EvalScratch::default();
    let mut out = DecisionFrame::default();
    let mut x1024 = vec![0.0f32; d1024.dim];
    let mut h1024 = vec![0.0f32; d1024.h_dim];
    let mut z1024 = vec![0.0f32; DENSE_DIM + d1024.h_dim];

    let mut f = File::create(format!("{out_dir}/two_stage_cascade.csv")).unwrap();
    writeln!(f, "tau_esc,escalated_pct,combined_acc,combined_f1,combined_mean_us").unwrap();

    for &tau in &[0.0f32, 0.30, 0.50, 0.65, 0.75, 0.85, 0.92, 1.01] {
        let mut esc = 0usize;
        let (mut tp, mut fp, mut fn_, mut tn) = (0usize, 0usize, 0usize, 0usize);
        let t_start = Instant::now();
        for &idx in test_idx {
            let rv = &views[idx];
            let truth = reqs[idx].is_anomalous;
            let pred = if tau > 1.0 {
                // Pure D=1024 Tier-2 baseline (no Tier-1 stage)
                esc += 1;
                encode_csic_exact_var_dim(black_box(rv), d1024.dim, &mut x1024);
                gemv_f32_hard_swish(&d1024.tw, d1024.h_dim, d1024.dim, &x1024, &d1024.tb, &mut h1024);
                z1024[..DENSE_DIM].copy_from_slice(&x1024[..DENSE_DIM]);
                z1024[DENSE_DIM..].copy_from_slice(&h1024);
                fast_sigmoid(dot_f32(&d1024.hw, &z1024) + d1024.hb) >= 0.5
            } else {
                d128_tier1.classify_into(black_box(rv), &mut sc, &mut out);
                if out.min_confidence < tau {
                    esc += 1;
                    encode_csic_exact_var_dim(black_box(rv), d1024.dim, &mut x1024);
                    gemv_f32_hard_swish(&d1024.tw, d1024.h_dim, d1024.dim, &x1024, &d1024.tb, &mut h1024);
                    z1024[..DENSE_DIM].copy_from_slice(&x1024[..DENSE_DIM]);
                    z1024[DENSE_DIM..].copy_from_slice(&h1024);
                    fast_sigmoid(dot_f32(&d1024.hw, &z1024) + d1024.hb) >= 0.5
                } else {
                    out.heads[0].as_noul().unwrap().triggered()
                }
            };
            match (pred, truth) {
                (true, true) => tp += 1,
                (true, false) => fp += 1,
                (false, true) => fn_ += 1,
                (false, false) => tn += 1,
            }
        }
        let comb_us = t_start.elapsed().as_nanos() as f64 / (test_idx.len().max(1) as f64 * 1000.0);
        let esc_frac = esc as f64 / test_idx.len().max(1) as f64;
        let acc = (tp + tn) as f64 / test_idx.len().max(1) as f64;
        let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
        let rec = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
        let f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
        println!(
            "  tau_esc={:.2} -> esc={:5.1}% | combined Acc={:.2}% F1={:.2}% | live mean={:.2} us",
            tau, esc_frac * 100.0, acc * 100.0, f1 * 100.0, comb_us
        );
        writeln!(f, "{tau:.2},{:.4},{:.4},{:.4},{:.2}", esc_frac, acc, f1, comb_us).unwrap();
    }
}

fn score_4class_logits(items: &[([f32; 4], usize)], temp: f32) -> (f32, f32, f32) {
    let mut bin_c = [0u32; 10];
    let mut bin_conf = [0.0f32; 10];
    let mut bin_acc = [0.0f32; 10];
    let mut ok = 0u32;
    let mut nll = 0.0f32;
    let mut probs = [0.0f32; 4];
    for &(l, y) in items {
        softmax_temp(&l, temp, &mut probs);
        let mut bi = 0;
        let mut bp = -1.0f32;
        for i in 0..4 {
            if probs[i] > bp {
                bp = probs[i];
                bi = i;
            }
        }
        let hit = bi == y;
        if hit {
            ok += 1;
        }
        nll -= (probs[y] + 1e-6).ln();
        let b = ((bp * 10.0) as usize).min(9);
        bin_c[b] += 1;
        bin_conf[b] += bp;
        bin_acc[b] += if hit { 1.0 } else { 0.0 };
    }
    let n = items.len().max(1) as f32;
    let mut ece = 0.0f32;
    for b in 0..10 {
        if bin_c[b] > 0 {
            ece += (bin_c[b] as f32 / n) * ((bin_conf[b] - bin_acc[b]).abs() / bin_c[b] as f32);
        }
    }
    (ok as f32 / n, ece, nll / n)
}

// ============================================================================
// 7. SST-5 5-Seed Ordinal vs One-Hot Ablation (mean +/- std + exact .kref bytes)
// ============================================================================

fn load_sst5(data_dir: &str) -> (Vec<TextItem>, Vec<TextItem>, Vec<TextItem>) {
    let tr = Path::new(data_dir).join("sst5_train.jsonl");
    let va = Path::new(data_dir).join("sst5_val.jsonl");
    let te = Path::new(data_dir).join("sst5_test.jsonl");
    if !tr.exists() || !te.exists() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    (parse_sst_jsonl(&tr), parse_sst_jsonl(&va), parse_sst_jsonl(&te))
}

fn parse_sst_jsonl(path: &Path) -> Vec<TextItem> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let Some(t_pos) = line.find("\"text\": \"") else { continue };
        let after_t = &line[t_pos + 9..];
        let Some(end_t) = after_t.find("\", \"label\": ") else { continue };
        let text = after_t[..end_t].replace("\\\"", "\"");
        let after_l = &after_t[end_t + 12..];
        let digit = after_l.bytes().next().unwrap_or(b'9');
        if (b'0'..=b'4').contains(&digit) {
            out.push(TextItem {
                text,
                label: (digit - b'0') as usize,
            });
        }
    }
    out
}

fn run_sst5_eval(train: &[TextItem], val: &[TextItem], test: &[TextItem], out_dir: &str) {
    println!(
        "\n--- [Exp 7] SST-5 5-Seed Ordinal Rubric Ablation (train={}, val={}, test={}) ---",
        train.len(), val.len(), test.len()
    );

    let make_samples = |items: &[TextItem], is_score: bool| -> Vec<TrainingSample> {
        items
            .iter()
            .map(|it| {
                let target = if is_score {
                    HeadTarget::Score(it.label)
                } else {
                    HeadTarget::Choice(it.label)
                };
                TrainingSample::from_text(&it.text, vec![target])
            })
            .collect()
    };

    let s_tr = make_samples(train, true);
    let s_va = make_samples(val, true);
    let s_te = make_samples(test, true);
    let c_tr = make_samples(train, false);
    let c_va = make_samples(val, false);

    let seeds = [0x5575_0001u64, 0x5575_0002, 0x5575_0003, 0x5575_0004, 0x5575_0005];
    let mut score_runs = Vec::new();
    let mut choice_runs = Vec::new();
    let mut score_bytes = 0usize;
    let mut choice_bytes = 0usize;

    for &seed in &seeds {
        let cfg = TrainConfig {
            hidden_dim: 32,
            epochs: 25,
            learning_rate: 0.025,
            l2_decay: 3e-4,
            seed,
            enable_tier0: false,
            tier0_exit_confidence: 0.95,
            escalation_threshold: 0.40,
        };
        let score_schema = Schema::builder("sst5-score")
            .score("sentiment", &["vneg", "neg", "neu", "pos", "vpos"])
            .build()
            .unwrap();
        let (se, _) = train_reflex(score_schema, &s_tr, &s_va, &cfg).unwrap();
        score_bytes = se.to_kref_bytes(WeightEncoding::Float32).len();
        score_runs.push(eval_ordinal(&se, &s_te, true));

        let choice_schema = Schema::builder("sst5-choice")
            .choice("sentiment", &["vneg", "neg", "neu", "pos", "vpos"])
            .build()
            .unwrap();
        let (ce, _) = train_reflex(choice_schema, &c_tr, &c_va, &cfg).unwrap();
        choice_bytes = ce.to_kref_bytes(WeightEncoding::Float32).len();
        choice_runs.push(eval_ordinal(&ce, &s_te, false));
    }

    let stats = |runs: &[(f64, f64, f64, f64, f64)], col: fn(&(f64, f64, f64, f64, f64)) -> f64| -> (f64, f64) {
        let n = runs.len() as f64;
        let mean = runs.iter().map(col).sum::<f64>() / n;
        let var = runs.iter().map(|r| (col(r) - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
        (mean, var.sqrt())
    };

    let (sm_mae, ss_mae) = stats(&score_runs, |r| r.0);
    let (sm_rmse, ss_rmse) = stats(&score_runs, |r| r.1);
    let (sm_ex, ss_ex) = stats(&score_runs, |r| r.2);
    let (sm_w1, ss_w1) = stats(&score_runs, |r| r.3);
    let (sm_ece, ss_ece) = stats(&score_runs, |r| r.4);

    let (cm_mae, cs_mae) = stats(&choice_runs, |r| r.0);
    let (cm_rmse, cs_rmse) = stats(&choice_runs, |r| r.1);
    let (cm_ex, cs_ex) = stats(&choice_runs, |r| r.2);
    let (cm_w1, cs_w1) = stats(&choice_runs, |r| r.3);
    let (cm_ece, cs_ece) = stats(&choice_runs, |r| r.4);

    println!(
        "  [Score<5> Ordinal ({} B / {:.2} KiB)] MAE={:.4}+/-{:.4} RMSE={:.4}+/-{:.4} Exact={:.2}+/-{:.2}% W1={:.2}+/-{:.2}% ECE={:.4}+/-{:.4}",
        score_bytes, score_bytes as f64 / 1024.0,
        sm_mae, ss_mae, sm_rmse, ss_rmse, sm_ex * 100.0, ss_ex * 100.0, sm_w1 * 100.0, ss_w1 * 100.0, sm_ece, ss_ece
    );
    println!(
        "  [Choice<5> OneHot ({} B / {:.2} KiB)] MAE={:.4}+/-{:.4} RMSE={:.4}+/-{:.4} Exact={:.2}+/-{:.2}% W1={:.2}+/-{:.2}% ECE={:.4}+/-{:.4}",
        choice_bytes, choice_bytes as f64 / 1024.0,
        cm_mae, cs_mae, cm_rmse, cs_rmse, cm_ex * 100.0, cs_ex * 100.0, cm_w1 * 100.0, cs_w1 * 100.0, cm_ece, cs_ece
    );

    let mut f = File::create(format!("{out_dir}/sst5_ordinal_ablation.csv")).unwrap();
    writeln!(f, "head_type,bytes,kib,mae_mean,mae_std,rmse_mean,rmse_std,exact_mean,exact_std,within1_mean,within1_std,ece_mean,ece_std").unwrap();
    writeln!(
        f,
        "ordinal_score,{score_bytes},{:.2},{sm_mae:.4},{ss_mae:.4},{sm_rmse:.4},{ss_rmse:.4},{sm_ex:.4},{ss_ex:.4},{sm_w1:.4},{ss_w1:.4},{sm_ece:.5},{ss_ece:.5}",
        score_bytes as f64 / 1024.0
    ).unwrap();
    writeln!(
        f,
        "onehot_choice,{choice_bytes},{:.2},{cm_mae:.4},{cs_mae:.4},{cm_rmse:.4},{cs_rmse:.4},{cm_ex:.4},{cs_ex:.4},{cm_w1:.4},{cs_w1:.4},{cm_ece:.5},{cs_ece:.5}",
        choice_bytes as f64 / 1024.0
    ).unwrap();
}

fn eval_ordinal(
    engine: &ReflexEngine,
    samples: &[TrainingSample],
    is_score: bool,
) -> (f64, f64, f64, f64, f64) {
    let mut scratch = EvalScratch::default();
    let mut out = DecisionFrame::default();
    let (mut abs_err, mut sq_err) = (0.0f64, 0.0f64);
    let (mut exact, mut adj1) = (0usize, 0usize);
    let mut bin_c = [0u32; 10];
    let mut bin_conf = [0.0f64; 10];
    let mut bin_acc = [0.0f64; 10];

    for s in samples {
        let truth = match s.targets[0] {
            HeadTarget::Score(lv) | HeadTarget::Choice(lv) => lv,
            _ => continue,
        };
        engine.classify_frame_into(&s.signal, &mut scratch, &mut out);
        let (expected, pred_lv, top_p) = if is_score {
            let sc = out.heads[0].into_score::<5>().unwrap();
            (sc.expected as f64, sc.level, sc.probs[sc.level] as f64)
        } else {
            let probs = out.heads[0].choice_probs().unwrap();
            let lv = out.heads[0].choice_index().unwrap();
            let exp: f64 = probs.iter().enumerate().map(|(i, &p)| i as f64 * p as f64).sum();
            (exp, lv, probs[lv] as f64)
        };
        let diff = (expected - truth as f64).abs();
        abs_err += diff;
        sq_err += diff * diff;
        if pred_lv == truth {
            exact += 1;
        }
        if pred_lv.abs_diff(truth) <= 1 {
            adj1 += 1;
        }
        let b = ((top_p * 10.0) as usize).min(9);
        bin_c[b] += 1;
        bin_conf[b] += top_p;
        bin_acc[b] += if pred_lv == truth { 1.0 } else { 0.0 };
    }
    let n = samples.len().max(1) as f64;
    let mut ece = 0.0f64;
    for b in 0..10 {
        if bin_c[b] > 0 {
            ece += (bin_c[b] as f64 / n) * ((bin_conf[b] - bin_acc[b]).abs() / bin_c[b] as f64);
        }
    }
    (abs_err / n, (sq_err / n).sqrt(), exact as f64 / n, adj1 as f64 / n, ece)
}

// ============================================================================
// Metric & Timing Helpers
// ============================================================================

struct BinaryMetrics {
    acc: f64,
    prec: f64,
    rec: f64,
    f1: f64,
    auc: f64,
    ece: f64,
    brier: f64,
    nll: f64,
}

/// Tie-aware Mann-Whitney U ROC-AUC (assigns exact average mid-ranks to tied scores).
fn compute_roc_auc_tie_aware(scores: &mut [(f32, bool)]) -> f64 {
    scores.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = scores.len();
    let mut pos_rank_sum = 0.0f64;
    let mut n_pos = 0u64;
    let mut n_neg = 0u64;

    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && scores[j].0 == scores[i].0 {
            j += 1;
        }
        // Average 1-based rank for tie group [i..j)
        let avg_rank = ((i + 1) + j) as f64 * 0.5;
        for item in &scores[i..j] {
            if item.1 {
                pos_rank_sum += avg_rank;
                n_pos += 1;
            } else {
                n_neg += 1;
            }
        }
        i = j;
    }

    if n_pos > 0 && n_neg > 0 {
        (pos_rank_sum - (n_pos * (n_pos + 1)) as f64 * 0.5) / (n_pos * n_neg) as f64
    } else {
        0.5
    }
}

fn eval_binary_noul(engine: &ReflexEngine, samples: &[TrainingSample]) -> BinaryMetrics {
    let mut scratch = EvalScratch::default();
    let mut out = DecisionFrame::default();
    let (mut tp, mut fp, mut fn_, mut tn) = (0usize, 0usize, 0usize, 0usize);
    let (mut brier, mut nll) = (0.0f64, 0.0f64);
    let mut bin_c = [0u32; 10];
    let mut bin_conf = [0.0f64; 10];
    let mut bin_acc = [0.0f64; 10];
    let mut scores: Vec<(f32, bool)> = Vec::with_capacity(samples.len());

    for s in samples {
        let truth = matches!(s.targets[0], HeadTarget::Noul(y) if y >= 0.5);
        engine.classify_frame_into(&s.signal, &mut scratch, &mut out);
        let noul = out.heads[0].as_noul().unwrap();
        let p = noul.prob as f64;
        let pred = noul.triggered();
        let y = if truth { 1.0 } else { 0.0 };
        brier += (p - y) * (p - y);
        nll += -(y * (p + 1e-6).ln() + (1.0 - y) * (1.0 - p + 1e-6).ln());
        scores.push((noul.prob, truth));

        let ok = pred == truth;
        match (pred, truth) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_ += 1,
            (false, false) => tn += 1,
        }
        let conf = if pred { p } else { 1.0 - p };
        let b = ((conf * 10.0) as usize).min(9);
        bin_c[b] += 1;
        bin_conf[b] += conf;
        bin_acc[b] += if ok { 1.0 } else { 0.0 };
    }

    let n = samples.len().max(1) as f64;
    let mut ece = 0.0f64;
    for b in 0..10 {
        if bin_c[b] > 0 {
            ece += (bin_c[b] as f64 / n) * ((bin_conf[b] - bin_acc[b]).abs() / bin_c[b] as f64);
        }
    }

    let auc = compute_roc_auc_tie_aware(&mut scores);
    let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let rec = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
    let f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };

    BinaryMetrics {
        acc: (tp + tn) as f64 / n,
        prec,
        rec,
        f1,
        auc,
        ece,
        brier: brier / n,
        nll: nll / n,
    }
}

fn eval_binary_selective(
    engine: &ReflexEngine,
    samples: &[TrainingSample],
    tau_esc: f32,
) -> (f64, f64, f64) {
    let mut scratch = EvalScratch::default();
    let mut out = DecisionFrame::default();
    let mut local = 0usize;
    let (mut tp, mut fp, mut fn_, mut tn) = (0usize, 0usize, 0usize, 0usize);
    for s in samples {
        let truth = matches!(s.targets[0], HeadTarget::Noul(y) if y >= 0.5);
        engine.classify_frame_into(&s.signal, &mut scratch, &mut out);
        if out.min_confidence >= tau_esc {
            local += 1;
            let pred = out.heads[0].as_noul().unwrap().triggered();
            match (pred, truth) {
                (true, true) => tp += 1,
                (true, false) => fp += 1,
                (false, true) => fn_ += 1,
                (false, false) => tn += 1,
            }
        }
    }
    let cov = local as f64 / samples.len().max(1) as f64;
    let acc = (tp + tn) as f64 / local.max(1) as f64;
    let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let rec = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
    let f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
    (cov, acc, f1)
}

struct MultiMetrics {
    acc: f64,
    macro_f1: f64,
    ece: f64,
    brier: f64,
    nll: f64,
}

fn eval_multiclass(engine: &ReflexEngine, samples: &[TrainingSample], k: usize) -> MultiMetrics {
    let mut scratch = EvalScratch::default();
    let mut out = DecisionFrame::default();
    let mut tp = vec![0usize; k];
    let mut fp = vec![0usize; k];
    let mut fn_ = vec![0usize; k];
    let mut ok = 0usize;
    let (mut brier, mut nll) = (0.0f64, 0.0f64);
    let mut bin_c = [0u32; 10];
    let mut bin_conf = [0.0f64; 10];
    let mut bin_acc = [0.0f64; 10];

    for s in samples {
        let HeadTarget::Choice(truth) = s.targets[0] else { continue };
        engine.classify_frame_into(&s.signal, &mut scratch, &mut out);
        let pred = out.heads[0].choice_index().unwrap();
        let probs = out.heads[0].choice_probs().unwrap();
        if pred == truth {
            ok += 1;
            tp[truth] += 1;
        } else {
            fp[pred] += 1;
            fn_[truth] += 1;
        }
        for i in 0..k {
            let y = if i == truth { 1.0 } else { 0.0 };
            let p = probs[i] as f64;
            brier += (p - y) * (p - y);
        }
        nll -= (probs[truth] as f64 + 1e-6).ln();
        let top_p = probs[pred] as f64;
        let b = ((top_p * 10.0) as usize).min(9);
        bin_c[b] += 1;
        bin_conf[b] += top_p;
        bin_acc[b] += if pred == truth { 1.0 } else { 0.0 };
    }
    let n = samples.len().max(1) as f64;
    let mut ece = 0.0f64;
    for b in 0..10 {
        if bin_c[b] > 0 {
            ece += (bin_c[b] as f64 / n) * ((bin_conf[b] - bin_acc[b]).abs() / bin_c[b] as f64);
        }
    }
    let mut f1_sum = 0.0f64;
    for i in 0..k {
        let p = if tp[i] + fp[i] > 0 { tp[i] as f64 / (tp[i] + fp[i]) as f64 } else { 0.0 };
        let r = if tp[i] + fn_[i] > 0 { tp[i] as f64 / (tp[i] + fn_[i]) as f64 } else { 0.0 };
        if p + r > 0.0 {
            f1_sum += 2.0 * p * r / (p + r);
        }
    }
    MultiMetrics {
        acc: ok as f64 / n,
        macro_f1: f1_sum / k as f64,
        ece,
        brier: brier / n,
        nll: nll / n,
    }
}

fn rebuild_with_temperature(engine: &ReflexEngine, temp: f32) -> ReflexEngine {
    let mut bytes = engine.to_kref_bytes(WeightEncoding::Float32);
    let mut pos = 28usize;
    let name_len = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
    pos += 2 + name_len;
    let head_count = engine.schema().heads.len();
    for _ in 0..head_count {
        pos += 1;
        let hlen = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        pos += 2 + hlen + 4;
        bytes[pos..pos + 4].copy_from_slice(&temp.to_le_bytes());
        pos += 4;
        let lcount = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        pos += 2;
        for _ in 0..lcount {
            let llen = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
            pos += 2 + llen;
        }
    }
    let payload_len = bytes.len() - 4;
    let crc = klarion_reflex::simd::crc32_ieee(&bytes[..payload_len]);
    bytes[payload_len..].copy_from_slice(&crc.to_le_bytes());
    ReflexEngine::from_kref_bytes(&bytes).expect("repatched kref valid")
}

/// 64-call batched window percentiles for sub-microsecond frame paths (clearly labeled `w64`).
fn measure_window_percentiles<F: FnMut()>(windows: usize, batch: usize, mut f: F) -> (f64, f64, f64, f64) {
    for _ in 0..(batch * 64) {
        f();
    }
    let mut samples = Vec::with_capacity(windows);
    for _ in 0..windows {
        let t0 = Instant::now();
        for _ in 0..batch {
            f();
        }
        samples.push(t0.elapsed().as_nanos() as f64 / batch as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
    (at(0.50), at(0.95), at(0.99), at(0.999))
}

/// True single-request per-call percentiles (p50, p95, p99, p99.9, mean) for microsecond E2E paths.
fn measure_single_percentiles<F: FnMut()>(n: usize, mut f: F) -> (f64, f64, f64, f64, f64) {
    for _ in 0..2000 {
        f();
    }
    let mut samples = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    for _ in 0..n {
        let t0 = Instant::now();
        f();
        let ns = t0.elapsed().as_nanos() as f64;
        sum += ns;
        samples.push(ns);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
    (at(0.50), at(0.95), at(0.99), at(0.999), sum / n as f64)
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn shuffle_usize(v: &mut [usize], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        v.swap(i, j);
    }
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.0)
    }
    fn next_signed(&mut self) -> f32 {
        (((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}
