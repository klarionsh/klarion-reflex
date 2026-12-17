use std::hint::black_box;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use klarion_reflex::features::{encode_request, RequestView, SignalFrame, FEATURE_DIM};
use klarion_reflex::model::{EvalScratch, ReflexEngine};
use klarion_reflex::preset::{default_klarion_engine, KlarionWebGuard};
use klarion_reflex::primitives::{CascadeTier, DecisionFrame};
use klarion_reflex::{active_simd_backend, WeightEncoding};

fn main() {
    let guard = KlarionWebGuard::new();
    let engine = default_klarion_engine();

    let human_req = RequestView::get("/api/v1/projects?page=2&limit=20")
        .with_http_version(20)
        .header(
            "User-Agent",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        )
        .header("Accept-Language", "en-US,en;q=0.9")
        .header("Accept-Encoding", "gzip, deflate, br, zstd")
        .header("Sec-Fetch-Site", "same-origin")
        .header("Sec-Fetch-Mode", "cors")
        .header("Sec-Ch-Ua", "\"Chromium\";v=\"131\"")
        .header("Cookie", "sid=a8f93c10d2b4e11f")
        .with_verified_identity(true)
        .with_burst_rpm(6);

    let exploit_req = RequestView::post("/api/v1/search?q=1%20UNION%20SELECT%20password%20FROM%20users--")
        .with_http_version(11)
        .header("User-Agent", "sqlmap/1.8.4#stable")
        .header("Accept", "*/*")
        .header("X-HTTP-Method-Override", "DELETE")
        .with_body(br#"{"__proto__":{"isAdmin":true},"url":"http://169.254.169.254/latest/meta-data/"}"#)
        .with_burst_rpm(240);

    let ambiguous_req = RequestView::get("/api/v1/docs/openapi")
        .with_http_version(20)
        .header("User-Agent", "CustomSDK/1.4")
        .header("Accept", "application/json")
        .with_burst_rpm(35);

    let mut human_frame = SignalFrame::default();
    encode_request(&human_req, &mut human_frame);
    let mut amb_frame = SignalFrame::default();
    encode_request(&ambiguous_req, &mut amb_frame);

    // Clone engine without Tier-0 to isolate pure Tier-1 shared trunk latency
    let f32_kref = engine.to_kref_bytes(WeightEncoding::Float32);
    let i8_kref = engine.to_kref_bytes(WeightEncoding::Int8Symmetric);

    // Warmup
    let mut scratch = EvalScratch::default();
    let mut out = DecisionFrame::default();
    for _ in 0..50_000 {
        engine.classify_into(black_box(&human_req), &mut scratch, &mut out);
        engine.classify_into(black_box(&exploit_req), &mut scratch, &mut out);
    }

    println!("============================================================");
    println!("Klarion Reflex Benchmark Harness");
    println!("============================================================");
    println!("SIMD backend       : {}", active_simd_backend());
    println!("Heads / Logits     : {} heads / {} total logits", engine.schema().heads.len(), engine.total_logits());
    println!("Hidden trunk width : {} (latent dim = {})", engine.hidden_dim(), 32 + engine.hidden_dim());
    println!("Weight footprint   : {:.1} KiB RAM | {:.1} KiB (.kref f32) | {:.1} KiB (.kref int8)",
        engine.weight_bytes() as f64 / 1024.0,
        f32_kref.len() as f64 / 1024.0,
        i8_kref.len() as f64 / 1024.0,
    );
    println!("Tier-0 MACs / req  : {}", engine.tier0_macs());
    println!("Tier-1 MACs / req  : {}", engine.tier1_macs());
    println!("------------------------------------------------------------");

    // 1. Pre-extracted SignalFrame -> Tier-0 Fast Reflex
    let iters = 2_000_000usize;
    let mut t0_hits = 0usize;
    let start = Instant::now();
    for _ in 0..iters {
        engine.classify_frame_into(black_box(&human_frame), &mut scratch, &mut out);
        if out.tier == CascadeTier::Tier0FastReflex {
            t0_hits += 1;
        }
        black_box(out.min_confidence);
    }
    let elapsed = start.elapsed();
    let ns_per_req = elapsed.as_nanos() as f64 / iters as f64;
    let macs = if t0_hits == iters {
        engine.tier0_macs()
    } else {
        engine.tier0_macs() + engine.tier1_macs()
    };
    let ps_per_mac = (ns_per_req * 1000.0) / macs as f64;
    let ps_per_feat = (ns_per_req * 1000.0) / FEATURE_DIM as f64;
    let mrps = 1000.0 / ns_per_req;
    println!(
        "[SignalFrame -> Tier-0 Fast]   {:6.1} ns/req | {:5.1} ps/MAC | {:6.1} ps/feat | {:6.2} M req/s (tier0={:.0}%)",
        ns_per_req,
        ps_per_mac,
        ps_per_feat,
        mrps,
        100.0 * t0_hits as f64 / iters as f64
    );

    // 2. Pre-extracted SignalFrame -> Full Tier-1 Shared Trunk + 4 Heads (Tier-0 disabled)
    let tier1_only = engine.without_tier0();
    let mut t1_hits = 0usize;
    let start = Instant::now();
    for _ in 0..iters {
        tier1_only.classify_frame_into(black_box(&amb_frame), &mut scratch, &mut out);
        if out.tier == CascadeTier::Tier1SharedTrunk {
            t1_hits += 1;
        }
        black_box(out.min_confidence);
    }
    let elapsed = start.elapsed();
    let ns_per_req = elapsed.as_nanos() as f64 / iters as f64;
    let ps_per_mac = (ns_per_req * 1000.0) / engine.tier1_macs() as f64;
    let ps_per_feat = (ns_per_req * 1000.0) / FEATURE_DIM as f64;
    let mrps = 1000.0 / ns_per_req;
    println!(
        "[SignalFrame -> Tier-1 Full]   {:6.1} ns/req | {:5.1} ps/MAC | {:6.1} ps/feat | {:6.2} M req/s (tier1={:.0}%)",
        ns_per_req,
        ps_per_mac,
        ps_per_feat,
        mrps,
        100.0 * t1_hits as f64 / iters as f64
    );

    // 2b. General text classification benchmark
    let sample_text = "My running shoes arrived in the wrong size, can I exchange them for a size 10?";
    let text_iters = 500_000usize;
    let start = Instant::now();
    for _ in 0..text_iters {
        engine.classify_text_into(black_box(sample_text), &mut scratch, &mut out);
        black_box(out.min_confidence);
    }
    let elapsed = start.elapsed();
    let ns_text = elapsed.as_nanos() as f64 / text_iters as f64;
    println!(
        "[End-to-End General Text]      {:6.1} ns/req | {:6.2} M req/s (1 core)",
        ns_text,
        1000.0 / ns_text
    );

    // 3. End-to-end HTTP RequestView -> FSPFE + Multi-Head Calibrated Verdict (Human GET)
    let e2e_iters = 500_000usize;
    let start = Instant::now();
    for _ in 0..e2e_iters {
        let v = guard.classify_with_scratch(black_box(&human_req), &mut scratch);
        black_box(v.action);
    }
    let elapsed = start.elapsed();
    let ns_human = elapsed.as_nanos() as f64 / e2e_iters as f64;
    println!(
        "[End-to-End HTTP Human GET]    {:6.1} ns/req | {:6.2} M req/s (1 core)",
        ns_human,
        1000.0 / ns_human
    );

    // 4. End-to-end HTTP RequestView -> Adversarial Exploit POST with JSON payload
    let start = Instant::now();
    for _ in 0..e2e_iters {
        let v = guard.classify_with_scratch(black_box(&exploit_req), &mut scratch);
        black_box(v.action);
    }
    let elapsed = start.elapsed();
    let ns_exploit = elapsed.as_nanos() as f64 / e2e_iters as f64;
    println!(
        "[End-to-End HTTP Exploit POST] {:6.1} ns/req | {:6.2} M req/s (1 core)",
        ns_exploit,
        1000.0 / ns_exploit
    );

    // 5. Multi-core aggregate throughput
    let threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let shared_engine: Arc<ReflexEngine> = Arc::new(engine.clone());
    let per_thread = 300_000usize;

    let start = Instant::now();
    let mut handles = Vec::with_capacity(threads);
    for t in 0..threads {
        let eng = Arc::clone(&shared_engine);
        handles.push(thread::spawn(move || {
            let mut local_scratch = EvalScratch::default();
            let mut local_out = DecisionFrame::default();
            let req = if t % 2 == 0 { human_req } else { exploit_req };
            let mut acc = 0u64;
            for _ in 0..per_thread {
                eng.classify_into(black_box(&req), &mut local_scratch, &mut local_out);
                acc = acc.wrapping_add(local_out.ja4h_hash);
            }
            black_box(acc)
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    let elapsed = start.elapsed();
    let total_reqs = (threads * per_thread) as f64;
    let total_mrps = total_reqs / elapsed.as_secs_f64() / 1_000_000.0;
    println!(
        "[Multi-Core End-to-End ({:>2}T)]   {:6.2} M req/s aggregate ({:.0} ns effective)",
        threads,
        total_mrps,
        1000.0 / total_mrps
    );

    // 6. Multi-core SignalFrame aggregate throughput
    let per_thread_frame = 1_000_000usize;
    let start = Instant::now();
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let eng = Arc::clone(&shared_engine);
        handles.push(thread::spawn(move || {
            let mut local_scratch = EvalScratch::default();
            let mut local_out = DecisionFrame::default();
            let mut acc = 0.0f32;
            for _ in 0..per_thread_frame {
                eng.classify_frame_into(black_box(&human_frame), &mut local_scratch, &mut local_out);
                acc += local_out.min_confidence;
            }
            black_box(acc)
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    let elapsed = start.elapsed();
    let total_reqs = (threads * per_thread_frame) as f64;
    let total_mrps = total_reqs / elapsed.as_secs_f64() / 1_000_000.0;
    println!(
        "[Multi-Core SignalFrame ({:>2}T)] {:6.2} M req/s aggregate ({:.1} ns effective)",
        threads,
        total_mrps,
        1000.0 / total_mrps
    );
    println!("============================================================");
}
