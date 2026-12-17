use klarion_reflex::{
    define_choice, train_reflex, HeadTarget, ReflexEngine, RequestView, Schema, TrainConfig,
    TrainingSample, WeightEncoding,
};

define_choice! {
    pub enum RouteLane {
        FastOrigin,
        ReadCache,
        Honeypot,
    }
}

fn main() {
    // 1. Define a Jev-style multi-head decision schema
    let schema = Schema::builder("checkout-router")
        .choice("lane", &["fast_origin", "read_cache", "honeypot"])
        .score("risk", &["none", "moderate", "severe"])
        .noul("requires_3ds", 0.50)
        .build()
        .expect("valid schema");

    // 2. Collect labeled web requests
    let mut samples = Vec::new();
    for _ in 0..30 {
        samples.push(TrainingSample::from_request(
            &RequestView::get("/catalog/shoes?size=10")
                .header("User-Agent", "Mozilla/5.0 Chrome/131.0 Safari/537.36")
                .header("Accept-Language", "en-US")
                .header("Accept-Encoding", "br")
                .header("Sec-Fetch-Site", "same-origin")
                .header("Sec-Ch-Ua", "\"Chromium\""),
            vec![
                HeadTarget::Choice(RouteLane::ReadCache as usize),
                HeadTarget::Score(0),
                HeadTarget::Noul(0.0),
            ],
        ));
        samples.push(TrainingSample::from_request(
            &RequestView::post("/checkout/pay")
                .header("User-Agent", "Mozilla/5.0 Chrome/131.0 Safari/537.36")
                .header("Accept-Language", "en-US")
                .header("Accept-Encoding", "br")
                .header("Sec-Fetch-Site", "same-origin")
                .header("Sec-Ch-Ua", "\"Chromium\"")
                .header("Cookie", "sid=valid")
                .with_verified_identity(true)
                .with_body(br#"{"amount":4900,"currency":"USD"}"#),
            vec![
                HeadTarget::Choice(RouteLane::FastOrigin as usize),
                HeadTarget::Score(1),
                HeadTarget::Noul(1.0),
            ],
        ));
        samples.push(TrainingSample::from_request(
            &RequestView::post("/checkout/pay?id=1%20UNION%20SELECT%20*")
                .with_http_version(11)
                .header("User-Agent", "python-httpx/0.27.0")
                .header("Authorization", "Bearer kg_canary_deadbeef")
                .with_burst_rpm(300),
            vec![
                HeadTarget::Choice(RouteLane::Honeypot as usize),
                HeadTarget::Score(2),
                HeadTarget::Noul(1.0),
            ],
        ));
    }

    // 3. Train and temperature-calibrate locally in pure Rust
    let (engine, report) = train_reflex(schema, &samples, &samples, &TrainConfig::default())
        .expect("training succeeded");

    println!("Training loss: {:.4}", report.final_train_loss);
    for h in &report.head_reports {
        println!(
            "  head {:<14} T={:.2} acc={:.1}% ECE={:.4} Brier={:.4}",
            h.head_name,
            h.temperature,
            h.accuracy * 100.0,
            h.ece,
            h.brier
        );
    }

    // 4. Pack to a compact int8 .kref binary bundle and reload
    let bundle = engine.to_kref_bytes(WeightEncoding::Int8Symmetric);
    println!("Serialized int8 .kref bundle: {} bytes", bundle.len());
    let reloaded = ReflexEngine::from_kref_bytes(&bundle).expect("valid .kref");

    // 5. Run a single-pass classification and extract strongly typed answers
    let probe = RequestView::get("/catalog/shoes?size=11")
        .header("User-Agent", "Mozilla/5.0 Chrome/131.0 Safari/537.36")
        .header("Accept-Language", "en-US")
        .header("Accept-Encoding", "br")
        .header("Sec-Fetch-Site", "same-origin")
        .header("Sec-Ch-Ua", "\"Chromium\"");

    let frame = reloaded.classify(&probe);
    let lane = frame.heads[0].into_typed_choice::<RouteLane, 3>().unwrap();
    let risk = frame.heads[1].into_score::<3>().unwrap();
    let requires_3ds = frame.heads[2].as_noul().unwrap();

    println!(
        "Decision: lane={:?} (conf={:.2}) risk={:.2}/2 requires_3ds={:.2} tier={:?}",
        lane.choice, lane.confidence, risk.expected, requires_3ds.prob, frame.tier
    );
}
