use klarion_reflex::features::{
    encode_request, RequestView, SignalFrame, FLAG_CANARY_REPLAY, FLAG_EXPLOIT_SIGNATURE,
    FLAG_METHOD_OVERRIDE_SMUGGLE, FLAG_ZERO_WIDTH_OBFUSCATION, MAX_SCAN_BYTES,
};
use klarion_reflex::{
    train_reflex, EnforcementAction, FormatError, HeadTarget, KlarionWebGuard, LiveReflex,
    ReflexEngine, Schema, TrafficKind, TrainConfig, TrainingSample, WeightEncoding,
};

#[test]
fn preset_classifies_core_web_threats_accurately() {
    let guard = KlarionWebGuard::new();

    // 1. Human browser
    let human = RequestView::get("/api/v1/profile")
        .header(
            "User-Agent",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        )
        .header("Accept-Language", "en-US,en;q=0.9")
        .header("Accept-Encoding", "gzip, br")
        .header("Sec-Fetch-Site", "same-origin")
        .header("Sec-Fetch-Mode", "cors")
        .header("Sec-Ch-Ua", "\"Chromium\";v=\"131\"")
        .header("Cookie", "sid=valid")
        .with_verified_identity(true);
    let v_human = guard.classify(&human);
    assert_eq!(v_human.traffic.choice, TrafficKind::Human);
    assert_eq!(v_human.action, EnforcementAction::Allow);
    assert!(!v_human.is_canary_replay.triggered());
    assert!(v_human.threat.expected < 1.0);

    // 2. Autonomous AI agent
    let ai = RequestView::get("/api/v1/admin/export")
        .with_http_version(11)
        .header("User-Agent", "Claude-Web-Agent/1.0 (+https://anthropic.com)")
        .header("Accept", "application/json")
        .with_burst_rpm(150);
    let v_ai = guard.classify(&ai);
    assert_eq!(v_ai.traffic.choice, TrafficKind::AiAgent);
    assert_eq!(v_ai.action, EnforcementAction::Honeypot);

    // 3. Stolen canary token replay even with spoofed browser UA
    let canary = RequestView::get("/api/v1/profile")
        .header(
            "User-Agent",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        )
        .header("Authorization", "Bearer kg_canary_f00dbabe1234")
        .with_burst_rpm(90);
    let v_canary = guard.classify(&canary);
    assert!(v_canary.is_canary_replay.triggered());
    assert_eq!(v_canary.action, EnforcementAction::Honeypot);
    assert_ne!(v_canary.fast_flags & FLAG_CANARY_REPLAY, 0);

    // 4. Credential stuffing burst
    let cred = RequestView::post("/api/auth/login")
        .with_http_version(11)
        .header("User-Agent", "python-requests/2.32.3")
        .header("X-Forwarded-For", "198.51.100.1, 203.0.113.2, 10.0.0.1")
        .with_body(br#"{"email":"root@example.com","password":"password123"}"#)
        .with_burst_rpm(500);
    let v_cred = guard.classify(&cred);
    assert_eq!(v_cred.traffic.choice, TrafficKind::CredentialStuffer);
    assert_eq!(v_cred.action, EnforcementAction::Challenge);

    // 5. Exploit probe (SQLi + SSRF + prototype pollution)
    let exploit = RequestView::post("/api/v1/users?id=1%20UNION%20SELECT%20password%20FROM%20users--")
        .with_http_version(11)
        .header("User-Agent", "sqlmap/1.8.4")
        .with_body(br#"{"__proto__":{"isAdmin":true},"url":"http://169.254.169.254/latest/meta-data/"}"#)
        .with_burst_rpm(250);
    let v_exploit = guard.classify(&exploit);
    assert_eq!(v_exploit.traffic.choice, TrafficKind::ExploitProbe);
    assert_eq!(v_exploit.action, EnforcementAction::Block);
    assert!(v_exploit.threat.expected >= 3.0);
    assert_ne!(v_exploit.fast_flags & FLAG_EXPLOIT_SIGNATURE, 0);

    // 6. Safe-to-unsafe HTTP method-override smuggling (GET -> DELETE)
    let smuggle = RequestView::get("/api/v1/users/42")
        .header("User-Agent", "curl/8.7.1")
        .header("X-HTTP-Method-Override", "DELETE");
    let v_smuggle = guard.classify(&smuggle);
    assert_ne!(v_smuggle.fast_flags & FLAG_METHOD_OVERRIDE_SMUGGLE, 0);
}

#[test]
fn kref_f32_and_int8_roundtrip_and_crc_verification() {
    let guard = KlarionWebGuard::new();
    let probe = RequestView::get("/api/v1/users?id=1%20UNION%20SELECT%20*")
        .header("User-Agent", "sqlmap/1.8.4");
    let orig = guard.classify(&probe);

    // Lossless f32 roundtrip
    let f32_bytes = guard.engine().to_kref_bytes(WeightEncoding::Float32);
    let reloaded_f32 = ReflexEngine::from_kref_bytes(&f32_bytes).expect("valid f32 kref");
    let guard_f32 = KlarionWebGuard::from_engine(reloaded_f32).expect("schema matches");
    let v_f32 = guard_f32.classify(&probe);
    assert_eq!(orig.traffic.choice, v_f32.traffic.choice);
    assert!((orig.threat.expected - v_f32.threat.expected).abs() < 1e-5);

    // Compact int8 roundtrip (~3.5x smaller)
    let i8_bytes = guard.engine().to_kref_bytes(WeightEncoding::Int8Symmetric);
    assert!(
        i8_bytes.len() * 3 < f32_bytes.len(),
        "int8={} f32={}",
        i8_bytes.len(),
        f32_bytes.len()
    );
    let reloaded_i8 = ReflexEngine::from_kref_bytes(&i8_bytes).expect("valid int8 kref");
    let guard_i8 = KlarionWebGuard::from_engine(reloaded_i8).expect("schema matches");
    let v_i8 = guard_i8.classify(&probe);
    assert_eq!(orig.traffic.choice, v_i8.traffic.choice);
    assert!((orig.threat.expected - v_i8.threat.expected).abs() < 0.15);

    // Flipping a single bit must be rejected by CRC32
    let mut corrupted = i8_bytes.clone();
    corrupted[24] ^= 0x01;
    let err = ReflexEngine::from_kref_bytes(&corrupted).unwrap_err();
    assert!(matches!(err, FormatError::ChecksumMismatch { .. }));
}

#[test]
fn live_reflex_atomic_hot_swap() {
    let live = LiveReflex::new(KlarionWebGuard::new().engine().clone());
    let req = RequestView::get("/healthz").header("User-Agent", "Googlebot/2.1");
    let before = live.classify(&req);
    live.swap(KlarionWebGuard::new().engine().clone());
    let after = live.classify(&req);
    assert_eq!(before.heads[0].choice_index(), after.heads[0].choice_index());
}

#[test]
fn adversarial_zero_width_obfuscation_and_256kib_cap() {
    // Zero-width space inserted inside query string
    let obfuscated = RequestView::get("/api/search?q=hello\u{200B}\u{200C}world")
        .header("User-Agent", "curl/8.7.1");
    let mut frame = SignalFrame::default();
    encode_request(&obfuscated, &mut frame);
    assert_ne!(frame.fast_flags & FLAG_ZERO_WIDTH_OBFUSCATION, 0);

    // Oversized 512 KiB body must be bounded to MAX_SCAN_BYTES (256 KiB)
    let huge_body = vec![b'A'; MAX_SCAN_BYTES * 2];
    let huge_req = RequestView::post("/upload").with_body(&huge_body);
    encode_request(&huge_req, &mut frame);
    assert_eq!(frame.bytes_scanned as usize, "/upload".len() + MAX_SCAN_BYTES);
}

#[test]
fn custom_schema_training_achieves_low_ece_and_high_accuracy() {
    let schema = Schema::builder("unit-calibration")
        .choice("kind", &["benign", "probe"])
        .noul("block", 0.5)
        .build()
        .unwrap();

    let mut samples = Vec::new();
    for _ in 0..40 {
        samples.push(TrainingSample::from_request(
            &RequestView::get("/home")
                .header("User-Agent", "Mozilla/5.0 Chrome/131.0 Safari/537.36")
                .header("Accept-Language", "en-US")
                .header("Accept-Encoding", "br")
                .header("Sec-Fetch-Site", "same-origin")
                .header("Sec-Ch-Ua", "\"Chromium\""),
            vec![HeadTarget::Choice(0), HeadTarget::Noul(0.0)],
        ));
        samples.push(TrainingSample::from_request(
            &RequestView::get("/api?id=1%20UNION%20SELECT%20*")
                .header("User-Agent", "sqlmap/1.8"),
            vec![HeadTarget::Choice(1), HeadTarget::Noul(1.0)],
        ));
    }

    let (engine, report) =
        train_reflex(schema, &samples, &samples, &TrainConfig::default()).unwrap();
    for h in &report.head_reports {
        assert!(h.accuracy >= 0.99, "head {} acc={}", h.head_name, h.accuracy);
        assert!(h.ece < 0.08, "head {} ece={}", h.head_name, h.ece);
    }
    assert_eq!(engine.schema().name, "unit-calibration");
}

#[test]
fn general_text_and_record_classification_works_outside_security_domain() {
    use klarion_reflex::RecordView;

    let schema = Schema::builder("general-router")
        .choice("team", &["returns", "billing", "tech"])
        .score("priority", &["low", "medium", "high"])
        .noul("refund_requested", 0.5)
        .build()
        .unwrap();

    let mut samples = Vec::new();
    for _ in 0..16 {
        samples.push(TrainingSample::from_record(
            &RecordView::from_text("Shoes arrived in the wrong size, want a return and refund")
                .field("tier", "standard")
                .numeric(0, 0.2),
            vec![HeadTarget::Choice(0), HeadTarget::Score(1), HeadTarget::Noul(1.0)],
        ));
        samples.push(TrainingSample::from_record(
            &RecordView::from_text("Charged twice on my invoice, refund duplicate card payment")
                .field("tier", "pro")
                .numeric(0, 0.7),
            vec![HeadTarget::Choice(1), HeadTarget::Score(2), HeadTarget::Noul(1.0)],
        ));
        samples.push(TrainingSample::from_record(
            &RecordView::from_text("API webhook returning 502 error on login endpoint")
                .field("tier", "enterprise")
                .numeric(0, 1.0),
            vec![HeadTarget::Choice(2), HeadTarget::Score(2), HeadTarget::Noul(0.0)],
        ));
    }

    let (engine, _) = train_reflex(schema, &samples, &samples, &TrainConfig::default()).unwrap();

    let out = engine.classify_record(
        &RecordView::from_text("Wrong size jacket arrived, need a refund")
            .field("tier", "standard")
            .numeric(0, 0.2),
    );
    assert_eq!(out.heads[0].choice_index(), Some(0));
    assert!(out.heads[2].as_noul().unwrap().triggered());

    let out_tech = engine.classify_text("Webhook endpoint returning 502 error after login");
    assert_eq!(out_tech.heads[0].choice_index(), Some(2));
    assert!(!out_tech.heads[2].as_noul().unwrap().triggered());
}
