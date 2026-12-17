use klarion_reflex::{KlarionWebGuard, RequestView};

fn main() {
    let guard = KlarionWebGuard::new();

    let cases: [(&str, RequestView<'_>); 5] = [
        (
            "Normal Chrome user",
            RequestView::get("/api/v1/profile")
                .header(
                    "User-Agent",
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
                )
                .header("Accept-Language", "en-US,en;q=0.9")
                .header("Accept-Encoding", "gzip, br")
                .header("Sec-Fetch-Site", "same-origin")
                .header("Sec-Fetch-Mode", "cors")
                .header("Sec-Ch-Ua", "\"Chromium\";v=\"131\"")
                .header("Cookie", "sid=a1b2c3d4")
                .with_verified_identity(true),
        ),
        (
            "Autonomous AI pentest agent",
            RequestView::get("/api/v1/admin/export")
                .with_http_version(11)
                .header("User-Agent", "Claude-Web-Agent/1.0 (+https://anthropic.com)")
                .header("Accept", "application/json")
                .with_burst_rpm(140),
        ),
        (
            "Stolen kg_canary_* token replay",
            RequestView::get("/api/v1/profile")
                .header(
                    "User-Agent",
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
                )
                .header("Authorization", "Bearer kg_canary_49c1a0f8e2b7")
                .with_burst_rpm(75),
        ),
        (
            "Credential stuffing burst",
            RequestView::post("/api/auth/login")
                .with_http_version(11)
                .header("User-Agent", "python-requests/2.32.3")
                .header("X-Forwarded-For", "198.51.100.12, 203.0.113.4, 10.0.0.1")
                .with_body(br#"{"email":"ceo@acme.io","password":"Winter2026!"}"#)
                .with_burst_rpm(480),
        ),
        (
            "SQLi + SSRF exploit probe",
            RequestView::post("/api/v1/users?id=1%20UNION%20SELECT%20*%20FROM%20users--")
                .with_http_version(11)
                .header("User-Agent", "sqlmap/1.8.4")
                .header("X-HTTP-Method-Override", "DELETE")
                .with_body(br#"{"webhook":"http://169.254.169.254/latest/meta-data/"}"#)
                .with_burst_rpm(220),
        ),
    ];

    for (label, req) in cases {
        let v = guard.classify(&req);
        println!(
            "{:<34} -> class={:<18} action={:<10} threat={:.2}/4 canary={:.2} step_up={:.2} tier={:?}",
            label,
            format!("{:?}", v.traffic.choice),
            format!("{:?}", v.action),
            v.threat.expected,
            v.is_canary_replay.prob,
            v.needs_step_up.prob,
            v.tier
        );
    }
}
