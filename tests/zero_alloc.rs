//! Strict verification that every hot-path inference entry point performs ZERO heap allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use klarion_reflex::{
    CascadeTier, DecisionFrame, EvalScratch, KlarionWebGuard, RecordView, RequestView,
};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn hot_path_performs_zero_heap_allocations() {
    // Initialize both Tier-0+Tier-1 and Tier-1-only engines BEFORE counting
    let guard = KlarionWebGuard::new();
    let engine = guard.engine();
    let tier1 = engine.without_tier0();

    let headers: [(&str, &str); 6] = [
        (
            "User-Agent",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        ),
        ("Accept-Language", "en-US,en;q=0.9"),
        ("Accept-Encoding", "gzip, br"),
        ("Sec-Fetch-Site", "same-origin"),
        ("Sec-Fetch-Mode", "cors"),
        ("Sec-Ch-Ua", "\"Chromium\";v=\"131\""),
    ];

    let human_req = RequestView::get("/app/dashboard")
        .with_headers(&headers)
        .with_verified_identity(true);

    let req = RequestView::post("/api/v1/search?q=1%20UNION%20SELECT%20password")
        .with_headers(&headers)
        .with_body(br#"{"__proto__":{"admin":true},"token":"kg_canary_1234"}"#)
        .with_burst_rpm(120);

    let fields: [(&str, &str); 2] = [("channel", "web"), ("plan", "enterprise")];
    let rec = RecordView::from_text("Shoes arrived in the wrong size, need a refund")
        .with_fields(&fields)
        .numeric(0, 129.0);

    let mut scratch = EvalScratch::default();
    let mut frame = DecisionFrame::default();

    // Warm up and verify both Tier-0 early exit and Tier-1 paths are exercised
    engine.classify_into(&human_req, &mut scratch, &mut frame);
    assert_eq!(frame.tier, CascadeTier::Tier0FastReflex);
    engine.classify_into(&req, &mut scratch, &mut frame);
    tier1.classify_into(&req, &mut scratch, &mut frame);
    assert_eq!(frame.tier, CascadeTier::Tier1SharedTrunk);

    // Also verify the C11 FFI hot path after one-time handle/fingerprint init
    let ffi_handle = klarion_reflex::ffi::klarion_reflex_new_default();
    let c_req = klarion_reflex::ffi::KlarionRequestC {
        method: b"GET".as_ptr() as *const core::ffi::c_char,
        method_len: 3,
        path: b"/app/dashboard".as_ptr() as *const core::ffi::c_char,
        path_len: 14,
        query: core::ptr::null(),
        query_len: 0,
        http_version: 20,
        has_verified_identity: 1,
        recent_burst_rpm: 0,
        headers: core::ptr::null(),
        headers_len: 0,
        body: core::ptr::null(),
        body_len: 0,
    };
    let mut c_out = klarion_reflex::ffi::KlarionWebVerdictC::default();
    unsafe {
        assert_eq!(
            klarion_reflex::ffi::klarion_reflex_classify_web(ffi_handle, &c_req, &mut c_out),
            0
        );
    }

    let before = ALLOC_COUNT.load(Ordering::SeqCst);
    for _ in 0..10_000 {
        engine.classify_into(&human_req, &mut scratch, &mut frame);
        engine.classify_into(&req, &mut scratch, &mut frame);
        tier1.classify_into(&req, &mut scratch, &mut frame);
        tier1.classify_text_into("Production webhook returning 502 timeouts", &mut scratch, &mut frame);
        tier1.classify_record_into(&rec, &mut scratch, &mut frame);
        let verdict = guard.classify_with_scratch(&req, &mut scratch);
        std::hint::black_box(verdict.action);
        unsafe {
            let rc = klarion_reflex::ffi::klarion_reflex_classify_web(ffi_handle, &c_req, &mut c_out);
            std::hint::black_box(rc);
        }
    }
    let after = ALLOC_COUNT.load(Ordering::SeqCst);

    unsafe {
        klarion_reflex::ffi::klarion_reflex_free(ffi_handle);
    }

    assert_eq!(
        before, after,
        "expected 0 heap allocations across all hot-path entry points, observed {}",
        after - before
    );
}
