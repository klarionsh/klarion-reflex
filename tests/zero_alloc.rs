//! Strict verification that hot-path classification performs ZERO heap allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use klarion_reflex::{DecisionFrame, EvalScratch, KlarionWebGuard, RequestView};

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
    // Initialize the preset engine BEFORE counting allocations
    let guard = KlarionWebGuard::new();
    let engine = guard.engine();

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

    let req = RequestView::post("/api/v1/search?q=1%20UNION%20SELECT%20password")
        .with_headers(&headers)
        .with_body(br#"{"__proto__":{"admin":true},"token":"kg_canary_1234"}"#)
        .with_burst_rpm(120);

    let mut scratch = EvalScratch::default();
    let mut frame = DecisionFrame::default();

    // Warm up once
    engine.classify_into(&req, &mut scratch, &mut frame);

    let before = ALLOC_COUNT.load(Ordering::SeqCst);
    for _ in 0..10_000 {
        engine.classify_into(&req, &mut scratch, &mut frame);
        let verdict = guard.classify_with_scratch(&req, &mut scratch);
        std::hint::black_box(verdict.action);
    }
    let after = ALLOC_COUNT.load(Ordering::SeqCst);

    assert_eq!(
        before, after,
        "expected 0 heap allocations on hot path, observed {}",
        after - before
    );
}
