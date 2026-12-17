# klarion-reflex

Klarion's general-purpose **System-1 multi-head classifier architecture** in zero-dependency Rust (with a C11 / C++20 ABI).

Built to classify web requests at scale, and designed so you can point the exact same engine at support triage, API routing, fraud/risk scoring, agent tool dispatch, or inline security enforcement without dragging in a runtime, a GPU, or a remote API hop.

## Why we built this

Single-pass discriminative models (like TypeSafe AI's Jev) got the developer interface right: instead of asking a generative LLM to emit brittle JSON token by token, you hand the model a piece of state and evaluate a handful of typed, calibrated questions (`Choice`, `Score`, `Noul`) off one shared forward pass.

The catch is latency. A remote decision API takes 70 to 500 ms over the network. That's fine for a background workflow, and too slow inside an HTTP proxy, an Axum middleware layer, a C++ gateway, or a hot routing loop doing hundreds of thousands of requests per second.

`klarion-reflex` keeps that multi-head calibrated interface and compiles the whole architecture down to **L1-cache-resident SIMD** that runs in-process:

- **Zero runtime dependencies:** pure Rust standard library; no ONNX Runtime, no PyTorch, no OpenSSL, no allocator churn.
- **Zero heap allocations on the hot path:** verified by a counting `#[global_allocator]` test across 10,000 consecutive requests.
- **Picosecond-scale per-MAC SIMD math:** 64-byte-aligned 4-row-tiled NEON (`aarch64`) and AVX2+FMA (`x86_64`) SIMD kernels, measured at **63 to 102 ps/MAC** via `reflex-bench` (156.5 ns per pre-extracted frame at Tier-0; 2.0 to 3.3 µs median end-to-end on public HTTP/text corpora via `paper-eval`).
- **3-tier reflexive cascade:** obvious traffic exits early at Tier-0 (linear skip path); remaining inputs run through the Tier-1 Wide+Deep shared trunk; low-confidence outputs raise `needs_escalation` for a local wider Tier-2 model or asynchronous System-2 fallback.
- **Compile-time typed ergonomics:** `define_choice!` gives you exhaustive Rust `match` arms instead of string-keyed JSON maps.
- **Built-in trainer, calibration, and `.kref` wire format:** train locally, fit per-head temperature scaling with ECE/Brier reporting, pack to a ~4.5 to 7.0 KiB CRC32-checked `int8` bundle (dequantized to `f32` at load time), and hot-swap live with `LiveReflex`.
- **C11 & C++20 native headers:** links as `libklarion_reflex.a` / `.dylib` / `.so` for C++, Go, Python, or Node hosts.

---

## Benchmarks

Measured on an **Apple M2 Pro** (10 cores, `rustc 1.99.1`, `aarch64-neon-fma`, 4 parallel heads / 12 logits, 25.2 KiB weight table resident in L1d cache):

| Path | Latency | Per-op / Effective | Throughput |
| :--- | ---: | ---: | ---: |
| `SignalFrame` → Tier-0 Fast Reflex (1,536 MACs) | **156.5 ns** | **101.9 ps / MAC** | **6.39 M req/s** (1 core) |
| `SignalFrame` → Tier-1 Full Trunk (4,864 MACs) | **306.6 ns** | **63.0 ps / MAC** | **3.26 M req/s** (1 core) |
| End-to-end general UTF-8 text (scan + sketch + 4 heads) | **1.32 µs** | - | **0.76 M req/s** (1 core) |
| End-to-end HTTP `GET` (headers + JA4H + scan + 4 heads) | **1.74 µs** | - | **0.57 M req/s** (1 core) |
| End-to-end HTTP adversarial `POST` + JSON payload | **2.37 µs** | - | **0.42 M req/s** (1 core) |
| C++20 FFI end-to-end (`clang++ -std=c++20 -O3`) | **1.70 µs** | - | **0.59 M req/s** (1 core) |
| Multi-core end-to-end HTTP (10 threads) | - | **367 ns** effective | **2.72 M req/s** aggregate |
| Multi-core `SignalFrame` Tier-0 (10 threads) | - | **28.3 ns** effective | **35.33 M req/s** aggregate |

Artifact size for a 4-head / 32-hidden model: **25.5 KiB** lossless `f32` or **7.0 KiB** symmetric `int8` `.kref` (measured via `reflex-bench`; full public-dataset benchmarks in `paper/klarion-reflex.pdf` use `paper-eval`).

Reproduce on your own hardware:

```bash
cargo run --release --bin reflex-bench
```

---

## Quick Start

### 1. General-purpose classification (any text, record, or routing problem)

Define your heads once, train and calibrate locally, and match on strongly typed Rust enums:

```rust
use klarion_reflex::{
    define_choice, train_reflex, HeadTarget, RecordView, Schema, TrainConfig, TrainingSample,
};

define_choice! {
    pub enum Department {
        Returns,
        Shipping,
        Billing,
        Technical,
    }
}

let schema = Schema::builder("support-triage-v1")
    .choice("department", &["returns", "shipping", "billing", "technical"])
    .score("urgency", &["low", "normal", "high", "critical"])
    .noul("wants_refund", 0.50)
    .build()?;

// Feed labeled text or structured key-value records (plus optional numeric slots)
let samples = vec![
    TrainingSample::from_record(
        &RecordView::from_text("Shoes arrived in the wrong size, can I swap or get a refund?")
            .field("channel", "web_chat")
            .numeric(0, 129.0),
        vec![
            HeadTarget::Choice(Department::Returns.to_index()),
            HeadTarget::Score(1),
            HeadTarget::Noul(1.0),
        ],
    ),
    // ...more training examples
];

let (engine, report) = train_reflex(schema, &samples, &val_samples, &TrainConfig::default())?;

// Single forward pass evaluates all three heads simultaneously (0 heap allocations)
let frame = engine.classify_text("Double billed on my Visa card, please refund the extra charge!");

let dept = frame.heads[0].into_typed_choice::<Department, 4>().unwrap();
let urgency = frame.heads[1].into_score::<4>().unwrap();
let wants_refund = frame.heads[2].as_noul().unwrap();

match dept.choice {
    Department::Billing if wants_refund.triggered() => { /* route to refunds queue */ }
    Department::Technical if urgency.expected >= 2.5 => { /* page on-call */ }
    _ => { /* standard queue */ }
}
```

### 2. Web requests at scale (built-in Klarion preset or custom HTTP schema)

`RequestView<'a>` borrows directly from your HTTP server's slices without copying headers or bodies. You can train your own web routing/caching schema on top of it, or use Klarion's built-in calibrated web-defense preset out of the box:

```rust
use klarion_reflex::{EnforcementAction, KlarionWebGuard, RequestView};

let guard = KlarionWebGuard::new();

let req = RequestView::post("/api/v1/users?id=1%20UNION%20SELECT%20password%20FROM%20users--")
    .with_http_version(11)
    .header("User-Agent", "sqlmap/1.8.4")
    .header("Accept", "*/*")
    .with_body(br#"{"__proto__":{"isAdmin":true}}"#)
    .with_burst_rpm(220);

let verdict = guard.classify(&req);

match verdict.action {
    EnforcementAction::Allow => { /* forward to origin */ }
    EnforcementAction::Challenge => { /* step-up check */ }
    EnforcementAction::Honeypot => { /* route autonomous agent / canary replay to tarpit */ }
    EnforcementAction::Block => { /* reject at the edge */ }
}
```

For zero-allocation hot loops inside a worker thread, reuse an `EvalScratch` and `DecisionFrame`:

```rust
use klarion_reflex::{DecisionFrame, EvalScratch, LiveReflex};

let live = LiveReflex::new(engine);
let mut scratch = EvalScratch::default();
let mut frame = DecisionFrame::default();

// Hot loop: 0 heap allocations, read-locked Arc snapshot (RwLock::read()) per batch or request
let active = live.snapshot();
active.classify_into(&req, &mut scratch, &mut frame);

// Later, when a new calibrated .kref bundle arrives from your control plane:
// live.swap(ReflexEngine::from_kref_bytes(&new_bundle)?);
```

### 3. Embedding from C++20 / C

Build the static library once (`cargo build --release --lib`) and include [`include/klarion_reflex.hpp`](include/klarion_reflex.hpp) (or [`include/klarion_reflex.h`](include/klarion_reflex.h) for pure C11):

```cpp
#include "klarion_reflex.hpp"

klarion::ReflexGuard guard;

klarion::Request req;
req.method = "POST";
req.path = "/api/v1/users";
req.query = "id=1%20UNION%20SELECT%20*";
req.header("User-Agent", "sqlmap/1.8.4");
req.body = R"({"__proto__":{"isAdmin":true}})";

auto verdict = guard.classify(req);
```

Compile and run the included C++ demo:

```bash
cargo build --release --lib
clang++ -std=c++20 -O3 examples/cpp_example.cpp target/release/libklarion_reflex.a -o examples/cpp_example
./examples/cpp_example
```

---

## How it works

```text
  Raw UTF-8 text / RecordView / HTTP RequestView (borrowed slices, 0 copies)
                                │
                                ▼
  [FSPFE] Single-pass scan -> 64-byte aligned SignalFrame ([f32; 128])
          32 dense signals + 96 L2-normalized word & 3/4-gram Count-Sketch lanes
                                │
                  ┌─────────────┴─────────────┐
                  ▼                           │
    [Tier-0 Fast Reflex]                      │
    1 linear SIMD GEMV                        │
    min_conf >= τ_exit ? ── yes ──► Return    │
                  │ no                        │
                  ▼                           │
    [Tier-1 Wide+Deep Shared Trunk]           │
    h = HardSwish(W_trunk · x + b_trunk)      │
    z = [x_dense(32) ; h(H)]                  │
                  │                           │
                  ▼                           │
    [Fused Parallel Head Bank]                │
    1 tiled SIMD GEMV -> all Choice / Score / Noul logits at once
    Per-head temperature calibration + System-2 escalation flag
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full breakdown of the feature encoder, Wide+Deep residual layout, `aarch64` NEON 4-row tiling and `x86_64` AVX2+FMA dot kernels, ordinal score loss, temperature calibration, and the `.kref` binary format.

---

## Examples & Verification

```bash
# Run unit tests, integration tests, doctests, and the strict 0-allocation test
cargo test --all-targets
cargo test --doc

# General-purpose support ticket router (Choice + Score + Noul)
cargo run --example ticket_router

# Custom HTTP routing schema + int8 .kref serialization roundtrip
cargo run --example custom_schema

# Klarion Guard web-defense preset demo
cargo run --example web_gateway
```

## Paper & Reproducibility

The full technical paper (arXiv LaTeX source, bibliography, vector figures, and compiled PDF) lives in [`paper/`](paper/):

- Source: [`paper/main.tex`](paper/main.tex) and [`paper/references.bib`](paper/references.bib)
- Compiled PDF: [`paper/klarion-reflex.pdf`](paper/klarion-reflex.pdf)
- arXiv upload bundle (`\pdfoutput=1` + pre-compiled `main.bbl`): [`paper/arxiv-submission.tar.gz`](paper/arxiv-submission.tar.gz)
- Public benchmark reproduction (CSIC 2010 HTTP, AG News, SST-5, L1 cache cliff, and cascade ablations):

```bash
bash paper/scripts/fetch_datasets.sh ./datasets
cargo run --release --bin paper-eval -- ./datasets ./paper/results
```

## License

MIT (see [`LICENSE`](LICENSE)).
