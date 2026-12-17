# Klarion Reflex Architecture

Klarion Reflex is Klarion Security's general-purpose, local, non-autoregressive **System-1 multi-head classifier architecture**. It was built to classify web requests at scale inside Klarion Guard, and factored cleanly so any Rust, C, or C++ service can use the same engine for routing, triage, scoring, or inline request filtering.

## Why a Local System-1 Engine?

Discriminative decision models like TypeSafe AI's Jev showed why software-facing classification shouldn't look like chat generation: instead of prompting an LLM to emit fragile JSON token-by-token, a single non-autoregressive pass maps input state directly into parallel, calibrated typed outputs (`Choice`, `Score`, `Noul`).

The catch is the network hop. Calling a remote decision API costs 50–500 ms per request. Inline HTTP proxies, reverse-proxy filters, Axum middleware, and high-throughput routers operate on microsecond budgets and cannot wait on an outbound RPC for every request.

Klarion Reflex keeps that multi-head calibrated interface and compiles the entire forward pass down to **zero-allocation, L1-cache-resident SIMD** inside your host process.

---

## Execution Pipeline

```text
Text / RecordView<'a> / HTTP RequestView<'a>  (borrowed slices, zero copy)
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 0 — Fused Single-Pass Feature Encoder (FSPFE)               │
│  • Domain-agnostic RecordView / text encoder OR HTTP RequestView  │
│  • Bounded 256 KiB scan (deterministic p99 tail latency)          │
│  • 32 dense slots: caller numerics & text shape, OR HTTP/JA4H,    │
│    Shannon & Rényi-2 entropy, zero-width stripping & probe flags  │
│  • 96 signed word + char 3/4-gram Count-Sketch lanes (L2-normed)  │
│  Output: 64-byte aligned SignalFrame ([f32; 128] = 512 bytes)     │
└───────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 1 — Tier-0 Fast Reflex Cascade (Optional Early Exit)        │
│  • Single SIMD GEMV: logits = W_t0 · x + b_t0                     │
│  • Per-head temperature calibration                               │
│  • If min_confidence(all heads) >= τ_exit  ──► IMMEDIATE RETURN   │
└───────────────────────────────────────────────────────────────────┘
        │ (ambiguous / borderline traffic)
        ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 2 — Tier-1 Wide+Deep Shared Trunk + Fused Head Bank         │
│  • Shared hidden bottleneck: h = HardSwish(W_trunk · x + b_trunk) │
│  • Wide+Deep residual concat: z = [x_dense(32) ; h(H)]            │
│  • Single fused 4-row-tiled SIMD GEMV computes ALL head logits:   │
│      logits = W_heads · z + b_heads                               │
└───────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 3 — Calibrated Typed Head Decoding & System-2 Escalation    │
│  • Choice<K>  -> temperature softmax, argmax, margin, confidence  │
│  • Score<L>   -> temperature softmax, expected value E[s], level  │
│  • Noul       -> temperature sigmoid, prob ∈ [0,1], triggered     │
│  • Sets `needs_escalation = true` if min_confidence < τ_escalate  │
└───────────────────────────────────────────────────────────────────┘
```

---

## Key Engineering Choices

### 1. Zero-Allocation Hot Path
Every inference buffer (`SignalFrame`, hidden activations, Wide+Deep latent vector, logit buffer, and `DecisionFrame`) lives on the stack in 64-byte cache-line aligned structs (`EvalScratch` and `DecisionFrame`). The `tests/zero_alloc.rs` suite installs a custom `#[global_allocator]` counting wrapper and asserts **0 heap allocations across 10,000 consecutive classifications**.

### 2. Why Wide + Deep (`z = [x_dense ; h]`)?
Pure linear models miss cross-feature interactions (for example, a spoofed Chrome `User-Agent` combined with missing `Sec-Fetch-*` headers and a high-entropy JSON body). Pure deep MLPs can blur sharp deterministic indicators like a `kg_canary_*` honeytoken replay. Concatenating the 32 dense telemetry channels directly alongside the `HardSwish` hidden representation gives every decision head both:
- Crisp, zero-distortion direct paths for high-signal security telemetry.
- Non-linear semantic interactions over the 96-dimensional Count-Sketch n-gram embedding.

### 3. L1-Resident 4-Row-Tiled SIMD GEMV
With `FEATURE_DIM = 128`, `hidden_dim = 32`, and `total_logits = 12` (`klarion-web-v1`), the entire Tier-1 weight table is ~19 KiB — well inside a single core's 64 KiB L1 data cache.

On `aarch64` (Apple Silicon, AWS Graviton), `gemv_f32_neon_4x` keeps the input vector `x` live in NEON registers while accumulating 4 output rows in parallel with `vfmaq_f32`, cutting load traffic by 4×. On `x86_64`, `dot_f32` runtime-dispatches to 4-accumulator AVX2+FMA (`_mm256_fmadd_ps`).

### 4. Calibration & Escalation
Uncalibrated neural logits are notoriously overconfident. Klarion Reflex includes a pure-Rust post-hoc **temperature scaling** optimizer (`src/train.rs`) that tunes a dedicated temperature `T_h` per head on a held-out validation split to minimize Negative Log-Likelihood (NLL) and reports 10-bin Expected Calibration Error (ECE) and Brier score.

For `Score` heads, training uses a unimodal ordinal target kernel rather than rigid one-hot cross-entropy, producing smooth probability distributions over adjacent severity levels so `ScoreAnswer::expected` behaves continuously.

### 5. `.kref` Binary Artifact Format
Trained models pack into a self-contained `.kref` byte buffer (`src/format.rs`):

| Field | Size | Purpose |
| :--- | :--- | :--- |
| Magic (`KREF`) | 4 B | File signature |
| Version & Flags | 4 B | Format version (`1`), Tier-0 presence, `f32` vs symmetric `i8` weights |
| Schema Fingerprint | 8 B | FNV-1a 64-bit hash over head kinds, names, and class labels |
| Dimensions & Escalation | 12 B | `input_dim`, `dense_dim`, `hidden_dim`, `head_count`, `escalation_threshold` |
| Schema Metadata & Temps | var | Head definitions, thresholds, per-head calibrated temperatures |
| Weight Matrices & Biases | var | Lossless `f32` or per-row symmetric `i8` quantized tensors (~3.5× smaller) |
| Trailing CRC32 | 4 B | IEEE 802.3 checksum verified before decoding |

Combined with `LiveReflex`, control planes can push newly calibrated ~7 KiB `i8` bundles to edge proxies and hot-swap them atomically with zero downtime.
