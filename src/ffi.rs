//! Stable C11 FFI for embedding Klarion Reflex in C++, C, Go, Python, and Node.js.

use core::ffi::c_char;
use core::slice;
use std::sync::OnceLock;

use crate::features::{HttpMethod, RequestView, SignalFrame};
use crate::model::{EvalScratch, ReflexEngine};
use crate::preset::{decode_web_verdict, default_klarion_engine, klarion_web_schema};
use crate::primitives::DecisionFrame;

#[inline]
fn klarion_web_fingerprint() -> u64 {
    static FP: OnceLock<u64> = OnceLock::new();
    *FP.get_or_init(|| klarion_web_schema().fingerprint)
}

/// Opaque handle to a compiled [`ReflexEngine`].
pub struct KlarionReflexHandle {
    engine: ReflexEngine,
}

/// C-compatible key/value header pair (UTF-8, non-owning).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KlarionHeader {
    pub name: *const c_char,
    pub name_len: usize,
    pub value: *const c_char,
    pub value_len: usize,
}

/// C-compatible zero-copy HTTP request descriptor.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KlarionRequestC {
    pub method: *const c_char,
    pub method_len: usize,
    pub path: *const c_char,
    pub path_len: usize,
    pub query: *const c_char,
    pub query_len: usize,
    pub http_version: u8,
    pub has_verified_identity: u8,
    pub recent_burst_rpm: u32,
    pub headers: *const KlarionHeader,
    pub headers_len: usize,
    pub body: *const u8,
    pub body_len: usize,
}

/// Flat C-compatible verdict returned by `klarion_reflex_classify_web`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct KlarionWebVerdictC {
    /// `0=Human, 1=BenignBot, 2=AiAgent, 3=CredentialStuffer, 4=ExploitProbe`
    pub traffic_class: u8,
    /// `0=Allow, 1=Challenge, 2=Honeypot, 3=Block`
    pub action: u8,
    /// `0=Tier0FastReflex, 1=Tier1SharedTrunk`
    pub tier: u8,
    pub needs_escalation: u8,
    pub traffic_probs: [f32; 5],
    pub traffic_confidence: f32,
    pub traffic_margin: f32,
    pub threat_expected: f32,
    pub threat_level: u8,
    pub canary_prob: f32,
    pub step_up_prob: f32,
    pub ja4h_hash: u64,
    pub fast_flags: u32,
}

/// Create a handle backed by the built-in calibrated `klarion-web-v1` engine.
#[no_mangle]
pub extern "C" fn klarion_reflex_new_default() -> *mut KlarionReflexHandle {
    let handle = Box::new(KlarionReflexHandle {
        engine: default_klarion_engine().clone(),
    });
    Box::into_raw(handle)
}

/// Load a compiled `.kref` binary bundle from memory. Returns NULL on error.
///
/// # Safety
/// `bytes` must point to at least `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn klarion_reflex_from_kref(
    bytes: *const u8,
    len: usize,
) -> *mut KlarionReflexHandle {
    if bytes.is_null() || len == 0 {
        return core::ptr::null_mut();
    }
    let slice = slice::from_raw_parts(bytes, len);
    match ReflexEngine::from_kref_bytes(slice) {
        Ok(engine) => Box::into_raw(Box::new(KlarionReflexHandle { engine })),
        Err(_) => core::ptr::null_mut(),
    }
}

/// Free a [`KlarionReflexHandle`]. Passing NULL is a safe no-op.
///
/// # Safety
/// `handle` must be NULL or a pointer previously returned by `klarion_reflex_new_default`
/// or `klarion_reflex_from_kref`, and must not be freed twice.
#[no_mangle]
pub unsafe extern "C" fn klarion_reflex_free(handle: *mut KlarionReflexHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Classify a [`KlarionRequestC`] with the `klarion-web-v1` schema into `out`.
/// Returns `0` on success, `-1` on invalid pointer, `-2` if the loaded engine's
/// schema does not match `klarion-web-v1`.
///
/// # Safety
/// `handle`, `req`, and `out` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn klarion_reflex_classify_web(
    handle: *const KlarionReflexHandle,
    req: *const KlarionRequestC,
    out: *mut KlarionWebVerdictC,
) -> i32 {
    if handle.is_null() || req.is_null() || out.is_null() {
        return -1;
    }
    let engine = &(*handle).engine;
    if engine.schema().fingerprint != klarion_web_fingerprint() {
        return -2;
    }
    let r = &*req;

    let method = HttpMethod::from_bytes(ptr_bytes(r.method as *const u8, r.method_len));
    let path = ptr_str(r.path, r.path_len);
    let query = ptr_str(r.query, r.query_len);
    let body = ptr_bytes(r.body, r.body_len);

    let mut view = RequestView::new(method, path)
        .with_http_version(if r.http_version == 0 { 20 } else { r.http_version })
        .with_body(body)
        .with_verified_identity(r.has_verified_identity != 0)
        .with_burst_rpm(r.recent_burst_rpm);
    if !query.is_empty() {
        view.query = query;
    }

    if !r.headers.is_null() && r.headers_len > 0 {
        let hdrs = slice::from_raw_parts(r.headers, r.headers_len);
        for h in hdrs {
            view = view.header(ptr_str(h.name, h.name_len), ptr_str(h.value, h.value_len));
        }
    }

    let mut scratch = EvalScratch::default();
    let mut frame = DecisionFrame::default();
    engine.classify_into(&view, &mut scratch, &mut frame);
    let verdict = decode_web_verdict(&frame);

    *out = KlarionWebVerdictC {
        traffic_class: verdict.traffic.choice as u8,
        action: verdict.action as u8,
        tier: verdict.tier as u8,
        needs_escalation: verdict.needs_escalation as u8,
        traffic_probs: verdict.traffic.probs,
        traffic_confidence: verdict.traffic.confidence,
        traffic_margin: verdict.traffic.margin,
        threat_expected: verdict.threat.expected,
        threat_level: verdict.threat.level as u8,
        canary_prob: verdict.is_canary_replay.prob,
        step_up_prob: verdict.needs_step_up.prob,
        ja4h_hash: verdict.ja4h_hash,
        fast_flags: verdict.fast_flags,
    };
    0
}

/// Classify a pre-extracted 128-float [`SignalFrame`] directly (skips HTTP scan).
///
/// # Safety
/// `handle`, `features_128`, and `out` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn klarion_reflex_classify_features(
    handle: *const KlarionReflexHandle,
    features_128: *const f32,
    out: *mut KlarionWebVerdictC,
) -> i32 {
    if handle.is_null() || features_128.is_null() || out.is_null() {
        return -1;
    }
    let engine = &(*handle).engine;
    if engine.schema().fingerprint != klarion_web_fingerprint() {
        return -2;
    }
    let mut signal = SignalFrame::default();
    let src = slice::from_raw_parts(features_128, 128);
    signal.features.copy_from_slice(src);

    let mut scratch = EvalScratch::default();
    let mut frame = DecisionFrame::default();
    engine.classify_frame_into(&signal, &mut scratch, &mut frame);
    let verdict = decode_web_verdict(&frame);

    *out = KlarionWebVerdictC {
        traffic_class: verdict.traffic.choice as u8,
        action: verdict.action as u8,
        tier: verdict.tier as u8,
        needs_escalation: verdict.needs_escalation as u8,
        traffic_probs: verdict.traffic.probs,
        traffic_confidence: verdict.traffic.confidence,
        traffic_margin: verdict.traffic.margin,
        threat_expected: verdict.threat.expected,
        threat_level: verdict.threat.level as u8,
        canary_prob: verdict.is_canary_replay.prob,
        step_up_prob: verdict.needs_step_up.prob,
        ja4h_hash: verdict.ja4h_hash,
        fast_flags: verdict.fast_flags,
    };
    0
}

/// Return a NUL-terminated static string naming the active SIMD backend.
#[no_mangle]
pub extern "C" fn klarion_reflex_simd_backend() -> *const c_char {
    #[cfg(target_arch = "aarch64")]
    {
        c"aarch64-neon-fma".as_ptr()
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return c"x86_64-avx2-fma".as_ptr();
        }
        c"x86_64-scalar-autovec".as_ptr()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        c"scalar-autovec".as_ptr()
    }
}

unsafe fn ptr_bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    }
}

unsafe fn ptr_str<'a>(ptr: *const c_char, len: usize) -> &'a str {
    if ptr.is_null() || len == 0 {
        return "";
    }
    let bytes = slice::from_raw_parts(ptr as *const u8, len);
    core::str::from_utf8(bytes).unwrap_or("")
}
