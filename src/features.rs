//! Zero-copy feature encoders for general text, structured key-value records,
//! and high-throughput HTTP web requests.
//!
//! Everything in here funnels into the same 64-byte aligned `SignalFrame`
//! (`32` dense slots + `96` signed Count-Sketch n-gram lanes = `128` floats).
//! Keeping the representation fixed at 128 floats is deliberate: it's an exact
//! multiple of 16 `f32` lanes (four NEON registers / two AVX2 registers) and
//! sits inside 8 cache lines, with zero heap allocation from raw bytes to logits.

/// Hard cap on body scanning (256 KiB). Keeps tail latency bounded even if
/// someone throws a 50 MB upload at an inline proxy.
pub const MAX_SCAN_BYTES: usize = 256 * 1024;

/// Dense hand-crafted / numeric signal slots (`features[0..32]`).
pub const DENSE_DIM: usize = 32;

/// Signed Count-Sketch subword/byte n-gram embedding slots (`features[32..128]`).
pub const SKETCH_DIM: usize = 96;

/// Total input dimension (`32 + 96 = 128`).
pub const FEATURE_DIM: usize = DENSE_DIM + SKETCH_DIM;

/// Max inline headers/fields you can chain on the stack before using a borrowed slice.
pub const MAX_INLINE_HEADERS: usize = 32;
pub const MAX_INLINE_FIELDS: usize = 32;

// Bitmask flags populated during HTTP scanning so callers can branch cheaply
// or log deterministic telemetry without re-parsing the request.
pub const FLAG_CANARY_REPLAY: u32 = 1 << 0;
pub const FLAG_METHOD_OVERRIDE_SMUGGLE: u32 = 1 << 1;
pub const FLAG_ZERO_WIDTH_OBFUSCATION: u32 = 1 << 2;
pub const FLAG_EXPLOIT_SIGNATURE: u32 = 1 << 3;
pub const FLAG_AUTOMATION_UA: u32 = 1 << 4;
pub const FLAG_BROWSER_BASELINE_COMPLETE: u32 = 1 << 5;
pub const FLAG_AUTH_SURFACE: u32 = 1 << 6;
pub const FLAG_VERIFIED_IDENTITY: u32 = 1 << 7;

/// 64-byte aligned feature vector fed directly into `ReflexEngine`.
///
/// If you're running in eBPF/XDP, an Envoy filter, or a custom ML pipeline and
/// already have numeric features in hand, fill `SignalFrame::features` yourself
/// and call `engine.classify_frame_into(...)` to skip parsing completely.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct SignalFrame {
    pub features: [f32; FEATURE_DIM],
    pub ja4h_hash: u64,
    pub fast_flags: u32,
    pub bytes_scanned: u32,
}

impl Default for SignalFrame {
    fn default() -> Self {
        Self {
            features: [0.0; FEATURE_DIM],
            ja4h_hash: 0,
            fast_flags: 0,
            bytes_scanned: 0,
        }
    }
}

impl SignalFrame {
    #[inline]
    pub fn reset(&mut self) {
        self.features = [0.0; FEATURE_DIM];
        self.ja4h_hash = 0;
        self.fast_flags = 0;
        self.bytes_scanned = 0;
    }

    /// Convenience constructor when you already have a precomputed feature vector.
    #[inline]
    pub fn from_features(features: [f32; FEATURE_DIM]) -> Self {
        Self {
            features,
            ja4h_hash: 0,
            fast_flags: 0,
            bytes_scanned: 0,
        }
    }
}

// ============================================================================
// General-Purpose Text & Structured Record Views (Domain-Agnostic)
// ============================================================================

/// Zero-copy general-purpose input for classifying arbitrary text, JSON blobs,
/// support tickets, agent tool calls, or structured telemetry records.
///
/// Mixes optional free-form text, key-value string fields (hashed with
/// field-scoped seeds so `"status=error"` doesn't collide with `"body=error"`),
/// and up to 16 caller-supplied dense numeric features (`numeric(0..16, val)`).
#[derive(Clone, Copy, Debug)]
pub struct RecordView<'a> {
    pub text: &'a str,
    fields: [(&'a str, &'a str); MAX_INLINE_FIELDS],
    fields_len: usize,
    external_fields: &'a [(&'a str, &'a str)],
    numerics: [f32; 16],
}

impl<'a> Default for RecordView<'a> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> RecordView<'a> {
    #[inline]
    pub fn new() -> Self {
        Self {
            text: "",
            fields: [("", ""); MAX_INLINE_FIELDS],
            fields_len: 0,
            external_fields: &[],
            numerics: [0.0; 16],
        }
    }

    #[inline]
    pub fn from_text(text: &'a str) -> Self {
        let mut r = Self::new();
        r.text = text;
        r
    }

    #[inline]
    pub fn with_text(mut self, text: &'a str) -> Self {
        self.text = text;
        self
    }

    /// Attach a key-value string field on the stack (zero heap allocation).
    #[inline]
    pub fn field(mut self, key: &'a str, value: &'a str) -> Self {
        if self.fields_len < MAX_INLINE_FIELDS {
            self.fields[self.fields_len] = (key, value);
            self.fields_len += 1;
        }
        self
    }

    /// Borrow an external slice of key-value fields directly.
    #[inline]
    pub fn with_fields(mut self, fields: &'a [(&'a str, &'a str)]) -> Self {
        self.external_fields = fields;
        self
    }

    /// Set a domain-specific numeric signal in slot `0..16` (e.g., order amount,
    /// latency ms, token count, retry count, account age).
    #[inline]
    pub fn numeric(mut self, slot: usize, value: f32) -> Self {
        if slot < 16 {
            self.numerics[slot] = value;
        }
        self
    }

    #[inline(always)]
    pub fn fields(&self) -> &[(&'a str, &'a str)] {
        if !self.external_fields.is_empty() {
            self.external_fields
        } else {
            &self.fields[..self.fields_len]
        }
    }
}

/// Encode raw UTF-8 text into a [`SignalFrame`] in one allocation-free pass.
///
/// Great for drop-in Jev-style classification of messages, logs, prompts, or
/// JSON payloads without dragging in a BPE tokenizer.
#[inline]
pub fn encode_text(text: &str, out: &mut SignalFrame) {
    let rec = RecordView::from_text(text);
    encode_record(&rec, out);
}

/// Encode a general [`RecordView`] (text + key/value fields + numeric slots)
/// into a 64-byte aligned [`SignalFrame`].
pub fn encode_record(rec: &RecordView<'_>, out: &mut SignalFrame) {
    out.reset();
    let (record_hash, total_bytes) = encode_record_into_slice(rec, &mut out.features);
    out.ja4h_hash = record_hash;
    out.bytes_scanned = total_bytes;
}

/// Encode raw UTF-8 text into a caller-supplied feature slice (`len >= DENSE_DIM`)
/// in a single pass with zero heap allocations.
#[inline]
pub fn encode_text_into_slice(text: &str, out_features: &mut [f32]) {
    let rec = RecordView::from_text(text);
    encode_record_into_slice(&rec, out_features);
}

/// Encode a general [`RecordView`] into any caller-supplied feature slice
/// (`len >= DENSE_DIM`) in a single pass with zero heap allocations.
/// Returns `(record_hash, bytes_scanned)`.
pub fn encode_record_into_slice(rec: &RecordView<'_>, f: &mut [f32]) -> (u64, u32) {
    assert!(f.len() >= DENSE_DIM, "feature slice must be at least DENSE_DIM floats");
    f.fill(0.0);
    let sketch_dim = f.len() - DENSE_DIM;

    // Slots 0..16 belong to caller-provided numeric features untouched.
    f[..16].copy_from_slice(&rec.numerics);

    let text_b = rec.text.as_bytes();
    let capped_len = text_b.len().min(MAX_SCAN_BYTES);
    let text_slice = &text_b[..capped_len];
    let fields = rec.fields();

    // Basic shape statistics on the text body (slots 16..32). These help the
    // dense skip-path pick up shouting/urgency, question marks, code/JSON
    // payloads, numbers, and length without burning sketch capacity.
    let mut upper = 0u32;
    let mut digits = 0u32;
    let mut excl = 0u32;
    let mut qmark = 0u32;
    let mut words = 0u32;
    let mut in_word = false;
    let mut non_ascii = 0u32;
    let mut braces = 0u32;

    for &b in text_slice {
        if b.is_ascii_uppercase() {
            upper += 1;
        } else if b.is_ascii_digit() {
            digits += 1;
        } else if b == b'!' {
            excl += 1;
        } else if b == b'?' {
            qmark += 1;
        } else if matches!(b, b'{' | b'}' | b'[' | b']') {
            braces += 1;
        } else if b >= 0x80 {
            non_ascii += 1;
        }

        let is_ws = b.is_ascii_whitespace();
        if !is_ws && !in_word {
            words += 1;
            in_word = true;
        } else if is_ws {
            in_word = false;
        }
    }

    let inv_len = if capped_len > 0 {
        1.0 / capped_len as f32
    } else {
        0.0
    };
    let (shannon, renyi2, pct_enc, special) = compute_payload_stats(&[], &text_slice[..capped_len.min(4096)]);

    f[16] = ((capped_len as f32 + 1.0).ln() / 10.0).min(1.5);
    f[17] = ((words as f32 + 1.0).ln() / 8.0).min(1.5);
    f[18] = (upper as f32 * inv_len * 2.0).min(1.5);
    f[19] = (digits as f32 * inv_len * 3.0).min(1.5);
    f[20] = (excl as f32).min(5.0) * 0.25;
    f[21] = (qmark as f32).min(5.0) * 0.25;
    f[22] = (braces as f32 * inv_len * 8.0).min(1.5);
    f[23] = (non_ascii as f32 * inv_len * 2.0).min(1.5);
    f[24] = (fields.len() as f32 / 16.0).min(2.0);
    f[25] = (shannon * 0.125).clamp(0.0, 1.0);
    f[26] = (renyi2 * 0.125).clamp(0.0, 1.0);
    f[27] = pct_enc;
    f[28] = special;

    // Hash both word tokens AND character 3/4-grams into the 96-dim Count-Sketch.
    // Words catch exact intent ("refund", "cancel", "invoice"); char n-grams
    // handle typos, plurals, and morphological variants automatically.
    let sketch_sample = &text_slice[..capped_len.min(4096)];
    hash_words_into_sketch(sketch_sample, 0x517C_C1B7_2722_0A95, &mut f[DENSE_DIM..]);
    hash_ngrams_into_sketch(sketch_sample, 0x9E37_79B9_7F4A_7C15, &mut f[DENSE_DIM..]);

    // Hash each structured key=value field with a key-derived seed so identical
    // values under different keys project into distinct directions.
    let mut record_hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut total_bytes = capped_len;
    for &(k, v) in fields {
        let kb = k.as_bytes();
        let vb = v.as_bytes();
        total_bytes += kb.len() + vb.len();
        let mut kseed = 0xA076_1D64_78BD_642Fu64;
        for &c in kb {
            let lc = c.to_ascii_lowercase() as u64;
            kseed = mix64(kseed ^ lc);
            record_hash = (record_hash ^ lc).wrapping_mul(0x0000_0100_0000_01B3);
        }
        // Whole value token (exact match for enums like plan="enterprise")
        let mut vh = kseed;
        for &c in vb {
            vh = mix64(vh ^ (c.to_ascii_lowercase() as u64));
        }
        if sketch_dim > 0 {
            let idx = (vh as usize) % sketch_dim;
            let sign = if (vh >> 63) == 0 { 1.5f32 } else { -1.5f32 };
            f[DENSE_DIM + idx] += sign;

            hash_words_into_sketch(vb, kseed.rotate_left(13), &mut f[DENSE_DIM..]);
            hash_ngrams_into_sketch(vb, kseed.rotate_left(29), &mut f[DENSE_DIM..]);
        }
    }

    normalize_sketch(&mut f[DENSE_DIM..]);
    (record_hash, total_bytes as u32)
}

// ============================================================================
// High-Throughput HTTP / Web-Request View
// ============================================================================

/// HTTP method normalized for zero-copy classification.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum HttpMethod {
    #[default]
    Get = 0,
    Post = 1,
    Put = 2,
    Delete = 3,
    Patch = 4,
    Head = 5,
    Options = 6,
    Other = 7,
}

impl HttpMethod {
    #[inline(always)]
    pub fn from_bytes(b: &[u8]) -> Self {
        match b {
            b"GET" | b"get" => Self::Get,
            b"POST" | b"post" => Self::Post,
            b"PUT" | b"put" => Self::Put,
            b"DELETE" | b"delete" => Self::Delete,
            b"PATCH" | b"patch" => Self::Patch,
            b"HEAD" | b"head" => Self::Head,
            b"OPTIONS" | b"options" => Self::Options,
            _ => Self::Other,
        }
    }

    #[inline(always)]
    pub fn is_safe(self) -> bool {
        matches!(self, Self::Get | Self::Head | Self::Options)
    }

    #[inline(always)]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Delete => "DELETE",
            Self::Patch => "PATCH",
            Self::Head => "HEAD",
            Self::Options => "OPTIONS",
            Self::Other => "OTHER",
        }
    }
}

/// Zero-copy borrowed view of an incoming HTTP request.
///
/// Works for any web workload: L7 routing, cache-bypass decisions, API tiering,
/// bot/scraper filtering, or WAF/anti-agent enforcement.
#[derive(Clone, Copy, Debug)]
pub struct RequestView<'a> {
    pub method: HttpMethod,
    pub path: &'a str,
    pub query: &'a str,
    /// Encoded as `10` (HTTP/1.0), `11` (1.1), `20` (HTTP/2), `30` (HTTP/3).
    pub http_version: u8,
    /// Borrowed slice straight from your HTTP parser (used instead of inline headers if non-empty).
    pub external_headers: &'a [(&'a str, &'a str)],
    inline_headers: [(&'a str, &'a str); MAX_INLINE_HEADERS],
    inline_len: usize,
    pub body: &'a [u8],
    pub has_verified_identity: bool,
    /// Optional rolling request rate from the same IP/fingerprint window (`0` if untracked).
    pub recent_burst_rpm: u32,
}

impl<'a> RequestView<'a> {
    #[inline]
    pub fn new(method: HttpMethod, path_and_query: &'a str) -> Self {
        let (path, query) = match path_and_query.split_once('?') {
            Some((p, q)) => (p, q),
            None => (path_and_query, ""),
        };
        Self {
            method,
            path,
            query,
            http_version: 20,
            external_headers: &[],
            inline_headers: [("", ""); MAX_INLINE_HEADERS],
            inline_len: 0,
            body: &[],
            has_verified_identity: false,
            recent_burst_rpm: 0,
        }
    }

    #[inline]
    pub fn get(path_and_query: &'a str) -> Self {
        Self::new(HttpMethod::Get, path_and_query)
    }

    #[inline]
    pub fn post(path_and_query: &'a str) -> Self {
        Self::new(HttpMethod::Post, path_and_query)
    }

    #[inline]
    pub fn put(path_and_query: &'a str) -> Self {
        Self::new(HttpMethod::Put, path_and_query)
    }

    #[inline]
    pub fn delete(path_and_query: &'a str) -> Self {
        Self::new(HttpMethod::Delete, path_and_query)
    }

    #[inline]
    pub fn with_http_version(mut self, version: u8) -> Self {
        self.http_version = version;
        self
    }

    #[inline]
    pub fn header(mut self, name: &'a str, value: &'a str) -> Self {
        if self.inline_len < MAX_INLINE_HEADERS {
            self.inline_headers[self.inline_len] = (name, value);
            self.inline_len += 1;
        }
        self
    }

    #[inline]
    pub fn with_headers(mut self, headers: &'a [(&'a str, &'a str)]) -> Self {
        self.external_headers = headers;
        self
    }

    #[inline]
    pub fn with_body(mut self, body: &'a [u8]) -> Self {
        self.body = body;
        self
    }

    #[inline]
    pub fn with_verified_identity(mut self, verified: bool) -> Self {
        self.has_verified_identity = verified;
        self
    }

    #[inline]
    pub fn with_burst_rpm(mut self, rpm: u32) -> Self {
        self.recent_burst_rpm = rpm;
        self
    }

    #[inline(always)]
    pub fn headers(&self) -> &[(&'a str, &'a str)] {
        if !self.external_headers.is_empty() {
            self.external_headers
        } else {
            &self.inline_headers[..self.inline_len]
        }
    }
}

/// Fused single-pass HTTP request encoder: turns a borrowed [`RequestView`]
/// into a 64-byte aligned [`SignalFrame`] with zero heap allocations.
pub fn encode_request(req: &RequestView<'_>, out: &mut SignalFrame) {
    out.reset();
    let (ja4h, flags, bytes_scanned) = encode_request_into_slice(req, &mut out.features);
    out.ja4h_hash = ja4h;
    out.fast_flags = flags;
    out.bytes_scanned = bytes_scanned;
}

/// Fused single-pass HTTP request encoder writing directly into any caller-supplied
/// feature slice (`len >= DENSE_DIM`) with zero heap allocations.
/// Returns `(ja4h_hash, fast_flags, bytes_scanned)`.
pub fn encode_request_into_slice(req: &RequestView<'_>, f: &mut [f32]) -> (u64, u32, u32) {
    assert!(f.len() >= DENSE_DIM, "feature slice must be at least DENSE_DIM floats");
    f.fill(0.0);

    // -- Structural method / version / path shape --
    f[0] = match req.method {
        HttpMethod::Get | HttpMethod::Head | HttpMethod::Options => 0.0,
        HttpMethod::Post => 0.5,
        HttpMethod::Put | HttpMethod::Patch => 0.75,
        HttpMethod::Delete | HttpMethod::Other => 1.0,
    };
    f[1] = if req.method == HttpMethod::Post { 1.0 } else { 0.0 };
    f[2] = match req.http_version {
        10 => 1.0, // HTTP/1.0 in 2026 is almost always a raw socket script or scanner
        11 => 0.4,
        20 => 0.0,
        30 => -0.1,
        _ => 0.5,
    };

    let path_b = req.path.as_bytes();
    let query_b = req.query.as_bytes();
    let body_cap = req.body.len().min(MAX_SCAN_BYTES);
    let body_b = &req.body[..body_cap];

    let mut path_depth = 0u32;
    for &b in path_b {
        if b == b'/' {
            path_depth += 1;
        }
    }
    let mut query_params = if query_b.is_empty() { 0u32 } else { 1u32 };
    for &b in query_b {
        if b == b'&' {
            query_params += 1;
        }
    }

    f[3] = ((path_b.len() as f32) / 128.0).min(2.0);
    f[4] = ((path_depth as f32) / 8.0).min(2.0);
    f[5] = ((query_b.len() as f32) / 256.0).min(2.0);
    f[6] = ((query_params as f32) / 12.0).min(2.0);
    f[7] = if body_b.is_empty() {
        0.0
    } else {
        ((body_b.len() as f32 + 1.0).ln() / 12.5).min(1.5)
    };

    // -- Headers: JA4H-style order fingerprint, browser baseline, UA & canary --
    let headers = req.headers();
    let mut ja4h: u64 = 0xcbf2_9ce4_8422_2325 ^ (req.method as u64);
    let mut has_accept_lang = false;
    let mut has_accept_enc = false;
    let mut has_sec_fetch = false;
    let mut has_sec_ch_ua = false;
    let mut has_cookie = false;
    let mut has_auth = false;
    let mut has_referer = false;
    let mut has_user_agent = false;
    let mut xff_hops = 0u32;
    let mut method_override_smuggle = false;
    let mut automation_ua_score = 0.0f32;
    let mut ai_agent_ua_score = 0.0f32;
    let mut benign_bot_ua_score = 0.0f32;
    let mut browser_ua_score = 0.0f32;
    let mut canary_hit = false;
    let mut header_zero_width = 0u32;

    for &(name, value) in headers {
        let nb = name.as_bytes();
        let vb = value.as_bytes();

        // Preserve wire order in the JA4H hash; headless clients often send
        // valid header names in a dead-giveaway alphabetical order.
        for &c in nb {
            ja4h ^= c.to_ascii_lowercase() as u64;
            ja4h = ja4h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        ja4h ^= b',' as u64;
        ja4h = ja4h.wrapping_mul(0x0000_0100_0000_01B3);

        if contains_bytes(vb, b"kg_canary_") {
            canary_hit = true;
        }
        header_zero_width += count_zero_width(vb);

        if eq_ascii_icase(nb, b"accept-language") {
            has_accept_lang = true;
        } else if eq_ascii_icase(nb, b"accept-encoding") {
            has_accept_enc = true;
        } else if starts_with_ascii_icase(nb, b"sec-fetch-") {
            has_sec_fetch = true;
        } else if starts_with_ascii_icase(nb, b"sec-ch-ua") {
            has_sec_ch_ua = true;
        } else if eq_ascii_icase(nb, b"cookie") {
            has_cookie = true;
        } else if eq_ascii_icase(nb, b"authorization") {
            has_auth = true;
        } else if eq_ascii_icase(nb, b"referer") {
            has_referer = true;
        } else if eq_ascii_icase(nb, b"x-forwarded-for") {
            xff_hops = 1 + vb.iter().filter(|&&c| c == b',').count() as u32;
        } else if eq_ascii_icase(nb, b"x-http-method-override")
            || eq_ascii_icase(nb, b"x-method-override")
        {
            // Flag safe-to-unsafe smuggling (e.g. GET masquerading as DELETE)
            let target = HttpMethod::from_bytes(vb.trim_ascii());
            if req.method.is_safe() && !target.is_safe() {
                method_override_smuggle = true;
            }
        } else if eq_ascii_icase(nb, b"user-agent") {
            has_user_agent = true;
            score_user_agent(
                vb,
                &mut browser_ua_score,
                &mut benign_bot_ua_score,
                &mut automation_ua_score,
                &mut ai_agent_ua_score,
            );
            hash_ngrams_into_sketch(vb, 0x9E37_79B9_7F4A_7C15, &mut f[DENSE_DIM..]);
        }
    }

    let missing_browser_headers = (!has_accept_lang as u32)
        + (!has_accept_enc as u32)
        + (!has_sec_fetch as u32)
        + (!has_sec_ch_ua as u32);

    f[8] = ((headers.len() as f32) / 16.0).min(2.0);
    f[9] = (missing_browser_headers as f32) / 4.0;
    f[10] = if has_user_agent { 0.0 } else { 1.0 };
    f[11] = browser_ua_score;
    f[12] = benign_bot_ua_score;
    f[13] = automation_ua_score;
    f[14] = ai_agent_ua_score;
    f[15] = if has_cookie { 1.0 } else { 0.0 };
    f[16] = if has_auth { 1.0 } else { 0.0 };
    f[17] = if has_referer { 1.0 } else { 0.0 };
    f[18] = ((xff_hops as f32) / 4.0).min(2.0);
    f[19] = if method_override_smuggle { 1.0 } else { 0.0 };
    f[20] = if req.has_verified_identity { 1.0 } else { 0.0 };
    f[21] = if req.recent_burst_rpm == 0 {
        0.0
    } else {
        ((req.recent_burst_rpm as f32 + 1.0).ln() / 7.5).min(2.0)
    };

    // -- Path, query & bounded body scan --
    let mut sqli_hits = 0u32;
    let mut ssrf_hits = 0u32;
    let mut proto_hits = 0u32;
    let mut traversal_hits = 0u32;
    let mut xss_ssti_hits = 0u32;
    let auth_surface = is_auth_path(path_b) as u32;
    let mut zero_width_hits = header_zero_width;

    if !canary_hit
        && (contains_bytes(path_b, b"kg_canary_")
            || contains_bytes(query_b, b"kg_canary_")
            || contains_bytes(body_b, b"kg_canary_"))
    {
        canary_hit = true;
    }

    for segment in [path_b, query_b, body_b] {
        if segment.is_empty() {
            continue;
        }
        zero_width_hits += count_zero_width(segment);
        scan_probe_indicators(
            segment,
            &mut sqli_hits,
            &mut ssrf_hits,
            &mut proto_hits,
            &mut traversal_hits,
            &mut xss_ssti_hits,
        );
    }

    // Cap sketch & entropy work on the body at 4 KiB so p99 latency never blows
    // up on large JSON/form POSTs. Probe scanning above still covers all 256 KiB.
    let sketch_body = &body_b[..body_b.len().min(4096)];
    hash_ngrams_into_sketch(path_b, 0xA076_1D64_78BD_642F, &mut f[DENSE_DIM..]);
    hash_ngrams_into_sketch(query_b, 0xE703_7ED1_A0B4_28DB, &mut f[DENSE_DIM..]);
    hash_ngrams_into_sketch(sketch_body, 0x8EBC_6AF0_9C88_C6E3, &mut f[DENSE_DIM..]);

    let (shannon_ent, renyi2_ent, pct_encoded, special_ratio) =
        compute_payload_stats(query_b, sketch_body);

    f[22] = (sqli_hits as f32).min(4.0) * 0.5;
    f[23] = (ssrf_hits as f32).min(4.0) * 0.5;
    f[24] = (proto_hits as f32).min(4.0) * 0.5;
    f[25] = (traversal_hits as f32).min(4.0) * 0.5;
    f[26] = (xss_ssti_hits as f32).min(4.0) * 0.5;
    f[27] = if canary_hit { 1.0 } else { 0.0 };
    f[28] = if zero_width_hits > 0 {
        ((zero_width_hits as f32).ln_1p() * 0.5).min(2.0)
    } else {
        0.0
    };
    f[29] = auth_surface as f32;
    f[30] = (shannon_ent * 0.125).clamp(0.0, 1.0);
    f[31] = (0.5 * (renyi2_ent * 0.125) + 0.3 * pct_encoded + 0.2 * special_ratio).clamp(0.0, 1.5);

    normalize_sketch(&mut f[DENSE_DIM..]);

    let mut flags = 0u32;
    if canary_hit {
        flags |= FLAG_CANARY_REPLAY;
    }
    if method_override_smuggle {
        flags |= FLAG_METHOD_OVERRIDE_SMUGGLE;
    }
    if zero_width_hits > 0 {
        flags |= FLAG_ZERO_WIDTH_OBFUSCATION;
    }
    if (sqli_hits + ssrf_hits + proto_hits + traversal_hits + xss_ssti_hits) > 0 {
        flags |= FLAG_EXPLOIT_SIGNATURE;
    }
    if automation_ua_score > 0.4 || ai_agent_ua_score > 0.4 {
        flags |= FLAG_AUTOMATION_UA;
    }
    if missing_browser_headers == 0 && browser_ua_score > 0.5 {
        flags |= FLAG_BROWSER_BASELINE_COMPLETE;
    }
    if auth_surface > 0 {
        flags |= FLAG_AUTH_SURFACE;
    }
    if req.has_verified_identity {
        flags |= FLAG_VERIFIED_IDENTITY;
    }

    (ja4h, flags, (path_b.len() + query_b.len() + body_b.len()) as u32)
}

/// L2-normalize the sketch channels so a 20-byte URL and a 4 KiB payload live
/// on the same magnitude scale and don't blow up calibrated logits.
#[inline]
fn normalize_sketch(sketch: &mut [f32]) {
    let mut norm_sq = 0.0f32;
    for &v in sketch.iter() {
        norm_sq = v.mul_add(v, norm_sq);
    }
    if norm_sq > 1e-8 {
        let inv_norm = 1.0 / norm_sq.sqrt();
        for v in sketch.iter_mut() {
            *v *= inv_norm;
        }
    }
}

#[inline(always)]
fn eq_ascii_icase(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for i in 0..a.len() {
        if a[i].to_ascii_lowercase() != b[i].to_ascii_lowercase() {
            return false;
        }
    }
    true
}

#[inline(always)]
fn starts_with_ascii_icase(a: &[u8], prefix: &[u8]) -> bool {
    if a.len() < prefix.len() {
        return false;
    }
    eq_ascii_icase(&a[..prefix.len()], prefix)
}

#[inline(always)]
fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    let first = needle[0];
    let limit = haystack.len() - needle.len();
    let mut i = 0;
    while i <= limit {
        if haystack[i] == first && &haystack[i..i + needle.len()] == needle {
            return true;
        }
        i += 1;
    }
    false
}

#[inline(always)]
fn contains_ascii_icase(haystack: &[u8], lower_needle: &[u8]) -> bool {
    if lower_needle.is_empty() || haystack.len() < lower_needle.len() {
        return false;
    }
    let first = lower_needle[0];
    let limit = haystack.len() - lower_needle.len();
    let mut i = 0;
    while i <= limit {
        if haystack[i].to_ascii_lowercase() == first {
            let mut matched = true;
            for j in 1..lower_needle.len() {
                if haystack[i + j].to_ascii_lowercase() != lower_needle[j] {
                    matched = false;
                    break;
                }
            }
            if matched {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Counts UTF-8 zero-width spaces / joiners / BOMs often slipped into payloads
/// to dodge naive regex WAF rules. Fast-exits on pure ASCII slices.
#[inline(always)]
fn count_zero_width(bytes: &[u8]) -> u32 {
    let mut i = 0;
    let mut count = 0u32;
    let len = bytes.len();
    // Single pass: only inspect 3-byte sequences when we hit 0xE2 or 0xEF.
    while i < len {
        let b0 = bytes[i];
        if b0 >= 0xE0 && i + 2 < len {
            if (b0 == 0xE2 && bytes[i + 1] == 0x80 && matches!(bytes[i + 2], 0x8B..=0x8F))
                || (b0 == 0xEF && bytes[i + 1] == 0xBB && bytes[i + 2] == 0xBF)
            {
                count += 1;
                i += 3;
                continue;
            }
        }
        i += 1;
    }
    count
}

fn score_user_agent(
    ua: &[u8],
    browser: &mut f32,
    benign_bot: &mut f32,
    automation: &mut f32,
    ai_agent: &mut f32,
) {
    // Fast path: real browsers almost always start with "Mozilla/5.0" and lack
    // CLI/scanner tokens unless headless/playwright is appended.
    let starts_mozilla = starts_with_ascii_icase(ua, b"mozilla/5.0");
    if starts_mozilla {
        if contains_ascii_icase(ua, b"chrome/")
            || contains_ascii_icase(ua, b"safari/")
            || contains_ascii_icase(ua, b"firefox/")
            || contains_ascii_icase(ua, b"edg/")
        {
            *browser = 1.0;
        }
        if contains_ascii_icase(ua, b"compatible;")
            && (contains_ascii_icase(ua, b"googlebot")
                || contains_ascii_icase(ua, b"bingbot")
                || contains_ascii_icase(ua, b"duckduckbot"))
        {
            *benign_bot = 1.0;
        }
        // Only check headless/agent markers when Mozilla/5.0 UA is present
        if contains_ascii_icase(ua, b"headless")
            || contains_ascii_icase(ua, b"playwright")
            || contains_ascii_icase(ua, b"puppeteer")
            || contains_ascii_icase(ua, b"selenium")
        {
            *automation = 1.0;
            *browser *= 0.2;
        }
        if contains_ascii_icase(ua, b"agent")
            || contains_ascii_icase(ua, b"gptbot")
            || contains_ascii_icase(ua, b"claude")
            || contains_ascii_icase(ua, b"openai")
        {
            *ai_agent = 1.0;
        }
        return;
    }

    if contains_ascii_icase(ua, b"googlebot")
        || contains_ascii_icase(ua, b"bingbot")
        || contains_ascii_icase(ua, b"duckduckbot")
        || contains_ascii_icase(ua, b"uptimerobot")
        || contains_ascii_icase(ua, b"stripe/")
        || contains_ascii_icase(ua, b"github-hookshot")
    {
        *benign_bot = 1.0;
    }

    if contains_ascii_icase(ua, b"python-requests")
        || contains_ascii_icase(ua, b"python-httpx")
        || contains_ascii_icase(ua, b"aiohttp")
        || contains_ascii_icase(ua, b"curl/")
        || contains_ascii_icase(ua, b"wget/")
        || contains_ascii_icase(ua, b"go-http-client")
        || contains_ascii_icase(ua, b"axios/")
        || contains_ascii_icase(ua, b"sqlmap")
        || contains_ascii_icase(ua, b"nuclei")
        || contains_ascii_icase(ua, b"ffuf")
        || contains_ascii_icase(ua, b"nikto")
        || contains_ascii_icase(ua, b"gobuster")
        || contains_ascii_icase(ua, b"headlesschrome")
        || contains_ascii_icase(ua, b"playwright")
        || contains_ascii_icase(ua, b"puppeteer")
        || contains_ascii_icase(ua, b"selenium")
    {
        *automation = 1.0;
        *browser *= 0.2;
    }

    if contains_ascii_icase(ua, b"claude")
        || contains_ascii_icase(ua, b"anthropic")
        || contains_ascii_icase(ua, b"openai")
        || contains_ascii_icase(ua, b"gptbot")
        || contains_ascii_icase(ua, b"perplexity")
        || contains_ascii_icase(ua, b"browser-use")
        || contains_ascii_icase(ua, b"agent")
        || contains_ascii_icase(ua, b"langchain")
        || contains_ascii_icase(ua, b"crewai")
        || contains_ascii_icase(ua, b"autogpt")
        || contains_ascii_icase(ua, b"pentestgpt")
        || contains_ascii_icase(ua, b"mcp")
    {
        *ai_agent = 1.0;
    }
}

#[inline(always)]
fn is_auth_path(path: &[u8]) -> bool {
    contains_ascii_icase(path, b"/login")
        || contains_ascii_icase(path, b"/signin")
        || contains_ascii_icase(path, b"/auth")
        || contains_ascii_icase(path, b"/oauth")
        || contains_ascii_icase(path, b"/token")
        || contains_ascii_icase(path, b"/session")
}

/// Scans a slice for common exploit probe signatures.
///
/// Uses a single-pass trigger-character prefilter first so benign paths like
/// `/api/v1/projects?page=2&limit=20` skip ~90% of substring checks cleanly.
fn scan_probe_indicators(
    seg: &[u8],
    sqli: &mut u32,
    ssrf: &mut u32,
    proto: &mut u32,
    traversal: &mut u32,
    xss_ssti: &mut u32,
) {
    let mut has_sqli_trigger = false;
    let mut has_ssrf_trigger = false;
    let mut has_proto_trigger = false;
    let mut has_trav_trigger = false;
    let mut has_xss_trigger = false;

    for &b in seg {
        match b {
            b'\'' | b'(' | b' ' | b'+' | b'%' => has_sqli_trigger = true,
            b':' => has_ssrf_trigger = true,
            b'_' | b'[' => has_proto_trigger = true,
            b'<' | b'{' | b'$' => has_xss_trigger = true,
            b'.' | b'\\' => has_trav_trigger = true,
            _ => {}
        }
        // Check for `.` / `%` overlap across trigger families
        if b == b'.' {
            has_ssrf_trigger = true;
            has_proto_trigger = true;
        } else if b == b'%' {
            has_trav_trigger = true;
            has_xss_trigger = true;
        } else if b == b'_' {
            has_sqli_trigger = true;
        } else if b == b'=' {
            has_xss_trigger = true;
        }
    }

    if has_sqli_trigger
        && (contains_ascii_icase(seg, b"union select")
            || contains_ascii_icase(seg, b"union%20select")
            || contains_ascii_icase(seg, b"union+select")
            || contains_ascii_icase(seg, b"information_schema")
            || contains_ascii_icase(seg, b"' or '1'='1")
            || contains_ascii_icase(seg, b"' or 1=1")
            || contains_ascii_icase(seg, b"%27%20or%201%3d1")
            || contains_ascii_icase(seg, b"sleep(")
            || contains_ascii_icase(seg, b"pg_sleep(")
            || contains_ascii_icase(seg, b"waitfor delay"))
    {
        *sqli += 1;
    }

    if has_ssrf_trigger
        && (contains_bytes(seg, b"169.254.169.254")
            || contains_ascii_icase(seg, b"metadata.google.internal")
            || contains_ascii_icase(seg, b"169.254.170.2")
            || contains_ascii_icase(seg, b"file:///")
            || contains_ascii_icase(seg, b"gopher://")
            || contains_ascii_icase(seg, b"http://127.0.0.1")
            || contains_ascii_icase(seg, b"http://localhost"))
    {
        *ssrf += 1;
    }

    if has_proto_trigger
        && (contains_ascii_icase(seg, b"__proto__")
            || contains_ascii_icase(seg, b"constructor.prototype")
            || contains_ascii_icase(seg, b"[\"prototype\"]"))
    {
        *proto += 1;
    }

    if (has_trav_trigger || contains_bytes(seg, b"/etc/"))
        && (contains_bytes(seg, b"../")
            || contains_ascii_icase(seg, b"%2e%2e")
            || contains_ascii_icase(seg, b"/etc/passwd")
            || contains_ascii_icase(seg, b"/proc/self/environ")
            || contains_ascii_icase(seg, b"..\\"))
    {
        *traversal += 1;
    }

    if has_xss_trigger
        && (contains_ascii_icase(seg, b"<script")
            || contains_ascii_icase(seg, b"%3cscript")
            || contains_ascii_icase(seg, b"onerror=")
            || contains_bytes(seg, b"{{")
            || contains_bytes(seg, b"${jndi:"))
    {
        *xss_ssti += 1;
    }
}

/// Signed word-token Count-Sketch (splits on non-alphanumeric boundaries,
/// ignores 1-char noise, zero allocations).
#[inline]
fn hash_words_into_sketch(bytes: &[u8], seed: u64, sketch: &mut [f32]) {
    let dim = sketch.len();
    if bytes.is_empty() || dim == 0 {
        return;
    }
    let mut h = seed;
    let mut tok_len = 0usize;
    for &b in bytes {
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
            h = mix64(h ^ (b.to_ascii_lowercase() as u64));
            tok_len += 1;
        } else if tok_len >= 2 {
            let idx = (h as usize) % dim;
            let sign = if (h >> 63) == 0 { 1.25f32 } else { -1.25f32 };
            sketch[idx] += sign;
            h = seed;
            tok_len = 0;
        } else {
            h = seed;
            tok_len = 0;
        }
    }
    if tok_len >= 2 {
        let idx = (h as usize) % dim;
        let sign = if (h >> 63) == 0 { 1.25f32 } else { -1.25f32 };
        sketch[idx] += sign;
    }
}

/// Signed Count-Sketch over lowercased 3-byte and 4-byte sliding windows.
///
/// Strips UTF-8 zero-width obfuscation bytes inline as we walk the slice, so
/// we never need to allocate a cleaned copy of the string.
#[inline]
fn hash_ngrams_into_sketch(bytes: &[u8], seed: u64, sketch: &mut [f32]) {
    let dim = sketch.len();
    if bytes.len() < 3 || dim == 0 {
        return;
    }

    let mut w0 = 0u8;
    let mut w1 = 0u8;
    let mut w2 = 0u8;
    let mut seen = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        // Skip zero-width codepoints in-place (U+200B..U+200F and U+FEFF)
        if i + 2 < bytes.len() {
            let b0 = bytes[i];
            if (b0 == 0xE2 && bytes[i + 1] == 0x80 && matches!(bytes[i + 2], 0x8B..=0x8F))
                || (b0 == 0xEF && bytes[i + 1] == 0xBB && bytes[i + 2] == 0xBF)
            {
                i += 3;
                continue;
            }
        }
        let b = bytes[i].to_ascii_lowercase();
        i += 1;

        if seen >= 2 {
            let gram3 = ((w1 as u64) << 16) | ((w2 as u64) << 8) | (b as u64);
            let h3 = mix64(gram3 ^ seed);
            let idx3 = (h3 as usize) % dim;
            let sign3 = if (h3 >> 63) == 0 { 1.0f32 } else { -1.0f32 };
            sketch[idx3] += sign3;

            if seen >= 3 {
                let gram4 = ((w0 as u64) << 24) | gram3;
                let h4 = mix64(gram4 ^ seed.rotate_left(17));
                let idx4 = (h4 as usize) % dim;
                let sign4 = if (h4 >> 63) == 0 { 0.75f32 } else { -0.75f32 };
                sketch[idx4] += sign4;
            }
        }

        w0 = w1;
        w1 = w2;
        w2 = b;
        seen += 1;
    }
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Computes Shannon entropy, Rényi-2 collision entropy, percent-encoding ratio,
/// and symbol density in a single stack-histogram pass using `fast_ln`.
fn compute_payload_stats(query: &[u8], body: &[u8]) -> (f32, f32, f32, f32) {
    let total = query.len() + body.len();
    if total == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut hist = [0u16; 256];
    let mut touched = [0u8; 256];
    let mut touched_len = 0usize;
    let mut pct_count = 0u32;
    let mut special_count = 0u32;

    for seg in [query, body] {
        for &b in seg {
            let slot = &mut hist[b as usize];
            if *slot == 0 {
                touched[touched_len] = b;
                touched_len += 1;
            }
            *slot = slot.saturating_add(1);
            if b == b'%' {
                pct_count += 1;
            }
            if matches!(
                b,
                b'\'' | b'"' | b';' | b'<' | b'>' | b'{' | b'}' | b'$' | b'(' | b')' | b'|' | b'`'
            ) {
                special_count += 1;
            }
        }
    }

    let inv_n = 1.0 / (total as f32);
    let mut shannon_ln = 0.0f32;
    let mut sum_p2 = 0.0f32;
    for i in 0..touched_len {
        let c = hist[touched[i] as usize];
        let p = (c as f32) * inv_n;
        shannon_ln -= p * crate::simd::fast_ln(p);
        sum_p2 = p.mul_add(p, sum_p2);
    }
    const LOG2_E: f32 = core::f32::consts::LOG2_E;
    let shannon = shannon_ln * LOG2_E;
    let renyi2 = if sum_p2 > 1e-12 {
        -crate::simd::fast_ln(sum_p2) * LOG2_E
    } else {
        0.0
    };
    let pct_ratio = ((pct_count as f32) * 3.0 * inv_n).min(1.0);
    let special_ratio = ((special_count as f32) * 4.0 * inv_n).min(1.0);
    (shannon, renyi2, pct_ratio, special_ratio)
}
