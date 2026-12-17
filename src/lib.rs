//! # Klarion Reflex
//!
//! A general-purpose, zero-dependency, SIMD-accelerated **System-1 multi-head
//! classifier architecture** built at Klarion Security for high-throughput web
//! requests, API routing, and low-latency structured decisions.
//!
//! Instead of generating text token-by-token (or paying a 50–500 ms network
//! round-trip to a remote decision API), Reflex runs a single non-autoregressive
//! Wide+Deep pass locally in your process and decodes arbitrary combinations of
//! calibrated **`Choice`**, **`Score`**, and **`Noul`** heads simultaneously,
//! with **zero heap allocations on the hot path**, L1-resident SIMD weights, a
//! 2-tier early-exit cascade, and a C11/C++20 ABI.
//!
//! Use it for any classification or routing problem (support triage, abuse/bot
//! filtering, cache-bypass routing, agent tool selection, fraud scoring, or
//! inline WAF enforcement via the optional [`KlarionWebGuard`] preset).
//!
//! ## Quick Start
//!
//! ```rust
//! use klarion_reflex::{EnforcementAction, KlarionWebGuard, RequestView, TrafficKind};
//!
//! let guard = KlarionWebGuard::new();
//!
//! let req = RequestView::get("/api/v1/users?id=1%20UNION%20SELECT%20password%20FROM%20users--")
//!     .header("User-Agent", "sqlmap/1.8.4")
//!     .header("Accept", "*/*");
//!
//! let verdict = guard.classify(&req);
//! assert_eq!(verdict.traffic.choice, TrafficKind::ExploitProbe);
//! assert_eq!(verdict.action, EnforcementAction::Block);
//! ```

pub mod features;
pub mod ffi;
pub mod format;
pub mod model;
pub mod preset;
pub mod primitives;
pub mod schema;
pub mod simd;
pub mod train;

pub use features::{
    encode_record, encode_record_into_slice, encode_request, encode_request_into_slice,
    encode_text, encode_text_into_slice, HttpMethod, RecordView, RequestView, SignalFrame,
    DENSE_DIM, FEATURE_DIM, MAX_SCAN_BYTES, SKETCH_DIM,
};
pub use format::{FormatError, WeightEncoding, KREF_MAGIC, KREF_VERSION};
pub use model::{EvalScratch, LiveReflex, ModelError, ReflexEngine, Tier0Cascade};
pub use preset::{
    default_klarion_engine, klarion_web_schema, EnforcementAction, KlarionWebGuard, TrafficKind,
    WebVerdict,
};
pub use primitives::{
    CascadeTier, ChoiceAnswer, ChoiceEnum, DecisionFrame, HeadOutput, NoulAnswer, ScoreAnswer,
    TypedChoice, MAX_CLASSES, MAX_HEADS,
};
pub use schema::{HeadKind, HeadSpec, Schema, SchemaBuilder, SchemaError};
pub use simd::active_simd_backend;
pub use train::{train_reflex, HeadCalibrationReport, HeadTarget, TrainConfig, TrainReport, TrainingSample};

/// Define a zero-overhead, compile-time typed [`ChoiceEnum`] for `Choice` heads.
///
/// ```rust
/// klarion_reflex::define_choice! {
///     pub enum RouteTarget {
///         Origin,
///         Cache,
///         Challenge,
///         Tarpit,
///     }
/// }
///
/// assert_eq!(RouteTarget::COUNT, 4);
/// assert_eq!(RouteTarget::from_index(2), Some(RouteTarget::Challenge));
/// ```
#[macro_export]
macro_rules! define_choice {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $($variant:ident),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        $vis enum $name {
            $($variant),+
        }

        impl $name {
            pub const COUNT: usize = [$($name::$variant),+].len();
            pub const LABELS: &'static [&'static str] = &[$(stringify!($variant)),+];

            #[inline(always)]
            pub fn from_index(index: usize) -> Option<Self> {
                const ALL: &[$name] = &[$($name::$variant),+];
                ALL.get(index).copied()
            }

            #[inline(always)]
            pub const fn to_index(self) -> usize {
                self as usize
            }

            #[inline(always)]
            pub const fn as_str(self) -> &'static str {
                Self::LABELS[self as usize]
            }
        }

        impl $crate::primitives::ChoiceEnum for $name {
            const COUNT: usize = $name::COUNT;
            const LABELS: &'static [&'static str] = $name::LABELS;

            #[inline(always)]
            fn from_index(index: usize) -> Option<Self> {
                $name::from_index(index)
            }

            #[inline(always)]
            fn to_index(self) -> usize {
                $name::to_index(self)
            }

            #[inline(always)]
            fn as_str(self) -> &'static str {
                $name::as_str(self)
            }
        }
    };
}
