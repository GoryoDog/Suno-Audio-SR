//! Music restoration with an explicit, bounded candidate residual.
//!
//! Diagnostics in this crate are signal measurements, not perceptual quality scores.
//! All operations are local. No model or original audio is uploaded.

mod analysis;
mod audio;
mod fusion;
mod resample;

pub use analysis::{analyze, level_match_gain, Analysis};
pub use audio::{make_demo, read_audio, write_wav, AudioBuffer};
pub use fusion::{process, ProcessReport, ProcessResult, RestoreMode, RestoreOptions};
pub use resample::resample;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// About200 MB of decoded interleaved float32 PCM. Working buffers need more.
pub const MAX_SAMPLES: usize = 50_000_000;
