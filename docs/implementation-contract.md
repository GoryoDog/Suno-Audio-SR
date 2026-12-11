# Internal integration contract

App: Sonora Restore. Native Rust egui frontend; Rust audio/DSP; isolated optional Python model worker. Windows 11 first, Linux/macOS build support. Source repo intended public with no user audio/models/private files. Research as of 2026-12-11 JST.

Workspace members: crates/sonora-core, crates/sonora-cli, crates/sonora-desktop. Rust edition 2021. Root owns core and CLI; GUI agent owns desktop only.

## sonora_core public API (root implements)
```rust
#[derive(Clone, Debug)]
pub struct AudioBuffer { pub sample_rate: u32, pub channels: usize, pub samples: Vec<f32> }
impl AudioBuffer { pub fn frames(&self)->usize; pub fn duration_seconds(&self)->f64; pub fn validate(&self)->anyhow::Result<()>; }
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Analysis { pub sample_rate:u32, pub channels:usize, pub frames:usize, pub duration_seconds:f64, pub peak_dbfs:f64, pub rms_dbfs:f64, pub dc_offset:Vec<f64>, pub near_clip_percent:f64, pub stereo_correlation:Option<f64>, pub side_to_mid_db:Option<f64>, pub bandwidth_hz:f32, pub spectral_centroid_hz:f32 }
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RestoreMode { Bypass, Cleanup, HighBand, FullBand }
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RestoreOptions { pub mode:RestoreMode, pub strength:f32, pub cutoff_hz:f32, pub transition_hz:f32, pub max_residual_db:f32, pub remove_dc:bool, pub ceiling_dbfs:f32 }
impl Default for RestoreOptions {} // Bypass, strength .25, cutoff 12000, transition 2000, max_residual -12, remove_dc false, ceiling -1.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ProcessReport { pub version:String, pub input:Analysis, pub output:Analysis, pub options:RestoreOptions, pub alignment_samples:i32, pub candidate_gain_db:f64, pub output_gain_db:f64, pub residual_rms_dbfs:f64, pub warnings:Vec<String> }
pub struct ProcessResult { pub audio:AudioBuffer, pub report:ProcessReport }
pub fn read_audio(path:&std::path::Path)->anyhow::Result<AudioBuffer>; // WAV/FLAC/MP3/Ogg/AAC through Symphonia
pub fn write_wav(path:&std::path::Path,audio:&AudioBuffer)->anyhow::Result<()>; // float32 WAV, refuses overwrite with create_new
pub fn analyze(audio:&AudioBuffer)->anyhow::Result<Analysis>;
pub fn process(input:&AudioBuffer,candidate:Option<&AudioBuffer>,options:&RestoreOptions,cancel:&std::sync::atomic::AtomicBool,progress:impl FnMut(f32))->anyhow::Result<ProcessResult>;
pub fn resample(audio:&AudioBuffer,rate:u32)->anyhow::Result<AudioBuffer>;
pub fn make_demo()->AudioBuffer; // generated 8-second stereo degraded signal (not copyrighted music)
pub fn level_match_gain(reference:&AudioBuffer,candidate:&AudioBuffer)->f32; // RMS only, UI must label RMS-match, NOT LUFS
```
HighBand mode: aligned calibrated mono-mid candidate residual, original stereo side retained; smooth complementary high-band mask, bounded residual, silence gate. FullBand: explicit experimental processing, stereo linked gain. Original never overwritten. Headroom attenuation disclosed, Bypass exact samples untouched (even above ceiling), report metrics diagnostics not quality proof.

## Optional worker contract
GUI invokes explicit configured Python executable using Command (never shell). Path worker defaults adjacent `engines/worker.py` or source root. CLI command:
`python engines/worker.py infer --engine audiosr|apollo|universr --input INPUT.wav --output CANDIDATE.wav --device cpu|cuda|mps --seed 42 --steps 50 --cutoff 12000 [--model-dir DIR]`
Worker outputs newline JSON events: `{"event":"progress","value":0.5,"message":"..."}`, `{"event":"result","output":"...","sample_rate":48000}`, or `{"event":"error","message":"..."}`. It rejects input=output/existing output, validates finite, chunks with overlap, writes mono candidate for AudioSR/UniverSR or full stereo Apollo. Default no network during inference; models prepared separately. No silent fallback of missing model to identity.
GUI should use background jobs + cancellation, display errors honestly, never freeze. It should support choosing original/candidate, analysis, modes/strength/cutoff/max residual, render/export, actual A/B playback with RMS matching and original/candidate/result selection, residual audition if feasible. Provide `--smoke-test` headless startup integration for CI (no real device required), and `--demo` for synthetic UI screenshot. No user audio uploads.

Root will refine worker flags after model audit; keep engine UI coherent and worker protocol modular. GUI can initially use candidate import and add engine launch later.
