use crate::analysis::{db, rms};
use crate::{analyze, resample, Analysis, AudioBuffer, VERSION};
use anyhow::{bail, Context, Result};
use rustfft::{num_complex::Complex32, FftPlanner};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RestoreMode {
    Bypass,
    Cleanup,
    HighBand,
    FullBand,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RestoreOptions {
    pub mode: RestoreMode,
    pub strength: f32,
    /// Lower edge of the protected-band transition, in Hz. User must confirm it.
    pub cutoff_hz: f32,
    pub transition_hz: f32,
    /// Maximum per-window residual RMS relative to original RMS (before strength).
    pub max_residual_db: f32,
    pub remove_dc: bool,
    /// Linked sample-peak ceiling. Not a certified true-peak limiter.
    pub ceiling_dbfs: f32,
}

impl Default for RestoreOptions {
    fn default() -> Self {
        Self {
            mode: RestoreMode::Bypass,
            strength: 0.25,
            cutoff_hz: 12000.0,
            transition_hz: 2000.0,
            max_residual_db: -12.0,
            remove_dc: false,
            ceiling_dbfs: -1.0,
        }
    }
}

impl RestoreOptions {
    fn validate(&self, rate: u32) -> Result<()> {
        for (name, value, min, max) in [
            ("strength", self.strength, 0.0, 1.0),
            ("cutoff", self.cutoff_hz, 500.0, 48000.0),
            ("transition", self.transition_hz, 100.0, 12000.0),
            ("residual bound", self.max_residual_db, -60.0, 0.0),
            ("sample-peak ceiling", self.ceiling_dbfs, -24.0, 0.0),
        ] {
            if !value.is_finite() || !(min..=max).contains(&value) {
                bail!("Invalid {name}: must be finite and between {min} and {max}");
            }
        }
        if self.mode == RestoreMode::HighBand
            && self.cutoff_hz + self.transition_hz >= rate as f32 * 0.5
        {
            bail!("Cutoff plus transition must be below the output Nyquist frequency");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProcessReport {
    pub version: String,
    /// SHA-256 of sample rate, channel count and decoded float32 PCM, all little-endian.
    pub input_pcm_sha256: String,
    pub candidate_pcm_sha256: Option<String>,
    pub output_pcm_sha256: String,
    pub input: Analysis,
    pub output: Analysis,
    pub options: RestoreOptions,
    /// Positive means the candidate was delayed and read ahead by this amount.
    pub alignment_samples: i32,
    pub candidate_gain_db: f64,
    pub output_gain_db: f64,
    pub residual_rms_dbfs: f64,
    pub warnings: Vec<String>,
}

pub struct ProcessResult {
    pub audio: AudioBuffer,
    pub report: ProcessReport,
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        bail!("Processing cancelled");
    }
    Ok(())
}

/// Create a bounded proposal, retaining the original for comparison.
pub fn process(
    input: &AudioBuffer,
    candidate: Option<&AudioBuffer>,
    options: &RestoreOptions,
    cancel: &AtomicBool,
    mut progress: impl FnMut(f32),
) -> Result<ProcessResult> {
    input.validate()?;
    let target_rate = if options.mode == RestoreMode::HighBand {
        input.sample_rate.max(48000)
    } else {
        input.sample_rate
    };
    options.validate(target_rate)?;
    check_cancel(cancel)?;
    progress(0.01);
    let input_analysis = analyze(input)?;
    let mut warnings = vec![
        "Measurements are consistency diagnostics, not a perceptual quality score.".to_owned(),
    ];
    if input_analysis.near_clip_percent > 0.01 {
        warnings
            .push("Near-full-scale samples detected. Lowering gain does not undo clipping.".into());
    }
    let mut audio = if options.mode == RestoreMode::Bypass {
        input.clone()
    } else {
        resample(input, target_rate)?
    };
    let original = audio.clone();
    let (mut alignment_samples, mut candidate_gain_db) = (0, 0.0);
    progress(0.08);
    if matches!(options.mode, RestoreMode::HighBand | RestoreMode::FullBand) {
        let candidate = candidate.context("Choose or generate a restoration candidate first")?;
        candidate.validate()?;
        if (candidate.duration_seconds() - audio.duration_seconds()).abs() > 0.25 {
            bail!(
                "Candidate length differs by more than 250 ms. Use the same full recording and trim model padding first"
            );
        }
        check_cancel(cancel)?;
        let candidate = resample(candidate, target_rate)?;
        let (lag, gain, correlation) = calibrate(&audio, &candidate, cancel)?;
        alignment_samples = lag;
        candidate_gain_db = db(gain as f64);
        if correlation < 0.35 && rms(&audio.samples) > 1e-7 {
            bail!(
                "Candidate does not reliably match this recording (alignment correlation {correlation:.3}); choose the correct candidate"
            );
        }
        if correlation < 0.85 {
            warnings.push(format!("Candidate alignment correlation is {correlation:.3}; inspect transients and vocals carefully."));
        }
        progress(0.15);
        let residual = fuse_residual(&audio, &candidate, options, lag, gain, cancel, |p| {
            progress(0.15 + p * 0.70)
        })?;
        for (value, delta) in audio.samples.iter_mut().zip(residual) {
            *value += delta;
        }
        warnings.push("Candidate content is inferred, not recovered ground truth. Compare at matched playback level.".into());
        if options.mode == RestoreMode::HighBand {
            warnings.push("High-band mode preserves the original side signal before optional DC correction and linked output gain. Added mid content can still change perceived width.".into());
            warnings.push("The protected band uses a windowed spectral mask; finite-window transition leakage is possible.".into());
        } else {
            warnings.push("Full-band fusion is experimental: vocals, transients, phase and stereo image may change.".into());
        }
    }
    check_cancel(cancel)?;
    if options.mode != RestoreMode::Bypass && options.remove_dc {
        let mut offsets = vec![0.0_f64; audio.channels];
        for frame in audio.samples.chunks_exact(audio.channels) {
            for (ch, &value) in frame.iter().enumerate() {
                offsets[ch] += value as f64;
            }
        }
        for mean in &mut offsets {
            *mean /= audio.frames() as f64;
        }
        for frame in audio.samples.chunks_exact_mut(audio.channels) {
            for (ch, value) in frame.iter_mut().enumerate() {
                *value -= offsets[ch] as f32;
            }
        }
    }
    let mut output_gain = 1.0;
    if options.mode != RestoreMode::Bypass {
        let peak = audio
            .samples
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f32, f32::max);
        let ceiling = 10.0_f32.powf(options.ceiling_dbfs / 20.0);
        if peak > ceiling {
            output_gain = ceiling / peak;
            for value in &mut audio.samples {
                *value *= output_gain;
            }
            warnings.push(format!("Applied {:.2} dB linked attenuation to meet the sample-peak ceiling. No dynamic compression or true-peak certification.", db(output_gain as f64)));
        }
    } else {
        warnings.push("Bypass keeps decoded samples and sample rate exactly, including existing peaks and DC.".into());
    }
    audio.validate()?;
    progress(0.93);
    let residual_energy = audio
        .samples
        .iter()
        .zip(&original.samples)
        .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
        .sum::<f64>()
        / audio.samples.len() as f64;
    let report = ProcessReport {
        version: VERSION.to_owned(),
        input_pcm_sha256: pcm_digest(input),
        candidate_pcm_sha256: candidate.map(pcm_digest),
        output_pcm_sha256: pcm_digest(&audio),
        input: input_analysis,
        output: analyze(&audio)?,
        options: options.clone(),
        alignment_samples,
        candidate_gain_db,
        output_gain_db: db(output_gain as f64),
        residual_rms_dbfs: db(residual_energy.sqrt()),
        warnings,
    };
    check_cancel(cancel)?;
    progress(1.0);
    Ok(ProcessResult { audio, report })
}

fn pcm_digest(audio: &AudioBuffer) -> String {
    let mut hash = Sha256::new();
    hash.update(audio.sample_rate.to_le_bytes());
    hash.update((audio.channels as u32).to_le_bytes());
    for sample in &audio.samples {
        hash.update(sample.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn lowpass_for_alignment(values: &[f32], rate: u32) -> Vec<f32> {
    let coefficient = 1.0 - (-std::f32::consts::TAU * 2000.0 / rate as f32).exp();
    let (mut a, mut b) = (0.0, 0.0);
    let mean = (values.iter().map(|&x| x as f64).sum::<f64>() / values.len().max(1) as f64) as f32;
    values
        .iter()
        .map(|&value| {
            a += coefficient * (value - mean - a);
            b += coefficient * (a - b);
            b
        })
        .collect()
}

fn calibrate(
    reference: &AudioBuffer,
    candidate: &AudioBuffer,
    cancel: &AtomicBool,
) -> Result<(i32, f32, f64)> {
    let mut ref_mono = reference.mid();
    let mut cand_mono = candidate.mid();
    // A mono model candidate represents Mid. Switching only the reference to
    // Left compares different signals and rejects correct side-heavy music.
    // The Left fallback is meaningful only when both recordings are stereo.
    if rms(&ref_mono) < rms(&reference.samples) * 0.05
        && reference.channels == 2
        && candidate.channels == 2
    {
        ref_mono = reference
            .samples
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[0])
            .collect();
        cand_mono = candidate
            .samples
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[0])
            .collect();
    }
    let a = lowpass_for_alignment(&ref_mono, reference.sample_rate);
    let b = lowpass_for_alignment(&cand_mono, reference.sample_rate);
    if rms(&a) < 1e-8 {
        // No AC Mid provides a timing/gain reference. A matching silent/DC Mid
        // is still valid, and total silence is protected by the fusion gate.
        // Side-only originals must not accept invented audible Mid content.
        let valid = rms(&b) < 1e-8 || rms(&reference.samples) < 1e-8;
        return Ok((0, 1.0, if valid { 1.0 } else { 0.0 }));
    }
    let max_lag = (reference.sample_rate / 20) as i32;
    let length = a.len().min(b.len());
    if length < 64 {
        return Ok((0, 1.0, 1.0));
    }
    let peak_index = a
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.abs().total_cmp(&y.1.abs()))
        .map(|x| x.0)
        .unwrap_or(0);
    let window = length.min(reference.sample_rate as usize * 3);
    let start = peak_index.saturating_sub(window / 2).min(length - window);
    let end = start + window;
    let stats = |lag: i32, stride: usize| -> (f64, f64, f64) {
        let (mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0);
        let (mut sx, mut sy, mut count) = (0.0, 0.0, 0.0_f64);
        for i in (start..end).step_by(stride) {
            let j = i as i64 + lag as i64;
            if j < 0 || j >= b.len() as i64 {
                continue;
            }
            let x = a[i] as f64;
            let y = b[j as usize] as f64;
            aa += x * x;
            bb += y * y;
            ab += x * y;
            sx += x;
            sy += y;
            count += 1.0;
        }
        let count = count.max(1.0);
        // Center each overlapping window. Shared DC must never make unrelated music match.
        (
            (aa - sx * sx / count).max(0.0),
            (bb - sy * sy / count).max(0.0),
            ab - sx * sy / count,
        )
    };
    let score = |lag: i32| {
        let (aa, bb, ab) = stats(lag, 8);
        ab / (aa * bb).sqrt().max(1e-20) - lag.abs() as f64 * 1e-8
    };
    let mut lag = 0;
    let mut best = score(0);
    for next in (-max_lag..=max_lag).step_by(8) {
        check_cancel(cancel)?;
        let value = score(next);
        if value > best {
            lag = next;
            best = value;
        }
    }
    let coarse = lag;
    for next in (coarse - 8).max(-max_lag)..=(coarse + 8).min(max_lag) {
        let value = score(next);
        if value > best {
            lag = next;
            best = value;
        }
    }
    let (aa, bb, ab) = stats(lag, 2);
    let correlation = ab / (aa * bb).sqrt().max(1e-20);
    let gain = (ab / bb.max(1e-20)).clamp(0.25, 4.0) as f32;
    Ok((lag, gain, correlation))
}

fn fuse_residual(
    reference: &AudioBuffer,
    candidate: &AudioBuffer,
    options: &RestoreOptions,
    lag: i32,
    gain: f32,
    cancel: &AtomicBool,
    mut progress: impl FnMut(f32),
) -> Result<Vec<f32>> {
    const N: usize = 4096;
    const HOP: usize = 1024;
    let frames = reference.frames();
    let highband = options.mode == RestoreMode::HighBand;
    let residual_channels = if highband { 1 } else { reference.channels };
    let mut residual = vec![0.0_f32; frames * residual_channels];
    for i in 0..frames {
        let j = i as i64 + lag as i64;
        if j < 0 || j >= candidate.frames() as i64 {
            continue;
        }
        let source = &reference.samples[i * reference.channels..(i + 1) * reference.channels];
        let target = &candidate.samples
            [j as usize * candidate.channels..(j as usize + 1) * candidate.channels];
        if highband {
            let original = source.iter().sum::<f32>() / reference.channels as f32;
            let proposal = target.iter().sum::<f32>() / candidate.channels as f32;
            residual[i] = proposal * gain - original;
        } else {
            for ch in 0..residual_channels {
                let proposal = if candidate.channels == 1 {
                    target[0]
                } else if reference.channels == 1 {
                    (target[0] + target[1]) * 0.5
                } else {
                    target[ch]
                };
                // A mono candidate changes only the mid component of stereo originals.
                let original = if candidate.channels == 1 && reference.channels == 2 {
                    (source[0] + source[1]) * 0.5
                } else {
                    source[ch]
                };
                residual[i * residual_channels + ch] = proposal * gain - original;
            }
        }
    }
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N);
    let inverse = planner.plan_fft_inverse(N);
    let window: Vec<f32> = (0..N)
        .map(|i| (0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos()).sqrt())
        .collect();
    let mut masks = vec![1.0_f32; N];
    if highband {
        for (bin, mask) in masks.iter_mut().enumerate() {
            let freq = bin.min(N - bin) as f32 * reference.sample_rate as f32 / N as f32;
            let position = ((freq - options.cutoff_hz) / options.transition_hz).clamp(0.0, 1.0);
            *mask = 0.5 - 0.5 * (std::f32::consts::PI * position).cos();
        }
    }
    let mut output = vec![0.0_f32; frames * reference.channels];
    let mut normalization = vec![0.0_f32; frames];
    let mut buffers = vec![vec![Complex32::default(); N]; residual_channels];
    let bound = 10.0_f64.powf(options.max_residual_db as f64 / 20.0);
    let mut start = -(N as isize / 2);
    while start < frames as isize {
        check_cancel(cancel)?;
        let mut original_energy = 0.0_f64;
        let mut valid_weight = 0.0_f64;
        for i in 0..N {
            let frame = start + i as isize;
            if frame >= 0 && frame < frames as isize {
                let frame = frame as usize;
                let energy = reference.samples
                    [frame * reference.channels..(frame + 1) * reference.channels]
                    .iter()
                    .map(|&v| (v as f64).powi(2))
                    .sum::<f64>()
                    / reference.channels as f64;
                original_energy += energy * (window[i] as f64).powi(2);
                valid_weight += (window[i] as f64).powi(2);
                for (ch, buffer) in buffers.iter_mut().enumerate() {
                    buffer[i] =
                        Complex32::new(residual[frame * residual_channels + ch] * window[i], 0.0);
                }
            } else {
                for buffer in &mut buffers {
                    buffer[i] = Complex32::default();
                }
            }
        }
        let mut residual_energy = 0.0_f64;
        for buffer in &mut buffers {
            fft.process(buffer);
            for (bin, &mask) in buffer.iter_mut().zip(&masks) {
                *bin *= mask;
            }
            inverse.process(buffer);
            for bin in buffer.iter_mut() {
                bin.re /= N as f32;
                residual_energy += (bin.re as f64).powi(2) / residual_channels as f64;
            }
        }
        // Silence receives no generated content. Smooth overlap windows also smooth this gain.
        let scale = if original_energy / valid_weight.max(1.0) < 1e-14 {
            0.0
        } else {
            (bound * (original_energy / residual_energy.max(1e-30)).sqrt()).min(1.0) as f32
                * options.strength
        };
        for i in 0..N {
            let frame = start + i as isize;
            if frame < 0 || frame >= frames as isize {
                continue;
            }
            let frame = frame as usize;
            normalization[frame] += window[i] * window[i];
            for ch in 0..reference.channels {
                let delta = buffers[if highband { 0 } else { ch }][i].re * window[i] * scale;
                output[frame * reference.channels + ch] += delta;
            }
        }
        start += HOP as isize;
        progress((start.max(0) as f32 / frames as f32).min(1.0));
    }
    for (frame, values) in output.chunks_exact_mut(reference.channels).enumerate() {
        for value in values {
            *value /= normalization[frame].max(1e-12);
        }
    }
    Ok(output)
}
