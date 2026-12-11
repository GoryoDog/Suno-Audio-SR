use crate::AudioBuffer;
use anyhow::Result;
use rustfft::{num_complex::Complex32, FftPlanner};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Analysis {
    pub sample_rate: u32,
    pub channels: usize,
    pub frames: usize,
    pub duration_seconds: f64,
    pub peak_dbfs: f64,
    pub rms_dbfs: f64,
    pub dc_offset: Vec<f64>,
    pub near_clip_percent: f64,
    pub stereo_correlation: Option<f64>,
    pub side_to_mid_db: Option<f64>,
    /// 99.5% power roll-off. NOT an inferred codec cutoff or quality score.
    pub bandwidth_hz: f32,
    pub spectral_centroid_hz: f32,
}

pub(crate) fn db(amplitude: f64) -> f64 {
    20.0 * amplitude.abs().max(1e-12).log10()
}

pub(crate) fn rms(samples: &[f32]) -> f64 {
    (samples.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / samples.len().max(1) as f64).sqrt()
}

pub fn analyze(audio: &AudioBuffer) -> Result<Analysis> {
    audio.validate()?;
    let mut dc_offset = vec![0.0; audio.channels];
    let mut peak = 0.0_f64;
    let mut near_clip = 0_usize;
    let (mut ll, mut rr, mut lr, mut mm, mut ss) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for frame in audio.samples.chunks_exact(audio.channels) {
        for (ch, &x) in frame.iter().enumerate() {
            dc_offset[ch] += x as f64;
            peak = peak.max(x.abs() as f64);
            if x.abs() >= 0.999 {
                near_clip += 1;
            }
        }
        if audio.channels == 2 {
            let (l, r) = (frame[0] as f64, frame[1] as f64);
            ll += l * l;
            rr += r * r;
            lr += l * r;
            mm += ((l + r) * 0.5).powi(2);
            ss += ((l - r) * 0.5).powi(2);
        }
    }
    for mean in &mut dc_offset {
        *mean /= audio.frames() as f64;
    }
    let stereo_correlation = if audio.channels == 2 && ll * rr > 1e-24 {
        Some((lr / (ll * rr).sqrt()).clamp(-1.0, 1.0))
    } else {
        None
    };
    let side_to_mid_db = if audio.channels == 2 {
        Some(db((ss / mm.max(1e-24)).sqrt()))
    } else {
        None
    };
    let (bandwidth_hz, spectral_centroid_hz) = spectral_summary(audio);
    Ok(Analysis {
        sample_rate: audio.sample_rate,
        channels: audio.channels,
        frames: audio.frames(),
        duration_seconds: audio.duration_seconds(),
        peak_dbfs: db(peak),
        rms_dbfs: db(rms(&audio.samples)),
        dc_offset,
        near_clip_percent: near_clip as f64 * 100.0 / audio.samples.len() as f64,
        stereo_correlation,
        side_to_mid_db,
        bandwidth_hz,
        spectral_centroid_hz,
    })
}

fn spectral_summary(audio: &AudioBuffer) -> (f32, f32) {
    // At most 128 evenly distributed windows, linked channel power (no anti-phase cancellation).
    let n = 4096;
    let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
    let mut spectrum = vec![0.0_f64; n / 2 + 1];
    let windows = audio.frames().div_ceil(n).clamp(1, 128);
    let mut buffer = vec![Complex32::default(); n];
    for w in 0..windows {
        let start = if windows == 1 {
            0
        } else {
            w * audio.frames().saturating_sub(n) / (windows - 1)
        };
        for ch in 0..audio.channels {
            let available = audio.frames().saturating_sub(start).min(n);
            // Subtract the real-window mean before the taper. Merely clearing
            // FFT bin zero leaves the DC component spread into adjacent bins by
            // the Hann window and can hide quiet music behind a DC offset.
            let mean = (0..available)
                .map(|i| audio.samples[(start + i) * audio.channels + ch] as f64)
                .sum::<f64>()
                / available.max(1) as f64;
            for (i, bin) in buffer.iter_mut().enumerate() {
                let sample = if i < available {
                    (audio.samples[(start + i) * audio.channels + ch] as f64 - mean) as f32
                } else {
                    0.0
                };
                let window = 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos();
                *bin = Complex32::new(sample * window, 0.0);
            }
            fft.process(&mut buffer);
            for (s, bin) in spectrum.iter_mut().zip(&buffer) {
                *s += bin.norm_sqr() as f64;
            }
        }
    }
    // DC is not bandwidth.
    spectrum[0] = 0.0;
    let energy: f64 = spectrum.iter().sum();
    if energy < 1e-20 {
        return (0.0, 0.0);
    }
    let mut cumulative = 0.0;
    let cutoff = spectrum
        .iter()
        .position(|&x| {
            cumulative += x;
            cumulative >= energy * 0.995
        })
        .unwrap_or(n / 2);
    let bin_hz = audio.sample_rate as f64 / n as f64;
    let centroid = spectrum
        .iter()
        .enumerate()
        .map(|(i, &p)| i as f64 * bin_hz * p)
        .sum::<f64>()
        / energy;
    (cutoff as f32 * bin_hz as f32, centroid as f32)
}

/// RMS matching only. It must not be advertised as BS.1770 loudness matching.
pub fn level_match_gain(reference: &AudioBuffer, candidate: &AudioBuffer) -> f32 {
    let source = rms(&reference.samples);
    let target = rms(&candidate.samples);
    if target < 1e-12 || source < 1e-12 {
        1.0
    } else {
        (source / target).clamp(0.1, 10.0) as f32
    }
}
