use crate::AudioBuffer;
use anyhow::{bail, Result};

/// Blackman-windowed sinc resampling with an anti-aliasing cutoff.
/// The 64-tap kernel widens in input samples for downsampling so its transition
/// width stays proportional to the destination Nyquist frequency.
/// Same kernel and timing for every channel; no learned/generated frequencies.
pub fn resample(audio: &AudioBuffer, rate: u32) -> Result<AudioBuffer> {
    audio.validate()?;
    if !(8_000..=384_000).contains(&rate) {
        bail!("Unsupported output sample rate");
    }
    if rate == audio.sample_rate {
        return Ok(audio.clone());
    }
    let ratio = rate as f64 / audio.sample_rate as f64;
    let frames = (audio.frames() as f64 * ratio).round().max(1.0) as usize;
    let output_samples = frames
        .checked_mul(audio.channels)
        .ok_or_else(|| anyhow::anyhow!("Resampled length overflows"))?;
    if output_samples > crate::MAX_SAMPLES {
        bail!(
            "Resampled audio would exceed the 50-million-sample memory budget; use a shorter excerpt"
        );
    }
    // A fixed input-tap count loses its stopband when rates differ greatly:
    // e.g. 192 kHz -> 8 kHz needs 24 times as many input samples per output.
    // Supported rates bound this at 3072 taps (384 kHz -> 8 kHz).
    let taps = (64.0 / ratio.min(1.0)).ceil() as usize;
    let taps = taps + taps % 2;
    let phases = 1024;
    let cutoff = ratio.min(1.0) * 0.94;
    let mut bank = Vec::with_capacity(phases);
    for phase in 0..phases {
        let frac = phase as f64 / phases as f64;
        let mut kernel = Vec::with_capacity(taps);
        for tap in 0..taps {
            let distance = tap as f64 - (taps / 2 - 1) as f64 - frac;
            let x = std::f64::consts::PI * distance * cutoff;
            let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
            let position = (distance / (taps as f64 / 2.0)).clamp(-1.0, 1.0);
            let window = 0.42
                + 0.5 * (std::f64::consts::PI * position).cos()
                + 0.08 * (std::f64::consts::TAU * position).cos();
            kernel.push(sinc * window * cutoff);
        }
        let sum: f64 = kernel.iter().sum();
        for value in &mut kernel {
            *value /= sum;
        }
        bank.push(kernel);
    }
    let mut output = vec![0.0; output_samples];
    for (frame, values) in output.chunks_exact_mut(audio.channels).enumerate() {
        let position = frame as f64 / ratio;
        let integer = position.floor() as isize;
        let phase = ((position.fract() * phases as f64).floor() as usize).min(phases - 1);
        for (ch, value) in values.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for (tap, &weight) in bank[phase].iter().enumerate() {
                let source = (integer + tap as isize - (taps / 2 - 1) as isize)
                    .clamp(0, audio.frames() as isize - 1) as usize;
                sum += audio.samples[source * audio.channels + ch] as f64 * weight;
            }
            *value = sum as f32;
        }
    }
    Ok(AudioBuffer {
        sample_rate: rate,
        channels: audio.channels,
        samples: output,
    })
}
