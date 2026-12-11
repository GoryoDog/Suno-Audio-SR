use anyhow::{bail, Context, Result};
use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{Decoder, DecoderOptions, CODEC_TYPE_FLAC, CODEC_TYPE_NULL};
use symphonia::core::errors::Error;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Interleaved, finite floating-point audio. Sample peaks above 1 are permitted.
#[derive(Clone, Debug)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: Vec<f32>,
}

impl AudioBuffer {
    pub fn frames(&self) -> usize {
        self.samples.len().checked_div(self.channels).unwrap_or(0)
    }

    pub fn duration_seconds(&self) -> f64 {
        self.frames() as f64 / self.sample_rate.max(1) as f64
    }

    pub fn validate(&self) -> Result<()> {
        if !(8_000..=384_000).contains(&self.sample_rate) {
            bail!("Sample rate must be between 8,000 and 384,000 Hz");
        }
        if !(1..=2).contains(&self.channels) {
            bail!("Only mono or stereo files are supported; choose an explicit downmix first");
        }
        if self.samples.is_empty() || !self.samples.len().is_multiple_of(self.channels) {
            bail!("Audio is empty or contains an incomplete frame");
        }
        if self.samples.len() > crate::MAX_SAMPLES {
            bail!(
                "Audio exceeds the 50-million-sample memory budget (about 8m40s at 48kHz stereo); split long recordings first"
            );
        }
        if self.samples.iter().any(|s| !s.is_finite()) {
            bail!("Audio contains NaN or infinity");
        }
        if self.samples.iter().any(|s| s.abs() > 64.0) {
            bail!(
                "Audio exceeds 64 times digital full scale; check file encoding before processing"
            );
        }
        if self.duration_seconds() > 3600.0 {
            bail!("This release supports files up to 60 minutes; split longer recordings first");
        }
        Ok(())
    }

    pub(crate) fn mid(&self) -> Vec<f32> {
        self.samples
            .chunks_exact(self.channels)
            .map(|frame| frame.iter().sum::<f32>() / self.channels as f32)
            .collect()
    }
}

/// Decode WAV, FLAC, MP3, Ogg/Vorbis and supported AAC/MP4 variants.
/// Packet decode errors are rejected. Exact PCM/FLAC sample counts, when
/// available, also distinguish a complete stream from a truncated EOF.
pub fn read_audio(path: &Path) -> Result<AudioBuffer> {
    let file = File::open(path).with_context(|| format!("Cannot open {}", path.display()))?;
    let source = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|x| x.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe().format(
        &hint,
        source,
        &FormatOptions {
            enable_gapless: true,
            ..Default::default()
        },
        &MetadataOptions::default(),
    )?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|track| track.codec_params.codec != CODEC_TYPE_NULL)
        .context("No supported audio track")?;
    let track_id = track.id;
    let parameters = &track.codec_params;
    let sample_count_is_exact = parameters.codec == CODEC_TYPE_FLAC
        || symphonia::default::codecs::PcmDecoder::supported_codecs()
            .iter()
            .any(|descriptor| descriptor.codec == parameters.codec);
    // Compressed container durations may be estimates or use other timebases.
    // Only enforce a declared count for sample-based lossless streams.
    let expected_frames = if sample_count_is_exact
        && parameters
            .time_base
            .is_some_and(|time| time.numer == 1 && Some(time.denom) == parameters.sample_rate)
    {
        parameters.n_frames.filter(|&frames| frames > 0)
    } else {
        None
    };
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
    let mut samples = Vec::new();
    let mut rate = 0;
    let mut channels = 0;
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(Error::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(err) => return Err(err.into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = decoder
            .decode(&packet)
            .context("Corrupt or unsupported audio packet")?;
        let spec = *decoded.spec();
        let current_channels = spec.channels.count();
        if rate != 0 && (rate != spec.rate || channels != current_channels) {
            bail!("Mid-stream sample-rate/channel changes are not supported");
        }
        rate = spec.rate;
        channels = current_channels;
        if !(1..=2).contains(&channels) {
            bail!("Only mono/stereo audio is supported");
        }
        let mut buffer = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        buffer.copy_interleaved_ref(decoded);
        if samples.len().saturating_add(buffer.samples().len()) > crate::MAX_SAMPLES {
            bail!(
                "Decoded audio exceeds the 50-million-sample memory budget; use a shorter excerpt"
            );
        }
        samples.extend_from_slice(buffer.samples());
        if samples.len() as u64 > 3600 * rate as u64 * channels as u64 {
            bail!("Audio exceeds the 60-minute limit");
        }
    }
    let audio = AudioBuffer {
        sample_rate: rate,
        channels,
        samples,
    };
    audio.validate()?;
    if let Some(expected) = expected_frames {
        if audio.frames() as u64 != expected {
            bail!(
                "Incomplete or inconsistent audio: decoded {} frames, but the lossless stream declares {expected}; the file may be truncated",
                audio.frames()
            );
        }
    }
    Ok(audio)
}

/// Export float32 WAV without overwriting any existing file, including symlinks.
pub fn write_wav(path: &Path, audio: &AudioBuffer) -> Result<()> {
    audio.validate()?;
    if audio.samples.len() as u64 * 4 + 128 > u32::MAX as u64 {
        bail!("Output exceeds the WAV RIFF 4 GB limit");
    }
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| {
            format!(
                "Cannot create {} (existing files are never overwritten)",
                path.display()
            )
        })?;
    let result = (|| -> Result<()> {
        let mut writer = hound::WavWriter::new(
            file,
            hound::WavSpec {
                channels: audio.channels as u16,
                sample_rate: audio.sample_rate,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )?;
        for &sample in &audio.samples {
            writer.write_sample(sample)?;
        }
        writer.finalize()?;
        Ok(())
    })();
    if result.is_err() {
        // Only a file this function successfully created can be removed here.
        let _ = std::fs::remove_file(path);
    }
    result
}

/// Deterministic synthesized test material, not a recording or an AI model output.
pub fn make_demo() -> AudioBuffer {
    let sample_rate = 48_000;
    let mut samples = Vec::with_capacity(8 * sample_rate as usize * 2);
    let mut noise = 0x12345678_u32;
    for i in 0..8 * sample_rate {
        let t = i as f32 / sample_rate as f32;
        let envelope = ((t * 2.0).min(1.0) * ((8.0 - t) * 3.0).min(1.0)).max(0.0);
        let tau = std::f32::consts::TAU;
        let chord = 0.14 * (tau * 220.0 * t).sin()
            + 0.09 * (tau * 277.18 * t).sin()
            + 0.07 * (tau * 329.63 * t).sin();
        let beat = ((t * 2.0).fract() * -24.0).exp() * (tau * 68.0 * t).sin() * 0.12;
        noise ^= noise << 13;
        noise ^= noise >> 17;
        noise ^= noise << 5;
        let hiss = (noise as f32 / u32::MAX as f32 - 0.5) * 0.006;
        let side = 0.04 * (tau * 880.0 * t).sin();
        samples.push(envelope * (chord + beat + side + hiss) + 0.002);
        samples.push(envelope * (chord + beat - side + hiss) + 0.002);
    }
    AudioBuffer {
        sample_rate,
        channels: 2,
        samples,
    }
}
