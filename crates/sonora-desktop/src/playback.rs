use anyhow::{Context, Result};
use rodio::{OutputStream, OutputStreamHandle, Sink, Source};
use sonora_core::AudioBuffer;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListenSource {
    Original,
    Restored,
    Difference,
    Candidate,
}

impl ListenSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::Original => "A · Original",
            Self::Restored => "B · Restored",
            Self::Difference => "Difference",
            Self::Candidate => "AI candidate",
        }
    }
}

#[derive(Default)]
pub struct Player {
    stream: Option<OutputStream>,
    handle: Option<OutputStreamHandle>,
    sink: Option<Sink>,
    started: Option<Instant>,
    position: f64,
    duration: f64,
    paused: bool,
}

impl Player {
    pub fn play(&mut self, audio: Arc<AudioBuffer>, gain: f32, position: f64) -> Result<()> {
        audio.validate()?;
        if self.stream.is_none() {
            let (stream, handle) = OutputStream::try_default().context(
                "No audio output device is available. Processing and export still work.",
            )?;
            self.stream = Some(stream);
            self.handle = Some(handle);
        }
        self.stop();
        let handle = self
            .handle
            .as_ref()
            .context("Audio output did not initialize")?;
        let sink = Sink::try_new(handle).context("Could not create audio playback")?;
        self.duration = audio.duration_seconds();
        self.position = position.clamp(0.0, self.duration);
        let start = ((self.position * f64::from(audio.sample_rate)) as usize * audio.channels)
            .min(audio.samples.len());
        sink.set_volume(gain.max(0.0));
        sink.append(ArcSource {
            audio,
            index: start,
            start,
        });
        self.sink = Some(sink);
        self.started = Some(Instant::now());
        self.paused = false;
        Ok(())
    }

    pub fn pause(&mut self) {
        self.position = self.position();
        self.started = None;
        self.paused = true;
        if let Some(sink) = &self.sink {
            sink.pause();
        }
    }

    pub fn resume(&mut self) {
        if let Some(sink) = &self.sink {
            sink.play();
            self.started = Some(Instant::now());
            self.paused = false;
        }
    }

    pub fn stop(&mut self) {
        if let Some(sink) = self.sink.take() {
            sink.stop();
        }
        self.started = None;
        self.position = 0.0;
        self.paused = false;
    }

    pub fn set_gain(&mut self, gain: f32) {
        if let Some(sink) = &self.sink {
            sink.set_volume(gain.max(0.0));
        }
    }

    pub fn position(&self) -> f64 {
        (self.position
            + self
                .started
                .map_or(0.0, |started| started.elapsed().as_secs_f64()))
        .min(self.duration)
    }

    pub fn is_playing(&self) -> bool {
        self.sink
            .as_ref()
            .is_some_and(|sink| !sink.empty() && !sink.is_paused())
    }

    pub fn is_paused(&self) -> bool {
        self.paused && self.sink.as_ref().is_some_and(|sink| !sink.empty())
    }

    pub fn has_ended(&self) -> bool {
        self.sink.as_ref().is_some_and(Sink::empty)
    }
}

struct ArcSource {
    audio: Arc<AudioBuffer>,
    index: usize,
    start: usize,
}

impl Iterator for ArcSource {
    type Item = f32;
    fn next(&mut self) -> Option<Self::Item> {
        let sample = self.audio.samples.get(self.index).copied()?;
        // A short playback-only fade avoids the abrupt beginning of a seek.
        let elapsed = (self.index - self.start) / self.audio.channels;
        let fade_samples = (self.audio.sample_rate as usize / 200).max(1);
        let fade = (elapsed as f32 / fade_samples as f32).min(1.0);
        self.index += 1;
        Some(sample * fade)
    }
}

impl Source for ArcSource {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }
    fn channels(&self) -> u16 {
        self.audio.channels as u16
    }
    fn sample_rate(&self) -> u32 {
        self.audio.sample_rate
    }
    fn total_duration(&self) -> Option<Duration> {
        Some(Duration::from_secs_f64(
            (self.audio.samples.len() - self.start) as f64
                / (f64::from(self.audio.sample_rate) * self.audio.channels as f64),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_keeps_channel_interleaving_and_stops_exactly() {
        let audio = Arc::new(AudioBuffer {
            sample_rate: 8_000,
            channels: 2,
            samples: vec![0.25, -0.25, 0.5, -0.5, 0.75, -0.75],
        });
        let mut source = ArcSource {
            audio,
            index: 0,
            start: 0,
        };
        assert_eq!(source.channels(), 2);
        let samples: Vec<f32> = source.by_ref().collect();
        assert_eq!(samples.len(), 6);
        assert!(samples
            .as_chunks::<2>()
            .0
            .iter()
            .all(|frame| (frame[0] + frame[1]).abs() < 1e-8));
        assert_eq!(source.next(), None);
    }
}
