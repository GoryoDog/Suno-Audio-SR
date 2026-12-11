# Sonora Restore native desktop

This crate is the Rust / egui desktop frontend. It shares audio decoding,
resampling, analysis and restoration with `sonora-core`; it does not reimplement
the processing algorithm in UI code. `rodio` provides local audio monitoring.

## Controls

1. Open or drop the source recording. Dropping a file replaces the current source
   and clears any earlier candidate and render.
2. Import a processed copy of that recording, or use an optional Python model.
   **Check engine** inspects local file/dependency availability. **Download
   model** explicitly downloads the pinned model files; Python dependencies
   still need the setup instructions in the project documentation.
3. Choose bypass, signal cleanup, high-band fusion or experimental full-band
   fusion. Render to create a comparison. Changing controls does not mutate an
   earlier render; export is disabled until the new settings have been rendered.
4. Monitor A (original), B (restored), the output-minus-original difference or
   the raw AI candidate. Clicking the waveform seeks; Space toggles playback.
   Switching sources retains the elapsed position. Monitoring includes a short
   fade at the start of playback and is not sample-synchronous ABX testing.
5. Export creates a **new** float32 WAV and a JSON processing report. Existing
   WAVs and reports are refused. If an AI candidate was used, the report also
   records its parameters and the model provenance returned by the worker.

RMS matching uses whole-track RMS and one common attenuation for the original,
candidate and restored choices to leave playback headroom. It is not integrated
LUFS matching. Difference monitoring is not normalized, and it includes changes
caused by the output's linked gain. None of the monitoring controls change the
exported waveform.

## Execution and verification

```text
cargo run -p sonora-desktop
cargo run -p sonora-desktop -- --demo
cargo run -p sonora-desktop -- --smoke-test
cargo test -p sonora-desktop
```

`--smoke-test` verifies the actual float-WAV import / bypass / difference / export
path without opening a display or an audio device. Unit tests exercise the real
egui layout at normal and minimum window sizes, export collision behavior,
channel interleaving and exact subprocess termination when a job is dropped.
The worker transport regression test requires Python 3 and verifies Japanese
JSON messages and paths through an actual subprocess with UTF-8 forced even
under a legacy locale. CI explicitly installs Python before running these tests.
The ignored subprocess fixture is launched explicitly by its cancellation test;
it is not an unimplemented test gate.

For an actual Linux renderer capture (requires a working X server):

```sh
cargo build -p sonora-desktop --features screenshot --locked
EFRAME_SCREENSHOT_TO="$PWD/gui-linux.png" \
  xvfb-run -a target/debug/sonora-restore --demo
```

All imports, renders, exports and Python operations run in background jobs.
Python is launched using an explicit executable and argument list, never through
a shell. Each job owns its subprocess; cancellation or app shutdown kills that
process. The application does not automatically install packages or upload
source audio. An unavailable audio output device produces an actionable error
without disabling processing or export.

These tests establish application behavior. They do not establish perceptual
improvement on a user's music, GPU performance, or physical audio-device output.
