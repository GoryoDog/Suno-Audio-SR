# Sonora Restore native desktop

This crate is the Rust / egui desktop frontend. It shares audio decoding,
resampling, analysis and restoration with `sonora-core`; it does not reimplement
the processing algorithm in UI code. `rodio` provides local audio monitoring.

## Controls

1. Open or drop the source recording. Dropping a file replaces the current source
   and clears any earlier candidate and render.
2. Import a processed copy of that recording, or select an optional AI engine
   and **Compute backend**, then choose **Install / Repair**. The app downloads
   a SHA-256-verified, pinned uv executable, installs managed Python, resolves
   the engine's setup plan, and installs an isolated environment and model.
   Python does not need to be installed beforehand. **Check engine** checks
   dependencies, model files and actual device operators. **Download model**
   reuses the selected Python environment to prepare model files only.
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

## Managed environments and GPU diagnostics

Engine/backend selections use separate compatible environments. The app reads
installation markers at startup, restores saved settings, and selects the
matching Python executable and inference device automatically. An explicit
AMD ROCm or NVIDIA CUDA selection is not silently replaced with CPU. Auto
selection displays its reason and the backend that was actually installed.
Device diagnostics expose the GPU name, HIP/ROCm version, FFT device and kernel
probe returned by the backend. These are operator checks; full-model execution
and listening remain separate validations.

The header's **AI engine setup** button jumps directly to these controls.
Launch with `--demo --show-setup` to display the setup controls alongside the
synthetic audio demo, including when capturing a real renderer screenshot.

**Engine environment · advanced** contains custom Python, worker and model-cache
paths. Changing engine or backend returns to the matching managed selection.
**Find installed environments** rescans installation markers without importing
Python or initializing a GPU. A missing/deleted interpreter cannot be reused
for another engine. Importing an existing candidate requires no Python at all.

Installation progress appears in **Task log**, with **Copy log** for diagnosis.
**Cancel** or closing the app terminates its owned subprocess tree, including
uv/pip descendants (Windows Job Object / Unix process group). A blocked network
read has a 15-second timeout. Partial new installations can be repaired using
the same button; existing unmanaged environments are not overwritten.

## Execution and verification

```text
cargo run -p sonora-desktop
cargo run -p sonora-desktop -- --demo
cargo run -p sonora-desktop -- --smoke-test
cargo test -p sonora-desktop
sonora-restore --install-engine apollo --backend cpu --json
sonora-restore --install-engine apollo --backend cpu --bootstrap-only --json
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

The headless `--install-engine` entry uses the same runtime manager as the GUI.
Its final JSON event has `operation: "install"`, absolute `python` and
`environment` paths, `backend`, `device`, and a verified device/kernel result.
`--runtime-dir ABS_PATH` isolates all managed runtimes/environments;
`--model-dir ABS_PATH` selects the model cache. `--no-prepare` skips only model
downloads. `--bootstrap-only` stops after verified uv, managed Python and the
setup plan, returning `operation: "bootstrap"` and `verified: false`; this is
not an engine-installation or model-inference success. CI exercises full
installation from the distributed package in an isolated directory.

For an actual Linux renderer capture (requires a working X server):

```sh
cargo build -p sonora-desktop --features screenshot --locked
EFRAME_SCREENSHOT_TO="$PWD/gui-linux.png" \
  xvfb-run -a target/debug/sonora-restore --demo
```

All imports, renders, exports and Python operations run in background jobs.
Python is launched using an explicit executable and argument list, never through
a shell. Each job owns its process tree. Packages/models are downloaded only
after the explicit setup or download action; source audio is not uploaded.
An unavailable audio output device produces an actionable error
without disabling processing or export.

These tests establish application behavior. They do not establish perceptual
improvement on a user's music, GPU performance, or physical audio-device output.
