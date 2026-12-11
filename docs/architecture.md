# Architecture and signal contract

Sonora Restore is a native Rust application. The GUI is implemented in Rust with egui/eframe; it is not a browser page. The ordinary audio path is Rust. Optional neural inference runs in an isolated Python child process, because the selected official model implementations and checkpoints use PyTorch.

```mermaid
flowchart TD
    A["Original audio"] --> B["Rust decode and diagnostics"]
    B --> C{"Chosen task"}
    C -->|"Keep / cleanup"| F["Protected original"]
    C -->|"Codec artifacts"| D["MPASCNet / Apollo candidate"]
    C -->|"Missing bandwidth"| E["UniverSR / AudioSR candidate"]
    D --> G["Align, calibrate, bound residual"]
    E --> G
    F --> H["Rust mix and level control"]
    G --> H
    H --> I["A/B, difference audition, new WAV + JSON"]
```

## Workspace

| Component | Responsibility |
|---|---|
| `sonora-core` | Validated audio buffers, decode/export, deterministic analysis, resampling, residual fusion |
| `sonora-desktop` | Native UI, transport, worker lifecycle, progress, cancellation, result export |
| `sonora-cli` | Headless analysis, synthesis fixture, fusion, reproducible smoke tests |
| `engines` | Optional local model preparation, fingerprint validation, chunked PyTorch inference |
| `.github/workflows` | Three-platform testing, archives and gated release publication |

## DSP behavior

1. Decode finite mono/stereo float PCM. Other channel layouts require an explicit external downmix. Reject malformed dimensions and unreasonably large amplitudes. Keep original bytes unchanged.
2. Bypass returns the decoded sample array without DSP, including original sample rate, DC and peaks. WAV export changes the container, not the decoded float samples.
3. HighBand works at at least48 kHz; FullBand/Cleanup keep the original sample rate. Resampling uses a64-tap Blackman-windowed sinc,1024 fractional phases and a0.94 anti-alias cutoff factor. The same kernel is used for both channels.
4. Compare candidate duration before resampling. A difference greater than250 ms is rejected. Estimate one common lag within±50 ms using low-passed cross-correlation; require correlation≥0.35 for non-silent input. Calibrate a common gain within±12 dB. This is waveform alignment, not musical time stretching. Unrelated, edited or time-warped candidates are not supported.
5. Compute a candidate residual with4096-sample square-root-Hann STFT windows and1024-sample hop. HighBand uses a raised-cosine mask from cutoff to cutoff+transition; protected bins have zero mask. Finite-window leakage remains possible. FullBand uses the entire residual and is labeled experimental.
6. HighBand derives one Mid residual and adds it equally toL/R. A mono FullBand candidate also adjusts Mid only. A stereo FullBand candidate can change Side. There is no claim that independent neural channels preserve stereo perceptually.
7. Bound each residual window relative to linked original-channel energy, gate windows below−140 dBFS power-equivalent RMS threshold, multiply by user strength, and normalize overlap-add. Silence means the window energy test; onset/offset boundary leakage is possible. This is not a separate learned artifact detector or transient-preservation model.
8. Optional DC subtraction is per channel. Optional output attenuation is one scalar for all channels, calculated against the requested sample-peak ceiling. No lookahead compression, true-peak compliance, automatic LUFS mastering or declipping is claimed.
9. Export float32 WAV and structured metadata using exclusive file creation. Store SHA-256 over sample rate(u32 LE), channels(u32 LE) and interleaved float32 little-endian PCM. These hashes identify decoded signals, not the original file container.

## Model lifecycle

The desktop launches a configured Python executable through structured process arguments, never a shell command constructed from audio filenames. Inputs are staged as float WAV for predictable decoding. The optional worker prepares pinned upstream model assets separately and records fingerprints. Inference requires local prepared files and does not upload audio. Missing models produce errors rather than bypassing silently.

Long audio is processed with context padding and normalized overlap-add. Padding is removed and exact output length is checked. Chunking can still change model results compared with whole-file inference; it is not mathematically identical for networks with global context. Seed control is recorded, but identical output across every accelerator/library version is not guaranteed.

The GUI keeps the exact child-process handle and requests cancellation/termination on cancel or window close. Audio loading, processing and export run outside the GUI frame loop. Read-only diagnostic values describe consistency and difference, not a generated "quality score".

## Limits of the first release

- Mono/stereo only; no automatic surround downmix, DAW plug-in, or real-time live-processing promise.
- Decoded and resampled PCM are capped at50 million interleaved samples (about8m40s at48kHz stereo), in addition to a60-minute duration cap. This bounds full-track working buffers; longer/high-rate material must be split first.
- Native playback testing in CI does not constitute testing every physical audio device.
- RMS comparison is not LUFS. Reported peak is sample peak, not true peak.
- No unconditional source separation, vocal regeneration, restoration of incorrect lyrics, universal denoise, or automatic best-model selector.
- HighBand preserves Side before optional DC correction/output gain, but Mid injection may change perceived width.
- Additional neural environments/weights are installed separately; the GUI remains usable for diagnostics and candidate comparison without them.
