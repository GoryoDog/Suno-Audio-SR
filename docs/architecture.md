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
3. HighBand works at at least 48 kHz; FullBand/Cleanup keep the original sample rate. Resampling uses a Blackman-windowed sinc, 1024 fractional phases and a 0.94 anti-alias cutoff factor. Upsampling uses 64 taps; downsampling widens the kernel to `ceil(64 / ratio)` input taps, rounded up to an even count, where `ratio = output_rate / input_rate`. Supported rates are 8–384 kHz, bounding the longest kernel at 3072 taps. The same kernel is used for both channels.
4. Compare candidate duration before resampling. A difference greater than 250 ms is rejected. Estimate one common lag within ±50 ms using low-passed cross-correlation; require correlation ≥0.35 for non-silent input. Calibrate a common gain within ±12 dB. This is waveform alignment, not musical time stretching. Unrelated, edited or time-warped candidates are not supported.
5. Compute a candidate residual with 4096-sample square-root-Hann STFT windows and 1024-sample hop. HighBand uses a raised-cosine mask from cutoff to cutoff+transition; protected bins have zero mask. Finite-window leakage remains possible. FullBand uses the entire residual and is labeled experimental.
6. HighBand derives one Mid residual and adds it equally to L/R. A mono FullBand candidate also adjusts Mid only. A stereo FullBand candidate can change Side. There is no claim that independent neural channels preserve stereo perceptually.
7. Bound each residual window relative to linked original-channel energy, gate windows below −140 dBFS power-equivalent RMS threshold, multiply by user strength, and normalize overlap-add. Silence means the window energy test; onset/offset boundary leakage is possible. This is not a separate learned artifact detector or transient-preservation model.
8. Optional DC subtraction is per channel. Optional output attenuation is one scalar for all channels, calculated against the requested sample-peak ceiling. No lookahead compression, true-peak compliance, automatic LUFS mastering or declipping is claimed.
9. Export float32 WAV and structured metadata using exclusive file creation. Store SHA-256 over sample rate (u32 LE), channels (u32 LE) and interleaved float32 little-endian PCM. These hashes identify decoded signals, not the original file container.

## Model lifecycle

The Rust RuntimeManager downloads a SHA-256-pinned official uv release, asks its managed Python distribution table for the required pinned Python, and obtains an absolute interpreter path. It invokes the stdlib setup planner to select the engine/backend profile, creates or repairs an owned virtual environment, installs dependencies, prepares pinned model files, and verifies actual device operators. The GUI and `--install-engine` entry point share this code. Engine/backend selections persist; advanced users can supply their own interpreter.

The desktop launches that absolute Python executable through structured process arguments, never a shell command constructed from audio filenames. Inputs are staged as float WAV for predictable decoding. The optional worker prepares pinned upstream model assets separately and records fingerprints. Inference requires local prepared files and does not upload audio. Missing models produce errors rather than bypassing silently.

Long audio is processed with context padding and normalized overlap-add. Padding is removed and exact output length is checked. Chunking can still change model results compared with whole-file inference; it is not mathematically identical for networks with global context. Seed control is recorded, but identical output across every accelerator/library version is not guaranteed.

AudioSR defaults to 50 DDIM steps. Its pinned upstream scheduler accepts exact counts of 1, 2, 4, 5, 8, 10, 20, 25, 40, 50, 100, 125 or 200 within the supported range. Other counts are rejected before model initialization; they can otherwise overrun the schedule or execute a different number of steps than reported. UniverSR defaults to 4 midpoint steps. AudioSR bandwidth cutoffs are 2–16 kHz; UniverSR accepts 4, 6, 8 or 12 kHz. These are model input-bandwidth settings, separate from the stored original audio and its sample rate. See [inference contracts](../engines/inference_contracts.py) and [model state audit](model-state-audit-v0.2.3.md).

The GUI owns the child process tree: a Windows Job Object with KILL_ON_JOB_CLOSE, or a Unix process group. Cancel and window close terminate only that owned subtree, including installer children. A matching pending environment marker allows a later retry; unrelated environments are not modified. Audio loading, processing and export run outside the GUI frame loop. Read-only diagnostic values describe consistency and difference, not a generated "quality score".

## Device placement and inference compatibility

ROCm and NVIDIA CUDA both use PyTorch’s internal `cuda` device spelling; reported `actual_device` distinguishes them using the actual HIP/CUDA build. Explicit accelerator requests fail when unavailable. The probe executes matrix multiplication, convolution, normalization, attention, and model-specific operations, and checks placement before declaring a backend verified. Kernel success is not a full-checkpoint or perceptual-quality test.

STFT/ISTFT are tested separately. When complex FFT kernels are unavailable, Apollo/MPASCNet/UniverSR can keep neural layers on the selected device and run transforms on CPU. AudioSR performs mel/STFT preprocessing and waveform postprocessing on CPU; its conditioning VAE, diffusion model and vocoder remain on the selected neural device. `fft_device` and its reason are reported, while the neural device is never silently changed to CPU.

AudioSR uses an explicitly versioned inference compatibility wheel built from the SHA-256-verified official 0.0.7 distribution. It preserves licensing and model tensors, declares modern compatible dependencies, reads staged WAVs via SoundFile, removes an unused CLAP evaluation module, and makes unused text tokenization and CLAP training imports lazy. The adapter avoids a redundant unused EMA container without substituting the active `model.*` weights. The conditioning VAE retains the upstream encoder and quantization convolution but does not construct its unused decoder/vocoder; the main synthesis VAE is unchanged. With the official checkpoint, the conditioning posterior mean/logvar match the original exactly on the recorded synthetic-mel test. Checkpoint mmap/assign limits duplicate weight memory. After both loading and device placement, the wrapper's ordinary scale reference is rebound to the registered checkpoint buffer; its value, dtype, device and reference identity are verified and reported. Input-peak compensation after upstream output normalization does not constitute an exact inverse normalization or preserve all local dynamics. See [runtime details](radeon-and-setup-ja.md).

## Limits

- Mono/stereo only; no automatic surround downmix, DAW plug-in, or real-time live-processing promise.
- Decoded and resampled PCM are capped at 50 million interleaved samples (about 8m 40s at 48 kHz stereo), in addition to a 60-minute duration cap. This bounds full-track working buffers; longer/high-rate material must be split first.
- CI exercises playback preparation and application logic, not actual playback through physical audio devices.
- RMS comparison is not LUFS. Reported peak is sample peak, not true peak.
- No unconditional source separation, vocal regeneration, restoration of incorrect lyrics, universal denoise, or automatic best-model selector.
- HighBand preserves Side before optional DC correction/output gain, but Mid injection may change perceived width.
- Neural environments/weights are downloaded by the GUI; diagnostics and candidate comparison work before installing them.
- Radeon profiles and real hardware validation infrastructure are implemented. The development host has no Radeon GPU, so physical Radeon end-to-end success must be established on compatible hardware.
- FullBand integration of a bandwidth-extension model does not make it a learned full-band codec restorer. The upstream SR implementations preserve/replace low-frequency information by design.
