# Local research-model engines (v0.2.3)

The Rust application decodes, diagnoses, compares, mixes and exports audio. The
optional Python workers generate candidates using the authors’ published neural
weights. An inference/integration pass does not establish better music quality.
See [the research](../docs/research-ja.md), [listening protocol](../docs/evaluation.md)
and [current validation evidence](../docs/validation-v0.2.3.md).

## Engines and normal settings

| Engine | Task | Candidate output | Weights | Steps | Retained chunk / overlap / context per side |
|---|---|---|---|---|---|
| Apollo | Codec-artifact restoration candidate | 44.1 kHz, independent L/R | 66.5 MB | Not applicable | 3 / 0.5 / 0.5 s |
| MPASCNet | Experimental codec-artifact comparator | 44.1 kHz, independent L/R | 26.0 MB | Not applicable | 3 / 0.5 / 0.5 s |
| UniverSR | Bandwidth extension | 48 kHz mono Mid | 229.1 MB | 4 midpoint steps | 3 / 0.5 / 0.5 s |
| AudioSR Basic | Diffusion bandwidth extension | 48 kHz mono Mid | 6.18 GB | 50 DDIM steps | 4.096 / 1.024 / 0.512 s |

Apollo remains the initial codec-restoration candidate. MPASCNet has shown timing
offsets varying across chunks on a private music test; the application’s single
whole-track alignment cannot repair that. Successful synthetic tests do not
remove this limitation.

SR model candidates can be passed to both FullBand and HighBand fusion. However,
UniverSR’s low-frequency spectral replacement and AudioSR’s low-band replacement
mean FullBand fusion does **not** turn these models into trained full-band codec
restorers. Low-/high-band residual measurements are consistency diagnostics,
not quality scores. Original stereo Side is preserved when a mono candidate is
mixed, subject to the documented common output gain and optional DC processing.

## GUI-managed installation

Choose an engine, choose **Compute backend**, and press **Install / Repair**.
The Rust RuntimeManager downloads a SHA-256-pinned official uv, installs pinned
managed Python, obtains its absolute path, calls the setup planner, installs a
separate engine/backend environment and prepares models. No Python installation,
PATH edit or manual `setup_engine.py` command is needed.

The same operation is available for CI and automation:

```console
sonora-restore --install-engine apollo --backend cpu --json
sonora-restore --install-engine audiosr --backend rocm --json
```

`--runtime-dir` and `--model-dir` choose storage roots. `--bootstrap-only` verifies
only uv/Python discovery and planning, with `verified=false`; it is not complete
engine installation. `--no-prepare` skips model download. Normal GUI installation
prepares the model as well as the Python environment.

CPU, NVIDIA CUDA, AMD ROCm and Apple MPS profiles are defined in
[backend_profiles.py](backend_profiles.py). Radeon uses AMD’s fixed ROCm 7.2.1 /
PyTorch 2.9.1 / Python 3.12 profile. OS drivers and a supported GPU are prerequisites.
No driver installation, security setting change or device permission change is
performed. See [Radeon details](../docs/radeon-and-setup-ja.md) for official sources
and the limits of current hardware validation.

Automatic hardware enumeration selects an installation candidate. A real runtime
probe then distinguishes HIP from NVIDIA CUDA, executes required neural and FFT
operations, and records GPU name/version/placement. Explicit GPU requests fail
when unavailable; they are not silently changed to CPU. CPU remains an explicit
choice. If GPU complex FFT is unavailable, the neural network can remain on the
GPU with disclosed CPU STFT/ISTFT. AudioSR mel/STFT preprocessing and waveform
postprocessing run on CPU; its conditioning VAE, diffusion model and vocoder stay
on the selected neural device.

Completed environment markers include the exact absolute Python and verified
backend. Switching engine/backend discovers the matching environment. The GUI
saves its preferences. Existing unmanaged directories are not modified; advanced
users may instead supply their own Python and run **Check engine**.

The underlying planner remains available to developers:

```console
python scripts/setup_engine.py --engine audiosr --backend rocm --plan --json
```

`--plan` is read-only and stdlib-only. Actual setup must run with the planned
Python minor; the GUI handles this selection automatically. PyTorch variants are
constrained during later dependency resolution to avoid replacing HIP/CUDA wheels
with another build. `pip check` and actual runtime verification are required.
Transitive pip dependencies are not a fully hashed lockfile.

## AudioSR compatibility distribution

Managed AudioSR uses Python 3.12 and `audiosr==0.0.7+sonora.4`. The
[builder](../scripts/build_audiosr_compat.py) verifies the official 0.0.7 wheel’s
SHA-256, retains its MIT license, produces explicit derivative metadata and a
new RECORD, and records source/modified file hashes in `SONORA_COMPAT.json`.

The changes are inference-specific: modern declared dependencies, SoundFile WAV
input instead of TorchAudio 2.9’s TorchCodec path, omission of an unused CLAP
evaluation module, and lazy unused text-tokenizer construction. The model adapter
constructs the architecture locally, omits an unused EMA container without changing
the active `model.*` weights, builds only the conditioning VAE’s encoder/quant_conv
(the main VAE is unchanged), and uses checkpoint mmap/assign to reduce duplicate
weight memory. The recorded official-checkpoint encoder equivalence test has
exactly matching posterior mean/logvar. After loading and device placement, the
adapter reconnects the conditioning wrapper's ordinary scale reference to the
registered checkpoint buffer and validates its scalar value, dtype and device.
The adapter rejects missing active state. Checkpoint tensors are unchanged.
A full inference pass, not import success, is required by release CI.

The legacy `requirements-audiosr.txt` remains an explicitly separate historical
baseline for Python 3.10/3.11. It is not the managed v0.2 installation route.

## Local model preparation and protocol

`--model-dir` is the shared cache root, not an engine subdirectory:

```console
python engines/worker.py prepare --engine apollo
python engines/worker.py doctor --engine apollo --device cpu --probe-device
python engines/worker.py infer --engine apollo --input source.wav --output candidate.wav --device cpu
```

`prepare` downloads only the manifest’s pinned source/checkpoint files and
preserves upstream notices. Byte counts and SHA-256 values are checked. No model
weights or copied upstream source are bundled in the Git repository or native
archives. A bad existing cache file is reported by name; the hash check is not
bypassed. The fast `doctor` without `--probe-device` checks presence only and does
not establish GPU availability. The GUI requests the real probe and model hashes.

Before inference the worker verifies local artifacts, enables Hugging Face offline
modes, and blocks Python socket connections. It does not call a download command.
This is application behavior, not an operating-system network sandbox. Audio is
not uploaded. Protocol stdout uses ASCII JSON Lines with Unicode escapes; paths
with Japanese characters and spaces are passed as separate process arguments.

Cache defaults are `%LOCALAPPDATA%/sonora-restore/models` on Windows and
`${XDG_CACHE_HOME:-~/.cache}/sonora-restore/models` elsewhere. `SONORA_MODEL_DIR`
or `--model-dir` overrides this location.

Output is a new float32 WAV. Existing output/input aliases, nonfinite samples,
invalid shape and duration errors are rejected. A temporary file is committed
through a same-directory hard link; use a filesystem supporting hard links such
as NTFS, APFS or ext4. Model failures do not return an identity signal as success.
Silent input chunks are passed through deliberately.

## Signal handling and limits

The defaults are seed 42, four CPU threads and CPU for direct worker invocation.
AudioSR defaults to 50 DDIM steps; its accepted exact counts are
`1, 2, 4, 5, 8, 10, 20, 25, 40, 50, 100, 125, 200`. Other counts are rejected
before loading the model because the pinned upstream scheduler can crash or run
more steps than requested. The GUI exposes the same discrete choices. UniverSR
defaults to 4 midpoint steps. See the [model state audit](../docs/model-state-audit-v0.2.3.md).
UniverSR cutoffs are exactly 4/6/8/12 kHz; AudioSR accepts 2–16 kHz. SR bandwidth
limiting affects only the candidate, never the stored original. High frequencies
already present in the original may be replaced by a different estimate, so SR
should be an explicit comparison rather than a sample-rate-label upgrade.

Chunks use neighboring samples for context, reflect at true file edges, discard
model context, and use normalized overlap-add. Exact output length is retained,
including partial final chunks. This does not make chunked inference identical
to whole-track inference. Apollo channels run serially, matching the upstream
independent-channel behavior. MPASCNet's shared peak normalization is compensated
per chunk. AudioSR also normalizes generated output to peak 0.5 upstream; its
adapter restores the input peak scale, which is not an exact inverse of input
normalization and can leave local level differences.

AudioSR rounds its input to a multiple of 5.12 s; the default retained chunk and
context form one 5.12 s block. It is not always a 10.24 s minimum. UniverSR processes
its default four-second block with its STFT-hop padding. Reports distinguish
original fixture duration, inference block size, padding, default steps and any
reduced experimental settings.

The worker caps decoded/resampled input at 50 million interleaved samples and
60 minutes. Neural-model memory is additional. Use short excerpts to establish
hardware feasibility; default 50-step AudioSR CPU inference is substantially more
expensive than simple DSP. Physical GPU/VRAM capacity is verified on the user’s
hardware, not inferred from the CPU test.

## Tests

The ordinary unit tests do not download models:

```console
python -m pip install -r engines/requirements-ci.txt
python -m unittest discover -s engines/tests -v
python -m unittest discover -s scripts/tests -v
```

After preparing a real engine and compiling the Rust CLI, run both fusion modes:

```console
python scripts/test_fullband_engines.py --engine audiosr --cli target/release/sonora --report audiosr-fullband.json --seconds 2 --threads 4
```

This test uses nonperiodic stereo synthetic audio, not user music. It runs the
real checkpoint with default steps/chunks, then the Rust FullBand and HighBand
pipeline. It checks finite/nonidentity output, duration/channels, common output
ceiling, preserved Side for mono SR, band-limited residual diagnostics, and refusal
of unrelated/nonfinite/wrong-duration candidates. A failure produces no success
claim. Linux sampled RSS is an observation, not a guaranteed peak-RAM measurement.

Release CI starts the model jobs after native packaging succeeds, then runs the
packaged GUI RuntimeManager installer and this 2-second test for all four engines
on Windows and Linux (eight jobs). AudioSR executes its real upstream scale,
encoder and exact-schedule regressions in the managed environment without skips;
the Linux job also compares full 50-step sampling against an independent ordinary
copy-load reference and a stale-scale negative control in fresh processes.
An additional mandatory Windows job reproduces the old distributed import error
and verifies AudioSR 50-step CPU inference and both fusion modes using real AMD
HIP wheels. It is not a physical Radeon or complete managed ROCm installation
test. Native 3 + model 8 + AMD 1 must all pass before the final release job.
A separate manually triggered Radeon workflow requires an actual compatible GPU
runner and records the real device. The ordinary CPU matrix does not prove
Radeon, CUDA or MPS end-to-end performance. Historical
v0.1 one-step UniverSR tests remain in `validation/` as historical records, not as
the v0.2 normal-setting evidence.

## Attribution

| Engine | Official implementation | Code | Weights |
|---|---|---|---|
| MPASCNet | [xinghour/MPASCNet](https://github.com/xinghour/MPASCNet) | Apache-2.0 | CC-BY-4.0 |
| Apollo | [JusperLee/Apollo](https://github.com/JusperLee/Apollo) | CC-BY-SA-4.0 | CC-BY-SA-4.0 |
| UniverSR | [woongzip1/UniverSR](https://github.com/woongzip1/UniverSR) | MIT | CC-BY-4.0 |
| AudioSR | [haoheliu/versatile_audio_super_resolution](https://github.com/haoheliu/versatile_audio_super_resolution) | MIT | Apache-2.0 |

Audited revisions, URLs, sizes and SHA-256 values are in `models.lock.json`.
See [license details](../docs/model-licenses.md). Review date: 2026-12-11 Japan time.
