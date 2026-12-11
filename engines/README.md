# Optional research-model workers

The Rust desktop app performs decoding, analysis, comparison, conservative mixing,
and export. These Python workers produce an **optional candidate** using the
authors' published neural-network weights. A completed model run does not prove
that a Suno/Udio recording sounds better. Keep the original and compare at matched
loudness; the research conclusions and listening protocol are in
[research-ja.md](../docs/research-ja.md) and [evaluation.md](../docs/evaluation.md).

## Available engines and validation scope

| ID | Intended task | Output | Weights | Actual validation in this project |
| --- | --- | --- | --- | --- |
| `mpascnet` | Music codec artifacts; experimental for generated music | 44.1 kHz, independent L/R | 26.0 MB | Official-checkpoint CPU inference, 1-second synthetic stereo fixture, default chunk settings |
| `apollo` | Music codec artifacts; experimental for generated music | 44.1 kHz, independent L/R | 66.5 MB | Official-checkpoint CPU inference, 1-second synthetic stereo fixture, default chunk settings |
| `universr` | Bandwidth extension, general-audio checkpoint | 48 kHz mono mid | 229.1 MB | Official-checkpoint CPU inference, **0.1-second fixture, one step, shortened chunks only** |
| `audiosr` | Diffusion bandwidth extension, Basic checkpoint | 48 kHz mono mid | 6.18 GB | Published API and wheel inspected; **full checkpoint inference has not been run here** |

Apollo is the initial codec-restoration candidate in the GUI. MPASCNet remains
an explicitly experimental research comparator: integration checks observed
timing offsets that can vary between chunks. The published preprocessing and
reconstruction formulas match, and transform-only round trips are accurate;
successful inference does not establish temporal consistency of the model output.
The current single whole-track alignment cannot repair varying local offsets.
This is a limitation of the tested combination, not a universal quality ranking.
UniverSR and AudioSR are separate bandwidth-extension experiments; they do not
establish that in-band singing or instrument artifacts are repaired.

The successful CPU runs are recorded in [validation/](validation/), including
exact model hashes, software versions, duration/channel checks, and nonidentity
checks. They use synthetic tones, not a music-quality benchmark. Cold model load,
padding, and other processes affect elapsed time; do not interpret those numbers
as real-time factors. The default UniverSR four-step, four-second padded CPU run
was interrupted after more than five minutes. Its normal-duration throughput is
not validated. Release CI adds OS-specific CPU checkpoint checks; consult its
model-smoke artifacts separately from the original local records. End-user
audio hardware, CUDA, Apple MPS, AMD ROCm, and DirectML have **not** been tested
here. The supplied setup uses CPU wheels.

## Setup

Python 3.10 or 3.11 is the supported setup-script choice. Use an isolated
environment. MPASCNet, Apollo, and UniverSR can share the newer environment;
AudioSR needs a separate environment because its published package pins
NumPy <= 1.23.5, librosa 0.9.2, and transformers 4.30.2. The actual newer-engine
CPU smoke environment used Python 3.12.16 and PyTorch 2.8.0+cpu; see the JSON
reports for the observed versions.

From the repository root, the project setup script creates the environment and
installs the appropriate dependency set. See its options and the Japanese usage
guide:

```console
python scripts/setup_engine.py --help
```

For manual CPU setup of MPASCNet/Apollo in an already activated environment:

```console
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r engines/requirements-restoration.txt
```

For UniverSR, add matching audio/vision packages and its requirements:

```console
python -m pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r engines/requirements-universr.txt
```

For AudioSR, use **a different Python 3.10/3.11 environment**:

```console
python -m pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r engines/requirements-audiosr.txt
```

AudioSR's primary wheel is pinned by its SHA-256 URL. Its environment and complete
inference are still an experimental integration, not an end-to-end validation.
The newer model sources are downloaded at explicit Git commits. Transitive pip
dependencies are not a complete hashed lockfile.

The GUI's **Python executable** must point to this environment's executable:
`.../Scripts/python.exe` on Windows, or `.../bin/python` on Linux/macOS. Selecting
a model does not install Python packages automatically.

## Prepare once; infer from local files

Commands below use Apollo as the initial candidate. `--model-dir` is always the
shared cache **root**, not its `apollo` subdirectory.

```console
python engines/worker.py doctor --engine apollo
python engines/worker.py prepare --engine apollo
python engines/worker.py infer --engine apollo --input source.wav --output candidate.wav --device cpu
```

`prepare` explicitly downloads each source/weight artifact listed in
`models.lock.json`, verifies its byte count and SHA-256, and preserves the upstream
license/readme files. No weights or copied third-party model source are bundled
in this Git repository or the Rust release. Failed or corrupted existing cache
files cause an error; remove the named file before preparing again.

`doctor` performs a fast dependency/file **presence check**. It does not import
PyTorch, prove GPU availability, or hash multi-gigabyte weights. Its result says
`verified: false` for that reason. `infer` verifies every cached artifact before
loading it. Inference enables Hugging Face offline modes and blocks Python
socket connections; it never calls a model-download command. This is an
application behavior, not an operating-system network sandbox.

Cache defaults are `%LOCALAPPDATA%/sonora-restore/models` on Windows and
`${XDG_CACHE_HOME:-~/.cache}/sonora-restore/models` elsewhere. Set
`SONORA_MODEL_DIR` or pass `--model-dir` to use another root. Paths with spaces and
Japanese characters are supported; no shell command is assembled by the GUI.
Protocol stdout is ASCII JSON Lines, which safely carries Unicode via JSON
escapes even when Windows redirects Python using CP932.

Output is a **new float32 WAV file**. Existing files and input/output aliases are
rejected. A temporary file is committed through a same-directory hard link, so
the output filesystem must support hard links, such as NTFS, APFS, or ext4.
The worker rejects nonfinite samples, model shape changes, duration mismatches,
and a zero/missing checkpoint; it does not fall back to a fake identity result.
Silent input chunks are passed through deliberately.

## Parameters and signal handling

| Engine | Core chunk | Overlap | Context on each side | Sampling steps | Cutoff parameter |
| --- | --- | --- | --- | --- | --- |
| MPASCNet | 3 s | 0.5 s | 0.5 s | Unused | Unused by model |
| Apollo | 3 s | 0.5 s | 0.5 s | Unused | Unused by model |
| UniverSR | 3 s | 0.5 s | 0.5 s | 4, midpoint | Exactly 4,000 / 6,000 / 8,000 / 12,000 Hz |
| AudioSR | 4.096 s | 1.024 s | 0.512 s | 50 DDIM | 2,000–16,000 Hz |

`--seed 42`, `--threads 4`, and `--device cpu` are the defaults. Custom chunk,
overlap, and context durations are available through the CLI. Overlap cannot
exceed half the retained chunk. Longer context increases memory and computation.
Apollo channels run sequentially because its published network already processes
them independently. An earlier eight-second padded stereo trial was killed by
the execution environment; the smaller defaults passed the real CPU smoke test.

Chunks use real neighboring samples as context, reflect at actual file edges,
discard model context, and normalize overlap-add weights. This retains exactly
the native-rate frame count, including partial final chunks, but is not identical
to whole-track inference. MPASCNet's preprocessing matches the published
peak-normalization/STFT behavior; its gain is restored afterwards. AudioSR's
upstream peak-0.5 normalization is compensated per chunk. AudioSR is constructed
locally because its convenience `build_model` ignores the supplied checkpoint
path and downloads a model.

The SR adapters downmix the candidate to `(L + R) / 2`. The Rust **HighBand** mixer
can retain the original side signal and trusted frequencies. They do not provide
joint stereo synthesis. They apply the selected bandwidth limitation only to the
model's candidate input to match the model conditioning; the user's original is
retained by the application. This can remove already-present high frequencies
from the candidate, so do not apply SR solely because a file has a 44.1/48 kHz
sample-rate label. UniverSR receives a native 48 kHz temporary WAV to distinguish
actual sample rate from effective bandwidth, and it pads to the STFT hop before
trimming to prevent duration loss.

The worker accepts at most 50 million interleaved samples both before loading and
after resampling: approximately 8.7 minutes of 48 kHz stereo. Memory requirements
also include overlap-add arrays and the neural network. Use shorter excerpts or
split long files. The application does not infer an unsupported AMD device as
CUDA; CPU remains available on a Windows AMD machine.

## Tests and optional real-model checks

The regular test suite downloads nothing and does not need PyTorch:

```console
python -m pip install -r engines/requirements-ci.txt
python -m unittest discover -s engines/tests -v
```

It covers normalized overlap-add boundaries, stereo and partial tails, resampling
length, resource limits, nonfinite output, refusal to overwrite, checkpoint
corruption, offline socket behavior, CLI errors, and Unicode JSON transport.

After preparing a real model, the following opt-in test synthesizes tones,
executes the checkpoint, checks output integrity, and writes a new JSON report:

```console
python engines/smoke.py --engine mpascnet --report mpascnet-smoke.json
```

The restricted UniverSR CPU check recorded here used:

```console
python engines/smoke.py --engine universr --report universr-short-smoke.json --seconds 0.1 --steps 1 --chunk-seconds 0.256 --overlap-seconds 0 --context-seconds 0.128
```

That command is an execution test, not a recommended music-quality preset. For
perceptual evaluation, use real authorized tracks, the untouched original, blind
level-matched comparisons, and the protocol in `docs/evaluation.md`.

## Primary implementations and licenses

The MIT license of Sonora Restore applies to our own adapter/application code.
Third-party code and weights retain their respective terms, documented in
[model-licenses.md](../docs/model-licenses.md) and the pinned manifest.

| Engine | Authors' implementation | Code license | Weight license |
| --- | --- | --- | --- |
| MPASCNet | [xinghour/MPASCNet](https://github.com/xinghour/MPASCNet) | Apache-2.0 | CC-BY-4.0 |
| Apollo | [JusperLee/Apollo](https://github.com/JusperLee/Apollo) | CC-BY-SA-4.0 | CC-BY-SA-4.0 |
| UniverSR | [woongzip1/UniverSR](https://github.com/woongzip1/UniverSR) | MIT | CC-BY-4.0 |
| AudioSR | [haoheliu/versatile_audio_super_resolution](https://github.com/haoheliu/versatile_audio_super_resolution) | MIT | Apache-2.0 |

Audited versions, source/weight revisions, URLs, sizes, and hashes are recorded in
`models.lock.json`; review date is 2026-12-11 (Japan time).
