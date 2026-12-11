#!/usr/bin/env python3
"""Verify real model -> Rust FullBand/HighBand using public synthetic audio only.

Prepare the selected engine first. This is an execution and preservation test,
not a music-quality benchmark. No input-file option exists: audio measurements
in these reports always describe the generated synthetic fixture.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engines.audio_runtime import convert_rate  # noqa: E402
from engines.model_store import default_cache, registry  # noqa: E402

RATE = 48000
SEED = 42
FIXTURE_VERSION = "nonperiodic-stereo-chirps-transients-v1"
DEFAULTS = {
    "apollo": (3.0, 0.5, 0.5, None),
    "mpascnet": (3.0, 0.5, 0.5, None),
    "universr": (3.0, 0.5, 0.5, 4),
    "audiosr": (4.096, 1.024, 0.512, 50),
}


def emit(event: str, **values) -> None:
    print(json.dumps({"event": event, **values}, ensure_ascii=True, allow_nan=False), flush=True)


def bandlimited_noise(rng: np.random.Generator, frames: int, cutoff: float) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(frames))
    frequencies = np.fft.rfftfreq(frames, 1 / RATE)
    mask = np.clip((cutoff - frequencies) / max(cutoff * 0.15, 1), 0, 1)
    noise = np.fft.irfft(spectrum * (0.5 - 0.5 * np.cos(np.pi * mask)), n=frames)
    return noise / max(float(np.std(noise)), 1e-12)


def synthetic_fixture(seconds: float, seed: int = SEED) -> np.ndarray:
    """Aperiodic pitched/transient mixture with a nonzero, independent Side.

    The frequencies and amplitudes vary continuously; a seeded noise component
    prevents the repeated-cycle alignment ambiguity of the v0.1 sine fixture.
    Source bandwidth is deliberately below 12 kHz for a defined SR task.
    """
    frames = round(seconds * RATE)
    if frames < RATE // 10:
        raise ValueError("Fixture must last at least 0.1 seconds")
    rng = np.random.default_rng(seed)
    t = np.arange(frames, dtype=np.float64) / RATE
    u = t / seconds
    phase = 2 * np.pi * (173 * t + 39 * t * t / seconds + 2.7 * np.sin(2.3 * u))
    envelope = 0.45 + 0.30 * np.sin(3.7 * np.pi * u + 0.3) ** 2 + 0.25 * u
    mid = sum(np.sin(h * phase + h * 0.17) / h for h in range(1, 13)) * envelope * 0.052
    mid += bandlimited_noise(rng, frames, 2400) * (0.010 + 0.008 * u)
    mid += bandlimited_noise(rng, frames, 10800) * 0.007
    for fraction, frequency, width in ((0.17, 1300, 0.018), (0.43, 3700, 0.011), (0.79, 5700, 0.025)):
        delta = t - fraction * seconds
        burst = np.exp(-0.5 * (delta / min(width, seconds / 12)) ** 2)
        mid += 0.065 * burst * np.sin(2 * np.pi * (frequency * delta + 900 * delta * delta))
    side = 0.020 * np.sin(2 * np.pi * (291 * t + 75 * t * t / seconds))
    side += bandlimited_noise(rng, frames, 6500) * (0.005 + 0.004 * u)
    fade = np.minimum(1, t / min(0.015, seconds / 8))
    fade *= np.minimum(1, (seconds - t) / min(0.021, seconds / 8))
    audio = np.column_stack((mid + side, mid - side)) * fade[:, None]
    audio *= 0.32 / max(float(np.max(np.abs(audio))), 1e-12)
    return np.asarray(audio, dtype=np.float32)


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values, dtype=np.float64) ** 2)))


def band_rms(values: np.ndarray, rate: int, lower: float, upper: float) -> float:
    """Parseval RMS of selected discrete Fourier bins; a diagnostic, not LUFS."""
    x = np.asarray(values, dtype=np.float64)
    spectrum = np.fft.rfft(x, axis=0)
    frequencies = np.fft.rfftfreq(len(x), 1 / rate)
    weights = np.full(len(frequencies), 2.0)
    weights[0] = 1.0
    if len(x) % 2 == 0:
        weights[-1] = 1.0
    selected = (frequencies >= lower) & (frequencies < upper)
    power = np.sum(np.abs(spectrum[selected]) ** 2 * weights[selected, None])
    return float(np.sqrt(power / (len(x) ** 2 * x.shape[1])))


def validate_backend(result: dict, requested: str) -> dict:
    keys = (
        "requested_device", "actual_device", "backend", "torch_device", "torch_version",
        "torch_cuda_version", "torch_hip_version", "gpu_name", "gpu_arch", "cpu_fallback",
        "fallback_reason", "fft_device", "fft_fallback_reason", "kernel_probe",
    )
    information = {key: result.get(key) for key in keys}
    if information["requested_device"] != requested or information["actual_device"] != requested:
        raise RuntimeError("Worker actual/requested device does not match the explicitly requested backend")
    if information["backend"] != requested or information["cpu_fallback"] is not False:
        raise RuntimeError("Worker silently changed backend or failed to report its fallback status")
    torch_device = str(information["torch_device"])
    if requested == "cpu" and torch_device != "cpu":
        raise RuntimeError("CPU request used a different Torch device")
    if requested == "rocm" and (not information["torch_hip_version"] or not torch_device.startswith("cuda")):
        raise RuntimeError("ROCm result lacks a HIP build or an actual HIP device")
    if requested == "cuda" and (information["torch_hip_version"] or not information["torch_cuda_version"] or not torch_device.startswith("cuda")):
        raise RuntimeError("CUDA result does not describe an NVIDIA CUDA device")
    if requested == "mps" and not torch_device.startswith("mps"):
        raise RuntimeError("MPS request used a different Torch device")
    probe = information["kernel_probe"]
    if not isinstance(probe, dict) or probe.get("passed") is not True or any(
        probe.get(part, {}).get("passed") is not True for part in ("neural", "fft")
    ):
        raise RuntimeError("Worker did not pass actual neural and FFT operator probes")
    if probe.get("physical_gpu_tested") is not (requested != "cpu"):
        raise RuntimeError("Worker operator-probe GPU evidence does not match the request")
    if probe["neural"].get("device") != torch_device or probe["fft"].get("device") != information["fft_device"]:
        raise RuntimeError("Worker operator-probe devices disagree with its backend report")
    if requested != "cpu" and not information["gpu_name"]:
        raise RuntimeError("GPU inference result does not identify the tested GPU")
    return information


def validate_audiosr_conditioning(result: dict) -> dict:
    """Check the live non-buffer alias, not merely checkpoint key coverage."""
    adapter = result.get("provenance", {}).get("adapter", {})
    latent = adapter.get("latent_scale_factor")
    conditioning = adapter.get("conditioning_scale_factor")
    if (isinstance(latent, bool) or not isinstance(latent, (int, float))
            or not math.isfinite(latent) or latent <= 0):
        raise RuntimeError("AudioSR did not report a valid loaded latent scale")
    if (isinstance(conditioning, bool) or not isinstance(conditioning, (int, float))
            or conditioning != latent or adapter.get("conditioning_scale_shared_reference") is not True):
        raise RuntimeError("AudioSR conditioning uses a stale or detached latent scale")
    return {"passed": True, "latent_scale_factor": latent, "conditioning_scale_factor": conditioning,
            "shared_reference_after_load_and_device_placement": True}


def validate_candidate_diagnostics(result: dict, engine: str) -> dict:
    """Reject gross corruption of this known synthetic fixture, not rate music."""
    diagnostics = result.get("candidate_diagnostics")
    if not isinstance(diagnostics, dict) or not isinstance(diagnostics.get("flags"), list):
        raise RuntimeError("Worker did not report candidate spectral diagnostics")
    if engine not in {"audiosr", "universr"}:
        return {"applicable": False, "scope": "Spectral measurements only; this engine has no SR anomaly gate",
                "perceptual_quality_verified": False}
    if diagnostics["flags"]:
        raise RuntimeError("Synthetic fixture candidate has gross spectral corruption: "
                           + ", ".join(diagnostics["flags"]))
    return {"passed": True, "applicable": True, "flags": [], "scope": "Gross-corruption regression for the synthetic SR fixture only",
            "perceptual_quality_verified": False}


def process_rss_mib(pid: int) -> float | None:
    """Linux worker RSS, sampled rather than a platform-independent peak claim."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError):
        pass
    return None


def run_worker(command: list[str], directory: Path, timeout: float, memory_limit: float,
               measurements: dict | None = None) -> tuple[dict, dict]:
    events: list[dict] = []
    messages: queue.Queue = queue.Queue()
    started = time.monotonic()
    peak_rss = None
    log = directory / "worker-stderr.log"
    environment = os.environ.copy()
    environment.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    with log.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr, text=True,
                                   encoding="utf-8", errors="strict", env=environment)

        def read_stdout() -> None:
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    messages.put(line)
            except Exception as error:
                messages.put(error)
            finally:
                messages.put(None)

        reader = threading.Thread(target=read_stdout, daemon=True)
        reader.start()
        last_heartbeat = started
        try:
            finished = False
            while not finished:
                now = time.monotonic()
                if now - started > timeout:
                    raise TimeoutError(f"Worker exceeded {timeout:g} seconds")
                rss = process_rss_mib(process.pid)
                if rss is not None:
                    peak_rss = max(peak_rss or 0, rss)
                    if memory_limit and rss > memory_limit:
                        raise MemoryError(f"Worker RSS exceeded the requested {memory_limit:g} MiB limit")
                if now - last_heartbeat >= 30:
                    emit("heartbeat", elapsed_seconds=round(now - started, 1), worker_rss_mib=rss)
                    last_heartbeat = now
                try:
                    line = messages.get(timeout=0.25)
                except queue.Empty:
                    continue
                if line is None:
                    finished = True
                elif isinstance(line, Exception):
                    raise line
                elif line.strip():
                    event = json.loads(line)
                    if not isinstance(event, dict) or not isinstance(event.get("event"), str):
                        raise RuntimeError("Worker emitted a malformed protocol event")
                    events.append(event)
                    if event["event"] in {"progress", "warning", "error"}:
                        emit("worker", payload=event)
            code = process.wait(timeout=max(1.0, timeout - (time.monotonic() - started)))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            reader.join(timeout=2)
            if process.stdout is not None:
                process.stdout.close()
            execution = {"wall_seconds": round(time.monotonic() - started, 3),
                         "exit_code": process.returncode, "sampled_worker_peak_rss_mib": peak_rss,
                         "rss_method": "Linux /proc sampled every <=0.25s; not process-tree or allocator peak" if peak_rss is not None else "unavailable"}
            if measurements is not None:
                measurements.update(execution)
            emit("worker_finished", **execution)
    results = [event for event in events if event["event"] == "result"]
    if code or len(results) != 1 or any(event["event"] == "error" for event in events):
        errors = [event.get("message", "") for event in events if event["event"] == "error"]
        tail = deque(log.read_text(encoding="utf-8", errors="replace").splitlines(), maxlen=10)
        detail = " | ".join(errors or tail).replace(str(directory), "<synthetic-test-dir>")
        raise RuntimeError(f"Worker failed (exit {code}, {len(results)} result events): {detail}")
    return results[0], execution


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    values, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(values) or not np.isfinite(values).all():
        raise RuntimeError("Output audio is empty or contains NaN/infinity")
    return values, int(rate)


def inspect_fusion(source: np.ndarray, output: np.ndarray, rate: int, report: dict,
                   mode: str, mono_candidate: bool) -> dict:
    if rate != RATE or output.shape != source.shape:
        raise RuntimeError(f"{mode}: output changed source rate, duration or stereo channel count")
    if not np.isfinite(output).all() or not np.any(output):
        raise RuntimeError(f"{mode}: output is nonfinite or silent")
    options = report["options"]
    if options["mode"] != mode.replace("-", "_") or abs(options["strength"] - 0.25) > 1e-6 or options["remove_dc"]:
        raise RuntimeError(f"{mode}: Rust report does not describe the requested strength/mode/DC settings")
    gain = 10 ** (report["output_gain_db"] / 20)
    difference = output.astype(np.float64) - source.astype(np.float64) * gain
    delta_rms = rms(difference)
    if delta_rms <= 1e-9:
        raise RuntimeError(f"{mode}: unexpectedly identical output; no meaningful numerical residual was exercised")
    side_error = None
    if mono_candidate or mode == "high-band":
        original_side = (source[:, 0].astype(np.float64) - source[:, 1]) * 0.5 * gain
        output_side = (output[:, 0].astype(np.float64) - output[:, 1]) * 0.5
        side_error = float(np.max(np.abs(original_side - output_side)))
        if side_error > 2e-6:
            raise RuntimeError(f"{mode}: original Side was changed beyond float32 tolerance")
    peak = float(np.max(np.abs(output)))
    if peak > 10 ** (options["ceiling_dbfs"] / 20) + 2e-6:
        raise RuntimeError(f"{mode}: output exceeded the reported sample-peak ceiling")
    return {"finite": True, "source_rate_frames_channels_preserved": True,
            "nonzero_residual": True, "difference_rms_after_linked_gain": delta_rms,
            "residual_rms_below_10khz": band_rms(difference, rate, 0, 10000),
            "residual_rms_above_14khz": band_rms(difference, rate, 14000, rate / 2 + 1),
            "side_preservation_required": mono_candidate or mode == "high-band",
            "side_max_absolute_error_after_linked_gain": side_error,
            "sample_peak": peak, "sample_peak_ceiling_met": True}


def run_rust(cli: Path, source: Path, candidate: Path, directory: Path, mode: str,
             expected_failure: str | None = None) -> tuple[dict, Path]:
    output = directory / f"{mode}.wav"
    report_path = directory / f"{mode}.json"
    command = [str(cli), "restore", str(source), "--candidate", str(candidate),
               "--output", str(output), "--report", str(report_path), "--mode", mode,
               "--strength", "0.25", "--cutoff", "12000", "--transition", "2000"]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=120)
    if expected_failure is not None:
        if result.returncode == 0 or output.exists() or report_path.exists():
            raise RuntimeError("Rust accepted an invalid candidate or left a published output/report")
        if expected_failure.lower() not in (result.stdout + result.stderr).lower():
            raise RuntimeError("Rust rejected the fixture for an unexpected reason: " + result.stderr[-1500:])
        return {"rejected": True, "reason_matched": expected_failure, "no_output_or_report_published": True}, output
    if result.returncode or not output.is_file() or not report_path.is_file():
        raise RuntimeError(f"Rust {mode} failed: " + result.stderr[-2500:])
    return json.loads(report_path.read_text(encoding="utf-8")), output


def rejection_controls(cli: Path, source: np.ndarray, directory: Path) -> dict:
    controls = {}
    # One second suffices and keeps negative controls independent of model cost.
    original = source[:min(len(source), RATE)]
    for name in ("unrelated", "nonfinite", "duration"):
        folder = directory / name
        folder.mkdir()
        source_path, candidate_path = folder / "source.wav", folder / "candidate.wav"
        sf.write(source_path, original, RATE, subtype="FLOAT")
        if name == "unrelated":
            noise = bandlimited_noise(np.random.default_rng(918273), len(original), 1700)
            candidate = np.repeat((noise * 0.08)[:, None], 2, axis=1).astype(np.float32)
            expected = "does not reliably match"
        elif name == "nonfinite":
            candidate = original.copy()
            candidate[len(candidate) // 2, 0] = np.nan
            expected = "NaN or infinity"
        else:
            candidate = np.pad(original, ((0, RATE // 2), (0, 0)))
            expected = "length differs"
        sf.write(candidate_path, candidate, RATE, subtype="FLOAT")
        controls[name], _ = run_rust(cli, source_path, candidate_path, folder, "full-band", expected)
    return controls


def configuration(engine: str, result: dict, frames: int) -> dict:
    chunk, overlap, context, steps = DEFAULTS[engine]
    actual = (result["chunk_seconds"], result["overlap_seconds"], result["context_seconds"], result["steps"])
    block_frames = round(actual[0] * result["sample_rate"]) + 2 * round(actual[2] * result["sample_rate"])
    information = {"default_steps": steps, "default_chunk_seconds": chunk,
                   "default_overlap_seconds": overlap, "default_context_seconds": context,
                   "default_steps_and_blocks_used": actual == (chunk, overlap, context, steps),
                   "worker_model_block_frames_including_context": block_frames,
                   "fixture_shorter_than_default_retained_chunk": frames < round(chunk * RATE),
                   "worker_padding": "Real neighboring context; reflect padding when the recording ends; cropped and normalized overlap-add"}
    if engine == "audiosr":
        duration = block_frames / 48000
        # Exact formula in pinned audiosr0.0.7 utils.read_wav_file.
        padded = duration + (5.12 - duration % 5.12) if duration % 5.12 != 0 else duration
        information.update({"upstream_padded_seconds_per_block": padded,
                            "upstream_padding_audit": "audiosr0.0.7 utils.read_wav_file: pad to a multiple of 5.12s; latent_t_size follows input features",
                            "input_bandwidth_preparation": "Mono Mid is resampled down to 24kHz and back to 48kHz before AudioSR; upstream also detects/conditions the low-pass band",
                            "upstream_retained_band": "Mel replacement and waveform postprocessing; waveform is normalized to 0.5 peak, then adapter restores source peak scale"})
    elif engine == "universr":
        padded = max(32768, ((block_frames + 511) // 512) * 512)
        information.update({"upstream_padded_frames_per_block": padded,
                            "input_bandwidth_preparation": "Adapter identifies its tensor as actual 48kHz; official enhance with effective input_sr=24000 resamples down/up to the declared 12kHz bandwidth",
                            "upstream_retained_band": "Original low-frequency complex STFT bins are concatenated with generated high bins before iSTFT; this is bandwidth extension, not an arbitrary low-band repair model"})
    return information


def interpreter_information(python: Path) -> dict:
    code = """import importlib.metadata as m, json, platform
packages = {}
for name in ('audiosr', 'numpy', 'scipy', 'soundfile', 'librosa', 'numba', 'matplotlib', 'torch', 'torchaudio', 'torchvision', 'transformers', 'huggingface-hub'):
    try:
        packages[name] = m.version(name)
    except m.PackageNotFoundError:
        pass
compatibility = None
if 'audiosr' in packages:
    distribution = m.distribution('audiosr')
    for entry in distribution.files or ():
        if str(entry).endswith('/SONORA_COMPAT.json'):
            compatibility = json.loads(distribution.locate_file(entry).read_text(encoding='utf-8'))
            break
print(json.dumps({'python': platform.python_version(), 'packages': packages,
                  'audiosr_compatibility_distribution': compatibility}))
"""
    result = subprocess.run([str(python), "-c", code], check=True, capture_output=True,
                            text=True, encoding="utf-8", timeout=30)
    return json.loads(result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=sorted(registry()))
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--model-dir", type=Path, default=default_cache())
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "rocm", "cuda", "mps"), default="cpu")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--chunk-seconds", type=float)
    parser.add_argument("--overlap-seconds", type=float)
    parser.add_argument("--context-seconds", type=float)
    parser.add_argument("--timeout-seconds", type=float, default=3600)
    parser.add_argument("--memory-limit-mib", type=float, default=0,
                        help="Optional Linux sampled worker RSS limit; 0 records without limiting")
    parser.add_argument("--work-dir", type=Path,
                        help="Optional NEW directory to retain synthetic WAVs/logs for debugging; omitted in published CI artifacts")
    args = parser.parse_args()
    for name, lower, upper in (("seconds", 0.1, 30), ("timeout_seconds", 10, 21600), ("memory_limit_mib", 0, 1048576)):
        value = getattr(args, name)
        if not math.isfinite(value) or not lower <= value <= upper:
            parser.error(f"{name} must be finite and between {lower} and {upper}")
    if not 1 <= args.threads <= 64:
        parser.error("threads must be between 1 and 64")
    if args.report.exists():
        parser.error("report already exists; choose a new evidence filename")
    if args.work_dir is not None and args.work_dir.exists():
        parser.error("work-dir already exists; choose a new directory")
    args.cli = args.cli.resolve()
    # Resolving a POSIX venv's python symlink launches its base interpreter and
    # discards the environment's installed packages. Keep the absolute venv path.
    args.python = Path(os.path.abspath(args.python))
    if not args.cli.is_file() or not args.python.is_file():
        parser.error("cli and python must name existing executables")
    report = {"schema_version": 2, "utc_time": datetime.now(timezone.utc).isoformat(),
              "status": "failed", "purpose": "Real official checkpoint -> Rust FullBand and HighBand execution/preservation; no perceptual quality, recovered truth, or speed ranking",
              "engine": args.engine, "requested_device": args.device,
              "environment": {"platform": platform.system(), "machine": platform.machine(),
                              "driver_python": platform.python_version(), "numpy": np.__version__,
                              "threads": args.threads},
              "private_audio_used": False, "fixture": {"version": FIXTURE_VERSION, "seed": SEED},
              "requested_overrides": {key: getattr(args, key) for key in ("steps", "chunk_seconds", "overlap_seconds", "context_seconds")},
              "limitations": ["Synthetic fixture only; no listening test or proof of improved generated music.",
                              "One global delay/gain correction does not prove local transient/phase alignment.",
                              "Mono SR Side preservation is a sample-domain invariant after linked gain, not unchanged perceived width.",
                              "Actual audio-device playback and real window interaction are not tested here."]}
    try:
        report["environment"]["engine_interpreter"] = interpreter_information(args.python)
        report["environment"]["cli"] = subprocess.run([str(args.cli), "--version"], check=True, capture_output=True,
                                                       text=True, encoding="utf-8", timeout=30).stdout.strip()
        fixture = synthetic_fixture(args.seconds)
        report["fixture"].update({"sample_rate": RATE, "channels": 2, "frames": len(fixture),
                                   "seconds": len(fixture) / RATE,
                                   "pcm_sha256": hashlib.sha256(fixture.astype("<f4").tobytes()).hexdigest(),
                                   "sample_peak": float(np.max(np.abs(fixture))), "rms": rms(fixture),
                                   "side_rms": rms((fixture[:, 0] - fixture[:, 1]) * 0.5)})
        if args.work_dir is not None:
            args.work_dir = args.work_dir.resolve()
            args.work_dir.mkdir(parents=True, exist_ok=False)
        workspace = nullcontext(str(args.work_dir)) if args.work_dir is not None else tempfile.TemporaryDirectory(prefix="sonora-fullband-synthetic-")
        with workspace as temporary:
            directory = Path(temporary)
            source, candidate = directory / "source.wav", directory / "candidate.wav"
            sf.write(source, fixture, RATE, subtype="FLOAT")
            report["negative_controls"] = rejection_controls(args.cli, fixture, directory)
            command = [str(args.python), str(ROOT / "engines" / "worker.py"), "infer", "--engine", args.engine,
                       "--model-dir", str(args.model_dir.resolve()), "--input", str(source), "--output", str(candidate),
                       "--device", args.device, "--threads", str(args.threads), "--seed", str(SEED), "--cutoff", "12000"]
            for option in ("steps", "chunk_seconds", "overlap_seconds", "context_seconds"):
                if getattr(args, option) is not None:
                    command += ["--" + option.replace("_", "-"), str(getattr(args, option))]
            report["execution"] = {}
            result, execution = run_worker(command, directory, args.timeout_seconds, args.memory_limit_mib,
                                            report["execution"])
            if Path(result.get("output", "")).resolve() != candidate.resolve() or not candidate.is_file():
                raise RuntimeError("Worker result does not name the expected new candidate file")
            result.pop("output")
            report["worker_result"], report["execution"] = result, execution
            report["backend_validation"] = validate_backend(result, args.device)
            report["candidate_spectral_validation"] = validate_candidate_diagnostics(result, args.engine)
            if args.engine == "audiosr":
                report["audiosr_conditioning_validation"] = validate_audiosr_conditioning(result)
            restored, rate = read_wav(candidate)
            registered = registry()[args.engine]
            expected_rate = registered["sample_rate"]
            channels = 1 if args.engine in {"audiosr", "universr"} else 2
            expected_frames = (len(fixture) * expected_rate + RATE - 1) // RATE
            if rate != expected_rate or restored.shape != (expected_frames, channels):
                raise RuntimeError("Candidate rate/duration/channels differ from the engine contract")
            if (result.get("engine"), result.get("sample_rate"), result.get("frames"), result.get("channels")) != (args.engine, rate, len(restored), channels):
                raise RuntimeError("Worker result metadata disagrees with the actual candidate WAV")
            expected_hashes = [item["sha256"] for item in registered["artifacts"] if item["kind"] == "weights"]
            if result.get("model_revision") != registered["model_revision"] or result.get("weights_sha256") != expected_hashes:
                raise RuntimeError("Worker did not report the pinned official model revision and weights")
            reference = convert_rate(fixture.mean(axis=1, keepdims=True) if channels == 1 else fixture, RATE, rate)
            delta = rms(restored.astype(np.float64) - reference)
            if rms(restored) < 1e-8 or delta < 1e-8:
                raise RuntimeError("Candidate is silent or unexpectedly identical to the model input")
            report["candidate_checks"] = {"finite": True, "expected_rate_frames_channels": True,
                                          "non_silent": True, "non_identity": True,
                                          "unaligned_difference_rms": delta, "rms": rms(restored),
                                          "pcm_sha256": hashlib.sha256(restored.astype("<f4").tobytes()).hexdigest()}
            report["configuration"] = configuration(args.engine, result, len(fixture))
            if all(getattr(args, key) is None for key in ("steps", "chunk_seconds", "overlap_seconds", "context_seconds")) and not report["configuration"]["default_steps_and_blocks_used"]:
                raise RuntimeError("Worker defaults changed; update the audited integration-test configuration before claiming default coverage")
            report["fusion"] = {}
            for mode in ("full-band", "high-band"):
                emit("fusion", mode=mode, strength=0.25)
                rust_report, path = run_rust(args.cli, source, candidate, directory, mode)
                output, output_rate = read_wav(path)
                checks = inspect_fusion(fixture, output, output_rate, rust_report, mode, channels == 1)
                report["fusion"][mode] = {"checks": checks, "rust_report": rust_report}
        report["status"] = "passed"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        emit("error", message=report["error"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write("\n")
    emit("result", status=report["status"], engine=args.engine,
         default_steps_and_blocks_used=report.get("configuration", {}).get("default_steps_and_blocks_used"))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
