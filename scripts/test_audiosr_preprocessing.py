#!/usr/bin/env python3
"""Audit AudioSR's real lowpass boundary and its late-chunk failure path.

Only generated public fixtures are accepted. The light mode uses the installed
upstream file reader, STFT, lowpass helper and pipeline without a neural model.
Optional real-model mode runs one six-second, two-chunk worker inference with
all 50 DDIM steps per chunk, followed by both native fusion modes. CPU only.
No private input audio, listening verdict or physical-GPU claim is produced.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RATE = 48000
FIXTURE_VERSION = "normal-to-low-band-two-chunks-v1"
BOUNDARY_CASES = {"silence", "dc", "bass_220hz", "quiet_bass_220hz", "low_900hz"}
INTERIOR_CASES = {"normal_4khz", "broadband", "near_nyquist", "short_bass_101_samples"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def emit(event: str, **values) -> None:
    print(json.dumps({"event": event, **values}, ensure_ascii=True, allow_nan=False), flush=True)


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def same_rng(left, right) -> bool:
    import numpy as np
    return left[0] == right[0] and np.array_equal(left[1], right[1]) and left[2:] == right[2:]


def transition_fixture():
    """The second ordinary 5.12-second model block contains only low bands.

    The first two seconds also contain a chirp near 4 kHz. Aperiodic low tones
    and an independent stereo Side avoid the alignment ambiguity of a single
    periodic sine. The retained duration is exactly 6.144 seconds / two chunks.
    """
    import numpy as np
    frames = round(6.144 * RATE)
    t = np.arange(frames, dtype=np.float64) / RATE
    mid = 0.12 * np.sin(2 * np.pi * (180 * t + 20 * t * t))
    mid += 0.035 * np.sin(2 * np.pi * (317 * t + 3 * t * t))
    fade = np.minimum(1, t / 0.03) * np.minimum(1, np.maximum(6.144 - t, 0) / 0.1)
    mid *= fade
    normal = np.minimum(1, t / 0.03) * np.minimum(1, np.maximum(2.0 - t, 0) / 0.03)
    mid += 0.08 * normal * np.sin(2 * np.pi * (3700 * t + 180 * t * t))
    side = 0.015 * np.sin(2 * np.pi * (80 * t + 5 * t * t)) * fade
    return np.asarray(np.column_stack((mid + side, mid - side)), dtype=np.float32)


def boundary_fixtures():
    import numpy as np
    frames = 2 * RATE
    t = np.arange(frames, dtype=np.float64) / RATE
    return {
        "silence": np.zeros(frames),
        "dc": np.full(frames, 0.1),
        "bass_220hz": 0.2 * np.sin(2 * np.pi * 220 * t),
        "quiet_bass_220hz": 1e-6 * np.sin(2 * np.pi * 220 * t),
        "low_900hz": 0.2 * np.sin(2 * np.pi * 900 * t),
        "normal_4khz": 0.2 * np.sin(2 * np.pi * 4000 * t),
        "broadband": np.random.default_rng(42).normal(0, 0.05, frames),
        "near_nyquist": 0.2 * np.cos(2 * np.pi * 23950 * t),
        "short_bass_101_samples": (0.2 * np.sin(2 * np.pi * 220 * t))[:101],
    }


def prepare_batch(path: Path):
    import torch
    from audiosr import utils
    mel, stft, waveform, duration, target_frame = utils.read_audio_file(str(path))
    batch = {"waveform": torch.FloatTensor(waveform), "stft": stft,
             "log_mel_spec": mel, "sampling_rate": RATE}
    cutoff = float(utils._locate_cutoff_freq(stft, percentile=0.985) / 1024 * 24000)
    return batch, cutoff, duration, target_frame


def compare_batches(left: dict, right: dict) -> None:
    import torch
    require(left.keys() == right.keys(), "Valid upstream batch keys changed")
    for key in left:
        if isinstance(left[key], torch.Tensor):
            require(left[key].dtype == right[key].dtype and torch.equal(left[key], right[key]),
                    f"Valid upstream pipeline tensor changed: {key}")
        else:
            require(left[key] == right[key], f"Valid upstream pipeline value changed: {key}")


def preprocessing_regression(directory: Path) -> dict:
    import numpy as np
    import soundfile as sf
    import torch
    from audiosr import pipeline, utils
    from engines.audiosr_preprocessing import POLICY, make_pipeline
    from engines.audio_runtime import convert_rate, process_chunks

    original_functions = (pipeline.super_resolution, pipeline.make_batch_for_super_resolution,
                          pipeline.lowpass_filtering_prepare_inference, utils.lowpass_filtering_prepare_inference)
    corrected = make_pipeline(pipeline)
    cases = []
    for name, samples in boundary_fixtures().items():
        path = directory / f"{name}.wav"
        sf.write(path, samples, RATE, subtype="FLOAT")
        batch, cutoff, duration, _ = prepare_batch(path)
        np.random.seed(42)
        upstream = None
        try:
            upstream = pipeline.lowpass_filtering_prepare_inference(batch)
            old = {"status": "passed"}
        except ValueError as error:
            require("0 < Wn < 1" in str(error), "Upstream failed for an unexpected reason")
            old = {"status": "expected_failure", "exception_type": "ValueError",
                   "message": str(error), "normalized_filter_frequency": 1.0}
        old_rng = np.random.get_state()
        expected_boundary = name in BOUNDARY_CASES
        require((cutoff < 1000) == expected_boundary, f"Fixture no longer selects the audited boundary: {name}")
        require((upstream is None) == expected_boundary, f"Upstream negative control changed: {name}")
        np.random.seed(42)
        repaired = corrected.lowpass_filtering_prepare_inference(batch)["waveform_lowpass"]
        require(repaired.shape == batch["waveform"].shape and torch.isfinite(repaired).all(),
                "Corrected conditioning changed shape or produced nonfinite samples")
        require(same_rng(old_rng, np.random.get_state()), "Corrected conditioning changed NumPy random-stream position")
        wanted = batch["waveform"] if expected_boundary else upstream["waveform_lowpass"]
        require(torch.equal(repaired, wanted), "Conditioning does not match the audited identity/original result")
        # Exercise the actual make_batch function's helper binding, mel and STFT
        # extraction, not only the guarded function called in isolation.
        np.random.seed(42)
        fixed_batch, fixed_duration = corrected.make_batch_for_super_resolution(str(path))
        require(fixed_duration == duration and all(torch.isfinite(x).all()
                for x in fixed_batch.values() if isinstance(x, torch.Tensor)), "Corrected real pipeline batch is invalid")
        exact_pipeline = None
        if not expected_boundary:
            fixed_rng = np.random.get_state()
            np.random.seed(42)
            original_batch, original_duration = pipeline.make_batch_for_super_resolution(str(path))
            compare_batches(original_batch, fixed_batch)
            require(original_duration == fixed_duration and same_rng(fixed_rng, np.random.get_state()),
                    "Valid real-pipeline duration or RNG state changed")
            exact_pipeline = True
        cases.append({"fixture": name, "input_frames": len(samples), "estimated_cutoff_hz": cutoff,
                      "effective_upstream_cutoff_hz": 24000 if expected_boundary else cutoff,
                      "upstream": old, "corrected_finite": True, "shape_preserved": True,
                      "rng_state_identical": True, "conditioning_bit_identical": True,
                      "comparison": "normalized_input_identity" if expected_boundary else "original_upstream_filter",
                      "whole_pipeline_valid_path_bit_identical": exact_pipeline,
                      "whole_pipeline_finite": True})

    # Exercise all four actual SciPy filter families on an interior cutoff.
    seeds = {}
    families = ["butter", "cheby1", "ellip", "bessel"]
    for seed in range(100):
        family = str(np.random.RandomState(seed).choice(families))
        seeds.setdefault(family, seed)
    require(set(seeds) == set(families), "Could not select every upstream filter family")
    family_results = []
    batch, _, _, _ = prepare_batch(directory / "normal_4khz.wav")
    for family, seed in sorted(seeds.items()):
        np.random.seed(seed)
        original = pipeline.lowpass_filtering_prepare_inference(batch)["waveform_lowpass"]
        state = np.random.get_state()
        np.random.seed(seed)
        repaired = corrected.lowpass_filtering_prepare_inference(batch)["waveform_lowpass"]
        require(torch.equal(original, repaired) and same_rng(state, np.random.get_state()),
                f"Valid {family} filter or RNG changed")
        family_results.append({"family": family, "seed": seed, "bit_identical": True, "rng_state_identical": True})

    # Same real chunk/context padding and bandwidth conversion as the adapter.
    # The callback returns the segment solely to inspect plumbing; this part
    # intentionally makes no claim of neural inference.
    sequence = []
    sequence_pipeline = make_pipeline(pipeline)
    source = transition_fixture().mean(axis=1, keepdims=True)

    def inspect(segment, index):
        limited = convert_rate(convert_rate(segment, RATE, 24000), 24000, RATE)[:len(segment)]
        path = directory / f"sequence-{index}.wav"
        sf.write(path, limited, RATE, subtype="FLOAT")
        _, cutoff, _, _ = prepare_batch(path)
        np.random.seed(42 + index)
        try:
            pipeline.make_batch_for_super_resolution(str(path))
            old = "passed"
        except ValueError as error:
            require("0 < Wn < 1" in str(error), "Late-chunk control failed for another reason")
            old = "expected_nyquist_error"
        np.random.seed(42 + index)
        repaired, duration = sequence_pipeline.make_batch_for_super_resolution(str(path))
        require(all(torch.isfinite(x).all() for x in repaired.values() if isinstance(x, torch.Tensor)),
                "Late-chunk repaired pipeline produced nonfinite data")
        sequence.append({"chunk_index": index, "estimated_cutoff_hz": cutoff, "old_result": old,
                         "corrected_pipeline_passed": True, "model_block_frames": len(segment),
                         "upstream_duration": duration})
        return segment

    processed = process_chunks(source, inspect, chunk=196608, overlap=49152, context=24576)
    require(len(sequence) == 2 and [x["old_result"] for x in sequence] == ["passed", "expected_nyquist_error"],
            "Fixture did not reproduce a later-chunk failure after a successful first chunk")
    require(processed.shape == source.shape and np.array_equal(processed, source), "Chunk inspector altered retained samples")
    require(original_functions == (pipeline.super_resolution, pipeline.make_batch_for_super_resolution,
                                   pipeline.lowpass_filtering_prepare_inference, utils.lowpass_filtering_prepare_inference),
            "Corrected pipeline mutated installed upstream functions")
    return {"passed": True, "policy": POLICY, "cases": cases, "filter_families": family_results,
            "late_chunk_path": {"passed": True, "fixture_version": FIXTURE_VERSION,
                                "neural_inference_executed": False, "chunks": sequence,
                                "retained_frames": len(source), "preprocessing": sequence_pipeline.preprocessing},
            "installed_modules_modified": False,
            "source_files": {Path(module.__file__).name: sha256(Path(module.__file__)) for module in (pipeline, utils)}}


def real_model_regression(args, directory: Path) -> dict:
    import numpy as np
    import soundfile as sf
    from engines.model_store import registry
    from scripts import test_fullband_engines as checks

    cli = {"version": subprocess.run([str(args.cli), "--version"], check=True, capture_output=True,
                                      text=True, encoding="utf-8", timeout=30).stdout.strip(),
           "sha256": sha256(args.cli)}
    source = transition_fixture()
    input_path, candidate_path = directory / "transition-input.wav", directory / "transition-candidate.wav"
    sf.write(input_path, source, RATE, subtype="FLOAT")
    result, execution = checks.run_worker([
        sys.executable, str(ROOT / "engines/worker.py"), "infer", "--engine", "audiosr",
        "--input", str(input_path), "--output", str(candidate_path), "--model-dir", str(args.model_dir.resolve()),
        "--device", "cpu", "--threads", str(args.threads), "--seed", "42", "--cutoff", "12000",
    ], directory, args.timeout_seconds, 0)
    require(Path(result.get("output", "")).resolve() == candidate_path.resolve(), "Worker output provenance mismatch")
    result.pop("output")
    candidate, rate = checks.read_wav(candidate_path)
    require(rate == RATE and candidate.shape == (len(source), 1), "Real candidate shape/rate mismatch")
    require((result.get("frames"), result.get("sample_rate"), result.get("channels")) == (len(source), RATE, 1),
            "Worker metadata differs from real candidate")
    registered = registry()["audiosr"]
    weights = [x["sha256"] for x in registered["artifacts"] if x["kind"] == "weights"]
    require(result.get("model_revision") == registered["model_revision"] and result.get("weights_sha256") == weights,
            "Real worker used an unpinned checkpoint")
    backend = checks.validate_backend(result, "cpu")
    conditioning = checks.validate_audiosr_conditioning(result)
    configuration = checks.configuration("audiosr", result, len(source))
    require(configuration["default_steps_and_blocks_used"], "Real low-band probe did not use normal 50-step/chunk settings")
    policy = result.get("provenance", {}).get("adapter", {}).get("lowpass_preprocessing", {})
    require(policy.get("normal_filter_calls") == 1 and policy.get("identity_conditioning_calls") == 1,
            "Real worker did not exercise one normal and one boundary-conditioning chunk")
    log = (directory / "worker-stderr.log").read_text(encoding="utf-8", errors="replace")
    calls = log.count("Running DDIM Sampling with 50 timesteps")
    require(calls == 2, "Real low-band path did not run both complete 50-step samplers")
    delta = checks.rms(candidate.astype(np.float64) - source.mean(axis=1, keepdims=True))
    require(checks.rms(candidate) > 1e-8 and delta > 1e-8, "Real candidate is silent or an unchanged input fallback")
    fusion = {}
    for mode in ("full-band", "high-band"):
        rust, path = checks.run_rust(args.cli, input_path, candidate_path, directory, mode)
        output, output_rate = checks.read_wav(path)
        fusion[mode] = {"checks": checks.inspect_fusion(source, output, output_rate, rust, mode, True),
                        "rust_report": rust}
    return {"executed": True, "passed": True, "fixture_version": FIXTURE_VERSION,
            "sample_rate": RATE, "frames": len(source), "channels": 2, "seconds": len(source) / RATE,
            "model_chunks": 2, "ddim_steps_per_chunk": 50, "sampler_calls_observed": calls,
            "source_pcm_sha256": hashlib.sha256(source.astype("<f4").tobytes()).hexdigest(),
            "candidate_pcm_sha256": hashlib.sha256(candidate.astype("<f4").tobytes()).hexdigest(),
            "candidate_nonidentity_rms": delta, "candidate_non_silent": True,
            "worker_result": result, "execution": execution, "backend": backend,
            "conditioning": conditioning, "configuration": configuration, "fusion": fusion, "cli": cli,
            "perceptual_quality_verified": False,
            "diagnostic_scope": "Candidate diagnostics are retained; the narrow-band fixture is an execution regression, not the normal broad-band spectral-quality gate."}


def validate_report(report: dict, require_real_model: bool) -> None:
    """Gate consumed by both real-package CI orchestrators (fail closed)."""
    from engines.audiosr_preprocessing import POLICY

    require(report.get("status") == "passed", "AudioSR preprocessing regression failed")
    require(report.get("actual_compute_device") == "cpu" and report.get("physical_gpu_tested") is False
            and report.get("private_audio_used") is False, "Incorrect preprocessing validation scope")
    light = report.get("preprocessing", {})
    require(light.get("passed") is True and light.get("installed_modules_modified") is False
            and light.get("policy") == POLICY,
            "Real upstream preprocessing did not pass without module mutation")
    cases = light.get("cases", [])
    require({x.get("fixture") for x in cases} == BOUNDARY_CASES | INTERIOR_CASES and len(cases) == 9,
            "Preprocessing evidence omitted a boundary or valid fixture")
    for item in cases:
        boundary = item["fixture"] in BOUNDARY_CASES
        require(item.get("upstream", {}).get("status") == ("expected_failure" if boundary else "passed"),
                "Upstream negative/positive control did not match")
        require(all(item.get(k) is True for k in ("corrected_finite", "shape_preserved", "rng_state_identical",
                                                 "conditioning_bit_identical", "whole_pipeline_finite")),
                "A repaired fixture did not preserve finite shape/values/RNG")
        if not boundary:
            require(item.get("whole_pipeline_valid_path_bit_identical") is True, "Interior pipeline output changed")
    families = light.get("filter_families", [])
    require({x.get("family") for x in families} == {"butter", "cheby1", "ellip", "bessel"}
            and len(families) == 4 and all(x.get("bit_identical") is True and x.get("rng_state_identical") is True for x in families),
            "Valid-path filter family or RNG evidence is incomplete")
    sequence = light.get("late_chunk_path", {})
    require(sequence.get("passed") is True and sequence.get("neural_inference_executed") is False
            and [x.get("old_result") for x in sequence.get("chunks", [])] == ["passed", "expected_nyquist_error"]
            and all(x.get("corrected_pipeline_passed") is True for x in sequence.get("chunks", [])),
            "Late-chunk failure path was not reproduced and repaired")
    real = report.get("real_model", {})
    require(real.get("executed") is require_real_model, "Real-model validation scope mismatch")
    if require_real_model:
        require(real.get("passed") is True and real.get("model_chunks") == 2
                and real.get("ddim_steps_per_chunk") == 50 and real.get("sampler_calls_observed") == 2,
                "Real checkpoint did not execute both default-step chunks")
        require(real.get("candidate_non_silent") is True and real.get("candidate_nonidentity_rms", 0) > 1e-8,
                "Real-model result is silent or a pass-through")
        require(real.get("backend", {}).get("actual_device") == "cpu"
                and real.get("backend", {}).get("cpu_fallback") is False,
                "Real checkpoint used an unexpected device")
        worker = real.get("worker_result", {})
        policy = worker.get("provenance", {}).get("adapter", {}).get("lowpass_preprocessing", {})
        require(worker.get("steps") == 50 and policy.get("policy") == POLICY
                and policy.get("normal_filter_calls") == 1 and policy.get("identity_conditioning_calls") == 1
                and policy.get("filter_choice_rng_preserved") is True and policy.get("installed_modules_modified") is False,
                "Actual worker did not retain the intended normal/boundary inference policy")
        require(set(real.get("fusion", {})) == {"full-band", "high-band"}
                and all(x.get("checks", {}).get("finite") is True for x in real["fusion"].values()),
                "Real checkpoint did not complete both Rust fusions")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--real-model", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=5400)
    args = parser.parse_args()
    if not 1 <= args.threads <= 64 or not math.isfinite(args.timeout_seconds) or not 10 <= args.timeout_seconds <= 10800:
        parser.error("Invalid thread or timeout budget")
    if args.real_model and (args.model_dir is None or args.cli is None or not args.cli.is_file()):
        parser.error("--real-model requires --model-dir and an existing --cli")
    report = {"schema_version": 1, "status": "failed", "utc_time": datetime.now(timezone.utc).isoformat(),
              "purpose": "Actual upstream AudioSR Nyquist conditioning and late-chunk regression",
              "private_audio_used": False, "physical_gpu_tested": False, "actual_compute_device": "cpu",
              "perceptual_quality_verified": False, "real_model": {"executed": False},
              "package": json.loads((ROOT / "BUILD_INFO.json").read_text(encoding="utf-8")) if (ROOT / "BUILD_INFO.json").is_file() else None}
    try:
        import torch
        torch.set_num_threads(args.threads)
        report["packages"] = {name: importlib.metadata.version(name) for name in ("audiosr", "torch", "numpy", "scipy")}
        with tempfile.TemporaryDirectory(prefix="sonora-audiosr-preprocessing-") as temporary:
            directory = Path(temporary)
            report["preprocessing"] = preprocessing_regression(directory)
            emit("progress", message="Actual upstream boundary, interior equivalence and late-chunk preprocessing passed")
            if args.real_model:
                report["real_model"] = real_model_regression(args, directory)
        report["status"] = "passed"
        validate_report(report, args.real_model)
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        emit("error", message=report["error"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write("\n")
    emit("result", operation="audiosr_preprocessing_regression", status=report["status"], report=str(args.report))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
