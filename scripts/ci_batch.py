#!/usr/bin/env python3
"""Exercise a packaged native Apollo -> AudioSR directory batch with real weights.

The orchestration Python uses only the lightweight CI audio dependencies. Model
Python paths are resolved by the packaged native launcher and RuntimeManager.
Two public synthetic WAVs remain in the work directory; publish only the final
batch-ci-evidence.json. A successful run is not a perceptual-quality claim.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ci_fullband import digest, packaged_tools  # noqa: E402
from scripts import test_fullband_engines as audio_checks  # noqa: E402
from engines.candidate_diagnostics import analyze_candidate  # noqa: E402

STAGES = ("apollo_candidate", "apollo_fullband", "audiosr_candidate", "final_highband")
OUTPUT_NAMES = ("01-apollo-candidate.wav", "02-apollo-fullband.wav", "03-audiosr-candidate.wav", "04-final.wav")
RATE = 48000


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def json_read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"Expected a JSON object: {path.name}")
    return value


def same_path(left: str | Path, right: str | Path) -> bool:
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def pcm_digest(values: np.ndarray, rate: int) -> str:
    """The Rust ProcessReport digest: rate/channels u32 LE, interleaved f32 LE."""
    header = struct.pack("<II", rate, values.shape[1])
    return hashlib.sha256(header + np.asarray(values, dtype="<f4").tobytes()).hexdigest()


def canonical_digest(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def argument(command: list[str], option: str) -> str:
    require(command.count(option) == 1, f"Stage command must contain exactly one {option}")
    index = command.index(option)
    require(index + 1 < len(command), f"Missing stage argument for {option}")
    return command[index + 1]


def validate_summary(execution: dict, relative_inputs: list[str], *, resume: bool) -> dict:
    require(execution["returncode"] == 0, "Native batch returned a nonzero exit status")
    require(len(execution["results"]) == 1, "Native batch requires exactly one final batch result")
    require(not execution["errors"], "Native batch reported an error before its success result")
    result = execution["results"][0]
    require(result.get("event") == "result" and result.get("operation") == "batch"
            and result.get("status") == "completed", "Native batch did not complete successfully")
    count = len(relative_inputs)
    expected = {"processed": 0 if resume else count, "skipped": count if resume else 0,
                "failed": 0, "interrupted": 0, "blocked": 0, "discovered": count,
                "executed_stages": 0 if resume else count * len(STAGES)}
    for key, value in expected.items():
        require(type(result.get(key)) is int and result[key] == value, f"Incorrect batch {key} counter")
    files = result.get("files")
    require(isinstance(files, list) and len(files) == count, "Batch omitted or duplicated an input file")
    require(sorted(item.get("relative_input", "") for item in files) == sorted(relative_inputs),
            "Batch traversal did not retain both relative input names")
    require(all(item.get("status") == ("skipped" if resume else "processed") for item in files),
            "Per-file status contradicts the batch summary")
    require(all(type(item.get("review_required")) is bool for item in files)
            and type(result.get("review_required")) is int
            and result["review_required"] == sum(item["review_required"] for item in files),
            "Batch review-required count does not match its per-file diagnostic flags")
    starts = execution["stage_starts"]
    expected_starts = Counter() if resume else Counter({name: count for name in STAGES})
    require(Counter(item.get("stage") for item in starts) == expected_starts,
            "Stage-start events do not match actual/resumed work")
    return result


def validate_stale_rejection(execution: dict) -> dict:
    require(execution["returncode"] != 0, "Stale resume unexpectedly returned success")
    require(not execution["stage_starts"], "Stale resume started an inference or fusion stage")
    for result in execution["results"]:
        require(result.get("status") == "failed" and result.get("executed_stages") == 0,
                "Stale resume did not report failure before executing stages")
    messages = [str(item.get("message", "")) for item in execution["errors"]]
    for result in execution["results"]:
        messages.append(str(result.get("error", "")))
        messages.extend(str(item.get("error", "")) for item in result.get("files", []))
    require("configuration mismatch" in "\n".join(messages).lower(),
            "Stale resume failed for a reason other than configuration mismatch")
    return {"rejected": True, "configuration_mismatch_reported": True,
            "executed_stages": 0, "nonzero_exit_status": execution["returncode"]}


def validate_completed_recovery(execution: dict, relative_inputs: list[str],
                                original_result: dict, previous_output: Path) -> dict:
    """A retry-only selection must reference verified completed older outputs."""
    result = validate_summary(execution, relative_inputs, resume=True)
    original = {item["relative_input"]: item for item in original_result["files"]}
    require(isinstance(result.get("retry_failed_from"), dict),
            "Failed-only recovery omitted its previous-output identity")
    for item in result["files"]:
        old = original[item["relative_input"]]
        require(item.get("reused_previous_completed") is True,
                "Completed old result was not explicitly marked as a previous result")
        require(same_path(item.get("previous_output_dir", ""), previous_output),
                "Recovery referenced a different previous output directory")
        require(same_path(item.get("manifest", ""), old["manifest"])
                and same_path(item.get("final_output", ""), old["final_output"]),
                "Recovery changed the selected manifest/final output instead of preserving the old result")
        validate_retained_diagnostics(json_read(Path(item["manifest"])), item)
    return result


def validate_stage_chain(stages: list[dict], source: dict) -> None:
    require([item.get("name") for item in stages] == list(STAGES),
            "Batch manifest has missing, duplicate or reordered stages")
    require(all(item.get("status") == "completed" for item in stages), "Batch manifest contains an incomplete stage")
    require(len({os.path.normcase(item["output"]["path"]) for item in stages}) == len(STAGES),
            "Batch did not retain four distinct outputs")
    for index, stage in enumerate(stages):
        # A fusion stage's input record identifies its candidate. Its separate
        # baseline is the positional Rust CLI input, checked below.
        expected = source if index == 0 else stages[index - 1]["output"]
        actual = stage["input"]
        require(same_path(actual["path"], expected["path"]) and actual["sha256"] == expected["sha256"]
                and actual["bytes"] == expected["bytes"],
                f"{stage['name']} input is not the required previous output (AudioSR requires Apollo fused output)")
        command = stage.get("command")
        require(isinstance(command, list) and len(command) >= 3 and all(isinstance(x, str) for x in command),
                f"{stage['name']} does not record its executed command")
        if index % 2 == 0:
            require(same_path(argument(command, "--input"), expected["path"]),
                    f"{stage['name']} command used a different input")
        else:
            baseline = source if index == 1 else stages[1]["output"]
            require(same_path(command[2], baseline["path"]), f"{stage['name']} used a different fusion baseline")
        require(same_path(argument(command, "--output"), stage["output"]["path"]),
                f"{stage['name']} command used a different output")
        if index % 2:
            require(same_path(argument(command, "--candidate"), stages[index - 1]["output"]["path"]),
                    f"{stage['name']} fused a different candidate")


def validate_worker_provenance(result: dict, engine: str, registered: dict, version: str) -> dict:
    require(result.get("event") == "result" and result.get("engine") == engine,
            "Worker result engine or event mismatch")
    require(result.get("version") == version, "Worker result does not match the packaged version")
    weights = [item["sha256"] for item in registered["artifacts"] if item["kind"] == "weights"]
    require(result.get("model_revision") == registered["model_revision"] and result.get("weights_sha256") == weights,
            "Worker checkpoint provenance does not match the packaged pinned model")
    provenance = result.get("provenance", {})
    require(provenance.get("model_revision") == registered["model_revision"]
            and provenance.get("weights_sha256") == weights,
            "Worker nested model provenance contradicts the pinned checkpoint")
    backend = audio_checks.validate_backend(result, "cpu")
    defaults = audio_checks.configuration(engine, result, result["frames"])
    require(defaults["default_steps_and_blocks_used"], "Batch used reduced/nondefault model steps or blocks")
    spectral = audio_checks.validate_candidate_diagnostics(result, engine)
    information = {"backend": backend, "default_configuration": defaults,
                   "model_revision": result["model_revision"], "weights_sha256": weights,
                   "candidate_spectral_validation": spectral}
    if engine == "audiosr":
        information["conditioning"] = audio_checks.validate_audiosr_conditioning(result)
    return information


def validate_reference_diagnostics(result: dict, reference: np.ndarray,
                                   candidate: np.ndarray, rate: int, engine: str) -> dict:
    """Check statistics of the signal the worker actually read against saved PCM.

    Spectral summaries alone are not unique waveform fingerprints. The harness
    also checks the recorded command, file bytes and Rust input/output hashes.
    """
    expected = analyze_candidate(reference, candidate, rate, engine=engine, cutoff_hz=12000)
    observed = result.get("candidate_diagnostics", {})
    require(observed.get("sample_rate") == rate and observed.get("method") == expected["method"],
            "Worker reference diagnostic method/rate does not match saved input")

    def numbers(value, prefix="reference") -> dict[str, float]:
        if isinstance(value, dict):
            return {key: number for name, child in value.items()
                    for key, number in numbers(child, f"{prefix}.{name}").items()}
        if isinstance(value, list):
            return {key: number for index, child in enumerate(value)
                    for key, number in numbers(child, f"{prefix}[{index}]").items()}
        require(not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value),
                "Reference diagnostics contain a nonnumeric/nonfinite measurement")
        return {prefix: float(value)}

    wanted = numbers(expected["reference"])
    actual = numbers(observed.get("reference", {}))
    require(actual.keys() == wanted.keys(), "Worker omitted saved-input reference diagnostics")
    relative_tolerance, absolute_tolerance = 1e-6, 1e-12
    differences = {name: abs(actual[name] - value) for name, value in wanted.items()}
    for name, value in wanted.items():
        require(math.isclose(actual[name], value, rel_tol=relative_tolerance, abs_tol=absolute_tolerance),
                f"Worker reference diagnostics do not match saved input: {name}")
    return {"passed": True, "numeric_fields_checked": len(wanted),
            "relative_tolerance": relative_tolerance, "absolute_tolerance": absolute_tolerance,
            "maximum_absolute_difference": max(differences.values()),
            "scope": "Sampled reference spectrum recomputed from the staged PCM; combined with command and file/PCM hashes, not a unique waveform signature"}


def validate_retained_diagnostics(manifest: dict, file_result: dict) -> dict:
    expected = []
    for stage in manifest["stages"]:
        if stage["name"] not in ("apollo_candidate", "audiosr_candidate"):
            continue
        result = json_read(Path(stage["result_path"]))
        diagnostic = result.get("candidate_diagnostics")
        require(isinstance(diagnostic, dict) and isinstance(diagnostic.get("flags"), list)
                and isinstance(diagnostic.get("warnings"), list), "Worker diagnostic flags/warnings are incomplete")
        require(stage.get("candidate_diagnostics") == diagnostic, "Stage discarded or changed worker diagnostics")
        expected.append({"stage": stage["name"], "engine": result["engine"],
                         "flags": diagnostic["flags"], "warnings": diagnostic["warnings"],
                         "result_path": stage["result_path"]})
    review = any(item["flags"] for item in expected)
    for value in (manifest, file_result):
        require(value.get("candidate_diagnostics") == expected and value.get("review_required") is review,
                "Manifest/file summary discarded diagnostic warnings or changed review-required status")
    return {"exact_worker_diagnostics_retained": True, "review_required": review,
            "diagnostics": expected,
            "scope": "Application review flag is advisory; the separate known synthetic SR fixture gate must also pass"}


def verify_file_record(record: dict, *, inside: Path | None = None) -> Path:
    path = Path(record["path"])
    require(path.is_absolute() and path.is_file(), "Artifact path is not an existing absolute file")
    if inside is not None:
        require(path.resolve().is_relative_to(inside.resolve()), "Artifact escaped its per-file output directory")
    require(record.get("bytes") == path.stat().st_size and record.get("sha256") == digest(path),
            f"Artifact fingerprint mismatch: {path.name}")
    return path


def checked_json(path: str, expected_hash: str, inside: Path) -> dict:
    target = Path(path)
    require(target.is_absolute() and target.is_file() and target.resolve().is_relative_to(inside.resolve()),
            "Stage JSON path is outside its per-file output directory")
    require(digest(target) == expected_hash, f"Stage JSON hash mismatch: {target.name}")
    return json_read(target)


def validate_fusion_fingerprints(report: dict, source: np.ndarray, source_rate: int,
                                 candidate: np.ndarray, candidate_rate: int,
                                 output: np.ndarray, output_rate: int, version: str) -> None:
    require(report.get("version") == version, "Rust fusion report version differs from the package")
    expected = {"input_pcm_sha256": pcm_digest(source, source_rate),
                "candidate_pcm_sha256": pcm_digest(candidate, candidate_rate),
                "output_pcm_sha256": pcm_digest(output, output_rate)}
    for key, value in expected.items():
        require(report.get(key) == value, f"Rust fusion {key} does not identify the actual staged WAV")


def validate_batch_state(state: dict, source: Path, runtime: Path, models: Path,
                         desktop: Path, cli: Path, threads: int) -> dict:
    require(state.get("kind") == "sonora-batch-state" and state.get("schema_version") == 1,
            "Batch root state is missing or unsupported")
    require(same_path(state["input_dir"], source), "Batch root state names a different source directory")
    expected = {"backend": "cpu", "apollo_strength": 0.25, "audiosr_strength": 0.25,
                "cutoff": 12000, "transition": 2000, "residual_db": -12, "ceiling_dbfs": -1,
                "remove_dc": False, "audiosr_steps": 50, "seed": 42, "threads": threads,
                "runtime_dir": str(runtime), "model_dir": str(models)}
    require(state.get("configuration") == expected, "Batch configuration does not match requested defaults/settings")
    require(state.get("configuration_sha256") == canonical_digest(state["configuration"]),
            "Batch configuration hash is inconsistent")
    tools = state.get("tool_fingerprints")
    require(isinstance(tools, dict) and state.get("tools_sha256") == canonical_digest(tools),
            "Batch tool fingerprint hash is inconsistent")
    require(tools.get("commands") == {"desktop": [str(desktop)], "cli": [str(cli)]},
            "Batch tools do not name the actual packaged executables")
    required = {"desktop_executable": desktop, "cli_executable": cli,
                "batch_script": desktop.parent / "scripts" / "batch_restore.py",
                "engines/worker.py": desktop.parent / "engines" / "worker.py",
                "engines/models.lock.json": desktop.parent / "engines" / "models.lock.json",
                "BUILD_INFO.json": desktop.parent / "BUILD_INFO.json"}
    for key, expected_path in required.items():
        require(key in tools["files"] and same_path(tools["files"][key]["path"], expected_path),
                f"Batch tool provenance omitted or changed {key}")
    for item in tools["files"].values():
        path = Path(item["path"])
        require(path.is_file() and path.resolve().is_relative_to(desktop.parent.resolve())
                and digest(path) == item["sha256"], "Batch tool file hash does not match the package")
    installed = {}
    for engine in ("apollo", "audiosr"):
        entry = state["engines"][engine]
        result = entry["result"]
        require(all(result.get(key) is True for key in ("verified", "ready", "installation_complete")),
                f"Managed {engine} environment was not fully verified")
        require(result.get("engine") == engine and result.get("actual_device") == "cpu"
                and result.get("backend") == "cpu", "Managed installer changed the requested engine/backend")
        python = Path(os.path.abspath(result["python"]))
        require(python.is_file() and python.is_relative_to(runtime)
                and same_path(result["model_dir"], models), "Managed engine paths escaped the fresh runtime/model roots")
        require(entry.get("identity_sha256") == canonical_digest(entry["identity"]),
                "Managed engine identity hash is inconsistent")
        require(entry["identity"].get("python") == result["python"]
                and entry["identity"].get("backend") == "cpu", "Managed engine identity contradicts its installer result")
        installed[engine] = {key: result.get(key) for key in (
            "python", "environment", "profile_id", "package_versions", "backend", "actual_device", "verified")}
    return {"configuration_sha256": state["configuration_sha256"], "tools_sha256": state["tools_sha256"],
            "tool_files_verified": len(tools["files"]), "engines": installed}


def inspect_file(item: dict, relative: str, source_root: Path, output_root: Path,
                 runtime: Path, models: Path, desktop: Path, cli: Path, metadata: dict,
                 registered: dict, batch_state: dict) -> tuple[dict, Path]:
    source_path = source_root / relative
    expected_manifest = output_root / Path(relative).parent / Path(relative).name / "manifest.json"
    require(same_path(item["manifest"], expected_manifest), "Batch manifest lost relative parent or original extension")
    manifest_path = Path(item["manifest"])
    manifest = json_read(manifest_path)
    require(manifest.get("schema_version") == 1 and manifest.get("kind") == "sonora-batch-file"
            and manifest.get("status") == "completed", "Per-file manifest is incomplete or unsupported")
    require(same_path(manifest["source"]["path"], source_path)
            and manifest["source"].get("relative_path") == relative, "Manifest source provenance mismatch")
    verify_file_record(manifest["source"])
    require(manifest.get("configuration") == batch_state["configuration"]
            and manifest.get("configuration_sha256") == batch_state["configuration_sha256"],
            "Per-file configuration differs from the verified batch state")
    require(manifest.get("tools_sha256") == batch_state["tools_sha256"],
            "Per-file tool provenance differs from the verified package")
    stages = manifest["stages"]
    validate_stage_chain(stages, manifest["source"])
    folder = manifest_path.parent
    values, source_rate = audio_checks.read_wav(source_path)
    require(source_rate == RATE and values.shape[1] == 2, "Synthetic input lost its 48 kHz stereo contract")
    arrays: list[tuple[np.ndarray, int]] = []
    evidence = []
    for index, stage in enumerate(stages):
        output = verify_file_record(stage["output"], inside=folder)
        require(output.name == OUTPUT_NAMES[index], "Retained intermediate/final output name mismatch")
        record_path = verify_file_record(stage["record"], inside=folder)
        stage_record = json_read(record_path)
        require(stage_record == {key: value for key, value in stage.items() if key != "record"},
                "Immutable stage record disagrees with the manifest")
        require(stage.get("configuration_sha256") == batch_state["configuration_sha256"]
                and stage.get("tools_sha256") == batch_state["tools_sha256"]
                and stage.get("source_sha256") == manifest["source"]["sha256"], "Stage provenance hash mismatch")
        for artifact in stage["artifacts"]:
            verify_file_record(artifact, inside=folder)
        stage_result = checked_json(stage["result_path"], stage["result_sha256"], folder)
        require(same_path(stage_result["output"], output), "Stage result does not identify the retained WAV")
        restored, rate = audio_checks.read_wav(output)
        arrays.append((restored, rate))
        previous, previous_rate = (values, source_rate) if index < 2 else arrays[1]
        base = {"stage": stage["name"], "input": stage["input"], "output": stage["output"],
                "result_sha256": stage["result_sha256"], "record_sha256": stage["record"]["sha256"],
                "pcm_sha256": pcm_digest(restored, rate), "sample_rate": rate,
                "frames": len(restored), "channels": restored.shape[1]}
        command = stage["command"]
        if index % 2 == 0:
            engine = "apollo" if index == 0 else "audiosr"
            require(stage.get("engine_identity_sha256") == batch_state["engines"][engine]["identity_sha256"],
                    "Stage engine identity differs from the managed installation")
            python = Path(os.path.abspath(command[0]))
            require(python.is_absolute() and python.is_file() and python.is_relative_to(runtime.resolve()),
                    "Worker Python was not automatically resolved inside the fresh managed runtime")
            require(same_path(python, batch_state["engines"][engine]["result"]["python"]),
                    "Worker Python differs from the managed installer's resolved interpreter")
            require(same_path(command[1], desktop.parent / "engines" / "worker.py")
                    and same_path(argument(command, "--model-dir"), models),
                    "Worker command did not use the packaged engine and fresh model cache")
            expected_rate = registered[engine]["sample_rate"]
            expected_channels = 2 if engine == "apollo" else 1
            expected_frames = (len(previous) * expected_rate + previous_rate - 1) // previous_rate
            require(rate == expected_rate and restored.shape == (expected_frames, expected_channels),
                    "Intermediate candidate duration/rate/channels mismatch")
            require((stage_result.get("sample_rate"), stage_result.get("frames"), stage_result.get("channels"))
                    == (rate, len(restored), expected_channels), "Worker metadata disagrees with its actual WAV")
            reference = previous.mean(axis=1, keepdims=True) if expected_channels == 1 else previous
            reference = audio_checks.convert_rate(reference, previous_rate, rate)
            difference = audio_checks.rms(restored.astype(np.float64) - reference)
            require(audio_checks.rms(restored) > 1e-8 and difference > 1e-8,
                    "Intermediate candidate is silent or unexpectedly identical to its input")
            base.update(validate_worker_provenance(stage_result, engine, registered[engine], metadata["version"]))
            reference_check = validate_reference_diagnostics(stage_result, reference, restored, rate, engine)
            base.update({"managed_python": str(python), "nonidentity_rms": difference,
                         "worker_reference_matches_staged_input": reference_check})
        else:
            require(same_path(command[0], cli) and command[1] == "restore", "Fusion did not use the packaged Rust CLI")
            report = checked_json(stage["report_path"], stage["report_sha256"], folder)
            require(same_path(stage_result["report"], stage["report_path"]), "Fusion result report path mismatch")
            candidate, candidate_rate = arrays[index - 1]
            validate_fusion_fingerprints(report, previous, previous_rate, candidate, candidate_rate,
                                         restored, rate, metadata["version"])
            mode = "full-band" if index == 1 else "high-band"
            checks = audio_checks.inspect_fusion(previous, restored, rate, report, mode, index == 3)
            base.update({"fusion_checks": checks, "rust_report": report,
                         "report_sha256": stage["report_sha256"]})
        evidence.append(base)
    require(same_path(item["final_output"], stages[-1]["output"]["path"]), "Final output does not identify the fourth stage")
    diagnostic_retention = validate_retained_diagnostics(manifest, item)
    return {"relative_input": relative, "source": manifest["source"], "manifest_sha256": digest(manifest_path),
            "configuration": manifest["configuration"], "configuration_sha256": manifest["configuration_sha256"],
            "tools_sha256": manifest["tools_sha256"], "stages": evidence,
            "diagnostic_retention": diagnostic_retention,
            "audiosr_input_is_apollo_fused_output": True,
            "audiosr_reference_matches_apollo_fused_mid": True,
            "four_distinct_outputs_retained": True}, folder


def snapshot_folders(folders: list[Path], root: Path) -> dict:
    result = {}
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                stat = path.stat()
                result[path.relative_to(root).as_posix()] = {
                    "sha256": digest(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    state = root / "batch-state.json"
    if state.is_file():
        stat = state.stat()
        result["batch-state.json"] = {"sha256": digest(state), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    require(bool(result), "Cannot verify resume against an empty output snapshot")
    return result


def unchanged(before: dict, after: dict, phase: str) -> dict:
    changed = sorted(key for key in before.keys() | after.keys() if before.get(key) != after.get(key))
    require(not changed, f"{phase} modified per-file outputs, hashes or mtimes: {changed[:5]}")
    snapshot_hash = hashlib.sha256(json.dumps(before, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"all_per_file_artifacts_unchanged": True, "artifacts_checked": len(before),
            "snapshot_sha256": snapshot_hash, "hashes_sizes_and_mtimes_checked": True}


def stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       capture_output=True, check=False, timeout=30)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)


def run_batch(command: list[str], log_dir: Path, label: str, timeout: float, threads: int) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    environment = os.environ.copy()
    environment.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS=str(threads))
    messages: queue.Queue = queue.Queue()
    results, errors, stage_starts = [], [], []
    with (log_dir / f"{label}.stderr.log").open("w", encoding="utf-8") as stderr, \
            (log_dir / f"{label}.stdout.jsonl").open("w", encoding="utf-8") as stdout_log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr, text=True,
                                   encoding="utf-8", env=environment, start_new_session=os.name != "nt")
        assert process.stdout is not None

        def read_stdout() -> None:
            try:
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
            done = False
            while not done:
                now = time.monotonic()
                if now - started > timeout:
                    raise TimeoutError(f"{label} batch exceeded {timeout:g} seconds")
                if now - last_heartbeat > 30:
                    print(json.dumps({"event": "heartbeat", "phase": label,
                                      "elapsed_seconds": round(now - started, 1)}), flush=True)
                    last_heartbeat = now
                try:
                    line = messages.get(timeout=0.25)
                except queue.Empty:
                    continue
                if line is None:
                    done = True
                    continue
                if isinstance(line, Exception):
                    raise line
                stdout_log.write(line)
                stdout_log.flush()
                if not line.strip():
                    continue
                event = json.loads(line)
                require(isinstance(event, dict), "Native batch emitted a non-object JSON event")
                print(json.dumps(event, ensure_ascii=True, allow_nan=False), flush=True)
                if event.get("event") == "result" and event.get("operation") == "batch":
                    results.append(event)
                if event.get("event") == "error":
                    errors.append(event)
                if event.get("phase") == "stage_start":
                    stage_starts.append(event)
            returncode = process.wait(timeout=max(1, timeout - (time.monotonic() - started)))
        except BaseException:
            stop_process(process)
            raise
        finally:
            process.stdout.close()
            reader.join(timeout=5)
    return {"returncode": returncode, "results": results, "errors": errors,
            "stage_starts": stage_starts, "wall_seconds": round(time.monotonic() - started, 3)}


def execution_summary(value: dict) -> dict:
    return {"returncode": value["returncode"], "results": value["results"], "errors": value["errors"],
            "stage_start_count": len(value["stage_starts"]), "wall_seconds": value["wall_seconds"]}


def native_command(desktop: Path, source: Path, output: Path, runtime: Path, models: Path, threads: int) -> list[str]:
    return [str(desktop), "--batch-restore", "--input-dir", str(source), "--output-dir", str(output),
            "--backend", "cpu", "--runtime-dir", str(runtime), "--model-dir", str(models), "--recursive",
            "--apollo-strength", "0.25", "--audiosr-strength", "0.25", "--cutoff", "12000",
            "--transition", "2000", "--threads", str(threads)]


def powershell_resume(desktop: Path, source: Path, output: Path, runtime: Path, models: Path, threads: int) -> list[str]:
    # The documented Windows entry point uses Windows PowerShell 5.1. Prefer it
    # so CI exercises the wrapper's .NET Framework / CRT argument-quoting path.
    shell = shutil.which("powershell") or shutil.which("pwsh")
    wrapper = desktop.parent / "scripts" / "batch_restore.ps1"
    require(shell is not None and wrapper.is_file(), "Windows package lacks a runnable PowerShell batch wrapper")
    return [shell, "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(wrapper),
            "-InputDir", str(source), "-OutputDir", str(output), "-Backend", "cpu",
            "-RuntimeDir", str(runtime), "-ModelDir", str(models), "-Recursive", "-Resume",
            "-ApolloStrength", "0.25", "-AudioSrStrength", "0.25", "-Cutoff", "12000",
            "-Transition", "2000", "-Threads", str(threads)]


def verify_native_preflight(desktop: Path, work: Path, runtime: Path, models: Path, threads: int) -> dict:
    help_run = subprocess.run([str(desktop), "--batch-restore", "--help"], capture_output=True,
                              text=True, encoding="utf-8", timeout=30)
    require(help_run.returncode == 0 and "--input-dir" in help_run.stdout,
            "Native batch help failed before bootstrap")
    missing = work / "Missing input 存在しない"
    command = native_command(desktop, missing, work / "preflight-unused-output", runtime, models, threads)
    rejected = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=30)
    require(rejected.returncode != 0 and "input" in (rejected.stdout + rejected.stderr).lower(),
            "Native batch did not reject a nonexistent input directory")
    require(not runtime.exists() and not models.exists(), "Native help/input validation unexpectedly bootstrapped an engine")
    return {"native_help_passed": True, "missing_input_rejected": True,
            "no_runtime_or_model_directory_created": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--target", choices=("x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"), required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu",), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--timeout-seconds", type=float, default=10800)
    args = parser.parse_args()
    if not 1 <= args.threads <= 64:
        parser.error("threads must be between 1 and 64")
    if not math.isfinite(args.seconds) or not 0.1 <= args.seconds <= 4.096:
        parser.error("seconds must be finite and between 0.1 and 4.096")
    if not math.isfinite(args.timeout_seconds) or not 10 <= args.timeout_seconds <= 21600:
        parser.error("timeout-seconds must be finite and between 10 and 21600")
    work = args.work_dir.resolve()
    if work.exists():
        parser.error("work-dir must be new; refusing to mix evidence from different runs")
    work.mkdir(parents=True)
    report = {"schema_version": 1, "status": "failed", "utc_time": datetime.now(timezone.utc).isoformat(),
              "purpose": "Packaged native directory batch with real Apollo and AudioSR, retained intermediates and verified resume",
              "private_audio_used": False, "physical_gpu_tested": False,
              "requested_backend": "cpu", "actual_compute_device": None,
              "preinstalled_python_path_supplied": False, "perceptual_quality_verified": False,
              "limitations": ["Public synthetic fixture only; no claim of improved music quality.",
                              "Hosted CPU execution does not verify physical Radeon/CUDA/MPS hardware.",
                              "Side preservation is checked for mono AudioSR relative to the Apollo fused input; stereo Apollo may change Side."]}
    try:
        desktop, cli, metadata = packaged_tools(args.package_dir.resolve(), work / "package", args.target)
        report.update(package_version=metadata["version"], source_commit=metadata["commit"],
                      package_target=metadata["target"], workflow_run_id=os.environ.get("GITHUB_RUN_ID"),
                      backend=args.backend, threads=args.threads)
        registered = json_read(desktop.parent / "engines" / "models.lock.json")["engines"]
        source = work / "Input 音源"
        output = work / "Output 復元"
        runtime = work / "Runtime Python 環境"
        models = work / "Models モデル"
        relative_inputs = ["音楽 テスト.WAV", "入れ子 フォルダ/音楽 テスト.wav"]
        fixtures = []
        for index, relative in enumerate(relative_inputs):
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            values = audio_checks.synthetic_fixture(args.seconds, seed=42 + index)
            sf.write(path, values, RATE, format="WAV", subtype="FLOAT")
            fixtures.append({"relative_input": relative, "seed": 42 + index, "seconds": len(values) / RATE,
                             "sample_rate": RATE, "frames": len(values), "channels": 2,
                             "file_sha256": digest(path), "pcm_sha256": pcm_digest(values, RATE)})
        report["fixtures"] = {"version": audio_checks.FIXTURE_VERSION, "files": fixtures,
                              "uppercase_extension": True, "nested_duplicate_stem": True}
        source_before = snapshot_folders([source], source)
        require(not runtime.exists() and not models.exists(), "Batch must begin with fresh runtime/model directories")
        report["preflight"] = verify_native_preflight(desktop, work, runtime, models, args.threads)
        command = native_command(desktop, source, output, runtime, models, args.threads)
        initial = run_batch(command, work / "harness-logs", "initial", args.timeout_seconds, args.threads)
        report["initial_execution"] = execution_summary(initial)
        result = validate_summary(initial, relative_inputs, resume=False)
        unchanged(source_before, snapshot_folders([source], source), "Initial batch original inputs")
        report["initial"] = {"launcher": "packaged_native", "result": result,
                             "stage_start_count": len(initial["stage_starts"]), "wall_seconds": initial["wall_seconds"]}
        batch_state = json_read(output / "batch-state.json")
        report["managed_setup"] = validate_batch_state(batch_state, source, runtime, models, desktop, cli, args.threads)
        files, folders = [], []
        by_relative = {item["relative_input"]: item for item in result["files"]}
        for relative in relative_inputs:
            evidence, folder = inspect_file(by_relative[relative], relative, source, output, runtime,
                                            models, desktop, cli, metadata, registered, batch_state)
            files.append(evidence)
            folders.append(folder)
        report["files"] = files
        report["actual_compute_device"] = "cpu"
        report["managed_python_inside_fresh_runtime"] = True
        before = snapshot_folders(folders, output)
        use_powershell = args.target.endswith("windows-msvc")
        resume_command = powershell_resume(desktop, source, output, runtime, models, args.threads) if use_powershell else command + ["--resume"]
        shell_version = None
        if use_powershell:
            shell_probe = subprocess.run([resume_command[0], "-NoLogo", "-NoProfile", "-NonInteractive",
                                          "-Command", "$PSVersionTable.PSVersion.ToString()"],
                                         check=True, capture_output=True, text=True, encoding="utf-8", timeout=30)
            shell_version = shell_probe.stdout.strip()
            require(len(shell_version.split(".")) >= 2 and all(part.isdigit() for part in shell_version.split(".")),
                    "PowerShell did not return a recognizable version")
        resumed = run_batch(resume_command, work / "harness-logs", "resume", 300, args.threads)
        report["resume_execution"] = execution_summary(resumed)
        resume_result = validate_summary(resumed, relative_inputs, resume=True)
        for item in resume_result["files"]:
            validate_retained_diagnostics(json_read(Path(item["manifest"])), item)
        resume_checks = unchanged(before, snapshot_folders(folders, output), "Resume")
        report["resume"] = {"launcher": "packaged_powershell_wrapper" if use_powershell else "packaged_native",
                            "launcher_executable": resume_command[0], "powershell_version": shell_version,
                            "windows_powershell_5_1_exercised": bool(shell_version and shell_version.split(".")[:2] == ["5", "1"]),
                            "result": resume_result, "executed_stages": 0, **resume_checks}
        stale_command = command + ["--resume"]
        stale_command[stale_command.index("--audiosr-strength") + 1] = "0.30"
        rejected = run_batch(stale_command, work / "harness-logs", "stale-config", 300, args.threads)
        report["stale_execution"] = execution_summary(rejected)
        stale_checks = validate_stale_rejection(rejected)
        report["stale_resume"] = {"changed_setting": "audiosr_strength", "before": 0.25, "requested": 0.30,
                                  **stale_checks, **unchanged(before, snapshot_folders(folders, output), "Stale resume")}
        # Exercise the explicit recovery selector with actual completed model
        # artifacts. Use a separately extracted package path so strict ordinary
        # resume would have different absolute tool fingerprints. This checks
        # relocation/recovery, not an invented second version's compatibility.
        relocated = work / "Relocated package 移動"
        shutil.copytree(desktop.parent, relocated)
        recovery_desktop = relocated / desktop.name
        recovery_output = work / "Recovered output 再処理"
        if use_powershell:
            recovery_command = powershell_resume(recovery_desktop, source, recovery_output,
                                                  runtime, models, args.threads)
            recovery_command.remove("-Resume")
            recovery_command.extend(("-RetryFailedFrom", str(output)))
            recovery_resume = recovery_command + ["-Resume"]
        else:
            recovery_command = native_command(recovery_desktop, source, recovery_output,
                                               runtime, models, args.threads)
            recovery_command.extend(("--retry-failed-from", str(output)))
            recovery_resume = recovery_command + ["--resume"]
        recovered = run_batch(recovery_command, work / "harness-logs", "recover-completed", 300, args.threads)
        report["recovery_execution"] = execution_summary(recovered)
        recovery_result = validate_completed_recovery(recovered, relative_inputs, result, output)
        require(json_read(recovery_output / "batch-state.json")["tools_sha256"] != batch_state["tools_sha256"],
                "Recovery did not exercise a different package path/tool identity")
        repeated = run_batch(recovery_resume, work / "harness-logs", "resume-recovery", 300, args.threads)
        report["recovery_resume_execution"] = execution_summary(repeated)
        validate_completed_recovery(repeated, relative_inputs, result, output)
        report["completed_result_recovery"] = {
            "launcher": "packaged_powershell_wrapper" if use_powershell else "packaged_native",
            "different_package_tool_identity": True,
            "scope": "Actual completed model outputs referenced from a relocated package; failed-track reruns and changed inputs are covered by subprocess contract tests",
            "result": recovery_result, "executed_stages": 0, "resume_executed_stages": 0,
            **unchanged(before, snapshot_folders(folders, output), "Completed-result recovery")}
        report["original_inputs_preserved"] = unchanged(source_before, snapshot_folders([source], source), "Original inputs")
        report["status"] = "passed"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        print(json.dumps({"event": "error", "message": report["error"]}, ensure_ascii=True), flush=True)
    path = work / "batch-ci-evidence.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"event": "result", "operation": "batch_ci", "status": report["status"],
                      "report": str(path), "private_audio_used": False, "physical_gpu_tested": False}), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
