"""Coordinator regressions using real subprocesses and small float WAV files.

The fixture replaces model/native commands, not subprocess execution or the
filesystem. These tests establish orchestration contracts, never model quality.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "batch_restore.py"
SPEC = importlib.util.spec_from_file_location("sonora_batch_under_test", SCRIPT)
batch = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = batch
SPEC.loader.exec_module(batch)


FAKE_TOOLS = r'''
import hashlib, json, math, os, pathlib, signal, struct, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
ARGS = sys.argv[1:]
CONTROL = json.loads((ROOT / "behavior.json").read_text())
assert "PYTHONHOME" not in os.environ and "PYTHONPATH" not in os.environ
with (ROOT / "calls.jsonl").open("a", encoding="utf-8") as log:
    log.write(json.dumps({"argv": ARGS, "marker": os.environ.get("SONORA_BATCH_PROCESS_GROUP"), "pid": os.getpid()}) + "\n")
def flag(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default
def emit(**value):
    print(json.dumps(value), flush=True)
def read_wav(path):
    data = pathlib.Path(path).read_bytes()
    offset, rate, channels = 12, None, None
    while offset + 8 <= len(data):
        kind, size = data[offset:offset+4], struct.unpack_from("<I", data, offset+4)[0]
        body = data[offset+8:offset+8+size]
        if kind == b"fmt ":
            _, channels, rate = struct.unpack_from("<HHI", body)
        if kind == b"data":
            return list(struct.unpack("<" + "f" * (len(body)//4), body)), rate, channels
        offset += 8 + size + (size & 1)
    raise ValueError("Missing WAV data")
def wav_bytes(samples, rate, channels):
    data = struct.pack("<" + "f" * len(samples), *samples)
    fmt = struct.pack("<HHIIHH", 3, channels, rate, rate*channels*4, channels*4, 32)
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body
def write_wav(path, samples, rate, channels):
    with pathlib.Path(path).open("xb") as stream:
        stream.write(wav_bytes(samples, rate, channels))
def converted(samples, rate, channels, wanted_rate, wanted_channels, gain=1.0):
    frames = len(samples) // channels
    count = (frames*wanted_rate + rate-1)//rate
    result = []
    for number in range(count):
        frame = samples[min(frames-1, number*rate//wanted_rate)*channels:][:channels]
        frame = [sum(frame)/channels] if wanted_channels == 1 else frame
        result.extend(value*gain for value in frame)
    return result
def pcm_hash(samples, rate, channels):
    return hashlib.sha256(struct.pack("<II", rate, channels) + struct.pack("<" + "f"*len(samples), *samples)).hexdigest()
if ARGS[0] == "install":
    engine = flag("--install-engine")
    environment = pathlib.Path(flag("--runtime-dir", str(ROOT / "managed runtime"))) / engine
    model_dir = pathlib.Path(flag("--model-dir", str(ROOT / "model cache")))
    environment.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    result = dict(event="result", operation="install", engine=engine, python=CONTROL.get("python_path", sys.executable),
        environment=str(environment), model_dir=str(model_dir), backend="cpu", actual_device="cpu", device="cpu",
        verified=True, ready=True, installation_complete=True, engine_import_verified=True, engines=[engine],
        profile_id="test-cpu", package_versions={"torch":"test"}, torch_hip=None, torch_device="cpu", cpu_fallback=False)
    if CONTROL.get("unverified"):
        result["engine_import_verified"] = False
    (environment / ".sonora-environment.json").write_text(json.dumps(result), encoding="utf-8")
    emit(**result)
elif ARGS[0] == "infer":
    engine, output, source = flag("--engine"), flag("--output"), flag("--input")
    if CONTROL.get("sleep_engine") == engine:
        # This stubborn descendant exposes the parent-exits-before-child bug.
        ready = ROOT / "grandchild-ready"
        child_code = "import pathlib,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); pathlib.Path(" + repr(str(ready)) + ").write_text('ready'); time.sleep(120)"
        child = subprocess.Popen([sys.executable, "-c", child_code])
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert ready.exists(), "Grandchild did not install its SIGTERM handler"
        (ROOT / "sleeping.json").write_text(json.dumps({"parent":os.getpid(), "child":child.pid}))
        time.sleep(120)
    samples, rate, channels = read_wav(source)
    out_rate, out_channels = (44100, channels) if engine == "apollo" else (48000, 1)
    samples = converted(samples, rate, channels, out_rate, out_channels, .97)
    write_wav(output, samples, out_rate, out_channels)
    if CONTROL.get("change_source") and engine == "apollo":
        with pathlib.Path(source).open("ab") as stream:
            stream.write(b"source changed")
    fail = CONTROL.get("error_engine") == engine and CONTROL.get("error_match", "") in source
    if fail:
        emit(event="error", message="Deliberate worker error despite exit zero")
    flagged = CONTROL.get("review") and engine == "audiosr"
    diagnostics = {"schema_version":1, "engine":engine, "flags":["extreme_high_band_dominance"] if flagged else [],
        "warnings":["Inspect generated high-band energy"] if flagged else []}
    emit(event="warning", message="Ordinary backend/preprocessing notice")
    registry = json.loads((ROOT / "engines" / "models.lock.json").read_text())["engines"][engine]
    emit(event="result", engine=engine, output=output, sample_rate=out_rate,
        channels=out_channels, frames=len(samples)//out_channels + int(CONTROL.get("bad_frames", False)),
        actual_device="cpu", backend="cpu", cpu_fallback=bool(CONTROL.get("fallback")),
        model_revision=registry["model_revision"], weights_sha256=[a["sha256"] for a in registry["artifacts"]],
        seed=int(flag("--seed")), steps=int(flag("--steps", 50)) if engine == "audiosr" else None,
        candidate_diagnostics=diagnostics)
elif ARGS[0] == "cli":
    source, candidate = ARGS[2], flag("--candidate")
    output, report_path, mode = flag("--output"), flag("--report"), flag("--mode")
    values, rate, channels = read_wav(source)
    proposed, proposed_rate, proposed_channels = read_wav(candidate)
    output_rate = max(48000, rate) if mode == "high-band" else rate
    restored = converted(values, rate, channels, output_rate, channels)
    write_wav(output, restored, output_rate, channels)
    report = {"output_pcm_sha256":pcm_hash(restored, output_rate, channels),
        "input_pcm_sha256":pcm_hash(values, rate, channels),
        "candidate_pcm_sha256":pcm_hash(proposed, proposed_rate, proposed_channels),
        "output":{"sample_rate":output_rate, "channels":channels, "frames":len(restored)//channels},
        "options":{"mode":mode.replace("-", "_"), "strength":float(flag("--strength")),
            "cutoff_hz":float(flag("--cutoff")), "transition_hz":float(flag("--transition")),
            "max_residual_db":float(flag("--residual-db")), "ceiling_dbfs":float(flag("--ceiling-dbfs")),
            "remove_dc":"--remove-dc" in ARGS}}
    if CONTROL.get("bad_report"):
        report["output_pcm_sha256"] = "wrong"
    with pathlib.Path(report_path).open("x", encoding="utf-8") as stream:
        json.dump(report, stream)
    emit(output=output, report=report_path, sample_rate=output_rate, frames=len(restored)//channels)
else:
    raise ValueError("Unexpected fixture command")
'''


def write_source(path: Path, frames=480, rate=48000, channels=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = [0.1 * math.sin(2 * math.pi * (440 + channel * 120) * frame / rate)
               for frame in range(frames) for channel in range(channels)]
    raw = struct.pack("<" + "f" * len(samples), *samples)
    fmt = struct.pack("<HHIIHH", 3, channels, rate, rate * channels * 4, channels * 4, 32)
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(raw)) + raw
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="sonora batch 日本語 ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.package = self.root / "package 日本語"
        (self.package / "engines").mkdir(parents=True)
        self.worker = self.package / "engines" / "worker.py"
        self.worker.write_text(FAKE_TOOLS, encoding="utf-8")
        registry = {"engines": {name: {"sample_rate": rate, "model_revision": name + "-revision",
                   "artifacts": [{"kind": "weights", "sha256": hashlib.sha256(name.encode()).hexdigest()}]}
                   for name, rate in (("apollo", 44100), ("audiosr", 48000))}}
        (self.package / "engines" / "models.lock.json").write_text(json.dumps(registry), encoding="utf-8")
        self.control()
        self.input = self.root / "入力 音源"
        self.output = self.root / "出力 結果"
        self.input.mkdir()
        self.source = self.input / "音楽 テスト.WAV"
        write_source(self.source)
        self.tools = batch.PackageTools(self.package, (sys.executable, str(self.worker), "install"),
                                        (sys.executable, str(self.worker), "cli"), self.worker)

    def control(self, **values):
        (self.package / "behavior.json").write_text(json.dumps(values), encoding="utf-8")

    def arguments(self, *extra):
        return ["--input-dir", str(self.input), "--output-dir", str(self.output), "--backend", "cpu", *extra]

    def run_batch(self, *extra):
        stream = io.StringIO()
        with redirect_stdout(stream):
            code = batch.main(self.arguments(*extra), tools=self.tools)
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        final = [item for item in events if item.get("event") == "result"]
        self.assertEqual(len(final), 1, events)
        self.assertEqual(final[0]["operation"], "batch")
        return code, final[0], events

    def calls(self):
        path = self.package / "calls.jsonl"
        return [json.loads(line)["argv"] for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    def manifest(self, source=None):
        path = self.output / (source or self.source).relative_to(self.input) / "manifest.json"
        return path, json.loads(path.read_text(encoding="utf-8"))

    def snapshot(self):
        return {path.relative_to(self.output).as_posix(): (batch.file_digest(path), path.stat().st_mtime_ns)
                for folder in (self.output / self.source.relative_to(self.input),)
                for path in folder.rglob("*") if path.is_file()}

    def tree_snapshot(self, root):
        return {path.relative_to(root).as_posix(): (batch.file_digest(path), path.stat().st_mtime_ns)
                for path in root.rglob("*") if path.is_file()}

    def test_unicode_recursive_chain_retains_four_outputs_and_actual_provenance(self):
        other = self.input / "入れ子 フォルダ" / "音楽 テスト.wav"
        write_source(other, frames=401)
        source_hash = batch.file_digest(self.source)
        with mock.patch.dict(os.environ, {"PYTHONHOME": "must be removed", "PYTHONPATH": "must be removed"}):
            code, result, events = self.run_batch("--recursive", "--remove-dc")
        self.assertEqual(code, 0, events)
        self.assertEqual((result["processed"], result["executed_stages"]), (2, 8))
        self.assertEqual(result["review_required"], 0)
        self.assertEqual([entry["relative_input"] for entry in result["files"]],
                         sorted([self.source.relative_to(self.input).as_posix(), other.relative_to(self.input).as_posix()], key=lambda s: (s.casefold(), s)))
        self.assertEqual(sum(call[0] == "install" for call in self.calls()), 2)
        self.assertEqual(batch.file_digest(self.source), source_hash)
        for source in (self.source, other):
            _, manifest = self.manifest(source)
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual([stage["name"] for stage in manifest["stages"]], list(batch.STAGES))
            for index, stage in enumerate(manifest["stages"]):
                output = Path(stage["output"]["path"])
                self.assertEqual(output.name, batch.FILENAMES[index])
                self.assertEqual(batch.fingerprint(output), stage["output"])
                self.assertEqual(batch.fingerprint(Path(stage["record"]["path"])), stage["record"])
                self.assertEqual(batch.file_digest(Path(stage["result_path"])), stage["result_sha256"])
                if index % 2:
                    self.assertTrue(Path(stage["report_path"]).is_file())
            apollo_fused = manifest["stages"][1]["output"]["path"]
            audiosr_command = manifest["stages"][2]["command"]
            self.assertEqual(audiosr_command[audiosr_command.index("--input") + 1], apollo_fused)
            self.assertEqual(manifest["stages"][2]["input"], manifest["stages"][1]["output"])

    def test_complete_resume_executes_nothing_and_preserves_artifact_mtimes(self):
        self.assertEqual(self.run_batch()[0], 0)
        before, calls = self.snapshot(), self.calls()
        code, result, events = self.run_batch("--resume", "--cutoff", "12000", "--transition", "2000")
        self.assertEqual(code, 0, events)
        self.assertEqual((result["skipped"], result["processed"], result["executed_stages"]), (1, 0, 0))
        self.assertEqual(self.calls(), calls)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(any(event.get("phase") == "stage_start" for event in events))

    def test_resume_rejects_changed_configuration_before_any_model_or_file_mutation(self):
        self.assertEqual(self.run_batch()[0], 0)
        before, calls = self.snapshot(), self.calls()
        code, result, events = self.run_batch("--resume", "--audiosr-strength", "0.30")
        self.assertEqual(code, 1)
        self.assertEqual(result["executed_stages"], 0)
        self.assertIn("configuration mismatch", result["error"])
        self.assertEqual(self.calls(), calls)
        self.assertEqual(self.snapshot(), before)

    def test_resume_rejects_changed_source_output_tool_and_environment(self):
        self.assertEqual(self.run_batch()[0], 0)
        _, manifest = self.manifest()
        calls = self.calls()
        source_raw = self.source.read_bytes()
        self.source.write_bytes(source_raw + b"changed")
        before = self.snapshot()
        code, result, _ = self.run_batch("--resume")
        self.assertEqual(code, 1)
        self.assertIn("source fingerprint mismatch", result["files"][0]["error"])
        self.assertEqual(self.snapshot(), before)
        self.source.write_bytes(source_raw)
        output = Path(manifest["stages"][2]["output"]["path"])
        output_raw = output.read_bytes()
        output.write_bytes(output_raw[:-4])
        before = self.snapshot()
        code, result, _ = self.run_batch("--resume")
        self.assertEqual(code, 1)
        self.assertIn("hash mismatch", result["files"][0]["error"])
        self.assertEqual(self.snapshot(), before)
        output.write_bytes(output_raw)
        self.worker.write_text(FAKE_TOOLS + "\n# changed tool\n", encoding="utf-8")
        code, result, _ = self.run_batch("--resume")
        self.assertEqual(code, 1)
        self.assertIn("tool fingerprint mismatch", result["error"])
        self.worker.write_text(FAKE_TOOLS, encoding="utf-8")
        marker = self.package / "managed runtime" / "apollo" / ".sonora-environment.json"
        value = json.loads(marker.read_text())
        value["package_versions"] = {"torch": "changed"}
        marker.write_text(json.dumps(value))
        code, result, _ = self.run_batch("--resume")
        self.assertEqual(code, 1)
        self.assertIn("environment fingerprint mismatch", result["error"])
        self.assertEqual(result["executed_stages"], 0)
        self.assertEqual(self.calls(), calls)

    def test_error_event_with_exit_zero_fails_and_resume_keeps_partial_attempt(self):
        self.control(error_engine="audiosr")
        code, result, _ = self.run_batch()
        self.assertEqual((code, result["failed"], result["executed_stages"]), (1, 1, 3))
        manifest_path, manifest = self.manifest()
        self.assertEqual(len(manifest["stages"]), 2)
        partial = manifest_path.parent / "attempt-0001" / "03-audiosr-candidate.wav"
        self.assertTrue(partial.is_file())
        partial_fingerprint = batch.fingerprint(partial)
        first_outputs = [stage["output"] for stage in manifest["stages"]]
        self.control()
        code, result, events = self.run_batch("--resume")
        self.assertEqual(code, 0, events)
        self.assertEqual(result["executed_stages"], 2)
        self.assertEqual(batch.fingerprint(partial), partial_fingerprint)
        _, manifest = self.manifest()
        self.assertEqual([stage["output"] for stage in manifest["stages"][:2]], first_outputs)
        self.assertEqual(Path(manifest["stages"][2]["output"]["path"]).parent.name, "attempt-0002")
        self.assertEqual(sum(call[0] == "install" for call in self.calls()), 2)

    def test_file_errors_continue_and_fail_fast_stops_the_next_file(self):
        first = self.input / "a.wav"
        second = self.input / "b.wav"
        self.source.unlink()
        write_source(first)
        write_source(second)
        self.control(error_engine="apollo", error_match="a.wav")
        code, result, _ = self.run_batch()
        self.assertEqual((code, result["failed"], result["processed"], result["blocked"]), (1, 1, 1, 0))
        self.output = self.root / "fail fast output"
        code, result, _ = self.run_batch("--fail-fast")
        self.assertEqual((code, result["failed"], result["processed"], result["blocked"], result["executed_stages"]), (1, 1, 0, 1, 1))

    def test_diagnostic_flags_are_retained_and_counted_separately_from_errors(self):
        self.control(review=True)
        code, result, _ = self.run_batch()
        self.assertEqual(code, 0)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["review_required"], 1)
        _, manifest = self.manifest()
        self.assertTrue(manifest["review_required"])
        self.assertEqual(manifest["candidate_diagnostics"][1]["flags"], ["extreme_high_band_dominance"])
        self.assertIn("not a perceptual-quality verdict", result["quality_note"])
        code, result, _ = self.run_batch("--resume")
        self.assertEqual(code, 0)
        self.assertEqual((result["skipped"], result["review_required"]), (1, 1))

    def test_metadata_fallback_and_bad_fusion_report_are_not_accepted_as_success(self):
        for behavior, reason in (({"bad_frames": True}, "metadata"), ({"fallback": True}, "fallback"),
                                 ({"bad_report": True}, "PCM hash")):
            with self.subTest(behavior=behavior):
                self.output = self.root / next(iter(behavior))
                self.control(**behavior)
                code, result, _ = self.run_batch()
                self.assertEqual(code, 1)
                self.assertIn(reason, result["files"][0]["error"])

    def test_source_modification_during_inference_cannot_commit_a_stage(self):
        self.control(change_source=True)
        code, result, _ = self.run_batch()
        self.assertEqual(code, 1)
        self.assertIn("changed while", result["files"][0]["error"])
        path, manifest = self.manifest()
        self.assertEqual(manifest["stages"], [])
        self.assertTrue((path.parent / "attempt-0001" / batch.FILENAMES[0]).is_file())

    def test_empty_or_invalid_input_and_invalid_options_do_not_install_models(self):
        self.source.unlink()
        code, result, _ = self.run_batch()
        self.assertEqual(code, 1)
        self.assertIn("No WAV files found", result["error"])
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.output / "batch-state.json").exists())
        self.input = self.root / "does not exist"
        self.assertEqual(self.run_batch()[0], 1)
        self.assertEqual(self.run_batch("--cutoff", "nan")[0], 1)
        self.assertEqual(self.calls(), [])

    def test_output_subtree_is_excluded_and_original_outputs_are_not_overwritten(self):
        self.output = self.input / "generated results"
        self.output.mkdir()
        existing = self.output / "unrelated.wav"
        write_source(existing)
        before = existing.read_bytes()
        code, result, _ = self.run_batch("--recursive")
        self.assertEqual(code, 0)
        self.assertEqual(result["discovered"], 1)
        self.assertEqual(existing.read_bytes(), before)
        snapshot = self.snapshot()
        code, result, _ = self.run_batch("--recursive")
        self.assertEqual(code, 1)
        self.assertIn("use --resume", result["error"])
        self.assertEqual(self.snapshot(), snapshot)
        self.assertEqual(self.run_batch("--recursive", "--resume")[1]["discovered"], 1)

    @unittest.skipIf(os.name == "nt", "Unprivileged Windows jobs do not always permit symlink creation")
    def test_symlink_input_output_and_resume_path_traversal_are_rejected(self):
        linked = self.input / "linked.wav"
        linked.symlink_to(self.source)
        (self.input / "linked directory").symlink_to(self.root, target_is_directory=True)
        code, result, events = self.run_batch("--recursive")
        self.assertEqual(code, 0)
        self.assertEqual(result["discovered"], 1)
        self.assertTrue(any("Skipped linked" in event.get("message", "") for event in events))
        path, manifest = self.manifest()
        outside = self.root / "outside-stage.json"
        old = Path(manifest["stages"][0]["record"]["path"])
        outside.write_bytes(old.read_bytes())
        manifest["stages"][0]["record"] = batch.fingerprint(outside)
        path.write_text(json.dumps(manifest), encoding="utf-8")
        code, result, _ = self.run_batch("--resume", "--recursive")
        self.assertEqual(code, 1)
        self.assertIn("escapes", result["files"][0]["error"])
        alias = self.root / "linked output"
        alias.symlink_to(self.output, target_is_directory=True)
        self.output = alias
        code, result, _ = self.run_batch("--resume")
        self.assertEqual(code, 1)
        self.assertIn("symlink", result["error"])

    @unittest.skipIf(os.name == "nt", "Unix venv executable symlink contract")
    def test_managed_python_symlink_is_preserved_in_worker_argv(self):
        interpreter = self.root / "managed venv" / "bin" / "python"
        interpreter.parent.mkdir(parents=True)
        interpreter.symlink_to(sys.executable)
        self.control(python_path=str(interpreter))
        code, _, events = self.run_batch()
        self.assertEqual(code, 0, events)
        _, manifest = self.manifest()
        self.assertEqual(manifest["stages"][0]["command"][0], str(interpreter))
        self.assertNotEqual(str(interpreter), str(interpreter.resolve()))

    def test_explicit_backend_cannot_silently_install_a_different_backend(self):
        code, result, _ = self.run_batch("--backend", "rocm")
        self.assertEqual(code, 1)
        self.assertIn("explicitly requested backend", result["error"])
        self.assertEqual(result["executed_stages"], 0)
        self.control(unverified=True)
        code, result, _ = self.run_batch()
        self.assertEqual(code, 1)
        self.assertIn("engine_import_verified", result["error"])

    def test_retry_failed_recomputes_all_four_stages_only_for_incomplete_tracks(self):
        failed_source = self.input / "unfinished track.wav"
        write_source(failed_source, frames=401)
        self.control(error_engine="audiosr", error_match=failed_source.name)
        code, original, _ = self.run_batch()
        self.assertEqual((code, original["processed"], original["failed"]), (1, 1, 1))
        old_output = self.output
        old_failed_path, old_failed = self.manifest(failed_source)
        self.assertEqual(len(old_failed["stages"]), 2)
        self.assertTrue((old_failed_path.parent / "attempt-0001" / "03-audiosr-candidate.wav").is_file())
        old_snapshot, calls = self.tree_snapshot(old_output), self.calls()
        self.control()
        (self.package / "engines" / "new_fix.py").write_text("# A new package fingerprint\n", encoding="utf-8")
        self.output = self.root / "retry output 日本語"
        code, recovered, events = self.run_batch("--retry-failed-from", str(old_output))
        self.assertEqual(code, 0, events)
        self.assertEqual((recovered["processed"], recovered["skipped"], recovered["executed_stages"]), (1, 1, 4))
        self.assertEqual(self.tree_snapshot(old_output), old_snapshot)
        recent = self.calls()[len(calls):]
        self.assertEqual(sum(item[0] == "install" for item in recent), 2)
        self.assertEqual(sum(item[0] == "infer" and "apollo" in item for item in recent), 1)
        self.assertEqual(sum(item[0] == "infer" and "audiosr" in item for item in recent), 1)
        by_name = {entry["relative_input"]: entry for entry in recovered["files"]}
        retained = by_name[self.source.name]
        self.assertTrue(retained["reused_previous_completed"])
        self.assertEqual(retained["previous_output_dir"], str(old_output))
        self.assertEqual(Path(retained["manifest"]), old_output / self.source.name / "manifest.json")
        self.assertTrue(Path(retained["final_output"]).is_relative_to(old_output))
        self.assertFalse((self.output / self.source.name).exists())
        new_path, new_manifest = self.manifest(failed_source)
        self.assertEqual(len(new_manifest["stages"]), 4)
        self.assertNotEqual(new_manifest["tools_sha256"], old_failed["tools_sha256"])
        self.assertFalse(new_manifest["retry_source"]["previous_stages_reused"])
        self.assertEqual(new_manifest["retry_source"]["completed_stages_in_previous_attempt"], 2)
        self.assertTrue(all(Path(stage["output"]["path"]).is_relative_to(new_path.parent) for stage in new_manifest["stages"]))
        state = json.loads((self.output / "batch-state.json").read_text())
        self.assertEqual(state["recovery_source"], recovered["retry_failed_from"])
        saved_new, calls = self.tree_snapshot(new_path.parent), self.calls()
        code, resumed, events = self.run_batch("--retry-failed-from", str(old_output), "--resume")
        self.assertEqual(code, 0, events)
        self.assertEqual((resumed["skipped"], resumed["executed_stages"]), (2, 0))
        self.assertEqual(self.calls(), calls)
        self.assertEqual(self.tree_snapshot(old_output), old_snapshot)
        self.assertEqual(self.tree_snapshot(new_path.parent), saved_new)

    def test_retry_completed_tracks_needs_no_model_install_and_preserves_prior_outputs(self):
        self.assertEqual(self.run_batch()[0], 0)
        old_output = self.output
        state = json.loads((old_output / "batch-state.json").read_text())
        for stored in state["engines"].values():
            environment = Path(stored["result"]["environment"])
            (environment / batch.ENVIRONMENT_MARKER).unlink()
            environment.rmdir()
        Path(state["engines"]["apollo"]["result"]["model_dir"]).rmdir()
        old_snapshot, calls = self.tree_snapshot(old_output), self.calls()
        self.control(unverified=True)  # An unnecessary installer would now fail.
        (self.package / "engines" / "new_fix.py").write_text("# Upgrade\n", encoding="utf-8")
        self.output = self.root / "new completed-reference output"
        code, recovered, events = self.run_batch("--retry-failed-from", str(old_output))
        self.assertEqual(code, 0, events)
        self.assertEqual((recovered["skipped"], recovered["processed"], recovered["executed_stages"]), (1, 0, 0))
        self.assertEqual(self.calls(), calls)
        self.assertEqual(self.tree_snapshot(old_output), old_snapshot)
        current_state = json.loads((self.output / "batch-state.json").read_text())
        self.assertEqual(current_state["engines"], {})
        self.assertNotEqual(current_state["tools_sha256"], state["tools_sha256"])
        self.assertEqual(self.run_batch("--retry-failed-from", str(old_output), "--resume")[0], 0)
        self.assertEqual(self.calls(), calls)
        self.assertEqual(self.tree_snapshot(old_output), old_snapshot)

    def test_retry_rejects_changed_configuration_source_or_retained_audio_before_execution(self):
        self.assertEqual(self.run_batch()[0], 0)
        old_output = self.output
        _, original = self.manifest()
        old_wave = Path(original["stages"][0]["output"]["path"])
        calls = self.calls()
        for label, changed, extra, message in (
                ("settings", None, ["--cutoff", "10000"], "configuration mismatch"),
                ("source", self.source, [], "source fingerprint mismatch"),
                ("output", old_wave, [], "output hash mismatch")):
            with self.subTest(label=label):
                before_bytes = changed.read_bytes() if changed else None
                if changed:
                    changed.write_bytes(before_bytes + b"modified")
                previous = self.tree_snapshot(old_output)
                self.output = self.root / ("rejected retry " + label)
                code, result, _ = self.run_batch("--retry-failed-from", str(old_output), *extra)
                self.assertEqual(code, 1)
                self.assertEqual(result["executed_stages"], 0)
                self.assertIn(message, result["error"])
                self.assertEqual(self.calls(), calls)
                self.assertEqual(self.tree_snapshot(old_output), previous)
                if changed:
                    changed.write_bytes(before_bytes)

    def test_retry_resume_requires_same_unchanged_previous_manifests(self):
        self.assertEqual(self.run_batch()[0], 0)
        old_output = self.output
        old_path, _ = self.manifest()
        self.output = self.root / "new reference output"
        self.assertEqual(self.run_batch("--retry-failed-from", str(old_output))[0], 0)
        calls = self.calls()
        code, result, _ = self.run_batch("--resume")
        self.assertEqual(code, 1)
        self.assertIn("recovery-source mismatch", result["error"])
        with old_path.open("ab") as handle:
            handle.write(b"\n")
        previous = self.tree_snapshot(old_output)
        code, result, _ = self.run_batch("--resume", "--retry-failed-from", str(old_output))
        self.assertEqual(code, 1)
        self.assertIn("recovery-source mismatch", result["error"])
        self.assertEqual(result["executed_stages"], 0)
        self.assertEqual(self.calls(), calls)
        self.assertEqual(self.tree_snapshot(old_output), previous)

    def test_retry_excludes_previous_output_nested_inside_input_directory(self):
        self.output = self.input / "old output"
        self.assertEqual(self.run_batch("--recursive")[0], 0)
        old_output = self.output
        previous, calls = self.tree_snapshot(old_output), self.calls()
        self.output = self.input / "new output"
        code, result, events = self.run_batch("--recursive", "--retry-failed-from", str(old_output))
        self.assertEqual(code, 0, events)
        self.assertEqual((result["discovered"], result["skipped"], result["executed_stages"]), (1, 1, 0))
        self.assertEqual(self.calls(), calls)
        self.assertEqual(self.tree_snapshot(old_output), previous)

    def test_retry_rejects_overlapping_outputs_and_unknown_input_manifests(self):
        self.assertEqual(self.run_batch()[0], 0)
        old_output = self.output
        previous, calls = self.tree_snapshot(old_output), self.calls()
        for output in (old_output, old_output / "nested new output", old_output.parent):
            with self.subTest(output=output):
                self.output = output
                code, result, _ = self.run_batch("--retry-failed-from", str(old_output))
                self.assertEqual(code, 1)
                self.assertIn("separate output directory", result["error"])
                self.assertEqual(self.tree_snapshot(old_output), previous)
        write_source(self.input / "new unknown.wav")
        self.output = self.root / "unknown input retry"
        code, result, _ = self.run_batch("--retry-failed-from", str(old_output))
        self.assertEqual(code, 1)
        self.assertIn("no previous per-file manifest", result["error"])
        self.assertEqual(result["executed_stages"], 0)
        self.assertEqual(self.calls(), calls)
        self.assertEqual(self.tree_snapshot(old_output), previous)

    def test_retry_rejects_inconsistent_old_state_or_changed_pinned_models(self):
        self.assertEqual(self.run_batch()[0], 0)
        old_output = self.output
        state_path = old_output / "batch-state.json"
        state_bytes = state_path.read_bytes()
        state = json.loads(state_bytes)
        state["tools_sha256"] = "not the stored fingerprint"
        state_path.write_text(json.dumps(state), encoding="utf-8")
        previous, calls = self.tree_snapshot(old_output), self.calls()
        self.output = self.root / "bad old identity retry"
        code, result, _ = self.run_batch("--retry-failed-from", str(old_output))
        self.assertEqual(code, 1)
        self.assertIn("tool provenance is inconsistent", result["error"])
        self.assertEqual(self.calls(), calls)
        self.assertEqual(self.tree_snapshot(old_output), previous)
        state_path.write_bytes(state_bytes)
        registry_path = self.package / "engines" / "models.lock.json"
        registry = json.loads(registry_path.read_text())
        registry["engines"]["audiosr"]["model_revision"] = "a different model"
        registry_path.write_text(json.dumps(registry), encoding="utf-8")
        self.output = self.root / "different registry retry"
        code, result, _ = self.run_batch("--retry-failed-from", str(old_output))
        self.assertEqual(code, 1)
        self.assertIn("model registry differs", result["error"])
        self.assertEqual(result["executed_stages"], 0)
        self.assertEqual(self.calls(), calls)

    def test_retry_accepts_only_exact_lf_crlf_registry_variants(self):
        registry_path = self.package / "engines" / "models.lock.json"
        lf = (json.dumps(json.loads(registry_path.read_bytes()), indent=2) + "\n").encode("utf-8")
        crlf = lf.replace(b"\n", b"\r\n")
        for name, original, current in (("LF to CRLF", lf, crlf), ("CRLF to LF", crlf, lf)):
            with self.subTest(direction=name):
                registry_path.write_bytes(original)
                self.output = self.root / ("prior " + name)
                self.assertEqual(self.run_batch()[0], 0)
                old_output = self.output
                before, calls = self.tree_snapshot(old_output), self.calls()
                registry_path.write_bytes(current)
                self.output = self.root / ("recovery " + name)
                code, result, events = self.run_batch("--retry-failed-from", str(old_output))
                self.assertEqual(code, 0, events)
                self.assertEqual((result["skipped"], result["executed_stages"]), (1, 0))
                self.assertEqual(self.calls(), calls)
                self.assertEqual(self.tree_snapshot(old_output), before)
                registry_path.write_bytes(current + b" ")
                self.output = self.root / ("different content " + name)
                code, result, _ = self.run_batch("--retry-failed-from", str(old_output))
                self.assertEqual(code, 1)
                self.assertIn("model registry differs", result["error"])
                self.assertEqual(self.calls(), calls)

    @unittest.skipIf(os.name == "nt", "Unix signal and /proc process-group regression")
    def test_sigterm_retains_interruption_and_kills_a_stubborn_grandchild(self):
        if not Path("/proc").exists():
            self.skipTest("This check inspects Linux process states")
        self.control(sleep_engine="apollo")
        wrapper = self.root / "run fixture.py"
        wrapper.write_text(
            "import importlib.util,pathlib,sys\n"
            f"spec=importlib.util.spec_from_file_location('batch_wrapper', {str(SCRIPT)!r})\n"
            "batch=importlib.util.module_from_spec(spec);sys.modules[spec.name]=batch;spec.loader.exec_module(batch)\n"
            f"root=pathlib.Path({str(self.package)!r});worker=root/'engines'/'worker.py'\n"
            "tools=batch.PackageTools(root,(sys.executable,str(worker),'install'),(sys.executable,str(worker),'cli'),worker)\n"
            "raise SystemExit(batch.main(sys.argv[1:],tools=tools))\n", encoding="utf-8")
        process = subprocess.Popen([sys.executable, str(wrapper), *self.arguments()], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, encoding="utf-8", env=batch.clean_environment(4))
        try:
            deadline = time.monotonic() + 15
            marker = self.package / "sleeping.json"
            while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertTrue(marker.exists(), "Fixture worker did not start")
            children = json.loads(marker.read_text())
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=12)
            self.assertEqual(process.returncode, 130, (stdout, stderr))
            final = json.loads(stdout.splitlines()[-1])
            self.assertEqual(final["status"], "interrupted")
            self.assertEqual(final["interrupted"], 1)
            self.assertTrue(Path(final["summary"]).is_file())
            self.assertEqual(self.manifest()[1]["status"], "interrupted")
            for pid in children.values():
                status = Path(f"/proc/{pid}/stat")
                if status.exists():
                    self.assertEqual(status.read_text().split(")", 1)[1].split()[0], "Z", f"Child {pid} remained live")
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)
            marker = self.package / "sleeping.json"
            if marker.exists():
                for pid in json.loads(marker.read_text()).values():
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


if __name__ == "__main__":
    unittest.main()
