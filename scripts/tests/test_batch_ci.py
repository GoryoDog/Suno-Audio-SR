"""Lightweight negative contracts for the real batch CI harness.

These small JSON/PCM fixtures test rejection logic, not model execution. The
release harness itself must run the packaged launcher and real checkpoints.
"""
import copy
import json
from pathlib import Path
import tempfile
import os
import unittest
from unittest.mock import patch

import numpy as np

from scripts import ci_batch


class BatchProtocolContracts(unittest.TestCase):
    inputs = ["音楽 テスト.WAV", "入れ子 フォルダ/音楽 テスト.wav"]

    def execution(self, *, resume=False):
        return {
            "returncode": 0, "errors": [],
            "stage_starts": [] if resume else [{"stage": stage} for _ in self.inputs for stage in ci_batch.STAGES],
            "results": [{"event": "result", "operation": "batch", "status": "completed",
                         "processed": 0 if resume else 2, "skipped": 2 if resume else 0,
                         "failed": 0, "interrupted": 0, "blocked": 0, "discovered": 2,
                         "review_required": 0,
                         "executed_stages": 0 if resume else 8,
                         "files": [{"relative_input": name, "status": "skipped" if resume else "processed",
                                    "review_required": False}
                                   for name in self.inputs]}],
        }

    def test_missing_duplicate_and_incomplete_file_results_fail(self):
        for change in ("missing", "duplicate", "failed"):
            execution = self.execution()
            files = execution["results"][0]["files"]
            if change == "missing":
                files.pop()
            elif change == "duplicate":
                files[1]["relative_input"] = files[0]["relative_input"]
            else:
                files[1]["status"] = "failed"
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                ci_batch.validate_summary(execution, self.inputs, resume=False)

    def test_zero_exit_cannot_hide_an_error_or_missing_final_result(self):
        execution = self.execution()
        execution["errors"] = [{"event": "error", "message": "Inference failed"}]
        with self.assertRaisesRegex(RuntimeError, "reported an error"):
            ci_batch.validate_summary(execution, self.inputs, resume=False)
        execution = self.execution()
        execution["results"] = []
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            ci_batch.validate_summary(execution, self.inputs, resume=False)

    def test_resume_cannot_reexecute_work_while_reporting_skipped(self):
        execution = self.execution(resume=True)
        self.assertEqual(ci_batch.validate_summary(execution, self.inputs, resume=True)["executed_stages"], 0)
        execution["stage_starts"] = [{"stage": "audiosr_candidate"}]
        with self.assertRaisesRegex(RuntimeError, "Stage-start"):
            ci_batch.validate_summary(execution, self.inputs, resume=True)
        execution = self.execution(resume=True)
        execution["results"][0]["executed_stages"] = 1
        with self.assertRaisesRegex(RuntimeError, "executed_stages"):
            ci_batch.validate_summary(execution, self.inputs, resume=True)

    def test_review_count_cannot_hide_flagged_files(self):
        execution = self.execution()
        execution["results"][0]["files"][1]["review_required"] = True
        with self.assertRaisesRegex(RuntimeError, "review-required count"):
            ci_batch.validate_summary(execution, self.inputs, resume=False)

    def test_stale_rejection_must_match_configuration_and_precede_work(self):
        execution = {"returncode": 1, "stage_starts": [], "results": [],
                     "errors": [{"event": "error", "message": "Resume configuration mismatch"}]}
        self.assertTrue(ci_batch.validate_stale_rejection(execution)["rejected"])
        for field, value in (("returncode", 0), ("stage_starts", [{"stage": "apollo_candidate"}]),
                             ("errors", [{"message": "No Python available"}])):
            wrong = copy.deepcopy(execution)
            wrong[field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                ci_batch.validate_stale_rejection(wrong)

    def test_completed_recovery_requires_explicit_old_output_references(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            previous = root / "Previous results"
            original = {"files": [{"relative_input": name,
                                    "manifest": str(previous / name / "manifest.json"),
                                    "final_output": str(previous / name / "attempt-0001" / "04-final.wav")}
                                   for name in self.inputs]}
            execution = self.execution(resume=True)
            result = execution["results"][0]
            result["retry_failed_from"] = {"root": str(previous)}
            for item, old in zip(result["files"], original["files"]):
                item.update(old, reused_previous_completed=True, previous_output_dir=str(previous))
            with patch.object(ci_batch, "json_read", return_value={}), \
                    patch.object(ci_batch, "validate_retained_diagnostics", return_value={}):
                ci_batch.validate_completed_recovery(execution, self.inputs, original, previous)
                for field, value in (("reused_previous_completed", False),
                                     ("previous_output_dir", str(root / "wrong")),
                                     ("final_output", str(root / "rewritten.wav"))):
                    wrong = copy.deepcopy(execution)
                    wrong["results"][0]["files"][0][field] = value
                    with self.subTest(field=field), self.assertRaises(RuntimeError):
                        ci_batch.validate_completed_recovery(wrong, self.inputs, original, previous)


class BatchChainContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = {"path": str(self.root / "source.wav"), "sha256": "a" * 64, "bytes": 100}
        self.stages = []
        for index, name in enumerate(ci_batch.STAGES):
            input_record = self.source if index == 0 else self.stages[index - 1]["output"]
            baseline = self.source if index < 2 else self.stages[1]["output"]
            output = {"path": str(self.root / ci_batch.OUTPUT_NAMES[index]),
                      "sha256": str(index + 1) * 64, "bytes": 100 + index}
            command = ([str(self.root / "python"), str(self.root / "worker.py"), "infer",
                        "--input", input_record["path"], "--output", output["path"]] if index % 2 == 0 else
                       [str(self.root / "sonora"), "restore", baseline["path"],
                        "--candidate", self.stages[index - 1]["output"]["path"], "--output", output["path"]])
            self.stages.append({"name": name, "status": "completed", "input": copy.deepcopy(input_record),
                                "output": output, "command": command})

    def test_complete_stage_links_distinguish_candidates_and_fusion_baselines(self):
        ci_batch.validate_stage_chain(self.stages, self.source)

    def test_audiosr_cannot_consume_source_or_raw_apollo_candidate(self):
        for wrong in (self.source, self.stages[0]["output"]):
            stages = copy.deepcopy(self.stages)
            stages[2]["input"] = copy.deepcopy(wrong)
            stages[2]["command"][stages[2]["command"].index("--input") + 1] = wrong["path"]
            with self.assertRaisesRegex(RuntimeError, "Apollo fused output"):
                ci_batch.validate_stage_chain(stages, self.source)

    def test_command_and_manifest_must_agree_about_audio_input(self):
        stages = copy.deepcopy(self.stages)
        command = stages[2]["command"]
        command[command.index("--input") + 1] = self.source["path"]
        with self.assertRaisesRegex(RuntimeError, "command used a different input"):
            ci_batch.validate_stage_chain(stages, self.source)

    def test_missing_stage_or_overwritten_intermediate_cannot_pass(self):
        with self.assertRaisesRegex(RuntimeError, "missing, duplicate or reordered"):
            ci_batch.validate_stage_chain(self.stages[:3], self.source)
        stages = copy.deepcopy(self.stages)
        stages[-1]["output"] = copy.deepcopy(stages[1]["output"])
        with self.assertRaisesRegex(RuntimeError, "four distinct outputs"):
            ci_batch.validate_stage_chain(stages, self.source)


class WorkerAndSignalContracts(unittest.TestCase):
    @staticmethod
    def worker():
        return {
            "event": "result", "engine": "apollo", "version": "contract-fixture",
            "model_revision": "fixture-revision", "weights_sha256": ["a" * 64],
            "provenance": {"model_revision": "fixture-revision", "weights_sha256": ["a" * 64]},
            "requested_device": "cpu", "actual_device": "cpu", "backend": "cpu", "torch_device": "cpu",
            "fft_device": "cpu", "cpu_fallback": False,
            "kernel_probe": {"passed": True, "physical_gpu_tested": False,
                             "neural": {"passed": True, "device": "cpu"},
                             "fft": {"passed": True, "device": "cpu"}},
            "sample_rate": 44100, "frames": 11025, "chunk_seconds": 3.0,
            "overlap_seconds": 0.5, "context_seconds": 0.5, "steps": None,
            "candidate_diagnostics": {"flags": []},
        }

    def test_checkpoint_and_version_provenance_mismatches_are_rejected(self):
        registered = {"model_revision": "fixture-revision", "artifacts": [{"kind": "weights", "sha256": "a" * 64}]}
        for field, value in (("model_revision", "other"), ("weights_sha256", ["b" * 64]), ("version", "wrong")):
            result = self.worker()
            result[field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                ci_batch.validate_worker_provenance(result, "apollo", registered, "contract-fixture")
        result = self.worker()
        result["provenance"]["weights_sha256"] = ["b" * 64]
        with self.assertRaisesRegex(RuntimeError, "nested model provenance"):
            ci_batch.validate_worker_provenance(result, "apollo", registered, "contract-fixture")

    def test_rust_fingerprint_must_identify_the_actual_intermediate(self):
        source = ci_batch.audio_checks.synthetic_fixture(0.25)
        candidate = (source.mean(axis=1, keepdims=True) * 0.9).astype(np.float32)
        output = (source + candidate * 0.01).astype(np.float32)
        report = {"version": "contract-fixture", "input_pcm_sha256": ci_batch.pcm_digest(source, 48000),
                  "candidate_pcm_sha256": ci_batch.pcm_digest(candidate, 48000),
                  "output_pcm_sha256": ci_batch.pcm_digest(output, 48000)}
        for field in ("input_pcm_sha256", "candidate_pcm_sha256", "output_pcm_sha256"):
            wrong = dict(report)
            wrong[field] = "0" * 64
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, field):
                ci_batch.validate_fusion_fingerprints(wrong, source, 48000, candidate, 48000,
                                                      output, 48000, "contract-fixture")

    def test_actual_reference_statistics_reject_source_substitution(self):
        source = ci_batch.audio_checks.synthetic_fixture(0.25).mean(axis=1, keepdims=True)
        fused = (source * 0.8).astype(np.float32)
        correct = {"candidate_diagnostics": ci_batch.analyze_candidate(fused, fused, 48000,
                                                                       engine="audiosr", cutoff_hz=12000)}
        self.assertTrue(ci_batch.validate_reference_diagnostics(correct, fused, fused, 48000, "audiosr")["passed"])
        wrong = {"candidate_diagnostics": ci_batch.analyze_candidate(source, fused, 48000,
                                                                     engine="audiosr", cutoff_hz=12000)}
        with self.assertRaisesRegex(RuntimeError, "do not match saved input"):
            ci_batch.validate_reference_diagnostics(wrong, fused, fused, 48000, "audiosr")

    def test_reference_tolerance_allows_small_numeric_variation_only(self):
        source = ci_batch.audio_checks.synthetic_fixture(0.25).mean(axis=1, keepdims=True)
        result = {"candidate_diagnostics": ci_batch.analyze_candidate(source, source, 48000,
                                                                      engine="audiosr", cutoff_hz=12000)}
        result["candidate_diagnostics"]["reference"]["sampled_mid_power"] *= 1 + 1e-8
        ci_batch.validate_reference_diagnostics(result, source, source, 48000, "audiosr")
        result["candidate_diagnostics"]["reference"]["sampled_mid_power"] *= 1.001
        with self.assertRaisesRegex(RuntimeError, "do not match saved input"):
            ci_batch.validate_reference_diagnostics(result, source, source, 48000, "audiosr")


class ResumeFileContracts(unittest.TestCase):
    def test_diagnostic_flags_are_retained_without_turning_review_into_execution_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            result_path = Path(directory) / "worker-result.json"
            diagnostics = {"flags": ["gross_input_band_spectral_shift"], "warnings": ["Inspect this candidate"]}
            result_path.write_text(json.dumps({"engine": "audiosr", "candidate_diagnostics": diagnostics}))
            summary = [{"stage": "audiosr_candidate", "engine": "audiosr", **diagnostics,
                        "result_path": str(result_path)}]
            manifest = {"stages": [{"name": "audiosr_candidate", "result_path": str(result_path),
                                    "candidate_diagnostics": diagnostics}],
                        "candidate_diagnostics": summary, "review_required": True}
            file_result = {"candidate_diagnostics": summary, "review_required": True}
            self.assertTrue(ci_batch.validate_retained_diagnostics(manifest, file_result)["review_required"])
            wrong = copy.deepcopy(file_result)
            wrong["candidate_diagnostics"][0]["warnings"] = []
            with self.assertRaisesRegex(RuntimeError, "discarded diagnostic warnings"):
                ci_batch.validate_retained_diagnostics(manifest, wrong)

    def test_same_output_bytes_with_changed_mtime_still_indicate_reexecution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "per-file"
            folder.mkdir()
            output = folder / "retained.bin"
            output.write_bytes(b"same bytes")
            before = ci_batch.snapshot_folders([folder], root)
            stat = output.stat()
            os.utime(output, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
            with self.assertRaisesRegex(RuntimeError, "hashes or mtimes"):
                ci_batch.unchanged(before, ci_batch.snapshot_folders([folder], root), "Resume")

    def test_same_size_and_mtime_cannot_hide_changed_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "per-file"
            folder.mkdir()
            output = folder / "retained.bin"
            output.write_bytes(b"first")
            before = ci_batch.snapshot_folders([folder], root)
            stat = output.stat()
            output.write_bytes(b"other")
            os.utime(output, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            with self.assertRaisesRegex(RuntimeError, "hashes or mtimes"):
                ci_batch.unchanged(before, ci_batch.snapshot_folders([folder], root), "Resume")

    def test_reported_file_hash_is_verified_against_file_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "retained.bin"
            output.write_bytes(b"original")
            record = {"path": str(output), "bytes": output.stat().st_size, "sha256": ci_batch.digest(output)}
            ci_batch.verify_file_record(record, inside=root)
            output.write_bytes(b"replaced")
            with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
                ci_batch.verify_file_record(record, inside=root)


class PowerShellSelectionContracts(unittest.TestCase):
    def command(self, root):
        scripts = root / "scripts"
        scripts.mkdir()
        (scripts / "batch_restore.ps1").write_text("# Selection fixture only; never executed\n")
        return ci_batch.powershell_resume(root / "sonora-restore.exe", root / "input", root / "output",
                                          root / "runtime", root / "models", 2)

    def test_windows_powershell_is_preferred_when_both_shells_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            available = {"powershell": str(root / "powershell.exe"), "pwsh": str(root / "pwsh.exe")}
            with patch.object(ci_batch.shutil, "which", side_effect=available.get) as find:
                command = self.command(root)
            self.assertEqual(command[0], available["powershell"])
            self.assertEqual([call.args[0] for call in find.call_args_list], ["powershell"])

    def test_pwsh_is_used_only_when_windows_powershell_is_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            available = {"pwsh": str(root / "pwsh.exe")}
            with patch.object(ci_batch.shutil, "which", side_effect=available.get) as find:
                command = self.command(root)
            self.assertEqual(command[0], available["pwsh"])
            self.assertEqual([call.args[0] for call in find.call_args_list], ["powershell", "pwsh"])


if __name__ == "__main__":
    unittest.main()
