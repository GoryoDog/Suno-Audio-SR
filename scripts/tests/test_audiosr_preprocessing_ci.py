import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from engines.audiosr_preprocessing import POLICY
from scripts.ci_fullband import verify_audiosr_preprocessing
from scripts.test_audiosr_preprocessing import BOUNDARY_CASES, INTERIOR_CASES, validate_report


def valid_report(real=False):
    cases = []
    for name in sorted(BOUNDARY_CASES | INTERIOR_CASES):
        boundary = name in BOUNDARY_CASES
        cases.append({"fixture": name, "upstream": {"status": "expected_failure" if boundary else "passed"},
                      "corrected_finite": True, "shape_preserved": True, "rng_state_identical": True,
                      "conditioning_bit_identical": True, "whole_pipeline_finite": True,
                      "whole_pipeline_valid_path_bit_identical": None if boundary else True})
    report = {
        "status": "passed", "actual_compute_device": "cpu", "physical_gpu_tested": False,
        "private_audio_used": False,
        "preprocessing": {"passed": True, "policy": POLICY, "installed_modules_modified": False,
                          "cases": cases,
                          "filter_families": [{"family": f, "bit_identical": True, "rng_state_identical": True}
                                              for f in ("butter", "cheby1", "ellip", "bessel")],
                          "late_chunk_path": {"passed": True, "neural_inference_executed": False,
                                              "chunks": [{"old_result": "passed", "corrected_pipeline_passed": True},
                                                         {"old_result": "expected_nyquist_error", "corrected_pipeline_passed": True}]}},
        "real_model": {"executed": False},
        "package": {"version": "test-version", "commit": "test-commit", "target": "test-target"},
    }
    if real:
        report["real_model"] = {
            "executed": True, "passed": True, "model_chunks": 2, "ddim_steps_per_chunk": 50,
            "sampler_calls_observed": 2, "candidate_non_silent": True, "candidate_nonidentity_rms": 0.01,
            "backend": {"actual_device": "cpu", "cpu_fallback": False},
            "worker_result": {"steps": 50, "provenance": {"adapter": {"lowpass_preprocessing": {
                "policy": POLICY, "normal_filter_calls": 1, "identity_conditioning_calls": 1,
                "filter_choice_rng_preserved": True, "installed_modules_modified": False}}}},
            "fusion": {mode: {"checks": {"finite": True}} for mode in ("full-band", "high-band")},
        }
    return report


class PreprocessingEvidence(unittest.TestCase):
    def test_light_and_real_reports_keep_their_execution_scope(self):
        validate_report(valid_report(), False)
        validate_report(valid_report(True), True)
        with self.assertRaises(RuntimeError):
            validate_report(valid_report(), True)
        with self.assertRaises(RuntimeError):
            validate_report(valid_report(True), False)

    def test_every_boundary_and_interior_case_is_required_once(self):
        for mutation in (lambda r: r["preprocessing"]["cases"].pop(),
                         lambda r: r["preprocessing"]["cases"].append(copy.deepcopy(r["preprocessing"]["cases"][0]))):
            r = valid_report()
            mutation(r)
            with self.assertRaises(RuntimeError):
                validate_report(r, False)

    def test_old_boundary_failure_must_be_reproduced(self):
        r = valid_report()
        next(x for x in r["preprocessing"]["cases"] if x["fixture"] == "bass_220hz")["upstream"]["status"] = "passed"
        with self.assertRaises(RuntimeError):
            validate_report(r, False)

    def test_valid_output_and_rng_changes_are_rejected(self):
        for key in ("rng_state_identical", "conditioning_bit_identical", "whole_pipeline_valid_path_bit_identical"):
            r = valid_report()
            next(x for x in r["preprocessing"]["cases"] if x["fixture"] == "normal_4khz")[key] = False
            with self.assertRaises(RuntimeError):
                validate_report(r, False)

    def test_unsupported_policy_or_installed_module_mutation_is_rejected(self):
        for key, value in (("policy", "different-policy"), ("installed_modules_modified", True)):
            r = valid_report()
            r["preprocessing"][key] = value
            with self.assertRaises(RuntimeError):
                validate_report(r, False)

    def test_all_four_filter_families_are_required(self):
        r = valid_report()
        r["preprocessing"]["filter_families"].pop()
        with self.assertRaises(RuntimeError):
            validate_report(r, False)

    def test_late_chunk_control_must_pass_then_fail(self):
        r = valid_report()
        r["preprocessing"]["late_chunk_path"]["chunks"][0]["old_result"] = "expected_nyquist_error"
        with self.assertRaises(RuntimeError):
            validate_report(r, False)

    def test_lowpass_identity_must_not_skip_real_diffusion(self):
        for key, value in (("sampler_calls_observed", 1), ("candidate_nonidentity_rms", 0),
                           ("ddim_steps_per_chunk", 10)):
            r = valid_report(True)
            r["real_model"][key] = value
            with self.assertRaises(RuntimeError):
                validate_report(r, True)
        r = valid_report(True)
        r["real_model"]["worker_result"]["provenance"]["adapter"]["lowpass_preprocessing"]["identity_conditioning_calls"] = 0
        with self.assertRaises(RuntimeError):
            validate_report(r, True)

    def test_both_fusions_and_exact_cpu_scope_are_required(self):
        r = valid_report(True)
        r["real_model"]["fusion"].pop("high-band")
        with self.assertRaises(RuntimeError):
            validate_report(r, True)
        r = valid_report(True)
        r["real_model"]["backend"]["cpu_fallback"] = True
        with self.assertRaises(RuntimeError):
            validate_report(r, True)


class PackagedPreprocessingInvocation(unittest.TestCase):
    def invoke(self, real=False, wrong_commit=False):
        with tempfile.TemporaryDirectory() as d:
            package = Path(d)
            record = valid_report(real)
            (package / "BUILD_INFO.json").write_text(json.dumps(record["package"]))
            if wrong_commit:
                record["package"]["commit"] = "different-commit"
            report = package / "report.json"
            report.write_text(json.dumps(record))
            python = package / "managed python"
            environment = {"PYTHONUTF8": "1"}
            with patch("scripts.ci_fullband.subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as run:
                result = verify_audiosr_preprocessing(
                    python, package, report, environment=environment, threads=2,
                    model_dir=package / "models" if real else None,
                    cli=package / "sonora" if real else None)
                command = run.call_args.args[0]
                self.assertEqual(command[0], str(python))
                self.assertEqual(command[1], str(package / "scripts/test_audiosr_preprocessing.py"))
                self.assertIs(run.call_args.kwargs["env"], environment)
                self.assertEqual("--real-model" in command, real)
                self.assertEqual(result["real_model_executed"], real)
                self.assertTrue(result["passed"])

    def test_managed_interpreter_runs_light_and_real_packaged_scripts(self):
        self.invoke()
        self.invoke(True)

    def test_report_from_another_package_commit_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "verified package"):
            self.invoke(wrong_commit=True)

    def test_incomplete_real_model_configuration_is_rejected_before_launch(self):
        with patch("scripts.ci_fullband.subprocess.run") as run:
            with self.assertRaises(ValueError):
                verify_audiosr_preprocessing(Path("python"), Path("package"), Path("report"), model_dir=Path("models"))
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
