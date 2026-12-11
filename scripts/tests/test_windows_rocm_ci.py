"""Reject reports that conflate Windows HIP-wheel import checks with GPU tests."""
from pathlib import Path
import tempfile
import unittest

from scripts.ci_windows_rocm import validate_bootstrap, validate_import_evidence


class WindowsHipEvidence(unittest.TestCase):
    def valid(self):
        return {"torch_version": "2.9.1+rocm7.2.1", "torch_hip_version": "7.2.test",
                "distributed_available": False, "distributed_group_present": False,
                "audiosr_version": "0.0.7+sonora.test", "inference_import_passed": True,
                "clap_imported": False, "distributed_nn_imported": False,
                "actual_compute_device": "cpu", "physical_gpu_tested": False}

    def test_real_hip_wheel_cpu_evidence_is_accepted(self):
        validate_import_evidence(self.valid(), "0.0.7+sonora.test")

    def test_other_builds_or_faked_distributed_surface_are_rejected(self):
        for change in ({"torch_version": "2.9.1+cpu"}, {"torch_hip_version": None},
                       {"distributed_available": True}, {"distributed_group_present": True}):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                validate_import_evidence({**self.valid(), **change}, "0.0.7+sonora.test")

    def test_stale_or_unsupported_imports_are_rejected(self):
        for change in ({"audiosr_version": "0.0.7"}, {"inference_import_passed": False},
                       {"clap_imported": True}, {"distributed_nn_imported": True}):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                validate_import_evidence({**self.valid(), **change}, "0.0.7+sonora.test")

    def test_cpu_check_cannot_be_published_as_gpu_evidence(self):
        for change in ({"actual_compute_device": "rocm"}, {"physical_gpu_tested": True}):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                validate_import_evidence({**self.valid(), **change}, "0.0.7+sonora.test")

    def test_bootstrap_requires_managed_python_and_no_ready_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "runtime"
            runtime.mkdir()
            python = runtime / "python.exe"
            python.touch()
            result = {"operation": "bootstrap", "bootstrap_verified": True, "verified": False, "ready": False,
                      "managed_python": str(python), "plan": {"backend": "rocm", "engine": "audiosr", "python_minor": "3.12"}}
            self.assertEqual(validate_bootstrap(result, runtime), python.resolve())
            for change in ({"verified": True}, {"ready": True}, {"managed_python": str(root / "external.exe")},
                           {"plan": {"backend": "cpu", "engine": "audiosr", "python_minor": "3.12"}}):
                with self.subTest(change=change), self.assertRaises(RuntimeError):
                    validate_bootstrap({**result, **change}, runtime)


if __name__ == "__main__":
    unittest.main()
