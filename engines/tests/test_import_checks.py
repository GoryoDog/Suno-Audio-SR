"""Import-check regressions; simulated failures are not GPU hardware evidence."""
import contextlib
import importlib
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

from engines import import_checks, model_store, worker


class EngineImportTests(unittest.TestCase):
    def test_old_audiosr_build_requires_gui_repair_before_import(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(import_checks, "version", return_value="0.0.7+sonora.3"), patch.object(import_checks, "_import") as load:
            with self.assertRaisesRegex(RuntimeError, "Install / Repair"):
                import_checks.verify_engine_imports(Path(directory), "audiosr")
            load.assert_not_called()

    def test_audiosr_imports_actual_entry_points_without_checkpoint_download(self):
        def load(name, attribute=None):
            # The import graph must remain offline, including import-time code.
            with self.assertRaisesRegex(RuntimeError, "disabled"):
                socket.create_connection(("example.com", 443))
            return f"{name}.{attribute}"
        with tempfile.TemporaryDirectory() as directory, patch.object(import_checks, "version", return_value=import_checks.AUDIOSR_COMPAT_VERSION), patch.object(import_checks, "_import", side_effect=load), patch.object(model_store, "prepare") as prepare:
            result = import_checks.verify_engine_imports(Path(directory), "audiosr")
            self.assertTrue(result["passed"])
            self.assertEqual(result["audiosr_compat_version"], import_checks.AUDIOSR_COMPAT_VERSION)
            self.assertFalse(result["checkpoint_loaded"])
            self.assertFalse(result["physical_gpu_tested"])
            self.assertIn("audiosr.latent_diffusion.models.ddpm.LatentDiffusion", result["imports"])
            self.assertTrue(any(name.endswith("ConditioningEncoderOnly") for name in result["imports"]))
            self.assertEqual(list(Path(directory).iterdir()), [])
            prepare.assert_not_called()

    def test_real_import_error_is_not_mistaken_for_package_presence(self):
        name = "sonora_test_broken_engine"
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, name + ".py").write_text("raise ImportError(\"cannot import name 'group' from 'torch.distributed'\")\n", encoding="utf-8")
            with patch.object(sys, "path", [directory, *sys.path]):
                importlib.invalidate_caches()
                self.assertIsNotNone(importlib.util.find_spec(name))
                with self.assertRaisesRegex(ImportError, "cannot import name 'group'"):
                    import_checks._import(name)
            self.assertNotIn(name, sys.modules)

    def test_prepared_source_is_verified_before_execution(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(import_checks, "_import") as load:
            with self.assertRaises(FileNotFoundError):
                import_checks.verify_engine_imports(Path(directory), "apollo")
            load.assert_not_called()


class WorkerImportRegressionTests(unittest.TestCase):
    def test_doctor_does_not_report_ready_after_operator_success_and_import_failure(self):
        status = {"files_present": True, "dependencies_present": True, "engine_import_verified": False, "import_checks": None, "verified": False}
        stdout, stderr = io.StringIO(), io.StringIO()
        error = ImportError("cannot import name 'group' from 'torch.distributed'")
        with patch.object(worker, "PROTOCOL_STDOUT", stdout), contextlib.redirect_stderr(stderr), patch.object(worker.model_store, "doctor", return_value=status), patch.object(worker.model_store, "verify_engine"), patch.object(worker, "runtime_probe", return_value={"actual_device": "cpu", "kernel_probe": {"passed": True}}), patch.object(worker, "import_probe", side_effect=error):
            code = worker.main(["doctor", "--engine", "audiosr", "--probe-device"])
        self.assertEqual(code, 1)
        messages = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([message["event"] for message in messages], ["error"])
        self.assertIn("cannot import name 'group'", messages[0]["message"])
        self.assertIn("Traceback (most recent call last)", stderr.getvalue())
        self.assertIn("ImportError", stderr.getvalue())

    def test_check_imports_reports_actual_package_identity_without_gpu_claim(self):
        stdout = io.StringIO()
        result = {"passed": True, "audiosr_compat_version": import_checks.AUDIOSR_COMPAT_VERSION, "physical_gpu_tested": False}
        with patch.object(worker, "PROTOCOL_STDOUT", stdout), patch.object(worker, "import_probe", return_value=result), patch.object(worker, "runtime_probe") as probe:
            code = worker.main(["check-imports", "--engine", "audiosr"])
        self.assertEqual(code, 0)
        event = json.loads(stdout.getvalue())
        self.assertTrue(event["engine_import_verified"])
        self.assertEqual(event["audiosr_compat_version"], import_checks.AUDIOSR_COMPAT_VERSION)
        self.assertNotIn("verified", event)
        probe.assert_not_called()

    def test_unprepared_source_engine_keeps_ready_false(self):
        status = {"files_present": False, "dependencies_present": True, "engine_import_verified": False, "import_checks": None, "verified": False}
        stdout = io.StringIO()
        with patch.object(worker, "PROTOCOL_STDOUT", stdout), patch.object(worker.model_store, "doctor", return_value=status), patch.object(worker, "runtime_probe", return_value={"actual_device": "cpu"}), patch.object(worker, "import_probe") as imports:
            code = worker.main(["doctor", "--engine", "apollo", "--probe-device"])
        self.assertEqual(code, 0)
        event = json.loads(stdout.getvalue())
        self.assertFalse(event["ready"])
        self.assertFalse(event["engine_import_verified"])
        imports.assert_not_called()


if __name__ == "__main__":
    unittest.main()
