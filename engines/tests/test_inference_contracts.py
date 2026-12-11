"""Reject known invalid sampling requests before imports, hashes or inference."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from engines.inference_contracts import validate_audiosr_steps, validate_sr_cutoff
from engines import worker


class AudioSrStepContractTests(unittest.TestCase):
    def test_non_exact_or_out_of_bounds_step_requests_are_rejected(self):
        for steps in (3, 9, 49, 99, 101, 0, 201, True, 50.0, "50", None):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "cannot execute other counts exactly"):
                validate_audiosr_steps(steps)
        self.assertEqual(validate_audiosr_steps(50), 50)

    def test_worker_rejects_before_hashing_or_reading_input(self):
        args = worker.parser().parse_args([
            "infer", "--engine", "audiosr", "--input", "missing-input.wav",
            "--output", "unused-output.wav", "--steps", "49",
        ])
        with patch.object(worker.model_store, "verify_engine") as verify:
            with self.assertRaisesRegex(ValueError, "AudioSR steps"):
                worker.infer(args)
            verify.assert_not_called()

    def test_direct_adapter_rejects_before_importing_optional_model(self):
        from engines.adapters import AudioSRAdapter
        with patch("importlib.metadata.version", side_effect=AssertionError("Model import attempted")):
            with self.assertRaisesRegex(ValueError, "AudioSR steps"):
                AudioSRAdapter(Path("missing-model"), "cpu", 42, 99, 12000)

    def test_cli_reports_invalid_schedule_without_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "candidate.wav"
            result = subprocess.run([
                sys.executable, str(Path(worker.__file__)), "infer", "--engine", "audiosr",
                "--input", str(Path(directory) / "missing.wav"), "--output", str(target),
                "--steps", "3",
            ], capture_output=True, text=True, encoding="utf-8", timeout=30)
            self.assertEqual(result.returncode, 1)
            event = json.loads(result.stdout.strip())
            self.assertEqual(event["event"], "error")
            self.assertIn("AudioSR steps", event["message"])
            self.assertFalse(target.exists())


class SrCutoffContractTests(unittest.TestCase):
    def test_supported_cutoffs_and_model_specific_boundaries(self):
        for cutoff in (2000, 4500.5, 16000):
            self.assertEqual(validate_sr_cutoff("audiosr", cutoff), cutoff)
        for cutoff in (4000, 6000, 8000, 12000):
            self.assertEqual(validate_sr_cutoff("universr", cutoff), cutoff)
        for engine, values in (
            ("audiosr", (1999, 16001, 20000)),
            ("universr", (2000, 4500, 16000, 20000)),
        ):
            for cutoff in (*values, float("nan"), float("inf"), True):
                with self.subTest(engine=engine, cutoff=cutoff), self.assertRaises(ValueError):
                    validate_sr_cutoff(engine, cutoff)

    def test_invalid_cutoff_stops_before_model_verification(self):
        for engine, cutoff in (("audiosr", "18000"), ("universr", "5000")):
            args = worker.parser().parse_args([
                "infer", "--engine", engine, "--input", "missing-input.wav",
                "--output", "unused-output.wav", "--cutoff", cutoff,
            ])
            with self.subTest(engine=engine), patch.object(worker.model_store, "verify_engine") as verify:
                with self.assertRaisesRegex(ValueError, "cutoff"):
                    worker.infer(args)
                verify.assert_not_called()

    def test_direct_audiosr_adapter_rejects_cutoff_before_model_import(self):
        from engines.adapters import AudioSRAdapter
        with patch("importlib.metadata.version", side_effect=AssertionError("Model import attempted")):
            with self.assertRaisesRegex(ValueError, "cutoff"):
                AudioSRAdapter(Path("missing-model"), "cpu", 42, 50, 18000)


if __name__ == "__main__":
    unittest.main()
