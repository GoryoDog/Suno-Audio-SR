import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

from engines import model_store


REPO = Path(__file__).resolve().parents[2]
WORKER = REPO / "engines/worker.py"


class ModelStoreTests(unittest.TestCase):
    def test_every_engine_has_pinned_weights_and_source_provenance(self):
        for name, entry in model_store.registry().items():
            with self.subTest(engine=name):
                self.assertTrue(entry["code_license"])
                self.assertTrue(entry["weights_license"])
                self.assertEqual(len(entry["model_revision"]), 40)
                weights = [a for a in entry["artifacts"] if a["kind"] == "weights"]
                self.assertTrue(weights)
                for artifact in entry["artifacts"]:
                    self.assertNotIn("/resolve/main/", artifact["url"])
                    self.assertNotIn("/blob/main/", artifact["url"])

    def test_corruption_and_missing_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.bin"
            contents = b"test-only checkpoint surrogate"
            artifact = {"bytes": len(contents), "sha256": hashlib.sha256(contents).hexdigest()}
            with self.assertRaises(FileNotFoundError):
                model_store.verify_artifact(path, artifact)
            path.write_bytes(contents)
            model_store.verify_artifact(path, artifact)
            path.write_bytes(b"X" + contents[1:])
            with self.assertRaisesRegex(ValueError, "Checksum"):
                model_store.verify_artifact(path, artifact)

    def test_inference_network_block_restores_functions(self):
        previous = socket.create_connection
        with model_store.offline():
            with self.assertRaisesRegex(RuntimeError, "disabled"):
                socket.create_connection(("example.com", 443))
        self.assertIs(socket.create_connection, previous)

    def test_source_path_cannot_escape_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                model_store.artifact_path(Path(directory), "mpascnet", {"path": "../../outside"})


class WorkerProtocolTests(unittest.TestCase):
    def run_worker(self, *args):
        return subprocess.run([sys.executable, str(WORKER), *args], text=True, capture_output=True, cwd=REPO, timeout=20)

    def test_doctor_is_lightweight_and_does_not_prepare_models(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_worker("doctor", "--engine", "mpascnet", "--model-dir", directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            event = json.loads(result.stdout)
            self.assertEqual(event["event"], "result")
            self.assertFalse(event["files_present"])
            self.assertFalse(event["verified"])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_missing_input_is_error_not_fake_restoration(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "output.wav"
            result = self.run_worker("infer", "--engine", "mpascnet", "--input", str(Path(directory) / "missing.wav"), "--output", str(target))
            self.assertNotEqual(result.returncode, 0)
            lines = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(lines[-1]["event"], "error")
            self.assertFalse(target.exists())

    def test_bad_numeric_configuration_rejected(self):
        result = self.run_worker("infer", "--engine", "mpascnet", "--input", "missing.wav", "--output", "unused.wav", "--cutoff", "nan")
        self.assertNotEqual(result.returncode, 0)

    def test_unicode_protocol_survives_non_utf8_stdout(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "日本語の音楽.wav")
            result = subprocess.run(
                [sys.executable, str(WORKER), "infer", "--engine", "mpascnet",
                 "--input", missing, "--output", str(Path(directory) / "出力.wav")],
                env={**os.environ, "PYTHONIOENCODING": "ascii"}, cwd=REPO,
                text=True, encoding="ascii", capture_output=True, timeout=20,
            )
            self.assertNotEqual(result.returncode, 0)
            event = json.loads(result.stdout.splitlines()[-1])
            self.assertEqual(event["event"], "error")
            self.assertIn("日本語の音楽.wav", event["message"])


if __name__ == "__main__":
    unittest.main()
