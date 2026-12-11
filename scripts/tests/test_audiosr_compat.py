from __future__ import annotations

import base64
import csv
from email.parser import BytesParser
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / "build_audiosr_compat.py"
SPEC = importlib.util.spec_from_file_location("audiosr_compat_builder", SCRIPT)
assert SPEC and SPEC.loader
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def upstream_fixture(reader: str | None = None) -> tuple[bytes, dict[str, bytes]]:
    files = {
        "audiosr/utils.py": ("def read_wav_file(filename):\n" + (reader or builder.OLD_READER) + "\n    return waveform, sr\n").encode(),
        "audiosr/latent_diffusion/models/ddpm.py": (
            "class DDPM:\n    def __init__(self):\n" + builder.OLD_CLAP + "\n    def forward(self, x):\n        return x\n"
        ).encode(),
        "audiosr/generative_network.py": b"# Unmodified network fixture\n",
        "audiosr/clap/training/data.py": (builder.OLD_TOKENIZER + "\n").encode(),
        f"{builder.OLD_INFO}/METADATA": (
            "Metadata-Version: 2.1\nName: audiosr\nVersion: 0.0.7\nSummary: Upstream\n"
            "Requires-Python: >=3.7\nRequires-Dist: numpy<=1.23.5\nLicense: MIT\n\n"
            "Original description 日本語\n"
        ).encode("utf-8"),
        f"{builder.OLD_INFO}/LICENSE": b"Upstream MIT license fixture\n",
        f"{builder.OLD_INFO}/WHEEL": b"Wheel-Version: 1.0\nTag: py3-none-any\n",
        f"{builder.OLD_INFO}/entry_points.txt": b"[console_scripts]\naudiosr = audiosr.__main__:main\n",
        f"{builder.OLD_INFO}/RECORD": b"old-record\n",
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as source:
        for name, payload in files.items():
            source.writestr(name, payload)
    return buffer.getvalue(), files


class CompatibilityWheelTests(unittest.TestCase):
    def test_tampered_upstream_is_rejected_before_transform(self):
        source, _ = upstream_fixture()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            builder.build_bytes(source, "0" * 64)

    def test_changed_upstream_reader_requires_a_new_audit(self):
        source, _ = upstream_fixture("    waveform, sr = another_reader(filename)")
        with self.assertRaisesRegex(ValueError, "reader no longer matches"):
            builder.build_bytes(source, hashlib.sha256(source).hexdigest())

    def test_output_declares_derivative_and_its_actual_dependencies(self):
        source, _ = upstream_fixture()
        wheel, _ = builder.build_bytes(source, hashlib.sha256(source).hexdigest())
        with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
            metadata_bytes = archive.read(f"{builder.NEW_INFO}/METADATA")
            metadata = BytesParser().parsebytes(metadata_bytes)
            self.assertEqual(metadata["Version"], builder.VERSION)
            self.assertEqual(metadata.get_all("Requires-Dist"), list(builder.REQUIRES))
            self.assertIn("Original description 日本語".encode(), metadata_bytes)
            self.assertFalse(any(name.endswith("entry_points.txt") for name in archive.namelist()))
            self.assertFalse(any(name.startswith(builder.OLD_INFO + "/") for name in archive.namelist()))

    def test_licenses_network_code_and_provenance_are_preserved(self):
        source, original = upstream_fixture()
        wheel, provenance = builder.build_bytes(source, hashlib.sha256(source).hexdigest())
        with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
            self.assertEqual(archive.read(f"{builder.NEW_INFO}/LICENSE"), original[f"{builder.OLD_INFO}/LICENSE"])
            self.assertEqual(archive.read("audiosr/generative_network.py"), original["audiosr/generative_network.py"])
            self.assertIn(b"self.clap = None", archive.read("audiosr/latent_diffusion/models/ddpm.py"))
            self.assertEqual(json.loads(archive.read(f"{builder.NEW_INFO}/SONORA_COMPAT.json")), provenance)
            self.assertFalse(provenance["generative_network_layers_changed"])
            self.assertTrue(provenance["unused_clap_evaluation_module_removed"])

    def test_every_wheel_member_has_a_valid_record_digest(self):
        source, _ = upstream_fixture()
        wheel, _ = builder.build_bytes(source, hashlib.sha256(source).hexdigest())
        with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
            rows = list(csv.reader(io.StringIO(archive.read(f"{builder.NEW_INFO}/RECORD").decode())))
            self.assertEqual({row[0] for row in rows}, set(archive.namelist()))
            for name, digest, size in rows:
                if name.endswith("/RECORD"):
                    self.assertEqual((digest, size), ("", ""))
                    continue
                payload = archive.read(name)
                expected = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode()
                self.assertEqual(digest, "sha256=" + expected)
                self.assertEqual(int(size), len(payload))

    def test_repeated_builds_are_byte_identical(self):
        source, _ = upstream_fixture()
        digest = hashlib.sha256(source).hexdigest()
        first, _ = builder.build_bytes(source, digest)
        second, _ = builder.build_bytes(source, digest)
        self.assertEqual(first, second)

    def test_text_model_is_not_requested_until_tokenizer_is_called(self):
        calls = []

        class Tokenizer:
            @staticmethod
            def from_pretrained(name):
                calls.append(name)
                return lambda text, **kw: {"text": text, **kw}

        scope = {"RobertaTokenizer": Tokenizer}
        exec(builder.NEW_TOKENIZER, scope)
        self.assertEqual(calls, [])
        self.assertEqual(scope["tokenize"]("one"), {"text": "one"})
        self.assertEqual(scope["tokenize"]("two"), {"text": "two"})
        self.assertEqual(calls, ["roberta-base"])


if __name__ == "__main__":
    unittest.main()
