#!/usr/bin/env python3
"""Build an explicitly versioned AudioSR inference compatibility wheel.

The original MIT-licensed 0.0.7 wheel is downloaded from its immutable PyPI URL
and verified before use. A new 0.0.7+sonora.4 distribution declares its actual
dependencies, retains upstream licenses, replaces the inference WAV reader,
and generates a new RECORD. It is not installed with dependency checks disabled.
Generative network layers and checkpoint tensors are not changed. The unused
CLAP evaluation module is omitted from the inference-only container, and its
training-only dependencies are not imported by the inference encoder module.
"""
from __future__ import annotations

import argparse
import base64
import csv
from email.parser import BytesParser
from email.policy import compat32
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
import urllib.request
import zipfile


SOURCE_URL = "https://files.pythonhosted.org/packages/7e/12/e53ffbe19d52d544ab7bcc4f1e0a691fd6ed5e4dc342ebc5a30fcbe519bf/audiosr-0.0.7-py3-none-any.whl"
SOURCE_SHA256 = "05794f995ab42458216eb302dd9768c1c1e535091ee54e9e09f69a60eaad96e2"
SOURCE_VERSION = "0.0.7"
VERSION = "0.0.7+sonora.4"
OLD_INFO = "audiosr-0.0.7.dist-info"
NEW_INFO = f"audiosr-{VERSION}.dist-info"
WHEEL_NAME = f"audiosr-{VERSION}-py3-none-any.whl"

# Torch variants are installed first from their official CPU/CUDA/ROCm sources.
# Local version suffixes on those wheels satisfy these public-version bounds.
REQUIRES = (
    "torch>=2.8,<2.10", "torchaudio>=2.8,<2.10", "torchvision>=0.23,<0.25",
    "numpy==1.26.4", "scipy==1.13.1", "soundfile==0.13.1", "librosa==0.10.2.post1",
    "numba==0.60.0", "einops==0.8.1", "transformers==4.56.2",
    "huggingface-hub==0.35.3", "torchlibrosa==0.1.0", "timm==1.0.15",
    "PyYAML==6.0.2", "tqdm==4.67.1", "pandas==2.2.3", "chardet==5.2.0",
    "Unidecode==1.4.0", "phonemizer==3.3.0", "progressbar2==4.5.0", "ftfy==6.3.1",
    "matplotlib==3.9.4",
)
OLD_READER = "    waveform, sr = torchaudio.load(filename)"
NEW_READER = """    # Sonora compatibility: worker inputs are local float WAV files.
    # SoundFile keeps the waveform contract without TorchCodec/FFmpeg on ROCm.
    _sonora_audio, sr = sf.read(filename, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(np.ascontiguousarray(_sonora_audio.T))"""
OLD_CLAP = """        self.clap = CLAPAudioEmbeddingClassifierFreev2(
            pretrained_path="",
            enable_cuda=self.device == "cuda",
            sampling_rate=self.sampling_rate,
            embed_mode="audio",
            amodel="HTSAT-base",
        )"""
NEW_CLAP = """        # Sonora inference-only compatibility: this evaluation module is
        # never read by AudioSR's sampling/forward path. Avoid an unused
        # RoBERTa download and allocation; the UNet/VAE/vocoder are unchanged.
        self.clap = None"""
OLD_CLAP_IMPORTS = """from audiosr.clap.open_clip import create_model
from audiosr.clap.training.data import get_audio_features"""
NEW_CLAP_IMPORTS = """# Sonora: AudioSR sampling uses VAEFeatureExtract, not the CLAP evaluator.
# CLAP's training losses import torch.distributed.nn, which is unavailable in
# Windows ROCm PyTorch builds without distributed support. Import these helpers
# only for explicit CLAP use; keep all encoder classes and forward paths intact.
def create_model(*args, **kwargs):
    from audiosr.clap.open_clip import create_model as _create_model

    return _create_model(*args, **kwargs)


def get_audio_features(*args, **kwargs):
    from audiosr.clap.training.data import get_audio_features as _get_audio_features

    return _get_audio_features(*args, **kwargs)

"""
OLD_TOKENIZER = 'tokenize = RobertaTokenizer.from_pretrained("roberta-base")'
NEW_TOKENIZER = '''# Sonora: sampling does not use text tokenization. Avoid network access on
# import; preserve the upstream callable only for explicit text use.
_sonora_text_tokenizer = None


def tokenize(*args, **kwargs):
    global _sonora_text_tokenizer
    if _sonora_text_tokenizer is None:
        _sonora_text_tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    return _sonora_text_tokenizer(*args, **kwargs)'''


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_bytes(source: bytes, expected_source_sha: str = SOURCE_SHA256) -> tuple[bytes, dict]:
    if sha256(source) != expected_source_sha:
        raise ValueError("AudioSR source wheel SHA-256 mismatch")
    with zipfile.ZipFile(io.BytesIO(source)) as upstream:
        names = upstream.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate source archive members")
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name:
                raise ValueError("Unexpected source archive path")
        files = {name: upstream.read(name) for name in names if not name.endswith("/")}
    metadata_parts = re.split(br"\r?\n\r?\n", files[f"{OLD_INFO}/METADATA"], maxsplit=1)
    if len(metadata_parts) != 2:
        raise ValueError("Upstream metadata has no description separator")
    metadata = BytesParser(policy=compat32).parsebytes(metadata_parts[0] + b"\n\n")
    if metadata.get("Name") != "audiosr" or metadata.get("Version") != SOURCE_VERSION:
        raise ValueError("Unexpected upstream distribution identity")
    if f"{OLD_INFO}/LICENSE" not in files:
        raise ValueError("Upstream license must be retained")
    original_utils = files["audiosr/utils.py"]
    utils = original_utils.decode("utf-8")
    if utils.count(OLD_READER) != 1:
        raise ValueError("Audited AudioSR inference reader no longer matches")
    files["audiosr/utils.py"] = utils.replace(OLD_READER, NEW_READER).encode("utf-8")
    ddpm_path = "audiosr/latent_diffusion/models/ddpm.py"
    original_ddpm = files[ddpm_path]
    ddpm = original_ddpm.decode("utf-8")
    if ddpm.count(OLD_CLAP) != 1 or ddpm.count("self.clap") != 1:
        raise ValueError("Audited unused CLAP module no longer matches")
    files[ddpm_path] = ddpm.replace(OLD_CLAP, NEW_CLAP).encode("utf-8")
    encoders_path = "audiosr/latent_diffusion/modules/encoders/modules.py"
    original_encoders = files[encoders_path]
    encoders_source = original_encoders.decode("utf-8")
    if encoders_source.count(OLD_CLAP_IMPORTS) != 1:
        raise ValueError("Audited eager CLAP imports no longer match")
    files[encoders_path] = encoders_source.replace(OLD_CLAP_IMPORTS, NEW_CLAP_IMPORTS).encode("utf-8")
    data_path = "audiosr/clap/training/data.py"
    original_data = files[data_path]
    data_source = original_data.decode("utf-8")
    if data_source.count(OLD_TOKENIZER) != 1:
        raise ValueError("Audited eager CLAP tokenizer no longer matches")
    files[data_path] = data_source.replace(OLD_TOKENIZER, NEW_TOKENIZER).encode("utf-8")
    metadata.replace_header("Version", VERSION)
    metadata.replace_header("Summary", "AudioSR inference compatibility build for Sonora Restore")
    metadata.replace_header("Requires-Python", ">=3.10,<3.13")
    del metadata["Requires-Dist"]
    for requirement in REQUIRES:
        metadata["Requires-Dist"] = requirement
    classifiers = metadata.get_all("Classifier", [])
    del metadata["Classifier"]
    for value in classifiers:
        if value not in {"Programming Language :: Python :: 3.7", "Programming Language :: Python :: Implementation :: PyPy"}:
            metadata["Classifier"] = value
    description_prefix = (
        "Sonora Restore inference compatibility distribution. This is a derivative of AudioSR 0.0.7, "
        "not an upstream release. NumPy/librosa/Transformers dependency versions and the local WAV "
        "reader are updated. Import-time text tokenizer and CLAP training dependencies are lazy. The unused CLAP evaluation "
        "module and Gradio demo dependency are omitted; the upstream training "
        "and standalone demonstration interfaces are outside this build's supported scope. "
        "See SONORA_COMPAT.json for provenance and exact modifications.\n\n"
    )
    files[f"{OLD_INFO}/METADATA"] = metadata.as_bytes(policy=compat32) + description_prefix.encode("utf-8") + metadata_parts[1]
    files[f"{OLD_INFO}/WHEEL"] = (
        "Wheel-Version: 1.0\nGenerator: sonora-audiosr-compat\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    ).encode("ascii")
    # The Sonora worker is the supported entry point; do not advertise an
    # upstream CLI whose ffmpeg/demo/training prerequisites are not installed.
    files.pop(f"{OLD_INFO}/entry_points.txt", None)
    files.pop(f"{OLD_INFO}/RECORD", None)
    files = {(NEW_INFO + name[len(OLD_INFO):] if name.startswith(OLD_INFO + "/") else name): data
             for name, data in files.items()}
    provenance = {
        "schema_version": 1, "name": "audiosr", "version": VERSION,
        "upstream_version": SOURCE_VERSION, "upstream_wheel_url": SOURCE_URL,
        "upstream_wheel_sha256": expected_source_sha, "upstream_license": "MIT (retained)",
        "supported_scope": "Sonora local inference adapter; upstream training/demo/CLI excluded",
        "requires_dist": list(REQUIRES),
        "source_changes": [{"path": "audiosr/utils.py",
                            "before_sha256": sha256(original_utils),
                            "after_sha256": sha256(files["audiosr/utils.py"]),
                            "reason": "Decode staged float WAV using SoundFile rather than TorchCodec"},
                           {"path": ddpm_path,
                            "before_sha256": sha256(original_ddpm),
                            "after_sha256": sha256(files[ddpm_path]),
                            "reason": "Omit unused CLAP evaluation module; no sampling/forward references"},
                           {"path": data_path,
                            "before_sha256": sha256(original_data),
                            "after_sha256": sha256(files[data_path]),
                            "reason": "Make unused text tokenizer lazy so import does not download RoBERTa"},
                           {"path": encoders_path,
                            "before_sha256": sha256(original_encoders),
                            "after_sha256": sha256(files[encoders_path]),
                            "reason": "Defer unused CLAP training imports so inference supports PyTorch without distributed"}],
        "generative_network_layers_changed": False, "unused_clap_evaluation_module_removed": True,
        "unused_clap_training_imports_deferred": True,
        "checkpoint_tensors_changed": False,
        "metadata_changes": ["Version and summary explicitly mark a derivative build",
                             "Declare supported Python and pinned inference dependencies",
                             "Omit unused Gradio demo dependency and upstream command entry point",
                             "Regenerate wheel RECORD for every member"],
    }
    files[f"{NEW_INFO}/SONORA_COMPAT.json"] = (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode("utf-8")
    record = io.StringIO(newline="")
    writer = csv.writer(record, lineterminator="\n")
    for name, data in sorted(files.items()):
        encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        writer.writerow((name, "sha256=" + encoded, str(len(data))))
    writer.writerow((f"{NEW_INFO}/RECORD", "", ""))
    files[f"{NEW_INFO}/RECORD"] = record.getvalue().encode("utf-8")
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as wheel:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 11, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            wheel.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return result.getvalue(), provenance


def build(output_dir: Path, source_wheel: Path | None = None) -> dict:
    if source_wheel is None:
        request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "SonoraRestore-AudioSR-Compatibility/0.2"})
        with urllib.request.urlopen(request, timeout=120) as response:
            source = response.read(32 * 1024 * 1024 + 1)
        if len(source) > 32 * 1024 * 1024:
            raise ValueError("Unexpectedly large source wheel")
    else:
        source = source_wheel.read_bytes()
    payload, provenance = build_bytes(source)
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / WHEEL_NAME
    if destination.exists():
        if destination.read_bytes() != payload:
            raise FileExistsError("Existing compatibility wheel has different contents")
    else:
        # Exclusively publish a complete local wheel; never truncate a prior build.
        import os
        descriptor, name = tempfile.mkstemp(prefix=".audiosr-", suffix=".whl", dir=output_dir)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return {"event": "result", "operation": "build_audiosr_compat", "wheel": str(destination),
            "version": VERSION, "source_sha256": SOURCE_SHA256,
            "wheel_sha256": sha256(payload), "provenance": provenance}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-wheel", type=Path, help="Optional local copy; the same fixed source hash is required")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = build(args.output_dir, args.source_wheel)
        print(json.dumps(result, ensure_ascii=True, allow_nan=False), flush=True)
        return 0
    except Exception as error:
        print(json.dumps({"event": "error", "operation": "build_audiosr_compat", "message": str(error)}, ensure_ascii=True), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
