"""Import the actual inference entry points without constructing a checkpoint.

Package presence and a working GPU kernel do not prove that a model's import
graph is compatible with that PyTorch build. In particular, Windows ROCm may
omit distributed training APIs that are irrelevant to single-device inference.
This module does not patch or fabricate any torch.distributed APIs.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import importlib
from importlib.metadata import version
from pathlib import Path
import sys

if __package__:
    from . import model_store
else:
    import model_store


AUDIOSR_COMPAT_VERSION = "0.0.7+sonora.4"


@contextmanager
def _source_path(path: Path):
    value = str(path)
    sys.path.insert(0, value)
    try:
        yield
    finally:
        sys.path.remove(value)


def _import(name: str, attribute: str | None = None) -> str:
    module = importlib.import_module(name)
    if attribute is not None:
        value = getattr(module, attribute)
        if not callable(value):
            raise TypeError(f"Inference entry point {name}.{attribute} is not callable.")
    return name if attribute is None else f"{name}.{attribute}"


def verify_engine_imports(cache: Path, engine: str) -> dict:
    """Check the same modules/classes used by adapters, offline and without weights.

    Source-based engines require their small registry-pinned source files to
    have been prepared. AudioSR is an installed distribution, so it can be
    checked before downloading its multi-gigabyte checkpoint.
    """
    item = model_store.registry()[engine]
    sources = [artifact for artifact in item["artifacts"] if artifact["kind"] == "source"]
    for artifact in sources:
        model_store.verify_artifact(model_store.artifact_path(cache, engine, artifact), artifact)
    package_version = None
    source = _source_path(cache / engine / "source") if sources else nullcontext()
    with model_store.offline(), source:
        if engine == "audiosr":
            package_version = version("audiosr")
            if package_version not in {"0.0.7", AUDIOSR_COMPAT_VERSION}:
                raise RuntimeError(f"AudioSR {package_version} is not the current audited inference build. Open AI engine setup and use Install / Repair to install {AUDIOSR_COMPAT_VERSION}.")
            imports = [
                _import("audiosr.pipeline", "super_resolution"),
                _import("audiosr.latent_diffusion.models.ddpm", "LatentDiffusion"),
                _import("audiosr.utils", "default_audioldm_config"),
                _import("audiosr.latent_encoder.autoencoder", "AutoencoderKL"),
                _import(f"{__package__}.audiosr_memory" if __package__ else "audiosr_memory", "ConditioningEncoderOnly"),
            ]
        elif engine == "apollo":
            imports = [_import("look2hear.models", "Apollo")]
        elif engine == "mpascnet":
            imports = [_import("env", "AttrDict"), _import("models.wapper", "MPASCNet")]
        elif engine == "universr":
            imports = [_import("universr", "UniverSR")]
        else:
            raise ValueError(f"Unsupported engine import check: {engine}")
    return {"passed": True, "engine": engine, "imports": imports,
            "source_files_verified": len(sources), "checkpoint_loaded": False,
            "audiosr_package_version": package_version,
            "audiosr_compat_version": package_version if package_version == AUDIOSR_COMPAT_VERSION else None,
            "physical_gpu_tested": False,
            "note": "Actual inference imports checked without loading checkpoint tensors. Device operators and complete inference are separate checks."}
