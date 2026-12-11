"""Pinned optional model cache. Preparation is the only network-enabled action."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import socket
import tempfile
from typing import Callable
import urllib.request


LOCK_PATH = Path(__file__).with_name("models.lock.json")


def registry() -> dict:
    data = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported model manifest schema.")
    for name, item in data["engines"].items():
        if not name.isalnum():
            raise ValueError("Invalid engine ID in model manifest.")
        for artifact in item["artifacts"]:
            parts = PurePosixPath(artifact["path"])
            if parts.is_absolute() or ".." in parts.parts or "\\" in str(parts):
                raise ValueError("Unsafe artifact path in model manifest.")
            if not artifact["url"].startswith("https://"):
                raise ValueError("Model URLs must use HTTPS.")
            if len(artifact["sha256"]) != 64 or any(
                c not in "0123456789abcdef" for c in artifact["sha256"]
            ):
                raise ValueError("Model manifest requires a real SHA-256 digest.")
            if artifact["bytes"] < 0 or (artifact.get("kind") == "weights" and artifact["bytes"] == 0):
                raise ValueError("Model manifest requires a nonnegative file size and nonempty weights.")
    return data["engines"]


def default_cache() -> Path:
    if os.environ.get("SONORA_MODEL_DIR"):
        return Path(os.environ["SONORA_MODEL_DIR"]).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "sonora-restore" / "models"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def artifact_path(cache: Path, engine: str, artifact: dict) -> Path:
    root = (cache / engine).resolve()
    path = root / artifact["path"]
    if not path.resolve().is_relative_to(root):
        raise ValueError("Artifact path escapes the model cache.")
    return path


def verify_artifact(path: Path, artifact: dict) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing model file: {path}. Run the explicit prepare command first.")
    if path.stat().st_size != artifact["bytes"] or digest(path) != artifact["sha256"]:
        raise ValueError(f"Checksum mismatch for {path}; remove it and run prepare again.")


def verify_engine(cache: Path, engine: str) -> dict:
    item = registry()[engine]
    for artifact in item["artifacts"]:
        verify_artifact(artifact_path(cache, engine, artifact), artifact)
    return item


def prepare(cache: Path, engine: str, emit: Callable[..., None]) -> None:
    item = registry()[engine]
    artifacts = item["artifacts"]
    total = sum(a["bytes"] for a in artifacts)
    completed = 0
    emit(
        "progress",
        value=0.0,
        message=(
            f"Preparing {item['name']}: code {item['code_license']}; "
            f"weights {item['weights_license']}. {total / 1e6:.1f} MB total."
        ),
    )
    for artifact in artifacts:
        path = artifact_path(cache, engine, artifact)
        if path.exists():
            verify_artifact(path, artifact)
            completed += artifact["bytes"]
            emit("progress", value=completed / total, message=f"Verified {artifact['path']}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".download-", dir=path.parent)
        temp_path = Path(temporary)
        try:
            request = urllib.request.Request(artifact["url"], headers={"User-Agent": "SonoraRestore/0.1"})
            with os.fdopen(descriptor, "wb") as handle, urllib.request.urlopen(request, timeout=60) as response:
                received = 0
                last_report = 0
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    received += len(block)
                    if received > artifact["bytes"]:
                        raise ValueError("Downloaded file exceeds the pinned size.")
                    handle.write(block)
                    if received - last_report >= 16 * 1024 * 1024:
                        emit("progress", value=(completed + received) / total, message=f"Downloading {artifact['path']}")
                        last_report = received
            verify_artifact(temp_path, artifact)
            # Concurrent prepares cannot overwrite a valid file.
            try:
                os.link(temp_path, path)
            except FileExistsError:
                verify_artifact(path, artifact)
            completed += artifact["bytes"]
            emit("progress", value=completed / total, message=f"Verified {artifact['path']}")
        finally:
            temp_path.unlink(missing_ok=True)
    emit("result", engine=engine, model_dir=str(cache / engine), prepared=True)


def doctor(cache: Path, engine: str) -> dict:
    item = registry()[engine]
    deps = ["numpy", "scipy", "soundfile", "torch"]
    if engine == "mpascnet":
        deps += ["rotary_embedding_torch"]
    elif engine == "apollo":
        deps += ["huggingface_hub", "omegaconf"]
    elif engine == "audiosr":
        deps += ["audiosr", "torchaudio"]
    elif engine == "universr":
        deps += ["torchaudio", "torchvision", "timm", "einops", "yaml", "torchdiffeq", "huggingface_hub"]
    available = {name: importlib.util.find_spec(name) is not None for name in deps}
    missing = [a["path"] for a in item["artifacts"] if not artifact_path(cache, engine, a).is_file()]
    return {
        "engine": engine,
        "dependencies": available,
        "missing_artifacts": missing,
        "files_present": not missing,
        "dependencies_present": all(available.values()),
        "engine_import_verified": False,
        "import_checks": None,
        "verified": False,
        "note": "Presence check only; infer verifies every checksum and loads the model.",
    }


@contextlib.contextmanager
def offline():
    """Block model imports/loaders from making network connections during infer."""
    names = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
    previous = {name: os.environ.get(name) for name in names}
    for name in names:
        os.environ[name] = "1"
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_create_connection = socket.create_connection

    def blocked(*_args, **_kwargs):
        raise RuntimeError("Network access is disabled during inference. Prepare models explicitly first.")

    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.create_connection = blocked
    try:
        yield
    finally:
        socket.socket.connect = original_connect
        socket.socket.connect_ex = original_connect_ex
        socket.create_connection = original_create_connection
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
