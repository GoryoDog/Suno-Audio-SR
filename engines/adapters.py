"""Thin adapters for independently prepared official research implementations.

Third-party source/weights are downloaded with pinned hashes into a local cache,
not included in Sonora's distribution. Imports are deliberately lazy.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import soundfile as sf

try:
    from .audio_runtime import convert_rate
except ImportError:
    from audio_runtime import convert_rate


def configure_torch(device: str, threads: int, seed: int):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment; choose CPU or install matching PyTorch.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable; choose CPU.")
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("Unsupported device. AMD DirectML/ROCm acceleration is not validated by this release.")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return torch


@contextmanager
def source_path(path: Path):
    path_str = str(path)
    sys.path.insert(0, path_str)
    try:
        yield
    finally:
        sys.path.remove(path_str)


def load_tensor_checkpoint(torch, path: Path, *, config_metadata: bool = False):
    # The caller verifies the official SHA-256 before importing or loading it.
    # TorchVersion is metadata in some official serialized state dicts.
    from torch.torch_version import TorchVersion

    allowed = [TorchVersion]
    if config_metadata:
        # Apollo's pinned official file contains training configuration alongside
        # tensor weights. Explicitly permit those data containers, without
        # falling back to unrestricted pickle or dynamically trusting globals.
        from collections import defaultdict
        from typing import Any
        from omegaconf import DictConfig, ListConfig
        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.nodes import AnyNode

        allowed += [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode,
                    dict, list, int, defaultdict, Any]
    with torch.serialization.safe_globals(allowed):
        return torch.load(str(path), map_location="cpu", weights_only=True)


class MPASCNetAdapter:
    sample_rate = 44100
    mono = False
    defaults = (3.0, 0.5, 0.5)

    def __init__(self, folder: Path, device: str, _seed: int, _steps: int, _cutoff: float):
        import torch

        with source_path(folder / "source"):
            from env import AttrDict
            from models.wapper import MPASCNet

            self.config = AttrDict(json.loads((folder / "source/config.json").read_text()))
            self.model = MPASCNet(self.config).to(device).eval()
        checkpoint = load_tensor_checkpoint(torch, folder / "checkpoint/best")
        self.model.load_state_dict(checkpoint.get("generator", checkpoint), strict=True)
        self.device = device
        self.window = torch.hann_window(self.config.win_size, device=device)

    def __call__(self, audio: np.ndarray, _index: int) -> np.ndarray:
        import torch

        peak = float(np.max(np.abs(audio)))
        if peak < 1e-8:
            return audio.copy()
        # Match the official peak-normalization and STFT preprocessing exactly.
        value = torch.from_numpy(np.ascontiguousarray((audio / peak).T)).to(self.device)
        h = self.config
        with torch.inference_mode():
            spectrum = torch.stft(
                value, h.n_fft, hop_length=h.hop_size, win_length=h.win_size,
                window=self.window, center=True, pad_mode="reflect", return_complex=True,
            )
            magnitude = (spectrum.real.square() + spectrum.imag.square() + 1e-9).sqrt().pow(h.compress_factor)
            phase = torch.atan2(spectrum.imag + 1e-10, spectrum.real + 1e-5)
            restored_magnitude, restored_phase, _ = self.model(magnitude, phase)
            restored_spectrum = torch.polar(restored_magnitude.pow(1.0 / h.compress_factor), restored_phase)
            restored = torch.istft(
                restored_spectrum, h.n_fft, hop_length=h.hop_size, win_length=h.win_size,
                window=self.window, center=True, length=len(audio),
            )
        return restored.cpu().numpy().T * peak


class ApolloAdapter:
    sample_rate = 44100
    mono = False
    defaults = (3.0, 0.5, 0.5)

    def __init__(self, folder: Path, device: str, _seed: int, _steps: int, _cutoff: float):
        import torch

        with source_path(folder / "source"):
            from look2hear.models import Apollo

            self.model = Apollo(sr=44100, win=20, feature_dim=256, layer=6).to(device).eval()
        checkpoint = load_tensor_checkpoint(torch, folder / "checkpoint/pytorch_model.bin", config_metadata=True)
        self.model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
        self.device = device

    def __call__(self, audio: np.ndarray, _index: int) -> np.ndarray:
        import torch

        if np.max(np.abs(audio)) < 1e-8:
            return audio.copy()
        # The network treats channels independently. Serial channel inference
        # preserves that behavior while bounding peak memory on CPU machines.
        channels = []
        with torch.inference_mode():
            for channel in range(audio.shape[1]):
                value = torch.from_numpy(np.ascontiguousarray(audio[:, channel])).reshape(1, 1, -1).to(self.device)
                channels.append(self.model(value).reshape(-1).cpu().numpy())
        return np.column_stack(channels)


class AudioSRAdapter:
    sample_rate = 48000
    mono = True
    # 4.096 seconds retained + 0.512s context on both sides = fixed 5.12s input.
    defaults = (4.096, 1.024, 0.512)

    def __init__(self, folder: Path, device: str, seed: int, steps: int, cutoff: float):
        from importlib.metadata import version

        if version("audiosr") != "0.0.7":
            raise RuntimeError("AudioSR adapter is audited for audiosr==0.0.7; use its separate requirements file.")
        import torch
        import audiosr.pipeline as pipeline
        from audiosr.latent_diffusion.models.ddpm import LatentDiffusion
        from audiosr.utils import default_audioldm_config

        if not 2000 <= cutoff <= 16000:
            raise ValueError("AudioSR cutoff must be 2,000–16,000 Hz, matching the published training range.")
        config = default_audioldm_config("basic")
        config["model"]["params"]["device"] = device
        # Upstream build_model ignores ckpt_path and downloads anyway. Construct
        # the published architecture locally instead; network is blocked outside.
        self.model = LatentDiffusion(**config["model"]["params"])
        checkpoint = load_tensor_checkpoint(torch, folder / "checkpoint/pytorch_model.bin")
        state = checkpoint.get("state_dict", checkpoint)
        mismatch = self.model.load_state_dict(state, strict=False)
        if len(mismatch.missing_keys) > max(4, len(self.model.state_dict()) // 20):
            raise RuntimeError("AudioSR checkpoint does not match the installed 0.0.7 architecture.")
        self.model = self.model.to(device).eval()
        self.pipeline = pipeline
        self.steps = steps
        self.seed = seed
        self.cutoff = cutoff

    def __call__(self, audio: np.ndarray, index: int) -> np.ndarray:
        # Explicitly bandwidth-limit only this experimental candidate, never the
        # user's original. The Rust mixer retains original unprocessed bands.
        low_rate = int(round(2 * self.cutoff))
        low = convert_rate(audio, self.sample_rate, low_rate)
        limited = convert_rate(low, low_rate, self.sample_rate)[: len(audio)]
        mean = float(limited.mean())
        peak = float(np.max(np.abs(limited - mean)))
        if peak < 1e-8:
            return audio.copy()
        with tempfile.TemporaryDirectory(prefix="sonora-audiosr-") as directory:
            path = Path(directory) / "chunk.wav"
            sf.write(path, limited, self.sample_rate, subtype="FLOAT")
            output = self.pipeline.super_resolution(
                self.model, str(path), seed=self.seed + index,
                ddim_steps=self.steps, guidance_scale=3.5,
            )
        raw = np.asarray(output, dtype=np.float32).reshape(-1)
        if len(raw) < len(audio):
            raise RuntimeError("AudioSR returned a short chunk.")
        # Upstream normalizes each input to peak 0.5. Undo that operation so
        # consecutive quiet/loud chunks are not independently peak-normalized.
        return (raw[: len(audio)] * (2 * (peak + 1e-8)) + mean)[:, None]


class UniverSRAdapter:
    sample_rate = 48000
    mono = True
    defaults = (3.0, 0.5, 0.5)

    def __init__(self, folder: Path, device: str, seed: int, steps: int, cutoff: float):
        if cutoff not in {4000, 6000, 8000, 12000}:
            raise ValueError("UniverSR requires a cutoff of exactly 4,000, 6,000, 8,000 or 12,000 Hz.")
        with source_path(folder / "source"):
            from universr import UniverSR

            self.model = UniverSR.from_pretrained(str(folder / "checkpoint"), device=device)
        self.steps = steps
        self.seed = seed
        self.input_rate = int(2 * cutoff)

    def __call__(self, audio: np.ndarray, index: int) -> np.ndarray:
        if np.max(np.abs(audio)) < 1e-8:
            return audio.copy()
        original_length = len(audio)
        # Upstream iSTFT does not pass a requested length. A multiple of its
        # 512-sample hop guarantees no tail loss with custom chunk durations.
        padding = (-original_length) % 512
        if padding:
            audio = np.pad(audio, ((0, padding), (0, 0)), mode="reflect" if original_length > 1 else "edge")
        # The upstream tensor API interprets input_sr as the ACTUAL tensor rate.
        # Use a native-48k file so effective bandwidth and actual rate stay distinct.
        with tempfile.TemporaryDirectory(prefix="sonora-universr-") as directory:
            path = Path(directory) / "chunk.wav"
            sf.write(path, audio, self.sample_rate, subtype="FLOAT")
            result = self.model.enhance(
                str(path), input_sr=self.input_rate, ode_method="midpoint",
                ode_steps=self.steps, guidance_scale=1.5, seed=self.seed + index,
            )
        raw = result.detach().cpu().numpy().reshape(-1)
        if len(raw) != len(audio):
            raise RuntimeError(f"UniverSR changed duration: {len(audio)} -> {len(raw)} samples.")
        return raw[:original_length, None]


ADAPTERS = {
    "mpascnet": MPASCNetAdapter,
    "apollo": ApolloAdapter,
    "audiosr": AudioSRAdapter,
    "universr": UniverSRAdapter,
}
