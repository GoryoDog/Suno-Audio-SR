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
    from .devices import assert_model_device
    from .inference_contracts import validate_audiosr_steps, validate_sr_cutoff
except ImportError:
    from audio_runtime import convert_rate
    from devices import assert_model_device
    from inference_contracts import validate_audiosr_steps, validate_sr_cutoff


@contextmanager
def source_path(path: Path):
    path_str = str(path)
    sys.path.insert(0, path_str)
    try:
        yield
    finally:
        sys.path.remove(path_str)


def load_tensor_checkpoint(torch, path: Path, *, config_metadata: bool = False, mmap: bool = False):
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
        return torch.load(str(path), map_location="cpu", weights_only=True, mmap=mmap)


class MPASCNetAdapter:
    sample_rate = 44100
    mono = False
    defaults = (3.0, 0.5, 0.5)

    def __init__(self, folder: Path, device: str, _seed: int, _steps: int, _cutoff: float, *, fft_device: str | None = None):
        import torch

        with source_path(folder / "source"):
            from env import AttrDict
            from models.wapper import MPASCNet

            self.config = AttrDict(json.loads((folder / "source/config.json").read_text()))
            self.model = MPASCNet(self.config).to(device).eval()
        checkpoint = load_tensor_checkpoint(torch, folder / "checkpoint/best")
        self.model.load_state_dict(checkpoint.get("generator", checkpoint), strict=True)
        assert_model_device(self.model, device)
        self.device = device
        self.fft_device = fft_device or device
        self.window = torch.hann_window(self.config.win_size, device=self.fft_device)

    def __call__(self, audio: np.ndarray, _index: int) -> np.ndarray:
        import torch

        peak = float(np.max(np.abs(audio)))
        if peak < 1e-8:
            return audio.copy()
        # Match the official peak-normalization and STFT preprocessing exactly.
        value = torch.from_numpy(np.ascontiguousarray((audio / peak).T)).to(self.fft_device)
        h = self.config
        with torch.inference_mode():
            spectrum = torch.stft(
                value, h.n_fft, hop_length=h.hop_size, win_length=h.win_size,
                window=self.window, center=True, pad_mode="reflect", return_complex=True,
            )
            magnitude = (spectrum.real.square() + spectrum.imag.square() + 1e-9).sqrt().pow(h.compress_factor)
            phase = torch.atan2(spectrum.imag + 1e-10, spectrum.real + 1e-5)
            restored_magnitude, restored_phase, _ = self.model(magnitude.to(self.device), phase.to(self.device))
            restored_magnitude = restored_magnitude.to(self.fft_device)
            restored_phase = restored_phase.to(self.fft_device)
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

    def __init__(self, folder: Path, device: str, _seed: int, _steps: int, _cutoff: float, *, fft_device: str | None = None):
        import torch

        with source_path(folder / "source"):
            from look2hear.models import Apollo

            self.model = Apollo(sr=44100, win=20, feature_dim=256, layer=6).to(device).eval()
        checkpoint = load_tensor_checkpoint(torch, folder / "checkpoint/pytorch_model.bin", config_metadata=True)
        self.model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
        assert_model_device(self.model, device)
        self.device = device
        self.fft_device = fft_device or device

    def _hybrid_forward(self, value):
        """Keep learned layers on GPU while explicitly moving only FFT data.

        This follows the pinned Apollo forward equations. Upstream's spectral
        split has no learned parameters, so it can run on the FFT device as is.
        """
        import torch

        model = self.model
        batch, channels, length = value.shape
        spectra, powers = model.spec_band_split(value.to(self.fft_device))
        features = []
        for index, spectrum in enumerate(spectra):
            components = torch.cat((spectrum.real, spectrum.imag, torch.log(powers[:, index].unsqueeze(1))), dim=1)
            features.append(model.BN[index](components.to(self.device)))
        features = model.net(torch.stack(features, dim=1))
        restored = []
        for index, width in enumerate(model.band_width):
            components = model.output[index](features[:, index]).view(batch * channels, 2, width, -1).to(self.fft_device)
            restored.append(torch.complex(components[:, 0], components[:, 1]))
        spectrum = torch.cat(restored, dim=1)
        return torch.istft(spectrum, n_fft=model.win, hop_length=model.stride,
                           window=torch.hann_window(model.win, device=self.fft_device), length=length).view(batch, channels, -1)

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
                output = self.model(value) if self.fft_device == self.device else self._hybrid_forward(value)
                channels.append(output.reshape(-1).cpu().numpy())
        return np.column_stack(channels)


class AudioSRAdapter:
    sample_rate = 48000
    mono = True
    # 4.096 seconds retained + 0.512s context on both sides = fixed 5.12s input.
    defaults = (4.096, 1.024, 0.512)

    def __init__(self, folder: Path, device: str, seed: int, steps: int, cutoff: float, *, fft_device: str | None = None):
        validate_audiosr_steps(steps)
        validate_sr_cutoff("audiosr", cutoff)
        from importlib.metadata import version

        installed_version = version("audiosr")
        if installed_version not in {"0.0.7", "0.0.7+sonora.4"}:
            raise RuntimeError("AudioSR requires audited version 0.0.7 or Sonora compatibility build 0.0.7+sonora.4. Use AI engine setup > Install / Repair to update the managed environment.")
        import torch
        import audiosr.pipeline as pipeline
        from audiosr.latent_diffusion.models.ddpm import LatentDiffusion
        from audiosr.utils import default_audioldm_config
        if __package__:
            from .audiosr_memory import bind_conditioning_scale
            from .audiosr_preprocessing import make_pipeline
        else:
            from audiosr_memory import bind_conditioning_scale
            from audiosr_preprocessing import make_pipeline

        guarded_pipeline = make_pipeline(pipeline)
        config = default_audioldm_config("basic")
        config["model"]["params"]["device"] = device
        compatibility_build = installed_version == "0.0.7+sonora.4"
        if compatibility_build:
            # Official 0.0.7 pipeline.super_resolution -> generate_batch does
            # not enter ema_scope (ddpm.py:1491 is commented out). Preserve
            # model.* exactly, and omit only the unused EMA snapshot container.
            # Do NOT replace the active model weights with model_ema values.
            config["model"]["params"]["use_ema"] = False
            conditioning = config["model"]["params"]["cond_stage_config"]
            if list(conditioning) != ["concat_lowpass_cond"]:
                raise RuntimeError("AudioSR conditioning configuration differs from the audited basic model.")
            encoder_config = conditioning["concat_lowpass_cond"]["params"]["first_stage_config"]
            if encoder_config["target"] != "audiosr.latent_encoder.autoencoder.AutoencoderKL":
                raise RuntimeError("Unexpected AudioSR conditioning VAE architecture.")
            # VAEFeatureExtract only calls encode. Retain exactly that upstream
            # Encoder + quant_conv, without constructing an unused 1.2 GiB
            # decoder/vocoder copy. Module path works as a package or CLI file.
            module = f"{__package__}.audiosr_memory" if __package__ else "audiosr_memory"
            encoder_config["target"] = f"{module}.ConditioningEncoderOnly"
        # Upstream build_model ignores ckpt_path and downloads anyway. Construct
        # the published architecture locally instead; network is blocked outside.
        self.model = LatentDiffusion(**config["model"]["params"])
        # The official checkpoint is >6 GB. Memory mapping and assigning the
        # state tensors avoid a second resident copy of all checkpoint weights.
        checkpoint = load_tensor_checkpoint(torch, folder / "checkpoint/pytorch_model.bin", mmap=True)
        state = checkpoint.get("state_dict", checkpoint)
        mismatch = self.model.load_state_dict(state, strict=False, assign=True)
        unused_prefixes = ("clap.", "model_ema.", "cond_stage_models.0.vae.decoder.",
                           "cond_stage_models.0.vae.vocoder.", "cond_stage_models.0.vae.post_quant_conv.") if compatibility_build else ()
        unexpected = [key for key in mismatch.unexpected_keys if not key.startswith(unused_prefixes)]
        if unexpected:
            raise RuntimeError(f"AudioSR contains unexpected active checkpoint keys: {unexpected[:5]}")
        if mismatch.missing_keys:
            raise RuntimeError(f"AudioSR checkpoint is missing required model state: {mismatch.missing_keys[:5]}")
        self.model = self.model.to(device).eval()
        # assign=True replaces the registered scale buffer. Upstream's wrapper
        # holds an unregistered reference to that buffer for conditioning, so
        # it must be rebound after both loading and final device placement.
        latent_scale = bind_conditioning_scale(self.model)
        del state, checkpoint
        assert_model_device(self.model, device)
        self.pipeline = guarded_pipeline
        self.steps = steps
        self.seed = seed
        self.cutoff = cutoff
        self.provenance = {"package_version": installed_version, "checkpoint_mmap": True,
                           "checkpoint_assign": True,
                           "unused_clap_keys": sum(key.startswith("clap.") for key in mismatch.unexpected_keys),
                           "unused_ema_keys": sum(key.startswith("model_ema.") for key in mismatch.unexpected_keys),
                           "unused_conditioning_synthesis_keys": sum(key.startswith("cond_stage_models.0.vae.") for key in mismatch.unexpected_keys),
                           "conditioning_encoder": "Official Encoder class and inherited AutoencoderKL.encode; original encoder/quant_conv checkpoint tensors.",
                           "diffusion_weights": "Original checkpoint model.*; no EMA substitution.",
                           "latent_scale_factor": latent_scale,
                           "conditioning_scale_factor": float(self.model.model.scale_factor.detach().cpu()),
                           "conditioning_scale_shared_reference": self.model.model.scale_factor is self.model.scale_factor,
                           "lowpass_preprocessing": self.pipeline.preprocessing,
                           "output_level_policy": "Upstream normalizes both input and generated output to peak 0.5; adapter restores input peak scale and DC, not the original waveform's exact gain envelope.",
                           "missing_keys": mismatch.missing_keys}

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
        # Upstream normalizes both its input and generated output to peak 0.5.
        # Restore the input chunk's peak scale and DC. Output normalization
        # means this is not an exact inverse or a guarantee of local dynamics.
        return (raw[: len(audio)] * (2 * (peak + 1e-8)) + mean)[:, None]


class UniverSRAdapter:
    sample_rate = 48000
    mono = True
    defaults = (3.0, 0.5, 0.5)

    def __init__(self, folder: Path, device: str, seed: int, steps: int, cutoff: float, *, fft_device: str | None = None):
        validate_sr_cutoff("universr", cutoff)
        with source_path(folder / "source"):
            from universr import UniverSR

            transform_device = fft_device or device

            class LocalUniverSR(UniverSR):
                # A 48 kHz tensor's actual rate must not be confused with the
                # effective input bandwidth. This also avoids TorchCodec/FFmpeg
                # dependencies introduced by torchaudio.load in PyTorch 2.9.
                def _load_audio(self, audio, input_sr=None):
                    import torch
                    if not isinstance(audio, torch.Tensor):
                        raise TypeError("Sonora's UniverSR loader accepts native 48 kHz tensors only.")
                    return audio.float(), 48000

                def _preprocess(self, waveform):
                    return super()._preprocess(waveform.to(transform_device)).to(device)

                def _postprocess(self, spectrum):
                    return super()._postprocess(spectrum.to(transform_device))

            self.model = LocalUniverSR.from_pretrained(str(folder / "checkpoint"), device=device)
            self.model.transform.to(transform_device)
            assert_model_device(self.model.model, device)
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
        import torch
        value = torch.from_numpy(np.ascontiguousarray(audio.T))
        result = self.model.enhance(
            value, input_sr=self.input_rate, ode_method="midpoint",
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
