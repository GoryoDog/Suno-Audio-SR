"""Explicit device selection and real operator checks; no implicit CPU inference.

HIP intentionally uses PyTorch's ``cuda`` API. Public reports always distinguish
AMD ROCm from NVIDIA CUDA. Importing this module does not import PyTorch.
"""
from __future__ import annotations

import os
import platform
from typing import Any

BACKENDS = ("auto", "cpu", "rocm", "cuda", "mps")


def resolve_device(torch, requested: str) -> dict[str, Any]:
    if requested not in BACKENDS:
        raise ValueError(f"Unknown backend: {requested}")
    hip = getattr(torch.version, "hip", None)
    cuda = getattr(torch.version, "cuda", None)
    cuda_available = bool(torch.cuda.is_available())
    mps = getattr(torch.backends, "mps", None)
    mps_available = bool(mps and mps.is_available())
    available = "rocm" if cuda_available and hip else "cuda" if cuda_available and cuda else "mps" if mps_available else "cpu"
    actual = available if requested == "auto" else requested
    if actual == "rocm" and not (cuda_available and hip):
        raise RuntimeError("ROCm was requested, but this environment has no usable HIP GPU. Install the Radeon profile and a supported AMD driver, or explicitly choose CPU. No CPU inference was started.")
    if actual == "cuda" and not (cuda_available and cuda and not hip):
        raise RuntimeError("NVIDIA CUDA was requested, but no usable NVIDIA CUDA runtime is present. A HIP build must be selected as ROCm. No CPU inference was started.")
    if actual == "mps" and not mps_available:
        raise RuntimeError("Apple MPS was requested but is unavailable. Explicitly choose CPU to continue.")
    if actual == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK=1 would silently move unsupported operations to CPU. Disable that override before selecting MPS.")
    internal = "cuda:0" if actual in ("rocm", "cuda") else actual
    gpu_name = None
    gpu_arch = None
    if actual in ("rocm", "cuda"):
        gpu_name = torch.cuda.get_device_name(0)
        properties = torch.cuda.get_device_properties(0)
        gpu_arch = getattr(properties, "gcnArchName", None) if hip else f"sm_{properties.major}{properties.minor}"
    elif actual == "mps":
        gpu_name = "Apple Metal GPU (MPS)"
        gpu_arch = platform.machine()
    return {
        "requested_device": requested, "actual_device": actual, "backend": actual,
        "device": "cuda" if actual in ("rocm", "cuda") else actual,
        "torch_device": internal, "torch_version": str(torch.__version__),
        "torch_cuda_version": cuda, "torch_hip_version": hip,
        "torch_hip": hip, "gpu_name": gpu_name, "gpu_arch": gpu_arch,
        "cpu_fallback": requested == "auto" and actual == "cpu",
        "fallback_reason": "No usable GPU runtime was found; auto selected CPU explicitly." if requested == "auto" and actual == "cpu" else None,
    }


def _check_tensor(torch, value, device: str, name: str) -> None:
    if value.device.type != device.split(":")[0]:
        raise RuntimeError(f"{name} executed on {value.device}, expected {device}.")
    if not bool(torch.isfinite(value).all().item()):
        raise RuntimeError(f"{name} produced a non-finite result.")


def _sync(torch, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elif device == "mps":
        torch.mps.synchronize()


def _neural_probe(torch, device: str, engine: str) -> dict:
    """Check operations used by these networks, beyond device enumeration."""
    f = torch.nn.functional
    with torch.inference_mode():
        a = torch.arange(16, dtype=torch.float32, device=device).reshape(4, 4)
        product = a @ torch.eye(4, device=device)
        _check_tensor(torch, product, device, "matrix multiplication")
        if not torch.equal(product, a):
            raise RuntimeError("GPU matrix multiplication failed its numeric check.")
        x = torch.linspace(-1, 1, 128, device=device).reshape(1, 4, 32)
        convolution = f.conv1d(x, torch.ones((4, 1, 3), device=device), padding=1, groups=4)
        normalized = f.group_norm(convolution, 2)
        _check_tensor(torch, f.silu(normalized), device, "convolution / normalization")
        image = x.reshape(1, 4, 4, 8)
        _check_tensor(torch, f.conv2d(image, torch.ones((4, 4, 3, 3), device=device), padding=1), device, "2D convolution")
        operations = ["matmul", "conv1d", "group_norm", "silu", "conv2d"]
        q = torch.linspace(-1, 1, 64, device=device).reshape(1, 2, 4, 8)
        attention = f.scaled_dot_product_attention(q, q, q, dropout_p=0.0)
        _check_tensor(torch, attention, device, "scaled dot product attention")
        operations.append("scaled_dot_product_attention")
        if engine == "mpascnet":
            recurrent = torch.nn.GRU(4, 8, batch_first=True).to(device).eval()
            output, _ = recurrent(x.transpose(1, 2).contiguous())
            _check_tensor(torch, output, device, "GRU")
            operations.append("gru")
        if engine == "universr":
            generator = torch.Generator(device=device).manual_seed(42)
            _check_tensor(torch, torch.randn((1, 2, 8, 8), generator=generator, device=device), device, "seeded sampling generator")
            operations.append("device_generator")
        _sync(torch, device)
    return {"passed": True, "device": device, "operations": operations}


def _fft_probe(torch, device: str) -> dict:
    errors = []
    with torch.inference_mode():
        for size in (882, 1024, 2048):
            value = torch.sin(torch.arange(size * 4, device=device, dtype=torch.float32) * 0.07).unsqueeze(0)
            window = torch.hann_window(size, device=device)
            spectrum = torch.stft(value, size, hop_length=size // 2, window=window, return_complex=True)
            # The adapters use polar/complex/view_as_real as well as FFT itself.
            spectrum = torch.polar(spectrum.abs(), spectrum.angle())
            restored = torch.istft(spectrum, size, hop_length=size // 2, window=window, length=value.shape[-1])
            _check_tensor(torch, restored, device, "complex STFT / iSTFT")
            error = float((restored - value).abs().max().item())
            if error > 3e-5:
                raise RuntimeError(f"STFT roundtrip error {error:g} exceeds tolerance.")
            errors.append(error)
        _sync(torch, device)
    return {"passed": True, "device": device, "fft_sizes": [882, 1024, 2048], "roundtrip_max_error": max(errors)}


def probe_device(torch, info: dict, engine: str, fft_preference: str = "auto") -> dict:
    if fft_preference not in ("auto", "cpu", "device"):
        raise ValueError("FFT device must be auto, cpu or device.")
    device = info["torch_device"]
    neural = _neural_probe(torch, device, engine)
    # AudioSR computes mel/STFT preprocessing and waveform postprocessing on
    # CPU. Its conditional VAE, diffusion model and vocoder use the neural device.
    fft_device = "cpu" if fft_preference == "cpu" or engine == "audiosr" else device
    reason = "AudioSR uses CPU mel/STFT preprocessing and waveform postprocessing; all neural modules use the selected device." if engine == "audiosr" else None
    try:
        fft = _fft_probe(torch, fft_device)
    except (RuntimeError, NotImplementedError) as error:
        if fft_preference != "auto" or fft_device == "cpu":
            raise RuntimeError(f"FFT probe failed on {fft_device}: {error}") from error
        # This is a disclosed transform-only path. Neural computation never
        # falls back, and adapters explicitly transfer spectral tensors.
        fft = _fft_probe(torch, "cpu")
        reason = f"GPU complex FFT failed; only STFT/iSTFT will run on CPU: {error}"
        fft_device = "cpu"
    info.update({"fft_device": fft_device, "fft_fallback_reason": reason})
    info["kernel_probe"] = {"passed": True, "neural": neural, "fft": fft, "physical_gpu_tested": info["actual_device"] != "cpu"}
    return info


def configure_device(requested: str, threads: int, seed: int, engine: str, *, fft_preference: str = "auto") -> tuple[Any, dict]:
    # Do not enable PyTorch's implicit operation-level MPS fallback.
    import torch

    torch.set_num_threads(threads)
    info = resolve_device(torch, requested)
    info = probe_device(torch, info, engine, fft_preference)
    torch.manual_seed(seed)
    if info["actual_device"] in ("rocm", "cuda"):
        torch.cuda.manual_seed_all(seed)
    return torch, info


def assert_model_device(model, device: str) -> None:
    """Check neural parameters and registered buffers, including GPU index.

    Separately placed CPU FFT transforms are checked by their own probe; callers
    pass the neural module here. Unregistered tensor aliases require their own
    model-specific validation, such as AudioSR's conditioning scale binding.
    """
    import torch

    expected = torch.device(device)
    parameters = list(model.named_parameters())
    if not parameters:
        raise RuntimeError("Cannot verify device placement for a model with no parameters.")
    state = [("parameter", name, value) for name, value in parameters]
    state += [("buffer", name, value) for name, value in model.named_buffers()]
    wrong = [
        f"{kind} {name} on {value.device}"
        for kind, name, value in state
        if value.device.type != expected.type
        or (expected.type == "cuda" and expected.index is not None
            and value.device.index != expected.index)
    ]
    if wrong:
        raise RuntimeError(f"Model state has {wrong[:8]}, expected {device}; CPU fallback is prohibited.")
