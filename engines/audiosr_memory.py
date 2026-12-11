"""AudioSR conditioning encoder with unused synthesis modules left unbuilt.

The official VAEFeatureExtract (AudioSR 0.0.7, modules.py:120-152) calls only
``vae.encode``. We inherit that exact upstream method and use its exact Encoder
class, parameter names and quantization convolution. The main synthesis VAE is
not replaced. Import this module only while loading the optional AudioSR model.
"""
from __future__ import annotations

import torch
from audiosr.latent_encoder.autoencoder import AutoencoderKL
from audiosr.latent_diffusion.modules.diffusionmodules.model import Encoder


def bind_conditioning_scale(model) -> float:
    """Restore AudioSR's non-buffer reference after loading and placement.

    Upstream LatentDiffusion registers ``scale_factor`` and passes the same
    tensor to DiffusionWrapper as an ordinary attribute. Its normal copying
    load updates both references in place. ``load_state_dict(assign=True)``
    replaces the registered tensor, leaving the wrapper at its initial 1.0.
    Module.to() can also replace a buffer, so call this after device placement.
    The wrapper uses this factor on every conditional and unconditional UNet
    input; matching only the checkpoint's registered keys cannot detect this.
    """
    scale = model._buffers.get("scale_factor")
    if not isinstance(scale, torch.Tensor) or scale.ndim != 0 or not scale.is_floating_point():
        raise RuntimeError("AudioSR requires a scalar floating-point latent scale buffer.")
    if not bool(torch.isfinite(scale)) or not bool(scale > 0):
        raise RuntimeError("AudioSR latent scale must be finite and positive.")
    parameter = next(model.model.diffusion_model.parameters())
    if scale.device != parameter.device or scale.dtype != parameter.dtype:
        raise RuntimeError("AudioSR latent scale must match the UNet's device and dtype.")
    model.model.scale_factor = scale
    return float(scale.detach().cpu())


class ConditioningEncoderOnly(AutoencoderKL):
    def __init__(self, ddconfig, embed_dim, image_key="fbank", sampling_rate=48000, subband=1, **unused):
        # Calling AutoencoderKL.__init__ would first allocate the decoder and
        # vocoder that this conditioning-only wrapper never executes.
        torch.nn.Module.__init__(self)
        if not ddconfig.get("double_z") or int(subband) != 1:
            raise ValueError("Only the audited AudioSR basic encoder configuration is supported.")
        if unused.get("ckpt_path") or unused.get("reload_from_ckpt"):
            raise ValueError("Conditioning weights must come from the verified main checkpoint.")
        self.encoder = Encoder(**ddconfig)
        self.quant_conv = torch.nn.Conv2d(2 * ddconfig["z_channels"], 2 * embed_dim, 1)
        self.embed_dim = embed_dim
        self.image_key = image_key
        self.sampling_rate = sampling_rate
        self.subband = int(subband)
        # AutoencoderKL.encode is inherited unchanged. Its only learned reads
        # are self.encoder and self.quant_conv; both are loaded strictly.

    def decode(self, _value):
        raise RuntimeError("The audited AudioSR conditioning VAE is encode-only; synthesis uses the unchanged main VAE.")

    def decode_to_waveform(self, _value):
        raise RuntimeError("The conditioning VAE does not synthesize waveforms.")
