"""Handle the audited AudioSR 0.0.7 full-Nyquist lowpass sentinel.

Upstream estimates a cutoff from the input STFT. For an estimate below 1 kHz,
it substitutes 24 kHz at 48 kHz sampling, intending to give up additional
lowpass filtering. Designing a digital IIR at that Nyquist endpoint instead
raises ``0 < Wn < 1``. This module gives that sentinel its identity-filter
meaning; the diffusion model still processes the resulting conditioning.

Valid interior cutoffs use the original upstream function unchanged. Private
function-global bindings inject the one helper into the original pipeline
code without mutating the installed audiosr modules or copying their model
inference implementation.
"""
from __future__ import annotations

from functools import update_wrapper
from types import FunctionType, SimpleNamespace


POLICY = "audiosr-0.0.7-nyquist-conditioning-identity-v1"


def _bind(function, **replacements):
    if not isinstance(function, FunctionType):
        raise RuntimeError("Expected the audited AudioSR Python pipeline functions.")
    namespace = function.__globals__.copy()
    for name, replacement in replacements.items():
        if name not in namespace or name not in function.__code__.co_names:
            raise RuntimeError(f"AudioSR pipeline dependency changed: {name}")
        namespace[name] = replacement
    bound = FunctionType(function.__code__, namespace, function.__name__,
                         function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return update_wrapper(bound, function)


def make_pipeline(pipeline):
    """Return the original inference code with isolated, guarded conditioning.

    ``preprocessing`` is a mutable provenance record updated only after a
    helper call succeeds. The adapter retains it in its final worker result.
    """
    import numpy as np
    import torch

    original = pipeline.lowpass_filtering_prepare_inference
    if not isinstance(original, FunctionType):
        raise RuntimeError("Expected the audited AudioSR lowpass helper.")
    original_names = set(original.__code__.co_names)
    original_constants = original.__code__.co_consts
    if not {"_locate_cutoff_freq", "lowpass", "random", "choice"} <= original_names or not all(
            value in original_constants for value in (0.985, 1024, 24000, 1000)):
        raise RuntimeError("AudioSR lowpass helper differs from the audited Nyquist-sentinel structure.")
    locate_cutoff = original.__globals__.get("_locate_cutoff_freq")
    if not isinstance(locate_cutoff, FunctionType) or original.__globals__.get("np") is not np or original.__globals__.get("torch") is not torch:
        raise RuntimeError("AudioSR lowpass helper dependencies differ from the audited module.")
    make_batch_original = pipeline.make_batch_for_super_resolution
    super_resolution_original = pipeline.super_resolution
    if not isinstance(make_batch_original, FunctionType) or not isinstance(super_resolution_original, FunctionType):
        raise RuntimeError("Expected the audited AudioSR Python pipeline functions.")
    if make_batch_original.__globals__.get("lowpass_filtering_prepare_inference") is not original or super_resolution_original.__globals__.get("make_batch_for_super_resolution") is not make_batch_original:
        raise RuntimeError("AudioSR pipeline helper bindings differ from the audited module.")
    preprocessing = {
        "policy": POLICY,
        "stage": "waveform_lowpass_conditioning_before_diffusion",
        "normal_filter_calls": 0,
        "identity_conditioning_calls": 0,
        "identity_estimate_min_hz": None,
        "identity_estimate_max_hz": None,
        "identity_reason": "The official below-1000-Hz fallback requests the 24000-Hz Nyquist endpoint; additional lowpass is identity. Neural inference is retained.",
        "filter_choice_rng_preserved": True,
        "installed_modules_modified": False,
    }

    def prepare_conditioning(batch):
        waveform, stft = batch["waveform"], batch["stft"]
        if batch["sampling_rate"] != 48000:
            raise ValueError("AudioSR conditioning requires its audited 48000 Hz preprocessing rate.")
        if not isinstance(waveform, torch.Tensor) or waveform.ndim != 2 or waveform.shape[0] != 1 or waveform.shape[1] == 0:
            raise ValueError("AudioSR conditioning requires one nonempty waveform channel.")
        if waveform.device.type != "cpu" or waveform.dtype != torch.float32:
            raise ValueError("AudioSR conditioning requires the upstream CPU float32 waveform.")
        if not isinstance(stft, torch.Tensor) or stft.ndim != 2 or stft.shape[0] == 0 or stft.shape[1] != 1024:
            raise ValueError("AudioSR conditioning requires the audited 1024-bin STFT.")
        if stft.device.type != "cpu" or not stft.is_floating_point():
            raise ValueError("AudioSR conditioning requires the upstream CPU magnitude STFT.")
        if not torch.isfinite(waveform).all() or not torch.isfinite(stft).all():
            raise ValueError("AudioSR conditioning inputs must contain only finite values.")
        if (stft < 0).any():
            raise ValueError("AudioSR conditioning requires nonnegative STFT magnitudes.")
        cutoff_bin = locate_cutoff(stft, percentile=0.985)
        if not 0 <= cutoff_bin < 1024:
            raise ValueError("AudioSR estimated cutoff is outside the audited STFT bins.")
        cutoff_hz = (cutoff_bin / 1024) * 24000
        if cutoff_hz >= 1000:
            # Preserve the official filter family selection, DSP, and RNG state
            # exactly for every existing valid interior cutoff.
            result = original(batch)
            preprocessing["normal_filter_calls"] += 1
            return result

        # The official function draws one filter family before attempting its
        # invalid Nyquist design. Keep this draw so downstream random streams
        # have the same position as the intended no-additional-lowpass branch.
        np.random.choice(["butter", "cheby1", "ellip", "bessel"])
        result = {"waveform_lowpass": waveform.detach().clone()}
        preprocessing["identity_conditioning_calls"] += 1
        previous_min = preprocessing["identity_estimate_min_hz"]
        previous_max = preprocessing["identity_estimate_max_hz"]
        preprocessing["identity_estimate_min_hz"] = cutoff_hz if previous_min is None else min(previous_min, cutoff_hz)
        preprocessing["identity_estimate_max_hz"] = cutoff_hz if previous_max is None else max(previous_max, cutoff_hz)
        return result

    make_batch = _bind(make_batch_original,
                       lowpass_filtering_prepare_inference=prepare_conditioning)
    super_resolution = _bind(super_resolution_original,
                             make_batch_for_super_resolution=make_batch)
    return SimpleNamespace(super_resolution=super_resolution,
                           make_batch_for_super_resolution=make_batch,
                           lowpass_filtering_prepare_inference=prepare_conditioning,
                           preprocessing=preprocessing)
