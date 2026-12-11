#!/usr/bin/env python3
"""Opt-in official-checkpoint comparison of AudioSR's conditioning encoders.

This CPU-only test constructs one original VAE and the inference-only encoder,
loads the original tensors strictly, and compares deterministic posterior
statistics. It does not run a diffusion model or make an audio-quality claim.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report already exists")
    if not 1 <= args.threads <= 64:
        parser.error("threads must be between 1 and 64")
    import torch
    from engines.model_store import offline, verify_engine
    from engines.adapters import load_tensor_checkpoint
    from test_fullband_engines import emit, interpreter_information

    item = verify_engine(args.model_dir, "audiosr")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    started = time.monotonic()
    with offline():
        from audiosr.utils import default_audioldm_config
        from audiosr.latent_encoder.autoencoder import AutoencoderKL
        from engines.audiosr_memory import ConditioningEncoderOnly

        params = default_audioldm_config("basic")["model"]["params"]["cond_stage_config"]["concat_lowpass_cond"]["params"]["first_stage_config"]["params"]
        emit("progress", message="Constructing the original conditional VAE alone and the encode-only module")
        original = AutoencoderKL(**params).eval()
        reduced = ConditioningEncoderOnly(**params).eval()
        checkpoint = load_tensor_checkpoint(torch, args.model_dir / "audiosr/checkpoint/pytorch_model.bin", mmap=True)
        prefix = "cond_stage_models.0.vae."
        state = {key[len(prefix):]: value for key, value in checkpoint["state_dict"].items() if key.startswith(prefix)}
        original.load_state_dict(state, strict=True, assign=True)
        active = {key: value for key, value in state.items() if key.startswith(("encoder.", "quant_conv."))}
        reduced.load_state_dict(active, strict=True, assign=True)
        if reduced.encode.__func__ is not AutoencoderKL.encode:
            raise RuntimeError("The reduced module no longer inherits the official encode method")
        fixture = torch.randn((1, 1, 32, 256), generator=torch.Generator().manual_seed(4731))
        with torch.inference_mode():
            original_posterior, reduced_posterior = original.encode(fixture), reduced.encode(fixture)
            mean_error = float((original_posterior.mean - reduced_posterior.mean).abs().max())
            logvar_error = float((original_posterior.logvar - reduced_posterior.logvar).abs().max())
            if not torch.equal(original_posterior.mean, reduced_posterior.mean) or not torch.equal(original_posterior.logvar, reduced_posterior.logvar):
                raise RuntimeError(f"Conditional posterior changed: mean error {mean_error}, logvar error {logvar_error}")
    peak_rss = None
    if sys.platform == "linux":
        import resource
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    report = {
        "schema_version": 1, "status": "passed", "utc_time": datetime.now(timezone.utc).isoformat(),
        "purpose": "Official-checkpoint conditional VAE encode equivalence after omitting unused synthesis modules; no music quality claim",
        "private_audio_used": False, "model_revision": item["model_revision"],
        "weights_sha256": [entry["sha256"] for entry in item["artifacts"] if entry["kind"] == "weights"],
        "environment": {"platform": platform.system(), "engine_interpreter": interpreter_information(Path(sys.executable)), "device": "cpu"},
        "source_method": "audiosr0.0.7 AutoencoderKL.encode inherited unchanged",
        "fixture": {"kind": "seeded synthetic mel-like tensor", "seed": 4731, "shape": [1, 1, 32, 256]},
        "strict_full_conditional_state_keys": len(state), "strict_active_state_keys": len(active),
        "checks": {"inherited_same_function_object": True, "posterior_mean_bit_exact": True,
                   "posterior_logvar_bit_exact": True, "posterior_mean_max_absolute_error": mean_error,
                   "posterior_logvar_max_absolute_error": logvar_error},
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "process_peak_rss_mib_linux_getrusage": peak_rss,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write("\n")
    emit("result", status="passed", posterior_mean_bit_exact=True, posterior_logvar_bit_exact=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
