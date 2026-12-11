#!/usr/bin/env python3
"""Compare real AudioSR sampling after assign-load with an independent copy-load.

Only a public synthetic fixture is accepted. Each variant runs in a fresh
process, uses the same seed/first-batch state and all 50 DDIM steps, and loads
all active official checkpoint tensors. This is a loading-semantics regression,
not a perceptual-quality benchmark or physical-GPU test.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def emit(event: str, **values) -> None:
    print(json.dumps({"event": event, **values}, allow_nan=False), flush=True)


def copy_reference_model(folder: Path):
    """Same active network, with upstream's ordinary in-place copying load.

    The production binding helper is deliberately never called. As in the
    audited inference adapter, unused CLAP/EMA/conditioning-synthesis modules
    are not constructed; the active Encoder/UNet/VAE/vocoder remain upstream.
    CPU placement is unchanged, so copying must preserve the constructor's
    original scalar object, as the upstream CPU build_model path does.
    """
    import torch
    from audiosr.latent_diffusion.models.ddpm import LatentDiffusion
    from audiosr.utils import default_audioldm_config
    from engines.adapters import load_tensor_checkpoint

    config = default_audioldm_config("basic")["model"]["params"]
    config["device"] = "cpu"
    config["use_ema"] = False
    condition = config["cond_stage_config"]["concat_lowpass_cond"]["params"]["first_stage_config"]
    if condition["target"] != "audiosr.latent_encoder.autoencoder.AutoencoderKL":
        raise RuntimeError("Unexpected conditioning architecture")
    condition["target"] = "engines.audiosr_memory.ConditioningEncoderOnly"
    model = LatentDiffusion(**config)
    initial_scalar = model.scale_factor
    if model.model.scale_factor is not initial_scalar or float(initial_scalar) != 1.0:
        raise RuntimeError("Unexpected upstream scale-factor initialization")
    checkpoint = load_tensor_checkpoint(torch, folder / "checkpoint/pytorch_model.bin", mmap=True)
    mismatch = model.load_state_dict(checkpoint["state_dict"], strict=False, assign=False)
    unused = ("clap.", "model_ema.", "cond_stage_models.0.vae.decoder.",
              "cond_stage_models.0.vae.vocoder.", "cond_stage_models.0.vae.post_quant_conv.")
    if mismatch.missing_keys or any(not key.startswith(unused) for key in mismatch.unexpected_keys):
        raise RuntimeError("Copy-load reference did not match every active checkpoint key")
    if model.scale_factor is not initial_scalar or model.model.scale_factor is not initial_scalar:
        raise RuntimeError("Copy-load failed to retain the upstream shared scalar object")
    del checkpoint
    return model.to("cpu").eval()


def run_variant(args) -> int:
    import numpy as np
    import torch
    import audiosr.pipeline as pipeline
    from engines import model_store
    from engines.adapters import AudioSRAdapter
    from engines.audio_runtime import process_chunks
    from engines.devices import configure_device
    from scripts.test_fullband_engines import synthetic_fixture
    from engines.candidate_diagnostics import analyze_candidate

    # Never infer from stale, unverified checkpoint bytes.
    model_store.verify_engine(args.model_dir, "audiosr")
    started = time.monotonic()
    with model_store.offline(), contextlib.redirect_stdout(sys.stderr):
        _, device = configure_device("cpu", args.threads, 42, "audiosr", fft_preference="cpu")
        if args.variant == "copy-reference":
            # Construct the adapter's signal path without invoking its model
            # loader/binding fix; this variant independently copies all weights.
            adapter = AudioSRAdapter.__new__(AudioSRAdapter)
            adapter.model = copy_reference_model(args.model_dir / "audiosr")
            adapter.pipeline = pipeline
            adapter.seed, adapter.steps, adapter.cutoff = 42, 50, 12000
        else:
            adapter = AudioSRAdapter(args.model_dir / "audiosr", "cpu", 42, 50, 12000, fft_device="cpu")
            if args.variant == "stale-scale":
                adapter.model.model.scale_factor = torch.tensor(1.0)
        # generate_batch calls make_decision(0) only after its first batch,
        # consuming an extra RNG draw. Fresh first-batch state is essential.
        adapter.model.conditional_dry_run_finished = False
        source = synthetic_fixture(args.seconds).mean(axis=1, keepdims=True)
        output = process_chunks(source, adapter, chunk=196608, overlap=49152, context=24576)
        scale = float(adapter.model.scale_factor)
        conditioning_scale = float(adapter.model.model.scale_factor)
        shared = adapter.model.model.scale_factor is adapter.model.scale_factor
    if output.shape != source.shape or not np.isfinite(output).all():
        raise RuntimeError("Invalid candidate shape or values")
    np.save(args.audio_result, output, allow_pickle=False)
    peak_rss = None
    if sys.platform == "linux":
        import resource
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    result = {"variant": args.variant, "process_peak_rss_mib": peak_rss,
              "peak_rss_method": "Linux getrusage(RUSAGE_SELF) ru_maxrss" if peak_rss is not None else "unavailable", "latent_scale_factor": scale,
              "conditioning_scale_factor": conditioning_scale, "shared_reference": shared,
              "frames": len(output), "channels": output.shape[1],
              "pcm_sha256": hashlib.sha256(output.tobytes()).hexdigest(),
              "elapsed_seconds": time.monotonic() - started, "backend": device,
              "candidate_diagnostics": analyze_candidate(source, output, 48000, engine="audiosr", cutoff_hz=12000)}
    args.variant_report.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    emit("result", **result)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=2.0, help="Synthetic retained duration, 0.1 to 4.096 seconds")
    parser.add_argument("--timeout", type=float, default=1800, help="Per-variant seconds")
    parser.add_argument("--variant", choices=("fixed", "copy-reference", "stale-scale"), help=argparse.SUPPRESS)
    parser.add_argument("--audio-result", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--variant-report", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.threads <= 64:
        parser.error("threads must be between 1 and 64")
    if not math.isfinite(args.seconds) or not 0.1 <= args.seconds <= 4.096:
        parser.error("seconds must be between 0.1 and 4.096")
    if args.variant:
        if args.audio_result is None or args.variant_report is None:
            parser.error("Internal variant requires result paths")
        return run_variant(args)
    if args.report is None:
        parser.error("--report is required")
    import numpy as np
    from engines.model_store import registry

    evidence = {}
    with tempfile.TemporaryDirectory(prefix="sonora-audiosr-equivalence-") as temporary:
        directory = Path(temporary)
        for variant in ("fixed", "copy-reference", "stale-scale"):
            emit("progress", message=f"AudioSR {variant}: all 50 DDIM steps on CPU")
            command = [sys.executable, str(Path(__file__).resolve()), "--model-dir", str(args.model_dir.resolve()),
                       "--threads", str(args.threads), "--seconds", str(args.seconds), "--variant", variant,
                       "--audio-result", str(directory / f"{variant}.npy"),
                       "--variant-report", str(directory / f"{variant}.json")]
            # Stream sampler progress instead of hiding a long operation.
            subprocess.run(command, check=True, timeout=args.timeout)
            evidence[variant] = json.loads((directory / f"{variant}.json").read_text(encoding="utf-8"))
        fixed = np.load(directory / "fixed.npy", allow_pickle=False)
        reference = np.load(directory / "copy-reference.npy", allow_pickle=False)
        broken = np.load(directory / "stale-scale.npy", allow_pickle=False)
    for variant in ("fixed", "copy-reference"):
        item = evidence[variant]
        if not item["shared_reference"] or item["latent_scale_factor"] != item["conditioning_scale_factor"]:
            raise RuntimeError(f"{variant} did not preserve the learned conditioning scale")
    if evidence["stale-scale"]["shared_reference"] or evidence["stale-scale"]["conditioning_scale_factor"] != 1.0:
        raise RuntimeError("Negative control did not reproduce the stale scalar")
    maximum = float(np.max(np.abs(fixed.astype(np.float64) - reference)))
    rmse = float(np.sqrt(np.mean((fixed.astype(np.float64) - reference) ** 2)))
    negative_rmse = float(np.sqrt(np.mean((fixed.astype(np.float64) - broken) ** 2)))
    rms = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
    # The CPU computation is normally bit-identical. Small tolerance admits
    # benign library-rounding changes while rejecting altered inference.
    np.testing.assert_allclose(fixed, reference, rtol=1e-5, atol=1e-6,
                               err_msg="Assign-load output diverges from ordinary copy-load")
    if negative_rmse <= max(1e-4, rms * 0.01):
        raise RuntimeError("Negative control failed to distinguish stale-scale inference")
    report = {"schema_version": 1, "status": "passed", "utc_time": datetime.now(timezone.utc).isoformat(),
              "purpose": "AudioSR real-sampling loading-semantics regression; no perceptual quality claim",
              "private_audio_used": False, "physical_gpu_tested": False,
              "fixture": {"version": "nonperiodic-stereo-chirps-transients-v1", "channels": "monoMid", "seconds": args.seconds},
              "sample_rate": 48000, "steps": 50, "seed": 42, "guidance_scale": 3.5,
              "model_revision": registry()["audiosr"]["model_revision"],
              "weights_sha256": registry()["audiosr"]["artifacts"][0]["sha256"],
              "variants": evidence,
              "comparison": {"fixed_copy_max_abs_error": maximum, "fixed_copy_rmse": rmse,
                             "fixed_copy_bit_identical": bool(np.array_equal(fixed, reference)),
                             "stale_scale_rmse": negative_rmse, "reference_rms": rms,
                             "stale_scale_relative_rmse": negative_rmse / max(rms, 1e-12)}}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    emit("result", status="passed", report=str(args.report), comparison=report["comparison"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
