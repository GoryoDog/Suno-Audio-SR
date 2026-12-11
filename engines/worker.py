#!/usr/bin/env python3
"""Sonora Restore optional model worker, JSON Lines on stdout.

prepare: explicitly download verified model/source files.
doctor: lightweight presence check; --probe-device also checks operators/imports/hashes.
probe: run actual neural/FFT operators without loading a model checkpoint.
check-imports: import inference entry points offline without loading weights.
infer: run a model offline; never replace an existing audio file.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

if __package__:
    from . import model_store
    from .inference_contracts import validate_audiosr_steps, validate_sr_cutoff
else:
    import model_store
    from inference_contracts import validate_audiosr_steps, validate_sr_cutoff


VERSION = "0.2.4"
PROTOCOL_STDOUT = sys.stdout


def emit(event: str, **data) -> None:
    # ASCII JSON is valid UTF-8 and remains correct when redirected Python on
    # Japanese Windows inherits CP932. JSON clients decode Unicode escapes.
    print(json.dumps({"event": event, **data}, ensure_ascii=True, allow_nan=False), file=PROTOCOL_STDOUT, flush=True)


def positive_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("Value must be positive and finite.")
    return result


def nonnegative_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("Value must be nonnegative and finite.")
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version=VERSION)
    commands = p.add_subparsers(dest="command", required=True)
    for command in ("prepare", "doctor", "probe", "check-imports", "infer"):
        sub = commands.add_parser(command)
        sub.add_argument("--engine", choices=sorted(model_store.registry()), required=True)
        sub.add_argument("--model-dir", type=Path, default=model_store.default_cache(), help="Root cache directory, shared by prepare and infer.")
        if command in ("doctor", "probe", "infer"):
            sub.add_argument("--device", choices=("auto", "cpu", "rocm", "cuda", "mps"), default="cpu")
            sub.add_argument("--fft-device", choices=("auto", "cpu", "device"), default="auto")
            sub.add_argument("--threads", type=int, default=4)
        if command == "doctor":
            sub.add_argument("--probe-device", action="store_true", help="Run real neural/FFT operations and verify local model hashes.")
        if command == "infer":
            sub.add_argument("--input", type=Path, required=True)
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--seed", type=int, default=42)
            sub.add_argument("--steps", type=int, default=None, help="AudioSR default50; UniverSR default4; restoration models do not use sampling steps.")
            sub.add_argument("--cutoff", type=positive_float, default=12000)
            sub.add_argument("--chunk-seconds", type=positive_float, default=None)
            sub.add_argument("--overlap-seconds", type=nonnegative_float, default=None)
            sub.add_argument("--context-seconds", type=nonnegative_float, default=None)
    return p


def infer(args) -> None:
    if not 1 <= args.threads <= 64:
        raise ValueError("Threads must be between 1 and 64.")
    if args.steps is not None and not 1 <= args.steps <= 200:
        raise ValueError("Steps must be between 1 and 200.")
    if not 0 <= args.seed <= (2**31 - 1):
        raise ValueError("Seed must be between 0 and 2^31-1.")
    steps = args.steps if args.steps is not None else (4 if args.engine == "universr" else 50)
    if args.engine == "audiosr":
        validate_audiosr_steps(steps)
    if args.engine in ("audiosr", "universr"):
        validate_sr_cutoff(args.engine, args.cutoff)

    # Keep startup/doctor/prepare independent of scientific Python dependencies.
    if __package__:
        from .audio_runtime import convert_rate, load_audio, process_chunks, save_exclusive, validate_paths
        from .candidate_diagnostics import analyze_candidate
        from .adapters import ADAPTERS
        from .devices import configure_device
    else:
        from audio_runtime import convert_rate, load_audio, process_chunks, save_exclusive, validate_paths
        from candidate_diagnostics import analyze_candidate
        from adapters import ADAPTERS
        from devices import configure_device

    validate_paths(args.input, args.output)
    emit("progress", value=0.0, message="Validating pinned local model files.")
    item = model_store.verify_engine(args.model_dir, args.engine)
    started = time.monotonic()
    audio, rate = load_audio(args.input)
    adapter_class = ADAPTERS[args.engine]
    target_rate = adapter_class.sample_rate
    original_channels = audio.shape[1]
    if adapter_class.mono and original_channels == 2:
        audio = audio.mean(axis=1, keepdims=True)
        emit("warning", message="SR candidate uses the mono mid signal. Rust FullBand and HighBand fusion preserve the original side signal before optional DC correction and linked output gain.")
    audio = convert_rate(audio, rate, target_rate)
    defaults = adapter_class.defaults
    settings = [
        defaults[0] if args.chunk_seconds is None else args.chunk_seconds,
        defaults[1] if args.overlap_seconds is None else args.overlap_seconds,
        defaults[2] if args.context_seconds is None else args.context_seconds,
    ]
    if any(not math.isfinite(x) for x in settings) or settings[0] > 30 or settings[2] > 10:
        raise ValueError("Chunk must be <=30s and context <=10s.")
    chunk, overlap, context = (round(seconds * target_rate) for seconds in settings)
    if chunk < 1 or overlap * 2 > chunk:
        raise ValueError("Overlap must be at most half the chunk duration.")
    if args.engine == "audiosr" and chunk + 2 * context > round(10.24 * target_rate):
        raise ValueError("AudioSR model input including context must be <=10.24 seconds.")
    with model_store.offline(), contextlib.redirect_stdout(sys.stderr):
        _, device_info = configure_device(args.device, args.threads, args.seed, args.engine, fft_preference=args.fft_device)
        for reason in (device_info["fallback_reason"], device_info.get("fft_fallback_reason")):
            if reason:
                emit("warning", message=reason)
        emit("progress", value=0.03, message=f"Loading {item['name']} on {device_info['actual_device']} ({device_info.get('gpu_name') or 'CPU'}); network disabled.")
        adapter = adapter_class(args.model_dir / args.engine, device_info["torch_device"], args.seed, steps, args.cutoff, fft_device=device_info["fft_device"])
        restored = process_chunks(
            audio, adapter, chunk=chunk, overlap=overlap, context=context,
            progress=lambda value: emit("progress", value=0.05 + 0.9 * value, message="Restoring audio chunks."),
        )
    emit("progress", value=0.96, message="Inspecting candidate signal consistency.")
    candidate_diagnostics = analyze_candidate(audio, restored, target_rate,
                                              engine=args.engine, cutoff_hz=args.cutoff)
    for warning in candidate_diagnostics["warnings"]:
        emit("warning", message=warning)
    save_exclusive(args.output, restored, target_rate)
    emit(
        "result", output=str(args.output.resolve()), sample_rate=target_rate, **device_info,
        channels=int(restored.shape[1]), frames=int(len(restored)),
        candidate_diagnostics=candidate_diagnostics,
        engine=args.engine, model_revision=item["model_revision"],
        weights_sha256=[a["sha256"] for a in item["artifacts"] if a["kind"] == "weights"],
        provenance={
            "source_repository": item["repository"], "source_revision": item.get("revision", item.get("package")),
            "model_repository": item["model_repo"], "model_revision": item["model_revision"],
            "weights_sha256": [a["sha256"] for a in item["artifacts"] if a["kind"] == "weights"],
            "code_license": item["code_license"], "weights_license": item["weights_license"],
            "adapter": getattr(adapter, "provenance", {}),
        },
        seed=args.seed, steps=steps if args.engine in ("audiosr", "universr") else None,
        chunk_seconds=settings[0], overlap_seconds=settings[1], context_seconds=settings[2],
        elapsed_seconds=round(time.monotonic() - started, 3), version=VERSION,
        note="Candidate only. Model execution is not a perceptual-quality guarantee; audition with the original.",
    )


def runtime_probe(args) -> dict:
    if __package__:
        from .devices import configure_device
    else:
        from devices import configure_device
    if not 1 <= args.threads <= 64:
        raise ValueError("Threads must be between 1 and 64.")
    with model_store.offline(), contextlib.redirect_stdout(sys.stderr):
        _, result = configure_device(args.device, args.threads, 42, args.engine, fft_preference=args.fft_device)
    return result


def import_probe(args) -> dict:
    if __package__:
        from .import_checks import verify_engine_imports
    else:
        from import_checks import verify_engine_imports
    with contextlib.redirect_stdout(sys.stderr):
        return verify_engine_imports(args.model_dir, args.engine)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parser().parse_args(argv)
        if args.command == "prepare":
            model_store.prepare(args.model_dir, args.engine, emit)
        elif args.command == "doctor":
            status = model_store.doctor(args.model_dir, args.engine)
            if args.probe_device:
                diagnostics = runtime_probe(args)
                status.update(diagnostics=diagnostics, **diagnostics)
                if status["files_present"]:
                    model_store.verify_engine(args.model_dir, args.engine)
                # AudioSR is installed as a package and can be checked before
                # its checkpoint download. Other engines use prepared source.
                if status["dependencies_present"] and (status["files_present"] or args.engine == "audiosr"):
                    status["import_checks"] = import_probe(args)
                    status["engine_import_verified"] = bool(status["import_checks"].get("passed"))
                    status["audiosr_compat_version"] = status["import_checks"].get("audiosr_compat_version")
                status["verified"] = status["files_present"] and status["dependencies_present"] and status["engine_import_verified"]
                status["note"] = "Device operators checked. Readiness also requires verified model files and actual inference imports; complete model inference is a separate validation."
            status["ready"] = bool(status["verified"])
            emit("result", **status)
        elif args.command == "probe":
            emit("result", engine=args.engine, verified=True, diagnostics=(info := runtime_probe(args)), **info)
        elif args.command == "check-imports":
            imports = import_probe(args)
            emit("result", engine=args.engine, engine_import_verified=bool(imports.get("passed")),
                 audiosr_compat_version=imports.get("audiosr_compat_version"), import_checks=imports)
        else:
            infer(args)
        return 0
    except KeyboardInterrupt:
        emit("error", message="Cancelled.")
        return 130
    except Exception as error:
        # Preserve JSON Lines on stdout while making the complete import chain
        # available in the GUI Task log and copied diagnostics.
        traceback.print_exc(file=sys.stderr)
        emit("error", message=f"{type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
