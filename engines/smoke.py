#!/usr/bin/env python3
"""Run an opt-in, real-checkpoint CPU smoke test on a synthetic audio fixture.

Models must already be prepared. This checks execution, duration and output
integrity; it cannot measure perceived music quality or Suno restoration.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

try:
    from .audio_runtime import convert_rate
    from .model_store import default_cache, registry
except ImportError:
    from audio_runtime import convert_rate
    from model_store import default_cache, registry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=sorted(registry()))
    parser.add_argument("--model-dir", type=Path, default=default_cache())
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--chunk-seconds", type=float)
    parser.add_argument("--overlap-seconds", type=float)
    parser.add_argument("--context-seconds", type=float)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0.1 <= args.seconds <= 30:
        parser.error("seconds must be between 0.1 and 30")
    if args.report.exists():
        parser.error("report already exists")

    rate = 48000
    time = np.arange(round(rate * args.seconds), dtype=np.float64) / rate
    envelope = np.minimum(1, time / 0.01) * np.minimum(1, (args.seconds - time) / 0.01)
    left = 0.12 * np.sin(2 * np.pi * 220 * time) + 0.06 * np.sin(2 * np.pi * 1320 * time)
    right = 0.11 * np.sin(2 * np.pi * 330 * time) + 0.04 * np.sin(2 * np.pi * 2200 * time)
    fixture = (np.column_stack((left, right)) * envelope[:, None]).astype(np.float32)
    with tempfile.TemporaryDirectory(prefix="sonora-model-smoke-") as directory:
        source = Path(directory) / "source.wav"
        output = Path(directory) / "candidate.wav"
        sf.write(source, fixture, rate, subtype="FLOAT")
        command = [
            sys.executable, str(Path(__file__).with_name("worker.py")), "infer",
            "--engine", args.engine, "--model-dir", str(args.model_dir),
            "--input", str(source), "--output", str(output), "--device", "cpu",
            "--threads", str(args.threads), "--cutoff", "12000", "--seed", "42",
        ]
        for option in ("steps", "chunk_seconds", "overlap_seconds", "context_seconds"):
            value = getattr(args, option)
            if value is not None:
                command += ["--" + option.replace("_", "-"), str(value)]
        # Streaming keeps long diffusion tests visibly alive; upstream diagnostic
        # output is forwarded to stderr by worker.py, protocol JSON stays clean.
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=None, text=True, encoding="utf-8")
        events = []
        assert process.stdout is not None
        for line in process.stdout:
            event = json.loads(line)
            events.append(event)
            print(line.rstrip(), flush=True)
        code = process.wait()
        if code:
            raise RuntimeError(f"Worker exited with {code}; no success report written.")
        result = next((event for event in reversed(events) if event["event"] == "result"), None)
        if result is None or not output.is_file():
            raise RuntimeError("Worker did not produce a result and audio file.")
        restored, restored_rate = sf.read(output, dtype="float32", always_2d=True)
        expected_rate = registry()[args.engine]["sample_rate"]
        expected_channels = 1 if args.engine in {"audiosr", "universr"} else 2
        expected_frames = math.ceil(len(fixture) * expected_rate / rate)
        if restored.shape != (expected_frames, expected_channels) or restored_rate != expected_rate:
            raise RuntimeError("Output channel, duration, or sample-rate contract failed.")
        if not np.isfinite(restored).all() or not np.any(restored):
            raise RuntimeError("Output is non-finite or entirely silent.")
        original = fixture.mean(axis=1, keepdims=True) if expected_channels == 1 else fixture
        reference = convert_rate(original, rate, expected_rate)
        difference_rms = float(np.sqrt(np.mean((restored.astype(np.float64) - reference) ** 2)))
        if difference_rms < 1e-8:
            raise RuntimeError("Unexpected identity output: checkpoint execution needs investigation.")
        result.pop("output", None)
        report = {
            "schema_version": 1, "utc_time": datetime.now(timezone.utc).isoformat(),
            "purpose": "Execution/integrity smoke test only; no perceptual-quality or speed claim.",
            "environment": {
                "platform": platform.system(), "machine": platform.machine(),
                "python": platform.python_version(), "torch": importlib.metadata.version("torch"),
                "numpy": np.__version__, "threads": args.threads, "device": "cpu",
            },
            "input": {"kind": "synthetic stereo tones with fades", "sample_rate": rate,
                      "channels": 2, "frames": len(fixture),
                      "pcm_sha256": hashlib.sha256(fixture.tobytes()).hexdigest()},
            "checks": {"finite": True, "duration_preserved": True, "channels_expected": True,
                       "nonidentity": True, "output_peak": float(np.max(np.abs(restored))),
                       "difference_rms": difference_rms,
                       "output_pcm_sha256": hashlib.sha256(restored.tobytes()).hexdigest()},
            "worker_result": result,
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(f"Smoke test passed; report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
