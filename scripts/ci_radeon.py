#!/usr/bin/env python3
"""Manually dispatched, real Radeon runner validation; no CPU fallback."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

from ci_fullband import install_engine


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--engine", choices=("apollo", "mpascnet", "universr", "audiosr"), required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    extension = ".exe" if os.name == "nt" else ""
    desktop = args.native_dir.resolve() / ("sonora-restore" + extension)
    cli = args.native_dir.resolve() / ("sonora" + extension)
    work = args.work_dir.resolve()
    reports = args.report_dir.resolve()
    reports.mkdir(parents=True, exist_ok=True)
    result = install_engine(desktop, args.engine, "rocm", work / "runtime", work / "models", 4)
    if result.get("actual_device", result.get("backend")) != "rocm":
        raise RuntimeError("A CPU or NVIDIA execution cannot satisfy the Radeon job")
    report = {"schema_version": 1, "utc_time": datetime.now(timezone.utc).isoformat(),
              "purpose": "Actual self-hosted Radeon installation, device probe, and model integration",
              "source_commit": os.environ.get("GITHUB_SHA"), "engine": args.engine,
              "installation": result, "perceptual_quality": "not_evaluated"}
    with (reports / f"{args.engine}-radeon-install.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    subprocess.run([
        result["python"], str(Path(__file__).with_name("test_fullband_engines.py")),
        "--engine", args.engine, "--device", "rocm", "--cli", str(cli),
        "--model-dir", str(work / "models"),
        "--report", str(reports / f"{args.engine}-radeon-fullband.json"),
        "--seconds", "3", "--threads", "4", "--timeout-seconds", "3600",
    ], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
