#!/usr/bin/env python3
"""Create an isolated CPU environment for one reviewed Sonora Restore engine.

Run with Python 3.10/3.11. Never erases an existing environment. Neural weights
are downloaded only when --prepare is supplied, or through the GUI button.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import venv


def default_environment(engine: str) -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    family = "restoration" if engine in ("mpascnet", "apollo") else engine
    return base / "SonoraRestore" / "environments" / family


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("mpascnet", "apollo", "universr", "audiosr"), required=True)
    parser.add_argument("--venv", type=Path, help="Environment destination; default: per-user application data.")
    parser.add_argument("--prepare", action="store_true", help="Also download the pinned model and reviewed source files.")
    parser.add_argument("--model-dir", type=Path, help="Optional model-cache directory used by prepare.")
    parser.add_argument("--plan", action="store_true", help="Print the exact plan without changing files or downloading anything.")
    args = parser.parse_args()
    if sys.version_info[:2] not in ((3, 10), (3, 11)) and not args.plan:
        parser.error("Use Python 3.10 or 3.11 for the pinned engine dependencies (recommended: 3.11).")
    root = Path(__file__).resolve().parent.parent
    destination = (args.venv or default_environment(args.engine)).expanduser().resolve()
    python = destination / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    family = "restoration" if args.engine in ("mpascnet", "apollo") else args.engine
    requirements = root / "engines" / f"requirements-{family}.txt"
    if not requirements.is_file():
        parser.error(f"Missing packaged requirements: {requirements}")
    torch_packages = ["torch==2.8.0"]
    if args.engine in ("universr", "audiosr"):
        torch_packages += ["torchaudio==2.8.0", "torchvision==0.23.0"]
    commands = [
        [str(python), "-m", "pip", "install", "--upgrade", "pip"],
        [str(python), "-m", "pip", "install", *torch_packages, "--index-url", "https://download.pytorch.org/whl/cpu"],
        [str(python), "-m", "pip", "install", "-r", str(requirements)],
        [str(python), "-m", "pip", "check"],
    ]
    worker = root / "engines" / "worker.py"
    cache_args = ["--model-dir", str(args.model_dir.expanduser().resolve())] if args.model_dir else []
    if args.prepare:
        commands.append([str(python), str(worker), "prepare", "--engine", args.engine, *cache_args])
    commands.append([str(python), str(worker), "doctor", "--engine", args.engine, *cache_args])
    print(json.dumps({"engine": args.engine, "device": "cpu", "environment": str(destination), "python_for_gui": str(python), "downloads_model": args.prepare, "commands": commands}, ensure_ascii=False, indent=2), flush=True)
    if args.plan:
        return 0
    if destination.exists() and not (destination / "pyvenv.cfg").is_file():
        parser.error("Destination exists and is not a Python virtual environment; choose an empty destination.")
    if not destination.exists():
        venv.EnvBuilder(with_pip=True, clear=False).create(destination)
    else:
        result = subprocess.run([str(python), "-c", "import sys;print(f'{sys.version_info.major}.{sys.version_info.minor}')"], check=True, capture_output=True, text=True)
        if result.stdout.strip() not in ("3.10", "3.11"):
            parser.error("Existing environment uses an incompatible Python; choose a new destination.")
    for command in commands:
        subprocess.run(command, check=True)
    print(f"\nEnvironment ready. Set the GUI Python executable to:\n{python}\n", flush=True)
    print("The GUI can now check the environment and download the selected model. Model execution and listening evaluation are separate checks.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Setup failed: {error}\nNo existing environment was deleted. Correct the issue and rerun, or choose a new --venv path.", file=sys.stderr)
        raise SystemExit(1)
