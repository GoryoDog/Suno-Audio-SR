#!/usr/bin/env python3
"""Exercise a packaged desktop's managed installer and real FullBand processing.

The Python running this orchestrator is only a CI utility. Neural inference uses
the absolute interpreter returned by the desktop's own RuntimeManager, inside a
fresh per-job runtime directory. No preinstalled Python path is passed to it.
Only synthetic fixtures and JSON evidence are published by this script.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def packaged_tools(package_dir: Path, destination: Path, target: str) -> tuple[Path, Path, dict]:
    suffix = ".zip" if target.endswith("windows-msvc") else ".tar.gz"
    matches = list(package_dir.glob(f"sonora-restore-*-{target}{suffix}"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {target} archive, found {len(matches)}")
    archive = matches[0]
    expected, filename = archive.with_name(archive.name + ".sha256").read_text(encoding="ascii").strip().split("  ", 1)
    if filename != archive.name or digest(archive) != expected:
        raise RuntimeError("Package checksum does not match")
    destination.mkdir(parents=True, exist_ok=False)
    root = destination.resolve()
    if suffix == ".zip":
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                path = (root / member.filename).resolve()
                if not path.is_relative_to(root):
                    raise RuntimeError("Unexpected path in package")
            bundle.extractall(root)
    else:
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(root, filter="data")
    information = list(root.glob("*/BUILD_INFO.json"))
    if len(information) != 1:
        raise RuntimeError("Expected one package metadata file")
    metadata = json.loads(information[0].read_text(encoding="utf-8"))
    if metadata["target"] != target:
        raise RuntimeError("Package target mismatch")
    if os.environ.get("GITHUB_SHA") and metadata["commit"] != os.environ["GITHUB_SHA"]:
        raise RuntimeError("Package is not from this workflow's commit")
    extension = ".exe" if target.endswith("windows-msvc") else ""
    folder = information[0].parent
    desktop, cli = folder / ("sonora-restore" + extension), folder / ("sonora" + extension)
    if not desktop.is_file() or not cli.is_file():
        raise RuntimeError("Package is missing its native executables")
    return desktop, cli, metadata


def install_engine(desktop: Path, engine: str, backend: str, runtime: Path, models: Path, threads: int) -> dict:
    if runtime.exists():
        raise RuntimeError("Managed-install CI must start with a new runtime directory")
    command = [
        str(desktop), "--install-engine", engine, "--backend", backend, "--json",
        "--runtime-dir", str(runtime.resolve()), "--model-dir", str(models.resolve()),
    ]
    environment = os.environ.copy()
    environment.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": str(threads)})
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=None, text=True, encoding="utf-8", env=environment)
    results = []
    assert process.stdout is not None
    try:
        for line in process.stdout:
            if not line.strip():
                continue
            event = json.loads(line)
            print(json.dumps(event, ensure_ascii=True), flush=True)
            if event.get("event") == "result" and event.get("operation") == "install":
                results.append(event)
        code = process.wait()
    except BaseException:
        process.terminate()
        process.wait(timeout=30)
        raise
    if code or len(results) != 1:
        raise RuntimeError(f"Managed installer failed: exit {code}, final result count {len(results)}")
    result = results[0]
    if result.get("verified") is not True or result.get("engine") != engine:
        raise RuntimeError("Managed installer did not verify the requested engine")
    if result.get("backend") != backend:
        raise RuntimeError("Managed installer changed the explicitly requested backend")
    python = Path(result["python"]).resolve()
    if not python.is_file() or not python.is_relative_to(runtime.resolve()):
        raise RuntimeError("Returned Python is outside the job's managed runtime")
    return result


def verify_audiosr_state(python: Path, package: Path, environment: dict | None = None) -> dict:
    """Run real upstream load/conditioning regressions in the installed engine.

    The lightweight three-platform suite can skip optional neural packages.
    These release jobs must execute the tests with the actual managed package;
    a missing import or any skipped test is a failure here.
    """
    code = r'''
import contextlib, importlib.metadata, json, sys, unittest
with contextlib.redirect_stdout(sys.stderr):
    import audiosr
    import torch
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        "engines.tests.test_audiosr_scale", "engines.tests.test_audiosr_memory",
        "engines.tests.test_audiosr_preprocessing",
    ])
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(suite)
if not result.wasSuccessful() or result.testsRun < 15 or result.skipped:
    raise SystemExit("Real AudioSR state regressions failed or were skipped")
print(json.dumps({"passed": True, "tests_run": result.testsRun, "skipped": 0,
                  "torch_version": str(torch.__version__),
                  "audiosr_version": importlib.metadata.version("audiosr"),
                  "actual_compute_device": "cpu", "physical_gpu_tested": False,
                  "purpose": "Actual upstream conditioning input, copy-load equivalence, exact DDIM schedules and Nyquist boundary guards; not a listening test"}))
'''
    process = subprocess.run([str(python), "-c", code], cwd=package, env=environment,
                             check=False, capture_output=True, text=True, encoding="utf-8", timeout=300)
    if process.stderr:
        print(process.stderr, file=sys.stderr, end="", flush=True)
    process.check_returncode()
    result = json.loads(process.stdout)
    if result.get("passed") is not True or result.get("skipped") != 0:
        raise RuntimeError("AudioSR state regression did not execute successfully")
    return result


def verify_audiosr_preprocessing(python: Path, package: Path, report_path: Path, *,
                                environment: dict | None = None, threads: int = 4,
                                model_dir: Path | None = None, cli: Path | None = None) -> dict:
    """Exercise the real package's boundary helper and optional checkpoint path."""
    from scripts.test_audiosr_preprocessing import validate_report

    if (model_dir is None) != (cli is None):
        raise ValueError("Real preprocessing validation requires both model_dir and cli")
    command = [str(python), str(package / "scripts/test_audiosr_preprocessing.py"),
               "--report", str(report_path), "--threads", str(threads)]
    if model_dir is not None:
        command += ["--real-model", "--model-dir", str(model_dir), "--cli", str(cli)]
    subprocess.run(command, cwd=package, env=environment, check=True, timeout=6000 if model_dir else 300)
    result = json.loads(report_path.read_text(encoding="utf-8"))
    validate_report(result, model_dir is not None)
    information = json.loads((package / "BUILD_INFO.json").read_text(encoding="utf-8"))
    reported_package = result.get("package")
    if not isinstance(reported_package, dict) or any(reported_package.get(key) != information[key] for key in ("version", "commit", "target")):
        raise RuntimeError("AudioSR preprocessing report does not identify the verified package")
    return {"passed": True, "report_file": report_path.name,
            "boundary_cases": len(result["preprocessing"]["cases"]),
            "late_chunk_path_verified": True, "real_model_executed": model_dir is not None,
            "actual_compute_device": "cpu", "physical_gpu_tested": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--engine", choices=("apollo", "mpascnet", "universr", "audiosr"), required=True)
    parser.add_argument("--backend", choices=("cpu", "rocm", "cuda", "mps"), default="cpu")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    reports = args.report_dir.resolve()
    reports.mkdir(parents=True, exist_ok=True)
    desktop, cli, metadata = packaged_tools(args.package_dir.resolve(), work / "package", args.target)
    # Spaces and Japanese characters exercise Windows subprocess/JSON handling.
    runtime = work / "Sonora runtime 環境"
    models = work / "Sonora models 音声"
    result = install_engine(desktop, args.engine, args.backend, runtime, models, args.threads)
    report = {
        "schema_version": 1,
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "purpose": "Packaged GUI RuntimeManager installation and automatic Python resolution",
        "engine": args.engine,
        "backend": args.backend,
        "package_version": metadata["version"],
        "package_commit": metadata["commit"],
        "package_target": metadata["target"],
        "preinstalled_python_path_supplied": False,
        "managed_python_inside_fresh_runtime": True,
        "installer_result": result,
    }
    if args.engine == "audiosr":
        report["audiosr_state_regression"] = verify_audiosr_state(Path(result["python"]), desktop.parent)
        real_model = args.backend == "cpu" and sys.platform == "linux"
        report["audiosr_preprocessing_regression"] = verify_audiosr_preprocessing(
            Path(result["python"]), desktop.parent, reports / "audiosr-preprocessing.json", threads=args.threads,
            model_dir=models if real_model else None, cli=cli if real_model else None)
    path = reports / f"{args.engine}-managed-install.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    script = desktop.parent / "scripts" / "test_fullband_engines.py"
    subprocess.run([
        result["python"], str(script), "--engine", args.engine,
        "--cli", str(cli), "--model-dir", str(models),
        "--report", str(reports / f"{args.engine}-fullband.json"),
        "--seconds", str(args.seconds), "--threads", str(args.threads),
        "--device", args.backend, "--timeout-seconds", str(args.timeout_seconds),
    ], check=True)
    if args.engine == "audiosr" and args.backend == "cpu" and sys.platform == "linux":
        # One hosted OS additionally compares complete 50-step sampling to an
        # independent ordinary copy-load. Fresh subprocesses isolate RNG state
        # and avoid retaining multiple multi-GB models simultaneously.
        subprocess.run([
            result["python"], str(desktop.parent / "scripts" / "test_audiosr_equivalence.py"),
            "--model-dir", str(models), "--threads", str(args.threads), "--seconds", "2",
            "--report", str(reports / "audiosr-load-equivalence.json"),
        ], check=True)
    print(json.dumps({"status": "passed", "engine": args.engine, "backend": args.backend,
                      "managed_install": True, "fullband_pipeline": True}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
