#!/usr/bin/env python3
"""Install an isolated, pinned neural-engine environment and verify its device.

--plan is read-only and stdlib-only. The GUI supplies a managed compatible
Python; this script never changes system Python, drivers or security settings.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit
import venv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engines import backend_profiles as profiles
from engines import model_store

PENDING = ".sonora-environment.pending.json"


class Reporter:
    def __init__(self, json_lines: bool):
        self.json_lines = json_lines

    def emit(self, event: str, **data) -> None:
        if self.json_lines or event in ("result", "error"):
            print(json.dumps({"event": event, **data}, ensure_ascii=True, allow_nan=False), flush=True)
        elif event == "progress":
            print(data.get("message", ""), file=sys.stderr, flush=True)

    def run(self, command: list[str], stage: str) -> dict | None:
        self.emit("progress", stage=stage, message=f"{stage}: starting.")
        child_env = {key: value for key, value in os.environ.items() if not key.startswith("PIP_")}
        child_env.update(PIP_CONFIG_FILE=os.devnull, PIP_NO_INPUT="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
                         PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1")
        result = None
        error_message = None
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace", env=child_env, bufsize=1) as process:
            assert process.stdout is not None
            try:
                for raw in process.stdout:
                    line = raw.rstrip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except ValueError:
                        item = None
                    if isinstance(item, dict) and item.get("event") == "result":
                        result = item
                        self.emit("progress", stage=stage, message=f"{stage}: completed.")
                    elif isinstance(item, dict) and item.get("event") == "error":
                        error_message = item.get("message", "Child process failed.")
                        self.emit("progress", stage=stage, message=error_message)
                    elif isinstance(item, dict) and item.get("event") in ("progress", "warning"):
                        self.emit("progress", stage=stage, message=item.get("message", ""), value=item.get("value"))
                    else:
                        self.emit("progress", stage=stage, message=line[:1500])
                code = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise
        if code:
            raise RuntimeError(f"{stage} failed (exit {code}): {error_message or 'See installation progress for the package/runtime error.'}")
        return result


def default_environment(engine: str, backend: str = "cpu") -> Path:
    return profiles.environment_root() / profiles.profile(engine, backend)["folder"]


def make_plan(args, *, hardware: dict | None = None) -> dict:
    hardware = hardware if hardware is not None else profiles.discover_hardware()
    backend, reason = profiles.choose_backend(args.backend, hardware)
    selected = profiles.profile(args.engine, backend, system=hardware["system"])
    env_root = (args.environment_root or profiles.environment_root()).expanduser().resolve()
    destination = (args.venv or env_root / selected["folder"]).expanduser().resolve()
    python = destination / ("Scripts/python.exe" if selected["system"] == "Windows" else "bin/python")
    cache = (args.model_dir or model_store.default_cache()).expanduser().resolve()
    return {**selected, "operation": "plan", "requested_backend": args.backend,
            "resolved_backend": backend, "selection_reason": reason, "hardware": hardware,
            "environment": str(destination), "environment_root": str(env_root), "python": str(python),
            "python_for_gui": str(python), "model_dir": str(cache), "downloads_model": args.prepare,
            "device": "cuda" if backend in ("rocm", "cuda") else backend,
            "ready": False, "verified": False}


def _read_marker(path: Path) -> dict | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != profiles.SCHEMA_VERSION:
        raise ValueError(f"Unknown environment marker: {path}")
    return data


def _write_marker(path: Path, data: dict) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=".sonora-marker-", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=True, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def validate_destination(plan: dict) -> tuple[dict | None, bool]:
    destination = Path(plan["environment"])
    if not destination.exists():
        return None, False
    if not destination.is_dir():
        raise ValueError("Environment destination is not a directory.")
    marker = _read_marker(destination / profiles.MARKER)
    pending = _read_marker(destination / PENDING)
    owner = marker or pending
    if not owner:
        raise ValueError("Destination already exists without a matching Sonora environment marker. It will not be modified; select an empty --venv path or use the existing Python manually.")
    for key in ("profile_id", "python_minor", "family", "system", "machine"):
        if owner.get(key) != plan[key]:
            raise ValueError(f"Existing environment {key} differs from the requested profile. It will not be modified; select another destination.")
    return marker, bool(marker and marker.get("installation_complete"))


def _pip(python: str, *arguments: str) -> list[str]:
    return [python, "-m", "pip", "--disable-pip-version-check", "--no-input", *arguments]


def ensure_pip(python: str, report: Reporter) -> None:
    """Resume a managed venv cancelled before its bundled pip was installed."""
    check = subprocess.run([python, "-m", "pip", "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    if check.returncode == 0:
        return
    report.run([python, "-m", "ensurepip", "--upgrade"], "Recovering bundled pip")
    check = subprocess.run([python, "-m", "pip", "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    if check.returncode:
        raise RuntimeError("The managed interpreter could not restore pip with ensurepip. No environment was deleted; select a fresh environment destination if its Python installation is damaged.")


def installed_versions(python: str) -> dict:
    result = subprocess.run([python, "-c", "import importlib.metadata as m,json;print(json.dumps({d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}))"], check=True, capture_output=True, text=True, encoding="utf-8")
    return json.loads(result.stdout)


def missing_runtime_packages(packages: list[str], installed: dict) -> list[str]:
    """Avoid downloading multi-GB official wheels on every repair click."""
    missing = []
    for package in packages:
        if package.startswith("https://"):
            filename = unquote(urlsplit(package).path.rsplit("/", 1)[-1])
            name, version, *_ = filename.removesuffix(".tar.gz").split("-")
        else:
            name, version = package.split("==", 1)
        current = installed.get(name.lower().replace("_", "-"))
        if current != version:
            missing.append(package)
    return missing


def ready_engines_for_cache(previous: dict | None, model_dir: str, engine: str, ready: bool) -> list[str]:
    # A shared Python environment can use different model caches. Readiness
    # from cache A must never be attributed to models in cache B.
    old_cache = (previous or {}).get("model_dir")
    same_cache = bool(old_cache and Path(old_cache).resolve() == Path(model_dir).resolve())
    engines = set(previous.get("engines", [])) if previous and same_cache else set()
    if ready:
        engines.add(engine)
    else:
        engines.discard(engine)
    return sorted(engines)


def _assert_runtime(result: dict | None, backend: str) -> dict:
    if not result or not result.get("verified"):
        raise RuntimeError("The runtime probe did not return a verified result.")
    if result.get("actual_device") != backend or result.get("backend") != backend:
        raise RuntimeError(f"Requested {backend}, but runtime reported {result.get('actual_device')}. Silent CPU/backend fallback is prohibited.")
    if not result.get("kernel_probe", {}).get("passed"):
        raise RuntimeError("The actual neural/FFT operator probe did not pass.")
    if backend == "rocm" and not result.get("torch_hip_version"):
        raise RuntimeError("ROCm requires an actual HIP-enabled PyTorch runtime.")
    if backend == "cuda" and (result.get("torch_hip_version") or not result.get("torch_cuda_version")):
        raise RuntimeError("The CUDA profile requires an NVIDIA CUDA runtime, not a HIP build.")
    if backend != "cpu" and result.get("cpu_fallback"):
        raise RuntimeError("GPU setup cannot succeed by falling back to CPU.")
    return result["diagnostics"]


def install(plan: dict, args, report: Reporter) -> dict:
    required = tuple(map(int, plan["python_minor"].split(".")))
    if sys.version_info[:2] != required:
        raise ValueError(f"This profile requires Python {plan['python_minor']}; rerun using the managed compatible interpreter returned by --plan.")
    previous, reused = validate_destination(plan)
    destination = Path(plan["environment"])
    python = plan["python"]
    worker = str(ROOT / "engines" / "worker.py")
    requirements = ROOT / "engines" / plan["requirements"]
    if not requirements.is_file():
        raise FileNotFoundError(f"Missing packaged requirements: {requirements}")
    vendors = {item["vendor"] for item in plan["hardware"]["devices"]}
    expected_vendor = {"rocm": "amd", "cuda": "nvidia", "mps": "apple"}.get(plan["backend"])
    if expected_vendor and expected_vendor not in vendors and not plan["hardware"]["warnings"]:
        raise RuntimeError(f"No {expected_vendor} GPU was detected. The {plan['backend']} profile was not replaced with CPU. Explicitly choose CPU or resolve hardware/driver detection before downloading GPU packages.")
    if reused:
        report.emit("progress", message="Repairing matching managed environment with its pinned packages; satisfied packages are retained.")
    destination.mkdir(parents=True, exist_ok=True)
    _write_marker(destination / PENDING, {key: plan[key] for key in ("schema_version", "profile_id", "python_minor", "family", "system", "machine")})
    if not (destination / "pyvenv.cfg").is_file() or not Path(python).is_file():
        report.emit("progress", message="Creating an isolated virtual environment.")
        venv.EnvBuilder(with_pip=True, clear=False).create(destination)
    ensure_pip(python, report)
    report.run(_pip(python, "install", "--no-cache-dir", "--index-url", "https://pypi.org/simple", f"pip=={profiles.PIP_VERSION}", "setuptools==80.9.0", "wheel==0.45.1"), "Packaging tools")
    installed = installed_versions(python)
    sdk_packages = missing_runtime_packages(plan["sdk_packages"], installed)
    if sdk_packages:
        report.run(_pip(python, "install", "--no-cache-dir", "--index-url", "https://pypi.org/simple", *sdk_packages), "AMD runtime libraries")
    torch_packages = missing_runtime_packages(plan["torch_packages"], installed)
    if torch_packages:
        report.run(_pip(python, "install", "--no-cache-dir", "--index-url", plan["torch_index"], *torch_packages), "PyTorch runtime")
    # Never permit later model dependencies to replace the selected HIP/
    # CUDA build with a different torch distribution from PyPI.
    installed = installed_versions(python)
    fixed = {name: value for name, value in installed.items() if name in ("torch", "torchaudio", "torchvision", "triton", "rocm")}
    constraints = destination / ".sonora-torch-constraints.txt"
    constraints.write_text("\n".join(f"{key}=={value}" for key, value in fixed.items()) + "\n", encoding="utf-8")
    if plan["compat_audiosr"]:
        built = report.run([sys.executable, str(ROOT / "scripts" / "build_audiosr_compat.py"), "--output-dir", str(destination / "sonora-wheels"), "--json"], "AudioSR compatibility package")
        if not built or built.get("version") != plan["audiosr_compat_version"] or not Path(built.get("wheel", "")).is_file():
            raise RuntimeError("The audited AudioSR compatibility builder did not produce its expected wheel.")
        report.run(_pip(python, "install", "--no-cache-dir", "--index-url", "https://pypi.org/simple", "-c", str(constraints), built["wheel"]), "AudioSR inference dependencies")
    report.run(_pip(python, "install", "--no-cache-dir", "--index-url", "https://pypi.org/simple", "-c", str(constraints), "-r", str(requirements)), "Engine dependencies")
    report.run(_pip(python, "check"), "Dependency consistency")
    if args.engine == "audiosr":
        imports = report.run([python, worker, "check-imports", "--engine", args.engine], "Actual AudioSR inference imports")
        if not imports or imports.get("engine") != args.engine or not imports.get("engine_import_verified") or imports.get("audiosr_compat_version") != plan["audiosr_compat_version"]:
            raise RuntimeError("AudioSR inference imports did not pass. The environment has not been marked ready.")
    probe = report.run([python, worker, "probe", "--engine", args.engine, "--device", plan["backend"]], "Actual neural and FFT device check")
    diagnostics = _assert_runtime(probe, plan["backend"])
    if diagnostics["torch_version"].split("+")[0] != plan["torch_version"]:
        raise RuntimeError("Installed PyTorch version differs from the selected pinned profile.")
    cache_args = ["--model-dir", plan["model_dir"]]
    if args.prepare:
        report.run([python, worker, "prepare", "--engine", args.engine, *cache_args], "Pinned model preparation")
    doctor = report.run([python, worker, "doctor", "--engine", args.engine, "--device", plan["backend"], "--probe-device", *cache_args], "Final environment verification")
    if not doctor or not doctor.get("dependencies_present"):
        raise RuntimeError("The final doctor check reports missing inference dependencies.")
    if (args.prepare or args.engine == "audiosr") and not doctor.get("engine_import_verified"):
        raise RuntimeError("The final doctor check did not verify actual engine imports. The environment has not been marked ready.")
    if args.engine == "audiosr" and doctor.get("audiosr_compat_version") != plan["audiosr_compat_version"]:
        raise RuntimeError("The imported AudioSR distribution differs from the requested compatibility build.")
    if args.prepare and not doctor.get("ready"):
        raise RuntimeError("The requested model is not ready after preparation.")
    engines = ready_engines_for_cache(previous, plan["model_dir"], args.engine, bool(doctor.get("ready")))
    marker = {key: plan[key] for key in ("schema_version", "profile_id", "python_minor", "python_version", "family", "system", "machine", "engine", "environment", "python", "model_dir", "requested_backend", "resolved_backend", "backend", "device")}
    marker.update(operation="install", installation_complete=True, ready=bool(doctor.get("ready")), verified=True,
                  engines=engines, prepared=bool(doctor.get("files_present")), reused=reused,
                  actual_device=diagnostics["actual_device"], torch_device=diagnostics["torch_device"],
                  gpu_name=diagnostics.get("gpu_name"), torch_hip=diagnostics.get("torch_hip_version"),
                  diagnostics=diagnostics, selection_reason=plan["selection_reason"],
                  cpu_fallback=plan["requested_backend"] == "auto" and plan["backend"] == "cpu",
                  verified_at=datetime.now(timezone.utc).isoformat(),
                  package_versions=installed_versions(python),
                  audiosr_compat_version=doctor.get("audiosr_compat_version"),
                  engine_import_verified=bool(doctor.get("engine_import_verified")),
                  import_checks=doctor.get("import_checks"),
                  note="Dependency consistency and actual operators checked. Ready models also require verified files and actual inference imports. Full model inference and listening quality remain separate validations.")
    _write_marker(destination / profiles.MARKER, marker)
    (destination / PENDING).unlink(missing_ok=True)
    return marker


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=profiles.ENGINES, required=True)
    parser.add_argument("--backend", choices=profiles.BACKENDS, default="auto")
    parser.add_argument("--environment-root", type=Path)
    parser.add_argument("--venv", type=Path, help="Explicit environment directory. Existing unmanaged environments are never modified.")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--json", action="store_true", help="Emit JSON Lines with one final result or error.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = argument_parser().parse_args(argv)
    report = Reporter(args.json)
    try:
        plan = make_plan(args)
        if args.plan:
            report.emit("result", **plan)
            return 0
        if plan["selection_reason"]:
            report.emit("progress", message=plan["selection_reason"])
        for prerequisite in plan["prerequisites"]:
            report.emit("progress", message=prerequisite)
        report.emit("result", **install(plan, args, report))
        return 0
    except KeyboardInterrupt:
        report.emit("error", message="Installation cancelled. Existing environments were not deleted; an incomplete new environment may be resumed.")
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report.emit("error", message=f"{type(error).__name__}: {error}", requested_backend=args.backend, engine=args.engine)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
