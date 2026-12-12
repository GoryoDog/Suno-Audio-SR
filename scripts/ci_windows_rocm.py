#!/usr/bin/env python3
"""Test AudioSR with the real Windows HIP wheels without claiming a GPU run.

A hosted Windows runner can exercise the PyTorch import surface and CPU kernels
of AMD's package. This is deliberately separate from managed ROCm installation:
no GPU-ready environment marker is written and no device probe is bypassed.
The old import graph is a negative control in a separate Python process.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.ci_fullband import packaged_tools, verify_audiosr_preprocessing, verify_audiosr_state
from scripts.setup_engine import Reporter, installed_versions


TARGET = "x86_64-pc-windows-msvc"


def validate_bootstrap(result: dict, runtime: Path) -> Path:
    if (result.get("operation") != "bootstrap" or result.get("bootstrap_verified") is not True
            or result.get("verified") is not False or result.get("ready") is not False):
        raise RuntimeError("Native bootstrap must not claim a verified GPU environment")
    plan = result.get("plan", {})
    if (plan.get("backend"), plan.get("engine"), plan.get("python_minor")) != ("rocm", "audiosr", "3.12"):
        raise RuntimeError("Bootstrap did not select the pinned Windows AudioSR ROCm profile")
    python = Path(result["managed_python"]).resolve()
    if not python.is_file() or not python.is_relative_to(runtime.resolve()):
        raise RuntimeError("Bootstrap Python is outside the fresh runtime directory")
    return python


def validate_import_evidence(result: dict, expected_audiosr: str) -> None:
    if result.get("torch_version") != "2.9.1+rocm7.2.1" or not result.get("torch_hip_version"):
        raise RuntimeError("Import regression requires AMD's real pinned HIP wheel")
    if result.get("distributed_available") is not False or result.get("distributed_group_present") is not False:
        raise RuntimeError("This test must cover the actual distributed-disabled Windows build")
    if result.get("audiosr_version") != expected_audiosr or result.get("inference_import_passed") is not True:
        raise RuntimeError("The expected AudioSR inference package did not import")
    if result.get("clap_imported") is not False or result.get("distributed_nn_imported") is not False:
        raise RuntimeError("Inference imported the unsupported CLAP/distributed training graph")
    if result.get("actual_compute_device") != "cpu" or result.get("physical_gpu_tested") is not False:
        raise RuntimeError("Hosted HIP-wheel CPU testing must not be reported as GPU execution")


def _python_json(python: Path, code: str, arguments: list[str], environment: dict) -> dict:
    result = subprocess.run([str(python), "-c", code, *arguments], check=False,
                            capture_output=True, text=True, encoding="utf-8", env=environment, timeout=180)
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="", flush=True)
    result.check_returncode()
    return json.loads(result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != "Windows":
        parser.error("This regression requires the real Windows AMD ROCm wheels")
    work, reports = args.work_dir.resolve(), args.report_dir.resolve()
    if work.exists():
        parser.error("work-dir must be new; this test provisions an isolated CI environment")
    work.mkdir(parents=True)
    reports.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "status": "failed", "utc_time": datetime.now(timezone.utc).isoformat(),
              "purpose": "Real Windows ROCm wheel import regression and CPU checkpoint integration",
              "actual_compute_device": "cpu", "physical_gpu_tested": False,
              "managed_rocm_install_verified": False,
              "limitations": ["Hosted Windows has no Radeon; GPU kernels and driver compatibility are not tested.",
                              "The CI-only dependency environment never creates a Sonora ready marker.",
                              "Synthetic audio only; no subjective quality evaluation."]}
    report_path = reports / "audiosr-windows-rocm-import.json"
    try:
        desktop, cli, metadata = packaged_tools(args.package_dir.resolve(), work / "package", TARGET)
        report.update(package_version=metadata["version"], package_commit=metadata["commit"], package_target=TARGET)
        package = desktop.parent
        runtime = work / "Managed Python 環境"
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("PIP_") and key not in ("PYTHONPATH", "PYTHONHOME")}
        environment.update(PIP_CONFIG_FILE=os.devnull, PIP_NO_INPUT="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                           PYTHONNOUSERSITE="1", OMP_NUM_THREADS="4")
        bootstrap = subprocess.run([
            str(desktop), "--install-engine", "audiosr", "--backend", "rocm", "--bootstrap-only", "--json",
            "--runtime-dir", str(runtime),
        ], check=False, capture_output=True, text=True, encoding="utf-8", env=environment, timeout=900)
        if bootstrap.stderr:
            print(bootstrap.stderr, file=sys.stderr, end="", flush=True)
        bootstrap.check_returncode()
        events = [json.loads(line) for line in bootstrap.stdout.splitlines() if line.strip()]
        results = [item for item in events if item.get("event") == "result" and item.get("operation") == "bootstrap"]
        if len(results) != 1:
            raise RuntimeError("Expected one native managed-Python bootstrap result")
        bootstrap_result = results[0]
        managed_python = validate_bootstrap(bootstrap_result, runtime)
        plan = bootstrap_result["plan"]
        report["bootstrap"] = bootstrap_result
        destination = work / "HIP wheel CPU test 環境"
        subprocess.run([str(managed_python), "-m", "venv", str(destination)], check=True, env=environment, timeout=180)
        python = destination / "Scripts" / "python.exe"
        reporter = Reporter(True)

        def pip(*arguments: str) -> list[str]:
            return [str(python), "-m", "pip", "--disable-pip-version-check", "--no-input", *arguments]

        reporter.run(pip("install", "--no-cache-dir", "--index-url", "https://pypi.org/simple",
                         "pip==25.3", "setuptools==80.9.0", "wheel==0.45.1"), "CI packaging tools")
        reporter.run(pip("install", "--no-cache-dir", "--index-url", "https://pypi.org/simple",
                         *plan["sdk_packages"]), "Official Windows AMD SDK packages")
        reporter.run(pip("install", "--no-cache-dir", "--index-url", plan["torch_index"],
                         *plan["torch_packages"]), "Official Windows HIP PyTorch packages")
        versions = installed_versions(str(python))
        fixed = {key: value for key, value in versions.items() if key in ("torch", "torchaudio", "torchvision", "rocm")}
        constraints = destination / "pinned-amd-wheels.txt"
        constraints.write_text("\n".join(f"{key}=={value}" for key, value in fixed.items()) + "\n", encoding="utf-8")
        built = reporter.run([str(managed_python), str(package / "scripts" / "build_audiosr_compat.py"),
                              "--output-dir", str(work / "wheels"), "--json"], "Build audited inference wheel")
        if not built or built.get("version") != plan["audiosr_compat_version"]:
            raise RuntimeError("Compatibility wheel version does not match the packaged profile")
        reporter.run(pip("install", "--no-cache-dir", "--index-url", "https://pypi.org/simple", "-c", str(constraints),
                         built["wheel"], "-r", str(package / "engines" / plan["requirements"])), "AudioSR dependencies")
        reporter.run(pip("check"), "Dependency consistency")
        report["packages"] = installed_versions(str(python))
        report["compatibility"] = built
        offline = {**environment, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        # This subprocess has no modified torch modules. Record the real missing
        # interface and verify that the repaired import graph never reaches it.
        evidence = _python_json(python, r'''
import contextlib, importlib.metadata, json, sys
with contextlib.redirect_stdout(sys.stderr):
    import torch
    from audiosr import build_model, super_resolution
    from audiosr.latent_diffusion.models.ddpm import LatentDiffusion
    from audiosr.latent_encoder.autoencoder import AutoencoderKL
    value = torch.arange(4, dtype=torch.float32, device="cpu")
    assert torch.equal(value + 1, torch.tensor([1., 2., 3., 4.]))
result = {"torch_version": str(torch.__version__), "torch_hip_version": torch.version.hip,
          "distributed_available": torch.distributed.is_available(),
          "distributed_group_present": hasattr(torch.distributed, "group"),
          "audiosr_version": importlib.metadata.version("audiosr"), "inference_import_passed": True,
          "clap_imported": any(name == "audiosr.clap" or name.startswith("audiosr.clap.") for name in sys.modules),
          "distributed_nn_imported": any(name == "torch.distributed.nn" or name.startswith("torch.distributed.nn.") for name in sys.modules),
          "actual_compute_device": str(value.device), "physical_gpu_tested": False}
print(json.dumps(result))
''', [], offline)
        validate_import_evidence(evidence, plan["audiosr_compat_version"])
        report["inference_import"] = evidence
        # Use the immutable, hash-checked upstream wheel without installing it.
        # A separate fresh process prevents its failed imports from polluting the
        # successful inference test. This reproduces the original user's error.
        provenance = built["provenance"]
        source = work / "audiosr-0.0.7-py3-none-any.whl"
        with urllib.request.urlopen(provenance["upstream_wheel_url"], timeout=120) as response:
            content = response.read(32 * 1024 * 1024 + 1)
        if len(content) > 32 * 1024 * 1024 or hashlib.sha256(content).hexdigest() != provenance["upstream_wheel_sha256"]:
            raise RuntimeError("Upstream negative-control wheel hash mismatch")
        source.write_bytes(content)
        control = _python_json(python, r'''
import contextlib, importlib.util, json, sys
sys.path.insert(0, sys.argv[1])
origin = importlib.util.find_spec("audiosr").origin
if not origin or not origin.startswith(sys.argv[1]):
    raise RuntimeError("Negative control did not select the original source wheel")
try:
    with contextlib.redirect_stdout(sys.stderr):
        import audiosr
except ImportError as error:
    print(json.dumps({"error_type": type(error).__name__, "message": str(error), "source_origin": origin}))
else:
    raise RuntimeError("Upstream AudioSR unexpectedly imported; the negative control did not reproduce the defect")
''', [str(source)], offline)
        if control.get("error_type") != "ImportError" or "'group'" not in control.get("message", "") or "torch.distributed" not in control.get("message", ""):
            raise RuntimeError("Upstream negative control failed for a different reason: " + repr(control))
        report["upstream_negative_control"] = {**control, "expected_failure_reproduced": True,
                                                "source_sha256": provenance["upstream_wheel_sha256"]}
        report["audiosr_state_regression"] = verify_audiosr_state(python, package, offline)
        report["audiosr_preprocessing_regression"] = verify_audiosr_preprocessing(
            python, package, reports / "audiosr-windows-rocm-preprocessing.json", environment=offline)
        models = work / "Models 音声"
        worker = package / "engines" / "worker.py"
        reporter.run([str(python), str(worker), "prepare", "--engine", "audiosr", "--model-dir", str(models)],
                     "Pinned checkpoint preparation")
        subprocess.run([
            str(python), str(package / "scripts" / "test_fullband_engines.py"), "--engine", "audiosr", "--device", "cpu",
            "--cli", str(cli), "--model-dir", str(models), "--report", str(reports / "audiosr-windows-rocm-cpu-fullband.json"),
            "--seconds", "2", "--threads", "4", "--timeout-seconds", "5400",
        ], check=True, env=environment, timeout=5700)
        fullband = json.loads((reports / "audiosr-windows-rocm-cpu-fullband.json").read_text(encoding="utf-8"))
        if (fullband.get("status") != "passed" or fullband.get("worker_result", {}).get("actual_device") != "cpu"
                or not fullband.get("worker_result", {}).get("torch_hip_version")
                or not fullband.get("configuration", {}).get("default_steps_and_blocks_used")):
            raise RuntimeError("AMD-wheel checkpoint result did not verify CPU execution with default AudioSR settings")
        report.update(status="passed", actual_checkpoint_cpu_inference=True, audiosr_ddim_steps=50,
                      fullband_and_highband_passed=True)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        print(json.dumps({"event": "error", "message": report["error"]}), flush=True)
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"event": "result", "status": report["status"], "physical_gpu_tested": False}), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
