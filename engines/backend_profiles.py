"""Audited installation profiles. Planning is pure stdlib and read-only.

ROCm 7.2.1 is a deliberately pinned compatibility profile, not a claim that it
is the newest AMD release. Driver installation is outside this application.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess

BACKENDS = ("auto", "cpu", "rocm", "cuda", "mps")
ENGINES = ("mpascnet", "apollo", "universr", "audiosr")
MARKER = ".sonora-environment.json"
SCHEMA_VERSION = 1
PIP_VERSION = "25.3"
AMD_DOCS = "https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/"
PYTORCH_DOCS = "https://pytorch.org/get-started/previous-versions/"


def discover_hardware(system: str | None = None) -> dict:
    system = system or platform.system()
    devices = []
    warnings = []
    try:
        if system == "Windows":
            command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                       "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID,DriverVersion | ConvertTo-Json -Compress"]
            response = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8", timeout=20)
            records = json.loads(response.stdout.lstrip("\ufeff") or "[]")
            for record in ([records] if isinstance(records, dict) else records or []):
                identifier = str(record.get("PNPDeviceID", "")).upper()
                name = str(record.get("Name", "Unknown GPU"))
                vendor = "amd" if "VEN_1002" in identifier else "nvidia" if "VEN_10DE" in identifier else "other"
                devices.append({"name": name, "vendor": vendor, "driver": record.get("DriverVersion"), "identifier": identifier})
        elif system == "Linux":
            seen = set()
            for card in sorted(Path("/sys/class/drm").glob("card*/device")):
                if not (card / "vendor").is_file():
                    continue
                identifier = str(card.resolve())
                if identifier in seen:
                    continue
                seen.add(identifier)
                vendor_id = (card / "vendor").read_text().strip().lower()
                vendor = "amd" if vendor_id == "0x1002" else "nvidia" if vendor_id == "0x10de" else "other"
                pci = (card / "device").read_text().strip() if (card / "device").is_file() else "unknown"
                devices.append({"name": f"{vendor.upper()} PCI {pci}", "vendor": vendor, "identifier": identifier,
                                "driver": (card / "driver").resolve().name if (card / "driver").exists() else None})
        elif system == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
            devices.append({"name": "Apple Silicon", "vendor": "apple", "driver": "macOS Metal"})
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        warnings.append(f"Hardware discovery could not complete: {error}")
    return {"system": system, "devices": devices, "warnings": warnings,
            "note": "Enumeration selects an installation candidate; only an actual runtime/operator probe verifies acceleration."}


def choose_backend(requested: str, hardware: dict) -> tuple[str, str | None]:
    if requested not in BACKENDS:
        raise ValueError(f"Unsupported backend: {requested}")
    if requested != "auto":
        return requested, None
    vendors = {item["vendor"] for item in hardware["devices"]}
    system = hardware["system"]
    if "amd" in vendors and system in ("Windows", "Linux"):
        return "rocm", "An AMD adapter was detected; ROCm must still pass the runtime/operator probe."
    if "nvidia" in vendors and system in ("Windows", "Linux"):
        return "cuda", "An NVIDIA adapter was detected; CUDA must still pass the runtime/operator probe."
    if "apple" in vendors and system == "Darwin":
        return "mps", "Apple Silicon was detected; MPS must still pass the runtime/operator probe."
    return "cpu", "No supported GPU candidate was detected; auto selected a CPU environment."


def environment_root() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "SonoraRestore" / "environments"


def profile(engine: str, backend: str, *, system: str | None = None, machine: str | None = None) -> dict:
    if engine not in ENGINES or backend not in BACKENDS or backend == "auto":
        raise ValueError("A concrete backend and supported engine are required.")
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    if system not in ("Windows", "Linux", "Darwin"):
        raise ValueError(f"Managed installation is unsupported on {system}.")
    if backend in ("rocm", "cuda") and (system not in ("Windows", "Linux") or machine not in ("x86_64", "amd64")):
        raise ValueError(f"{backend} installation requires 64-bit Windows/Linux on x86_64.")
    if backend == "mps" and (system != "Darwin" or machine not in ("arm64", "aarch64")):
        raise ValueError("The managed MPS profile requires Apple Silicon macOS.")
    if system == "Darwin" and machine not in ("arm64", "aarch64"):
        raise ValueError("Pinned modern PyTorch wheels require Apple Silicon on macOS; Intel macOS is not a managed profile.")
    family = "restoration" if engine in ("mpascnet", "apollo") else engine
    python_minor = "3.12" if backend == "rocm" or engine == "audiosr" else "3.11"
    modern = engine == "audiosr" or backend == "rocm"
    torch_version = "2.9.1" if modern else "2.8.0"
    audio_version = torch_version
    vision_version = "0.24.1" if modern else "0.23.0"
    sdk = []
    requirements = f"requirements-{family}.txt" if engine != "audiosr" else "requirements-audiosr-compat.txt"
    prerequisites = []
    urls = [PYTORCH_DOCS]
    index = "https://pypi.org/simple"
    torch_packages = [f"torch=={torch_version}"]
    if engine in ("universr", "audiosr"):
        torch_packages += [f"torchaudio=={audio_version}", f"torchvision=={vision_version}"]
    if backend == "rocm":
        if system == "Windows":
            base = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"
            sdk = [base + item for item in (
                "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
                "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
                "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl", "rocm-7.2.1.tar.gz")]
            torch_packages = [base + f"torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"]
            if engine in ("universr", "audiosr"):
                torch_packages += [base + "torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl", base + "torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"]
            prerequisites = ["Windows 11 64-bit and an AMD-supported Radeon GPU.",
                             "AMD's ROCm 7.2.1 profile specifies graphics driver 26.2.2. Install/check a compatible driver yourself; this app does not change drivers or security settings.",
                             "Microsoft Visual C++ 2015–2022 x64 runtime may be required by AMD's wheels."]
            urls += [AMD_DOCS + "install/installrad/windows/install-pytorch.html", AMD_DOCS + "compatibility/compatibilityrad/windows/windows_compatibility.html"]
        else:
            base = "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/"
            torch_packages = [base + "torch-2.9.1%2Brocm7.2.1.lw.gitff65f5bc-cp312-cp312-linux_x86_64.whl",
                              base + "triton-3.5.1%2Brocm7.2.1.gita272dfa8-cp312-cp312-linux_x86_64.whl"]
            if engine in ("universr", "audiosr"):
                torch_packages += [base + "torchaudio-2.9.0%2Brocm7.2.1.gite3c6ee2b-cp312-cp312-linux_x86_64.whl",
                                   base + "torchvision-0.24.0%2Brocm7.2.1.gitb919bd0c-cp312-cp312-linux_x86_64.whl"]
            prerequisites = ["The pinned CPython 3.12 wheel set is AMD's Ubuntu 24.04 profile.",
                             "Install the compatible AMD Linux driver/ROCm prerequisites and GPU access permissions separately. This app does not invoke sudo or change device permissions."]
            urls += [AMD_DOCS + "install/installrad/native_linux/install-pytorch.html", AMD_DOCS + "compatibility/compatibilityrad/native_linux/native_linux_compatibility.html"]
        stack = "rocm721-torch291"
    else:
        if backend == "cuda":
            index = "https://download.pytorch.org/whl/cu128"
            torch_packages = [item + "+cu128" for item in torch_packages]
            prerequisites = ["A compatible NVIDIA GPU and driver supporting the pinned CUDA 12.8 PyTorch wheel."]
        elif backend == "cpu" and system != "Darwin":
            index = "https://download.pytorch.org/whl/cpu"
            torch_packages = [item + "+cpu" for item in torch_packages]
        elif backend == "mps":
            prerequisites = ["Apple Silicon and a macOS version supported by the pinned PyTorch release."]
        stack = f"torch{torch_version.replace('.', '')}"
    if engine == "audiosr":
        # Keep the v0.2.0 runtime ABI/profile name so Install / Repair upgrades
        # the inference-only .4 wheel in place. Python, HIP and cached weights
        # are compatible; a new folder would duplicate multi-GB SDK packages.
        stack += "-audiosrs3"
    profile_id = f"{backend}-{stack}"
    return {"schema_version": SCHEMA_VERSION, "engine": engine, "family": family,
            "backend": backend, "profile_id": profile_id, "system": system, "machine": machine,
            "python_version": python_minor, "python_minor": python_minor,
            "folder": f"{family}-{backend}-py{python_minor.replace('.', '')}-{stack}",
            "torch_version": torch_version, "torch_packages": torch_packages,
            "torch_index": index, "sdk_packages": sdk, "requirements": requirements,
            "compat_audiosr": engine == "audiosr", "prerequisites": prerequisites,
            "audiosr_compat_version": "0.0.7+sonora.4" if engine == "audiosr" else None,
            "sources": urls, "hardware_validation": "Requires an actual local operator probe; this profile is not evidence of a hardware test."}
