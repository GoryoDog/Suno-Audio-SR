#!/usr/bin/env python3
"""Sequential Apollo -> FullBand -> AudioSR -> HighBand WAV batch restoration.

Uses only Python's standard library. The packaged desktop installs/verifies each
engine and supplies its own Python interpreter; no model packages are imported
by this coordinator. Original files and prior attempts are never overwritten.
"""
from __future__ import annotations

import argparse
import array
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid


SCHEMA_VERSION = 1
GROUP_MARKER = "SONORA_BATCH_PROCESS_GROUP"
ENVIRONMENT_MARKER = ".sonora-environment.json"
STAGES = ("apollo_candidate", "apollo_fullband", "audiosr_candidate", "final_highband")
FILENAMES = ("01-apollo-candidate.wav", "02-apollo-fullband.wav", "03-audiosr-candidate.wav", "04-final.wav")
SUPPORTED_STEPS = (1, 2, 4, 5, 8, 10, 20, 25, 40, 50, 100, 125, 200)
QUALITY_NOTE = "Execution completion is not a perceptual-quality verdict. Audition the retained candidates and final output against the original; absence of diagnostic flags does not establish quality."


def emit(event: str, **data) -> None:
    print(json.dumps({"event": event, "operation": "batch", **data}, ensure_ascii=True, allow_nan=False), flush=True)


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def identity(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path: Path):
    def invalid(value):
        raise ValueError(f"Non-finite JSON value: {value}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid)


def file_digest(path: Path, controller=None) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            if controller:
                controller.check()
            result.update(block)
    return result.hexdigest()


def fingerprint(path: Path, controller=None) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular non-symlink file: {path}")
    return {"path": str(path), "sha256": file_digest(path, controller), "bytes": path.stat().st_size}


def write_new_json(path: Path, value) -> str:
    data = json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return hashlib.sha256(data).hexdigest()


def update_owned_json(path: Path, value, previous_sha: str | None) -> str:
    if previous_sha is None:
        return write_new_json(path, value)
    if path.is_symlink() or file_digest(path) != previous_sha:
        raise RuntimeError(f"Manifest changed during processing; refusing to overwrite it: {path}")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    digest = write_new_json(temporary, value)
    os.replace(temporary, path)
    return digest


def safe_child(root: Path, path: Path) -> Path:
    path = path.absolute()
    if not path.is_relative_to(root):
        raise ValueError(f"Output path escapes its assigned directory: {path}")
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError(f"Output symlinks/junctions are not allowed: {current}")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Resolved output path escapes its assigned directory: {path}")
    return path


def make_directory(root: Path, path: Path) -> Path:
    safe_child(root, path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def discover_inputs(root: Path, output: Path, recursive: bool, excluded_roots: tuple[Path, ...] = ()) -> tuple[list[Path], list[str]]:
    files, warnings = [], []
    excluded = (output, *excluded_roots)
    for current, directories, names in os.walk(root, followlinks=False):
        folder = Path(current)
        kept = []
        for name in sorted(directories, key=lambda s: (s.casefold(), s)):
            candidate = folder / name
            if candidate.is_symlink() or (hasattr(candidate, "is_junction") and candidate.is_junction()):
                warnings.append(f"Skipped linked directory: {candidate}")
            elif any(candidate == excluded_root or candidate.is_relative_to(excluded_root) for excluded_root in excluded):
                continue
            elif recursive:
                kept.append(name)
        directories[:] = kept
        for name in names:
            path = folder / name
            if path.suffix.casefold() != ".wav" or any(path == excluded_root or path.is_relative_to(excluded_root) for excluded_root in excluded):
                continue
            if path.is_symlink() or not path.is_file():
                warnings.append(f"Skipped linked/non-regular input: {path}")
                continue
            if not path.resolve().is_relative_to(root):
                warnings.append(f"Skipped input outside the input directory: {path}")
                continue
            files.append(path)
    return sorted(files, key=lambda p: (p.relative_to(root).as_posix().casefold(), p.relative_to(root).as_posix())), warnings


@contextmanager
def output_lock(root: Path, *, create: bool = True):
    path = safe_child(root, root / ".sonora-batch.lock")
    marker = b"Sonora batch lock v1\n"
    if create:
        try:
            with path.open("xb") as initial:
                initial.write(marker)
        except FileExistsError:
            pass
    elif not path.is_file():
        raise ValueError("The previous output has no recognized batch lock; refusing an uncertain recovery source.")
    handle = path.open("r+b")
    try:
        if handle.read() != marker:
            raise ValueError("The batch lock path contains an unrelated file; choose a different output directory.")
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Another batch is using this output directory.") from error
        yield
    finally:
        handle.close()  # OS releases the lock even after abnormal process exit.


class Interrupted(RuntimeError):
    pass


class Controller:
    def __init__(self):
        self.interrupted = False
        self.signal_number = None

    def check(self):
        if self.interrupted:
            raise Interrupted("Batch interrupted; completed stages and partial attempt files were retained.")

    @contextmanager
    def signals(self):
        previous = {}
        def handler(number, _frame):
            self.interrupted = True
            self.signal_number = number
        for number in (signal.SIGINT, signal.SIGTERM):
            previous[number] = signal.signal(number, handler)
        try:
            yield
        finally:
            for number, value in previous.items():
                signal.signal(number, value)


def clean_environment(threads: int) -> dict:
    environment = os.environ.copy()
    for key in list(environment):
        if key.upper() in ("PYTHONHOME", "PYTHONPATH"):
            environment.pop(key)
    environment.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS=str(threads))
    return environment


class Runner:
    def __init__(self, controller: Controller, package: Path, threads: int):
        self.controller, self.package, self.threads = controller, package, threads

    def run(self, command: list[str], stdout: Path, stderr: Path, **scope) -> list[dict]:
        self.controller.check()
        environment = clean_environment(self.threads)
        marker = environment.get(GROUP_MARKER)
        inherited = False
        if os.name != "nt":
            if marker == "self":
                if os.getpgrp() != os.getpid():
                    raise RuntimeError("Invalid native batch process-group marker.")
                inherited = True
                environment[GROUP_MARKER] = str(os.getpgrp())
            elif marker and marker.isdigit():
                if int(marker) != os.getpgrp():
                    raise RuntimeError("Inherited batch process group does not match the current process.")
                inherited = True
            else:
                environment[GROUP_MARKER] = "self"
        else:
            inherited = marker == "windows-job"
            if not inherited:
                environment.pop(GROUP_MARKER, None)
        options = {"start_new_session": not inherited} if os.name != "nt" else {
            "creationflags": 0 if inherited else subprocess.CREATE_NEW_PROCESS_GROUP
        }
        records, errors = [], []
        lines = queue.Queue()
        with stdout.open("xb") as out_log, stderr.open("xb") as err_log:
            process = subprocess.Popen(command, cwd=self.package, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False, **options)
            def copy(pipe, destination, parse):
                try:
                    for raw in iter(pipe.readline, b""):
                        destination.write(raw)
                        destination.flush()
                        if parse:
                            lines.put(raw)
                finally:
                    pipe.close()
            readers = [threading.Thread(target=copy, args=(process.stdout, out_log, True), daemon=True),
                       threading.Thread(target=copy, args=(process.stderr, err_log, False), daemon=True)]
            for reader in readers:
                reader.start()
            ended_at = None
            try:
                while process.poll() is None or any(r.is_alive() for r in readers) or not lines.empty():
                    self.controller.check()
                    if process.poll() is not None:
                        ended_at = ended_at or time.monotonic()
                        if time.monotonic() - ended_at > 5:
                            raise RuntimeError("A subprocess descendant retained an output pipe after its parent exited.")
                    try:
                        raw = lines.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if not raw.strip():
                        continue
                    try:
                        if len(raw) > 2 * 1024 * 1024:
                            raise ValueError("JSON event exceeds the protocol limit")
                        item = json.loads(raw.decode("utf-8"))
                        if not isinstance(item, dict):
                            raise ValueError("Expected a JSON object")
                        canonical(item)  # Reject NaN/Infinity accepted by default json.loads.
                    except (ValueError, UnicodeError) as error:
                        errors.append(f"Invalid subprocess JSON: {error}")
                        continue
                    event = item.get("event")
                    if event == "error":
                        errors.append(str(item.get("message", "Subprocess reported an error")))
                    elif event in ("progress", "warning"):
                        emit(event, phase="subprocess", **scope,
                             message=item.get("message", ""), child_value=item.get("value"))
                    else:
                        records.append(item)
                code = process.wait()
                if code or errors:
                    reason = "; ".join(errors[:5]) or f"Subprocess exited with code {code}; see {stderr}"
                    raise RuntimeError(reason)
                return records
            except BaseException:
                self.terminate_tree(process, inherited)
                raise
            finally:
                for reader in readers:
                    reader.join(timeout=2)

    @staticmethod
    def terminate_tree(process, inherited):
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        elif not inherited:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        elif process.poll() is None:
            process.terminate()  # Native launcher owns the enclosing process group.
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            if os.name != "nt" and not inherited:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.wait(timeout=3)
        finally:
            # A parent can exit on SIGTERM while a grandchild ignores it. The
            # direct invocation owns this whole group, including surviving
            # descendants. Native invocations are cleaned by the outer owner
            # after this coordinator has persisted its interruption summary.
            if os.name != "nt" and not inherited:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@dataclass
class PackageTools:
    root: Path
    desktop: tuple[str, ...]
    cli: tuple[str, ...]
    worker: Path

    @classmethod
    def discover(cls, root: Path):
        suffix = ".exe" if os.name == "nt" else ""
        def find(name):
            for folder in (root, root / "target" / "release", root / "target" / "debug"):
                candidate = folder / (name + suffix)
                if candidate.is_file():
                    return str(candidate.absolute())
            raise FileNotFoundError(f"Missing packaged executable: {name + suffix} in {root}")
        worker = root / "engines" / "worker.py"
        if not worker.is_file():
            raise FileNotFoundError(f"Missing model worker: {worker}")
        return cls(root, (find("sonora-restore"),), (find("sonora"),), worker)

    def fingerprints(self) -> dict:
        files = {"desktop_executable": Path(self.desktop[0]), "cli_executable": Path(self.cli[0]),
                 "batch_script": Path(__file__).resolve()}
        for path in sorted((self.root / "engines").glob("*.py")):
            files[path.relative_to(self.root).as_posix()] = path
        for name in ("engines/models.lock.json", "scripts/setup_engine.py", "scripts/build_audiosr_compat.py", "BUILD_INFO.json"):
            if (self.root / name).is_file():
                files[name] = self.root / name
        for path in sorted((self.root / "engines").glob("requirements*.txt")):
            files[path.relative_to(self.root).as_posix()] = path
        return {"commands": {"desktop": self.desktop, "cli": self.cli},
                "files": {name: {"path": str(path), "sha256": file_digest(path)} for name, path in sorted(files.items())}}


def inspect_float_wav(path: Path) -> dict:
    """Validate our float32 WAV outputs without scientific Python or wave's PCM-only reader."""
    with path.open("rb") as handle:
        header = handle.read(12)
        size = os.fstat(handle.fileno()).st_size
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError(f"Expected a RIFF float WAV output: {path}")
        end = int.from_bytes(header[4:8], "little") + 8
        if end > size:
            raise ValueError(f"Truncated WAV output: {path}")
        position, fmt, data = 12, None, None
        while position + 8 <= end:
            handle.seek(position)
            chunk = handle.read(8)
            length = int.from_bytes(chunk[4:8], "little")
            if position + 8 + length > end:
                raise ValueError(f"Truncated WAV chunk: {path}")
            if chunk[:4] == b"fmt ":
                if length < 16:
                    raise ValueError("Incomplete WAV format")
                fields = handle.read(min(length, 40))
                codec, channels, rate, _, alignment, bits = struct.unpack_from("<HHIIHH", fields)
                if codec == 0xFFFE and len(fields) >= 40:
                    codec = int.from_bytes(fields[24:26], "little")
                fmt = (codec, channels, rate, alignment, bits)
            elif chunk[:4] == b"data":
                data = (position + 8, length)
                break
            position += 8 + length + (length & 1)
        if fmt is None or data is None:
            raise ValueError(f"WAV is missing format/data: {path}")
        codec, channels, rate, alignment, bits = fmt
        offset, length = data
        if codec != 3 or bits != 32 or channels not in (1, 2) or alignment != channels * 4:
            raise ValueError(f"Pipeline output must be mono/stereo float32 WAV: {path}")
        if not 8000 <= rate <= 384000 or not length or length % alignment or length // 4 > 50_000_000:
            raise ValueError(f"Invalid WAV frame/rate/size contract: {path}")
        pcm = hashlib.sha256(struct.pack("<II", rate, channels))
        handle.seek(offset)
        remaining = length
        while remaining:
            raw = handle.read(min(262144, remaining))
            if not raw or len(raw) % 4:
                raise ValueError(f"Incomplete WAV samples: {path}")
            pcm.update(raw)
            values = array.array("f")
            values.frombytes(raw)
            if sys.byteorder != "little":
                values.byteswap()
            if any(not math.isfinite(value) for value in values):
                raise ValueError(f"WAV contains NaN/infinity: {path}")
            remaining -= len(raw)
        return {"sample_rate": rate, "channels": channels, "frames": length // alignment,
                "pcm_sha256": pcm.hexdigest()}


def environment_identity(result: dict, engine: str, *, require_paths: bool = True) -> dict:
    for key in ("verified", "ready", "installation_complete", "engine_import_verified"):
        if result.get(key) is not True:
            raise ValueError(f"{engine} environment is not {key}")
    if engine not in result.get("engines", []):
        raise ValueError(f"{engine} is not in the environment's verified ready-engine list")
    backend = result.get("backend")
    if backend not in ("cpu", "rocm", "cuda", "mps") or result.get("actual_device") != backend:
        raise ValueError(f"{engine} environment reports an inconsistent backend/device")
    python = Path(result.get("python", ""))
    if not python.is_absolute() or (require_paths and not python.is_file()):
        raise ValueError(f"{engine} installer did not return an existing absolute Python path")
    model_dir = Path(result.get("model_dir", ""))
    if not model_dir.is_absolute() or (require_paths and not model_dir.is_dir()):
        raise ValueError(f"{engine} installer did not return an existing absolute model cache")
    return {key: result.get(key) for key in ("python", "environment", "model_dir", "backend", "actual_device", "device",
                "profile_id", "package_versions", "torch_hip", "torch_device")}


def review_details(stages: list[dict]) -> dict:
    diagnostics = [{"stage": stage["name"], "engine": stage["candidate_diagnostics"]["engine"],
                    "flags": stage["candidate_diagnostics"]["flags"],
                    "warnings": stage["candidate_diagnostics"]["warnings"],
                    "result_path": stage["result_path"]}
                   for stage in stages if stage.get("candidate_diagnostics")]
    return {"review_required": any(item["flags"] for item in diagnostics),
            "candidate_diagnostics": diagnostics, "quality_note": QUALITY_NOTE}


class Batch:
    def __init__(self, args, tools: PackageTools, controller: Controller):
        self.args, self.tools, self.controller = args, tools, controller
        self.runner = Runner(controller, tools.root, args.threads)
        self.input = args.input_dir.resolve()
        self.output = args.output_dir.resolve()
        self.recovery_root = args.retry_failed_from.resolve() if args.retry_failed_from else None
        self.recovery_source = None
        self.previous_files = {}
        self.previous_engines = {}
        self.configuration = {key: getattr(args, key) for key in (
            "backend", "apollo_strength", "audiosr_strength", "cutoff", "transition", "residual_db",
            "ceiling_dbfs", "remove_dc", "audiosr_steps", "seed", "threads")}
        self.configuration.update(runtime_dir=str(args.runtime_dir.resolve()) if args.runtime_dir else None,
                                  model_dir=str(args.model_dir.resolve()) if args.model_dir else None)
        self.configuration_sha = identity(self.configuration)
        self.tool_fingerprints = tools.fingerprints()
        self.tools_sha = identity(self.tool_fingerprints)
        self.registry = read_json(tools.root / "engines" / "models.lock.json")["engines"]
        self.engines = {}
        self.executed_stages = 0
        self.run_dir = None
        self.results = []

    def install(self):
        for engine in ("apollo", "audiosr"):
            command = [*self.tools.desktop, "--install-engine", engine, "--backend", self.args.backend, "--json"]
            for flag, value in (("--runtime-dir", self.args.runtime_dir), ("--model-dir", self.args.model_dir)):
                if value:
                    command.extend((flag, str(value.resolve())))
            records = self.runner.run(command, self.run_dir / f"install-{engine}.stdout.jsonl",
                                      self.run_dir / f"install-{engine}.stderr.log", phase_name="install", engine=engine)
            results = [item for item in records if item.get("event") == "result" and item.get("operation") == "install"]
            if len(results) != 1 or results[0].get("engine") != engine:
                raise RuntimeError(f"Installer did not return exactly one result for {engine}")
            result = results[0]
            stable = environment_identity(result, engine)
            if self.args.backend != "auto" and result["backend"] != self.args.backend:
                raise RuntimeError(f"{engine} silently changed the explicitly requested backend")
            if result["backend"] != "cpu" and result.get("cpu_fallback"):
                raise RuntimeError(f"{engine} reported an unexpected CPU fallback")
            if self.args.backend == "auto" and result["backend"] == "cpu":
                emit("warning", engine=engine, message="Automatic backend selection chose CPU. " + str(result.get("selection_reason") or "No GPU was selected by the managed installer."))
            result_path = self.run_dir / f"install-{engine}.result.json"
            write_new_json(result_path, result)
            self.engines[engine] = {"result": result, "identity": stable, "identity_sha256": identity(stable),
                                    "result_path": str(result_path)}

    def state(self, *, require_engines: bool = True):
        path = safe_child(self.output, self.output / "batch-state.json")
        if path.exists():
            if not self.args.resume:
                raise RuntimeError("This output directory contains a batch; use --resume or a new output directory.")
            state = read_json(path)
            if state.get("kind") != "sonora-batch-state" or state.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("Existing batch state is not a recognized Sonora manifest")
            if state.get("input_dir") != str(self.input):
                raise ValueError("Resume input-directory mismatch")
            if state.get("configuration_sha256") != self.configuration_sha or state.get("configuration") != self.configuration:
                raise ValueError("Resume configuration mismatch; choose the original settings or a new output directory.")
            if state.get("recovery_source") != self.recovery_source:
                raise ValueError("Resume recovery-source mismatch; retain the same --retry-failed-from source and its unchanged manifests.")
            if state.get("tools_sha256") != self.tools_sha:
                raise ValueError("Resume tool fingerprint mismatch; use a new output directory for the changed package.")
            self.engines = state["engines"]
            for engine in ("apollo", "audiosr") if require_engines else ():
                stored = self.engines[engine]
                marker = Path(stored["result"]["environment"]) / ENVIRONMENT_MARKER
                current = environment_identity(read_json(marker), engine)
                if identity(current) != stored["identity_sha256"]:
                    raise ValueError(f"Resume {engine} environment fingerprint mismatch; use a new output directory.")
            return
        if require_engines:
            self.install()
        write_new_json(path, {"kind": "sonora-batch-state", "schema_version": SCHEMA_VERSION,
                             "input_dir": str(self.input), "configuration": self.configuration,
                             "configuration_sha256": self.configuration_sha, "tools_sha256": self.tools_sha,
                             "tool_fingerprints": self.tool_fingerprints, "engines": self.engines,
                             "recovery_source": self.recovery_source})

    def verify_artifact(self, root: Path, record: dict):
        path = safe_child(root, Path(record["path"]))
        if fingerprint(path, self.controller) != record:
            raise ValueError(f"Resume output hash mismatch: {path}")

    def resume_manifest(self, folder: Path, path: Path, source: dict, *, tools_sha: str | None = None) -> dict:
        expected_tools_sha = self.tools_sha if tools_sha is None else tools_sha
        manifest = read_json(path)
        if manifest.get("kind") != "sonora-batch-file" or manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Existing per-file manifest is not recognized")
        if manifest.get("source") != source:
            raise ValueError("Resume source fingerprint mismatch; original audio changed")
        if manifest.get("configuration_sha256") != self.configuration_sha or manifest.get("configuration") != self.configuration:
            raise ValueError("Resume configuration mismatch in the per-file manifest")
        if manifest.get("tools_sha256") != expected_tools_sha:
            raise ValueError("Resume tool fingerprint mismatch in the per-file manifest")
        stages = manifest.get("stages", [])
        if len(stages) > len(STAGES):
            raise ValueError("Unexpected completed stage count")
        upstream = {k: source[k] for k in ("path", "sha256", "bytes")}
        for expected, stage in zip(STAGES, stages):
            if stage.get("name") != expected or stage.get("status") != "completed" or stage.get("input") != upstream:
                raise ValueError("Resume stage ordering/input provenance mismatch")
            self.verify_artifact(folder, stage["record"])
            saved = read_json(Path(stage["record"]["path"]))
            if saved != {k: value for k, value in stage.items() if k != "record"}:
                raise ValueError("Resume stage record mismatch")
            if saved.get("configuration_sha256") != self.configuration_sha or saved.get("tools_sha256") != expected_tools_sha:
                raise ValueError("Resume stage fingerprint mismatch")
            for artifact in stage["artifacts"]:
                self.verify_artifact(folder, artifact)
            self.verify_artifact(folder, stage["output"])
            inspect_float_wav(Path(stage["output"]["path"]))
            upstream = stage["output"]
        return manifest

    def validate_worker(self, records: list[dict], engine: str, output: Path, audio: dict, *, installed: dict | None = None) -> dict:
        results = [item for item in records if item.get("event") == "result"]
        if len(results) != 1:
            raise RuntimeError(f"Expected exactly one {engine} worker result")
        result = results[0]
        installed = self.engines[engine]["result"] if installed is None else installed
        if result.get("engine") != engine or Path(result.get("output", "")).absolute() != output:
            raise ValueError("Worker engine/output path mismatch")
        if result.get("actual_device") != installed["backend"] or result.get("backend") != installed["backend"] or result.get("cpu_fallback") is not False:
            raise ValueError("Worker backend changed or used a silent fallback")
        if any(result.get(key) != audio[key] for key in ("sample_rate", "channels", "frames")):
            raise ValueError("Worker metadata does not match the written WAV")
        pinned = self.registry[engine]
        weights = sorted(item["sha256"] for item in pinned["artifacts"] if item["kind"] == "weights")
        if result.get("model_revision") != pinned["model_revision"] or sorted(result.get("weights_sha256", [])) != weights:
            raise ValueError("Worker model provenance differs from the pinned registry")
        if audio["sample_rate"] != pinned["sample_rate"] or (engine == "audiosr" and audio["channels"] != 1):
            raise ValueError("Worker sample rate/channel contract is inconsistent")
        if engine == "audiosr" and result.get("steps") != self.args.audiosr_steps:
            raise ValueError("AudioSR returned a different sampling-step count")
        if result.get("seed") != self.args.seed:
            raise ValueError("Worker returned a different random seed")
        diagnostics = result.get("candidate_diagnostics", {})
        if not isinstance(diagnostics, dict) or diagnostics.get("engine") != engine:
            raise ValueError("Worker did not retain candidate diagnostics for this engine")
        for key in ("flags", "warnings"):
            if not isinstance(diagnostics.get(key), list) or any(not isinstance(item, str) for item in diagnostics[key]):
                raise ValueError(f"Worker candidate diagnostics have invalid {key}")
        return result

    def previous_manifest(self, path: Path) -> dict:
        """Validate retained results against their original provenance, never relabel it."""
        relative = path.relative_to(self.input).as_posix()
        folder = safe_child(self.recovery_root, self.recovery_root / relative)
        manifest_path = safe_child(folder, folder / "manifest.json")
        if not manifest_path.is_file():
            raise ValueError(f"Recovery has no previous per-file manifest for {relative}; refusing an unknown input.")
        source = fingerprint(path, self.controller)
        source["relative_path"] = relative
        manifest = self.resume_manifest(folder, manifest_path, source,
                                        tools_sha=self.recovery_source["tools_sha256"])
        if manifest.get("status") not in ("completed", "failed", "interrupted", "running"):
            raise ValueError(f"Recovery has an unknown previous status for {relative}")
        if manifest["status"] == "completed" and len(manifest["stages"]) != 4:
            raise ValueError(f"Recovery completed manifest does not contain all four stages: {relative}")

        def argument(command, name):
            if not isinstance(command, list) or command.count(name) != 1:
                raise ValueError(f"Recovery stage command has an invalid {name}")
            index = command.index(name)
            if index + 1 >= len(command):
                raise ValueError(f"Recovery stage command is missing a value for {name}")
            return command[index + 1]

        for number, stage in enumerate(manifest["stages"]):
            if stage.get("source_sha256") != source["sha256"]:
                raise ValueError("Recovery stage source fingerprint is inconsistent")
            output = Path(stage["output"]["path"])
            audio = inspect_float_wav(output)
            result_path = safe_child(folder, Path(stage["result_path"]))
            artifact_paths = {item["path"] for item in stage["artifacts"]}
            if str(result_path) not in artifact_paths or file_digest(result_path, self.controller) != stage.get("result_sha256"):
                raise ValueError("Recovery worker/result provenance is inconsistent")
            result = read_json(result_path)
            command = stage.get("command")
            if Path(argument(command, "--output")).absolute() != output:
                raise ValueError("Recovery command output differs from its retained WAV")
            if number % 2 == 0:
                engine = "apollo" if number == 0 else "audiosr"
                stored = self.previous_engines[engine]
                if stage.get("engine_identity_sha256") != stored["identity_sha256"]:
                    raise ValueError("Recovery worker environment provenance is inconsistent")
                if argument(command, "--engine") != engine or Path(argument(command, "--input")).absolute() != Path(stage["input"]["path"]):
                    raise ValueError("Recovery worker command input/engine provenance is inconsistent")
                validated = self.validate_worker([result], engine, output, audio, installed=stored["result"])
                if stage.get("candidate_diagnostics") != validated["candidate_diagnostics"]:
                    raise ValueError("Recovery worker diagnostics differ from the retained manifest")
            else:
                report_path = safe_child(folder, Path(stage["report_path"]))
                if str(report_path) not in artifact_paths or file_digest(report_path, self.controller) != stage.get("report_sha256"):
                    raise ValueError("Recovery fusion report fingerprint is inconsistent")
                report = read_json(report_path)
                if Path(result.get("output", "")).absolute() != output or Path(result.get("report", "")).absolute() != report_path:
                    raise ValueError("Recovery fusion result output/report path is inconsistent")
                if report.get("output_pcm_sha256") != audio["pcm_sha256"] or any(
                        report.get("output", {}).get(key) != audio[key] for key in ("sample_rate", "channels", "frames")):
                    raise ValueError("Recovery fusion report differs from the retained WAV")
                candidate = Path(stage["input"]["path"])
                if Path(argument(command, "--candidate")).absolute() != candidate or report.get("candidate_pcm_sha256") != inspect_float_wav(candidate)["pcm_sha256"]:
                    raise ValueError("Recovery fusion report used a different candidate")
                baseline = Path(source["path"]) if number == 1 else Path(manifest["stages"][1]["output"]["path"])
                if Path(argument(command, "restore")).absolute() != baseline:
                    raise ValueError("Recovery fusion command used a different baseline")
                if number == 3 and report.get("input_pcm_sha256") != inspect_float_wav(baseline)["pcm_sha256"]:
                    raise ValueError("Recovery final fusion did not use the retained Apollo intermediate")
                expected = {"mode": "full_band" if number == 1 else "high_band",
                            "strength": self.args.apollo_strength if number == 1 else self.args.audiosr_strength,
                            "cutoff_hz": self.args.cutoff, "transition_hz": self.args.transition,
                            "max_residual_db": self.args.residual_db, "ceiling_dbfs": self.args.ceiling_dbfs,
                            "remove_dc": self.args.remove_dc}
                options = report.get("options", {})
                for key, wanted in expected.items():
                    actual = options.get(key)
                    matches = (isinstance(actual, (float, int)) and math.isclose(actual, wanted, rel_tol=1e-6, abs_tol=1e-6)
                               if isinstance(wanted, float) else actual == wanted)
                    if not matches:
                        raise ValueError(f"Recovery fusion report used different {key}")
        if manifest.get("status") == "completed" and manifest.get("final_output") != manifest["stages"][-1]["output"]["path"]:
            raise ValueError("Recovery completed manifest points to a different final output")
        return manifest

    def prepare_recovery(self, inputs: list[Path]):
        if self.recovery_root is None:
            return
        state_path = safe_child(self.recovery_root, self.recovery_root / "batch-state.json")
        state = read_json(state_path)
        if state.get("kind") != "sonora-batch-state" or state.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Recovery source is not a recognized batch state")
        if state.get("input_dir") != str(self.input):
            raise ValueError("Recovery input-directory mismatch")
        if state.get("configuration_sha256") != self.configuration_sha or state.get("configuration") != self.configuration:
            raise ValueError("Recovery configuration mismatch; use the previous settings.")
        previous_tools = state.get("tool_fingerprints")
        if not isinstance(previous_tools, dict) or identity(previous_tools) != state.get("tools_sha256"):
            raise ValueError("Recovery source tool provenance is inconsistent")
        registry = previous_tools.get("files", {}).get("engines/models.lock.json", {})
        current_registry = (self.tools.root / "engines/models.lock.json").read_bytes()
        registry_lf = current_registry.replace(b"\r\n", b"\n")
        # Windows release checkout uses CRLF. Only exact line-ending variants
        # are compatible; JSON whitespace/content changes remain significant.
        compatible_registry_hashes = {hashlib.sha256(value).hexdigest() for value in
                                      (current_registry, registry_lf, registry_lf.replace(b"\n", b"\r\n"))}
        if registry.get("sha256") not in compatible_registry_hashes:
            raise ValueError("Recovery source model registry differs from the current pinned models")
        self.previous_engines = state.get("engines", {})
        for engine in ("apollo", "audiosr"):
            stored = self.previous_engines.get(engine, {})
            stable = environment_identity(stored.get("result", {}), engine, require_paths=False)
            if stable != stored.get("identity") or identity(stable) != stored.get("identity_sha256"):
                raise ValueError(f"Recovery {engine} environment provenance is inconsistent")
        self.recovery_source = {"kind": "sonora-batch-retry-source", "schema_version": SCHEMA_VERSION,
                                "output_dir": str(self.recovery_root), "batch_state": fingerprint(state_path, self.controller),
                                "configuration_sha256": self.configuration_sha,
                                "tools_sha256": state["tools_sha256"], "manifests": {}}
        for path in inputs:
            self.controller.check()
            relative = path.relative_to(self.input).as_posix()
            emit("progress", phase="recovery_verify", relative_input=relative,
                 message="Checking the previous manifest, retained WAVs and provenance before selecting a retry.")
            manifest = self.previous_manifest(path)
            manifest_path = self.recovery_root / relative / "manifest.json"
            self.recovery_source["manifests"][relative] = fingerprint(manifest_path, self.controller)
            self.previous_files[relative] = manifest

    def verify_recovery_source(self):
        if self.recovery_source is None:
            return
        for item in (self.recovery_source["batch_state"], *self.recovery_source["manifests"].values()):
            if fingerprint(Path(item["path"]), self.controller) != item:
                raise ValueError("Recovery source state/manifest changed; completed prior outputs were not adopted.")

    def stage(self, folder: Path, attempt: Path, number: int, source: dict, input_record: dict, stages: list[dict]) -> dict:
        name = STAGES[number]
        input_path = Path(input_record["path"])
        if fingerprint(input_path, self.controller) != input_record or fingerprint(Path(source["path"]), self.controller) != {k: source[k] for k in ("path", "sha256", "bytes")}:
            raise ValueError("Input audio changed before the stage started")
        output = safe_child(folder, attempt / FILENAMES[number])
        stem = output.with_suffix("")
        stdout, stderr = Path(str(stem) + ".stdout.jsonl"), Path(str(stem) + ".stderr.log")
        result_path, report_path = Path(str(stem) + ".result.json"), None
        engine = "apollo" if number == 0 else "audiosr" if number == 2 else None
        if engine:
            environment = self.engines[engine]["result"]
            # Keep the returned venv path verbatim: resolving its symlink could
            # execute the base interpreter without the installed model packages.
            command = [environment["python"], str(self.tools.worker), "infer", "--engine", engine,
                       "--input", str(input_path), "--output", str(output), "--model-dir", environment["model_dir"],
                       "--device", environment["backend"], "--threads", str(self.args.threads),
                       "--seed", str(self.args.seed), "--cutoff", str(self.args.cutoff)]
            if engine == "audiosr":
                command.extend(("--steps", str(self.args.audiosr_steps)))
        else:
            baseline = Path(source["path"]) if number == 1 else Path(stages[1]["output"]["path"])
            baseline_record = fingerprint(baseline, self.controller)
            report_path = Path(str(stem) + ".report.json")
            command = [*self.tools.cli, "restore", str(baseline), "--candidate", str(input_path), "--output", str(output),
                       "--report", str(report_path), "--mode", "full-band" if number == 1 else "high-band",
                       "--strength", str(self.args.apollo_strength if number == 1 else self.args.audiosr_strength),
                       "--cutoff", str(self.args.cutoff), "--transition", str(self.args.transition),
                       "--residual-db", str(self.args.residual_db), "--ceiling-dbfs", str(self.args.ceiling_dbfs)]
            if self.args.remove_dc:
                command.append("--remove-dc")
        emit("progress", phase="stage_start", stage=name, relative_input=source["relative_path"],
             value=number / 4, message=f"Starting {name}")
        self.executed_stages += 1
        records = self.runner.run(command, stdout, stderr, stage=name, relative_input=source["relative_path"])
        audio = inspect_float_wav(output)
        if engine:
            result = self.validate_worker(records, engine, output, audio)
        else:
            candidates = [item for item in records if "output" in item and "report" in item]
            if len(candidates) != 1:
                raise ValueError("Fusion CLI did not return exactly one output/report record")
            result = candidates[0]
            if Path(result["output"]).absolute() != output or Path(result["report"]).absolute() != report_path:
                raise ValueError("Fusion CLI returned different output/report paths")
            report = read_json(report_path)
            if report.get("output_pcm_sha256") != audio["pcm_sha256"]:
                raise ValueError("Fusion report PCM hash does not match the WAV")
            if any(report.get("output", {}).get(key) != audio[key] for key in ("sample_rate", "channels", "frames")):
                raise ValueError("Fusion report metadata differs from the WAV")
            if any(result.get(key) != audio[key] for key in ("sample_rate", "frames")):
                raise ValueError("Fusion CLI metadata differs from the WAV")
            expected_options = {"mode": "full_band" if number == 1 else "high_band",
                                "strength": self.args.apollo_strength if number == 1 else self.args.audiosr_strength,
                                "cutoff_hz": self.args.cutoff, "transition_hz": self.args.transition,
                                "max_residual_db": self.args.residual_db, "ceiling_dbfs": self.args.ceiling_dbfs,
                                "remove_dc": self.args.remove_dc}
            options = report.get("options", {})
            for key, wanted in expected_options.items():
                actual = options.get(key)
                if isinstance(wanted, float):
                    matches = isinstance(actual, (float, int)) and math.isclose(actual, wanted, rel_tol=1e-6, abs_tol=1e-6)
                else:
                    matches = actual == wanted
                if not matches:
                    raise ValueError(f"Fusion report used different {key}")
            if report.get("candidate_pcm_sha256") != inspect_float_wav(input_path)["pcm_sha256"]:
                raise ValueError("Fusion report did not use the retained candidate")
            if fingerprint(baseline, self.controller) != baseline_record:
                raise ValueError("Fusion baseline changed while the stage was running")
        if fingerprint(input_path, self.controller) != input_record or fingerprint(Path(source["path"]), self.controller) != {k: source[k] for k in ("path", "sha256", "bytes")}:
            raise ValueError("Input audio changed while the stage was running; output is not committed")
        if identity(self.tools.fingerprints()) != self.tools_sha:
            raise ValueError("Package tools changed during the stage; output is not committed")
        write_new_json(result_path, result)
        artifacts = [fingerprint(path, self.controller) for path in (output, stdout, stderr, result_path)]
        if report_path:
            artifacts.append(fingerprint(report_path, self.controller))
        record = {"name": name, "status": "completed", "input": input_record,
                  "output": fingerprint(output, self.controller), "command": command,
                  "result_path": str(result_path), "result_sha256": file_digest(result_path),
                  "report_path": str(report_path) if report_path else None,
                  "report_sha256": file_digest(report_path) if report_path else None,
                  "configuration_sha256": self.configuration_sha, "tools_sha256": self.tools_sha,
                  "source_sha256": source["sha256"], "artifacts": artifacts,
                  "engine_identity_sha256": self.engines[engine]["identity_sha256"] if engine else None,
                  "candidate_diagnostics": result["candidate_diagnostics"] if engine else None}
        record_path = Path(str(stem) + ".stage.json")
        write_new_json(record_path, record)
        record["record"] = fingerprint(record_path, self.controller)
        return record

    def process_file(self, path: Path) -> dict:
        relative = path.relative_to(self.input)
        previous = self.previous_files.get(relative.as_posix())
        if previous is not None and previous["status"] == "completed":
            self.verify_recovery_source()
            retained = self.previous_manifest(path)
            emit("progress", phase="file_skipped", relative_input=relative.as_posix(),
                 message="Verified completed previous outputs; retained their original paths and provenance.")
            return {"relative_input": relative.as_posix(), "status": "skipped",
                    "manifest": str(self.recovery_root / relative / "manifest.json"),
                    "final_output": retained["stages"][-1]["output"]["path"],
                    "reused_previous_completed": True, "previous_output_dir": str(self.recovery_root),
                    **review_details(retained["stages"])}
        folder = safe_child(self.output, self.output / relative)
        manifest_path = folder / "manifest.json"
        source = fingerprint(path, self.controller)
        source["relative_path"] = relative.as_posix()
        if previous is not None and source != previous["source"]:
            raise ValueError("Recovery source input changed after selection")
        previous_sha = None
        if manifest_path.exists():
            if not self.args.resume:
                raise ValueError("Existing file output requires --resume or a new output directory")
            safe_child(self.output, manifest_path)
            manifest = self.resume_manifest(folder, manifest_path, source)
            if len(manifest["stages"]) == 4 and manifest.get("status") == "completed":
                emit("progress", phase="file_skipped", relative_input=relative.as_posix(), message="Verified completed outputs; skipped all four stages.")
                return {"relative_input": relative.as_posix(), "status": "skipped", "manifest": str(manifest_path),
                        "final_output": manifest["stages"][-1]["output"]["path"], **review_details(manifest["stages"])}
            previous_sha = file_digest(manifest_path)
        else:
            make_directory(self.output, folder)
            manifest = {"kind": "sonora-batch-file", "schema_version": SCHEMA_VERSION,
                        "status": "running", "source": source, "configuration": self.configuration,
                        "configuration_sha256": self.configuration_sha, "tools_sha256": self.tools_sha, "stages": []}
            if previous is not None:
                manifest["retry_source"] = {"output_dir": str(self.recovery_root),
                                             "manifest": self.recovery_source["manifests"][relative.as_posix()],
                                             "previous_status": previous["status"],
                                             "completed_stages_in_previous_attempt": len(previous["stages"]),
                                             "previous_stages_reused": False}
        attempt_number = 1
        while (folder / f"attempt-{attempt_number:04d}").exists() or (folder / f"attempt-{attempt_number:04d}").is_symlink():
            attempt_number += 1
        attempt = safe_child(folder, folder / f"attempt-{attempt_number:04d}")
        attempt.mkdir(exist_ok=False)
        manifest["status"] = "running"
        manifest.pop("error", None)
        manifest.update(review_details(manifest["stages"]))
        previous_sha = update_owned_json(manifest_path, manifest, previous_sha)
        try:
            for number in range(len(manifest["stages"]), 4):
                upstream = manifest["stages"][-1]["output"] if number else {k: source[k] for k in ("path", "sha256", "bytes")}
                record = self.stage(folder, attempt, number, source, upstream, manifest["stages"])
                manifest["stages"].append(record)
                manifest.update(review_details(manifest["stages"]))
                previous_sha = update_owned_json(manifest_path, manifest, previous_sha)
            manifest["status"] = "completed"
            manifest["final_output"] = manifest["stages"][-1]["output"]["path"]
            update_owned_json(manifest_path, manifest, previous_sha)
            return {"relative_input": relative.as_posix(), "status": "processed", "manifest": str(manifest_path),
                    "final_output": manifest["final_output"], **review_details(manifest["stages"])}
        except (Exception, KeyboardInterrupt) as error:
            manifest["status"] = "interrupted" if isinstance(error, (Interrupted, KeyboardInterrupt)) else "failed"
            manifest["error"] = str(error)
            update_owned_json(manifest_path, manifest, previous_sha)
            raise

    def run(self) -> tuple[int, dict]:
        if not self.input.is_dir() or self.input == self.output:
            raise ValueError("Input must be a directory, and output must be a different directory.")
        if self.args.output_dir.is_symlink() or (hasattr(self.args.output_dir, "is_junction") and self.args.output_dir.is_junction()):
            raise ValueError("Output directory must not be a symlink/junction")
        if self.recovery_root is not None:
            if not self.recovery_root.is_dir() or self.args.retry_failed_from.is_symlink() or (
                    hasattr(self.args.retry_failed_from, "is_junction") and self.args.retry_failed_from.is_junction()):
                raise ValueError("Recovery output must be an existing non-linked batch directory")
            if self.output == self.recovery_root or self.output.is_relative_to(self.recovery_root) or self.recovery_root.is_relative_to(self.output):
                raise ValueError("Recovery requires a separate output directory, outside the previous output tree")
        inputs, warnings = discover_inputs(self.input, self.output, self.args.recursive,
                                           (self.recovery_root,) if self.recovery_root else ())
        for message in warnings:
            emit("warning", message=message)
        self.output.mkdir(parents=True, exist_ok=True)
        summary = {"schema_version": SCHEMA_VERSION, "operation": "batch", "status": "completed",
                   "input_dir": str(self.input), "output_dir": str(self.output), "discovered": len(inputs),
                   "processed": 0, "skipped": 0, "failed": 0, "interrupted": 0, "blocked": 0,
                   "executed_stages": 0, "review_required": 0, "quality_note": QUALITY_NOTE,
                   "files": self.results, "configuration": self.configuration}
        recovery_lock = output_lock(self.recovery_root, create=False) if self.recovery_root else nullcontext()
        with output_lock(self.output), recovery_lock:
            runs = make_directory(self.output, self.output / "batch-runs")
            self.run_dir = safe_child(runs, runs / uuid.uuid4().hex)
            self.run_dir.mkdir(exist_ok=False)
            try:
                self.controller.check()
                if not inputs:
                    raise ValueError("No WAV files found in the selected input directory. Check the path or use --recursive for subfolders.")
                else:
                    self.prepare_recovery(inputs)
                    if self.recovery_source is not None:
                        summary["retry_failed_from"] = self.recovery_source
                    require_engines = any(self.previous_files.get(path.relative_to(self.input).as_posix(), {}).get("status") != "completed" for path in inputs)
                    self.state(require_engines=require_engines)
                for path in inputs:
                    self.controller.check()
                    try:
                        result = self.process_file(path)
                    except Interrupted as error:
                        result = {"relative_input": path.relative_to(self.input).as_posix(), "status": "interrupted", "error": str(error)}
                        self.results.append(result)
                        summary["interrupted"] += 1
                        raise
                    except Exception as error:
                        result = {"relative_input": path.relative_to(self.input).as_posix(), "status": "failed", "error": f"{type(error).__name__}: {error}"}
                        emit("error", relative_input=result["relative_input"], message=result["error"])
                        manifest_path = self.output / path.relative_to(self.input) / "manifest.json"
                        try:
                            safe_child(self.output, manifest_path)
                            retained = read_json(manifest_path)
                            if retained.get("kind") == "sonora-batch-file":
                                result.update(manifest=str(manifest_path), **review_details(retained["stages"]))
                        except (OSError, ValueError, KeyError, TypeError):
                            pass
                    self.results.append(result)
                    summary[result["status"]] += 1
                    if result["status"] == "failed" and self.args.fail_fast:
                        break
                if summary["failed"]:
                    summary["status"] = "failed"
                self.verify_recovery_source()
            except Interrupted as error:
                summary.update(status="interrupted", error=str(error))
                emit("error", message=str(error), interrupted=True)
            except Exception as error:
                summary.update(status="failed", error=f"{type(error).__name__}: {error}")
                emit("error", message=summary["error"])
            summary["blocked"] = len(inputs) - len(self.results)
            summary["executed_stages"] = self.executed_stages
            summary["review_required"] = sum(bool(item.get("review_required")) for item in self.results)
            summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            summary_path = self.run_dir / "summary.json"
            summary["summary"] = str(summary_path)
            write_new_json(summary_path, summary)
        code = 130 if summary["status"] == "interrupted" else 1 if summary["status"] == "failed" else 0
        return code, summary


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--input-dir", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--package-dir", type=Path, default=Path(__file__).resolve().parents[1])
    result.add_argument("--retry-failed-from", type=Path,
                        help="Read-only previous batch output: retain verified completed tracks, recompute incomplete tracks in a separate output directory")
    result.add_argument("--backend", choices=("auto", "cpu", "rocm", "cuda", "mps"), default="auto")
    for name in ("recursive", "resume", "fail-fast", "remove-dc"):
        result.add_argument("--" + name, action="store_true")
    for name in ("runtime-dir", "model-dir"):
        result.add_argument("--" + name, type=Path)
    for name, default in (("apollo-strength", .25), ("audiosr-strength", .25), ("cutoff", 12000),
                          ("transition", 2000), ("residual-db", -12), ("ceiling-dbfs", -1)):
        result.add_argument("--" + name, type=float, default=float(default))
    result.add_argument("--audiosr-steps", type=int, choices=SUPPORTED_STEPS, default=50)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--threads", type=int, default=4)
    return result


def validate_options(args):
    for key, low, high in (("apollo_strength", 0, 1), ("audiosr_strength", 0, 1), ("cutoff", 2000, 16000),
                           ("transition", 100, 12000), ("residual_db", -60, 0), ("ceiling_dbfs", -24, 0)):
        value = getattr(args, key)
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{key} must be finite and between {low} and {high}")
    if args.cutoff + args.transition >= 24000:
        raise ValueError("Cutoff plus transition must be below the 48kHz output Nyquist frequency")
    if not 1 <= args.threads <= 64 or not 0 <= args.seed <= 2**31 - 1:
        raise ValueError("Threads must be1..64 and seed must be0..2^31-1")


def main(argv=None, *, tools: PackageTools | None = None) -> int:
    try:
        args = parser().parse_args(argv)
        validate_options(args)
        controller = Controller()
        with controller.signals():
            batch = Batch(args, tools or PackageTools.discover(args.package_dir.resolve()), controller)
            code, result = batch.run()
        emit("result", **{key: value for key, value in result.items() if key != "operation"})
        return code
    except (Exception, KeyboardInterrupt) as error:
        interrupted = isinstance(error, (Interrupted, KeyboardInterrupt))
        emit("error", message=f"{type(error).__name__}: {error}", interrupted=interrupted)
        emit("result", status="interrupted" if interrupted else "failed", processed=0, skipped=0,
             failed=0, interrupted=int(interrupted), blocked=0, executed_stages=0, files=[], error=str(error))
        return 130 if interrupted else 1


if __name__ == "__main__":
    raise SystemExit(main())
