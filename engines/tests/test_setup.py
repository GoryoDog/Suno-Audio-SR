import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import venv
from unittest.mock import patch

from engines import backend_profiles as profiles
from scripts import setup_engine as setup

REPO = Path(__file__).resolve().parents[2]


class ProfileTests(unittest.TestCase):
    def test_windows_rocm_uses_actual_official_cp312_wheels(self):
        plan = profiles.profile("universr", "rocm", system="Windows", machine="AMD64")
        self.assertEqual(plan["python_minor"], "3.12")
        self.assertEqual(len(plan["sdk_packages"]), 4)
        self.assertTrue(all(url.startswith("https://repo.radeon.com/") for url in plan["torch_packages"]))
        self.assertTrue(all("cp312-cp312-win_amd64.whl" in url for url in plan["torch_packages"]))

    def test_backend_environments_are_separate(self):
        folders = {profiles.profile("apollo", backend, system="Windows", machine="AMD64")["folder"] for backend in ("cpu", "cuda", "rocm")}
        self.assertEqual(len(folders), 3)

    def test_rocm_does_not_accept_unsupported_platform(self):
        with self.assertRaises(ValueError):
            profiles.profile("apollo", "rocm", system="Darwin", machine="arm64")

    def test_audiosr_uses_explicit_compatibility_distribution(self):
        plan = profiles.profile("audiosr", "rocm", system="Windows", machine="AMD64")
        self.assertTrue(plan["compat_audiosr"])
        self.assertEqual(plan["requirements"], "requirements-audiosr-compat.txt")
        self.assertEqual(plan["python_minor"], "3.12")

    def test_zero_gpu_explicit_rocm_plan_never_becomes_cpu(self):
        args = setup.argument_parser().parse_args(["--engine", "apollo", "--backend", "rocm", "--plan"])
        with patch.object(profiles.platform, "machine", return_value="x86_64"):
            plan = setup.make_plan(args, hardware={"system": "Linux", "devices": [], "warnings": []})
        self.assertEqual(plan["resolved_backend"], "rocm")
        self.assertEqual(plan["device"], "cuda")
        self.assertFalse(plan["verified"])

    def test_zero_gpu_install_errors_before_any_download(self):
        args = setup.argument_parser().parse_args(["--engine", "apollo", "--backend", "rocm"])
        with tempfile.TemporaryDirectory() as directory, patch.object(profiles.platform, "machine", return_value="x86_64"):
            args.venv = Path(directory) / "fresh"
            plan = setup.make_plan(args, hardware={"system": "Linux", "devices": [], "warnings": []})
            with patch.object(setup.sys, "version_info", (3, 12)), patch.object(setup.Reporter, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "not replaced with CPU"):
                    setup.install(plan, args, setup.Reporter(True))
            run.assert_not_called()
            self.assertFalse(args.venv.exists())

    def test_auto_amd_discovery_is_a_candidate_not_a_verified_gpu(self):
        backend, reason = profiles.choose_backend("auto", {"system": "Windows", "devices": [{"vendor": "amd"}]})
        self.assertEqual(backend, "rocm")
        self.assertIn("must still pass", reason)


class InstallerSafetyTests(unittest.TestCase):
    def test_audiosr_import_failure_stops_before_weights_and_keeps_pending_marker(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(profiles.platform, "machine", return_value="x86_64"):
            root = Path(directory)
            args = setup.argument_parser().parse_args(["--engine", "audiosr", "--backend", "cpu", "--prepare", "--venv", str(root / "managed")])
            plan = setup.make_plan(args, hardware={"system": "Linux", "devices": [], "warnings": []})
            wheel = root / "test.whl"
            wheel.touch()
            commands = []
            def run(command, stage):
                commands.append((command, stage))
                if stage == "AudioSR compatibility package":
                    return {"version": plan["audiosr_compat_version"], "wheel": str(wheel)}
                if stage == "Actual AudioSR inference imports":
                    raise RuntimeError("ImportError: cannot import name 'group' from 'torch.distributed'")
            report = setup.Reporter(True)
            with patch.object(setup.sys, "version_info", (3, 12)), patch.object(setup.venv, "EnvBuilder"), patch.object(setup, "ensure_pip"), patch.object(setup, "installed_versions", return_value={"torch": "2.9.1+cpu"}), patch.object(report, "run", side_effect=run), patch.object(report, "emit"):
                with self.assertRaisesRegex(RuntimeError, "cannot import name 'group'"):
                    setup.install(plan, args, report)
            stages = [stage for _, stage in commands]
            self.assertIn("Actual AudioSR inference imports", stages)
            self.assertNotIn("Pinned model preparation", stages)
            self.assertNotIn("Final environment verification", stages)
            self.assertFalse((root / "managed" / profiles.MARKER).exists())
            self.assertTrue((root / "managed" / setup.PENDING).is_file())

    def test_switching_cache_does_not_claim_other_models_are_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_a = str(Path(directory) / "cache-a")
            cache_b = str(Path(directory) / "cache-b")
            previous = {"model_dir": cache_a, "engines": ["mpascnet"]}
            self.assertEqual(setup.ready_engines_for_cache(previous, cache_b, "apollo", True), ["apollo"])
            self.assertEqual(setup.ready_engines_for_cache(previous, cache_a, "apollo", True), ["apollo", "mpascnet"])
            self.assertEqual(setup.ready_engines_for_cache(previous, cache_a, "mpascnet", False), [])

    def test_managed_repair_runs_pinned_dependency_install(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(profiles.platform, "machine", return_value="x86_64"):
            args = setup.argument_parser().parse_args(["--engine", "apollo", "--backend", "cpu", "--venv", str(Path(directory) / "managed")])
            plan = setup.make_plan(args, hardware={"system": "Linux", "devices": [], "warnings": []})
            destination = Path(plan["environment"])
            destination.mkdir()
            (destination / "pyvenv.cfg").write_text("preserve this environment")
            Path(plan["python"]).parent.mkdir()
            Path(plan["python"]).touch()
            marker = {key: plan[key] for key in ("schema_version", "profile_id", "python_minor", "family", "system", "machine")}
            marker["installation_complete"] = True
            setup._write_marker(destination / profiles.MARKER, marker)
            original = (destination / profiles.MARKER).read_bytes()
            commands = []
            def stop_after_dependency_install(command, stage):
                commands.append((command, stage))
                if stage == "Engine dependencies":
                    raise RuntimeError("Reached dependency repair")
            report = setup.Reporter(True)
            with patch.object(setup.sys, "version_info", (3, 11)), patch.object(setup, "ensure_pip"), patch.object(setup, "installed_versions", return_value={"torch": "2.8.0+cpu"}), patch.object(report, "run", side_effect=stop_after_dependency_install), patch.object(report, "emit"):
                with self.assertRaisesRegex(RuntimeError, "Reached dependency repair"):
                    setup.install(plan, args, report)
            self.assertTrue(any(stage == "Engine dependencies" and "-r" in command for command, stage in commands))
            self.assertFalse(any(stage == "PyTorch runtime" for _, stage in commands))
            self.assertEqual((destination / profiles.MARKER).read_bytes(), original)
            self.assertEqual((destination / "pyvenv.cfg").read_text(), "preserve this environment")

    def test_missing_managed_venv_structure_can_be_rebuilt_without_clear(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(profiles.platform, "machine", return_value="x86_64"):
            args = setup.argument_parser().parse_args(["--engine", "apollo", "--backend", "cpu", "--venv", str(Path(directory) / "managed")])
            plan = setup.make_plan(args, hardware={"system": "Linux", "devices": [], "warnings": []})
            destination = Path(plan["environment"])
            destination.mkdir()
            marker = {key: plan[key] for key in ("schema_version", "profile_id", "python_minor", "family", "system", "machine")}
            marker["installation_complete"] = True
            setup._write_marker(destination / profiles.MARKER, marker)
            with patch.object(setup.sys, "version_info", (3, 11)), patch.object(setup, "ensure_pip"), patch.object(setup.venv, "EnvBuilder") as builder, patch.object(setup.Reporter, "emit"), patch.object(setup.Reporter, "run", side_effect=RuntimeError("Stop before pip")):
                with self.assertRaisesRegex(RuntimeError, "Stop before pip"):
                    setup.install(plan, args, setup.Reporter(True))
            builder.assert_called_once_with(with_pip=True, clear=False)
            builder.return_value.create.assert_called_once_with(destination)

    def test_pip_missing_after_interrupted_venv_creation_is_repaired(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "managed"
            venv.EnvBuilder(with_pip=False).create(destination)
            python = str(destination / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
            before = subprocess.run([python, "-m", "pip", "--version"], capture_output=True)
            self.assertNotEqual(before.returncode, 0)
            with contextlib.redirect_stdout(io.StringIO()):
                setup.ensure_pip(python, setup.Reporter(True))
            after = subprocess.run([python, "-m", "pip", "--version"], capture_output=True)
            self.assertEqual(after.returncode, 0, after.stderr)
            self.assertTrue((destination / "pyvenv.cfg").exists())

    def test_matching_official_rocm_wheels_are_not_redownloaded(self):
        plan = profiles.profile("universr", "rocm", system="Windows", machine="AMD64")
        installed = {"torch": "2.9.1+rocm7.2.1", "torchaudio": "2.9.1+rocm7.2.1", "torchvision": "0.24.1+rocm7.2.1"}
        self.assertEqual(setup.missing_runtime_packages(plan["torch_packages"], installed), [])
        del installed["torchaudio"]
        missing = setup.missing_runtime_packages(plan["torch_packages"], installed)
        self.assertEqual(len(missing), 1)
        self.assertIn("torchaudio-2.9.1", missing[0])

    def test_unmanaged_existing_environment_is_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "pyvenv.cfg").write_text("sentinel")
            with self.assertRaisesRegex(ValueError, "will not be modified"):
                setup.validate_destination({"environment": directory})
            self.assertEqual((path / "pyvenv.cfg").read_text(), "sentinel")
            self.assertEqual(len(list(path.iterdir())), 1)

    def test_wrong_profile_marker_is_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            marker = {"schema_version": 1, "profile_id": "cpu-old"}
            (path / profiles.MARKER).write_text(json.dumps(marker))
            with self.assertRaisesRegex(ValueError, "profile_id differs"):
                setup.validate_destination({"environment": directory, "profile_id": "rocm-new"})
            self.assertEqual(json.loads((path / profiles.MARKER).read_text()), marker)

    def test_gpu_runtime_report_cannot_claim_cpu_success(self):
        result = {"verified": True, "actual_device": "cpu", "backend": "cpu", "kernel_probe": {"passed": True}}
        with self.assertRaisesRegex(RuntimeError, "fallback is prohibited"):
            setup._assert_runtime(result, "rocm")

    def test_child_results_are_wrapped_in_progress(self):
        output = io.StringIO()
        child = "import json;print(json.dumps({'event':'result','message':'日本語','ready':True}))"
        with contextlib.redirect_stdout(output):
            result = setup.Reporter(True).run([sys.executable, "-c", child], "diagnostics")
        lines = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertTrue(result["ready"])
        self.assertEqual(result["message"], "日本語")
        self.assertTrue(all(line["event"] == "progress" for line in lines))

    def test_plan_is_one_json_result_and_does_not_create_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "日本語"
            result = subprocess.run([sys.executable, str(REPO / "scripts/setup_engine.py"), "--engine", "apollo", "--backend", "cpu", "--venv", str(target), "--plan", "--json"], capture_output=True, text=True, encoding="ascii", env={**os.environ, "PYTHONIOENCODING": "ascii"}, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            lines = result.stdout.splitlines()
            self.assertEqual(len(lines), 1)
            event = json.loads(lines[0])
            self.assertEqual(event["operation"], "plan")
            self.assertIn("日本語", event["environment"])
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
