"""Device-selection contracts; mocked cases are not hardware validation."""
import importlib.util
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engines import devices


def fake_torch(*, hip=None, cuda=None, available=False, mps=False):
    return SimpleNamespace(
        __version__="test-only", version=SimpleNamespace(hip=hip, cuda=cuda),
        cuda=SimpleNamespace(is_available=lambda: available,
                             get_device_name=lambda _: "Test GPU",
                             get_device_properties=lambda _: SimpleNamespace(gcnArchName="gfx1201", major=9, minor=0)),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


class DeviceSelectionTests(unittest.TestCase):
    def test_explicit_rocm_never_falls_back_when_no_gpu_exists(self):
        for torch in (fake_torch(), fake_torch(hip="7.2", available=False), fake_torch(cuda="12.8", available=True)):
            with self.subTest(torch=torch), self.assertRaisesRegex(RuntimeError, "ROCm was requested"):
                devices.resolve_device(torch, "rocm")

    def test_hip_is_named_rocm_while_tensor_device_is_cuda(self):
        result = devices.resolve_device(fake_torch(hip="7.2", available=True), "rocm")
        self.assertEqual(result["actual_device"], "rocm")
        self.assertEqual(result["device"], "cuda")
        self.assertEqual(result["torch_device"], "cuda:0")
        self.assertEqual(result["torch_hip_version"], "7.2")
        self.assertFalse(result["cpu_fallback"])

    def test_nvidia_selection_rejects_hip_build(self):
        with self.assertRaisesRegex(RuntimeError, "HIP build"):
            devices.resolve_device(fake_torch(hip="7.2", available=True), "cuda")

    def test_auto_cpu_has_explicit_reason(self):
        result = devices.resolve_device(fake_torch(), "auto")
        self.assertEqual(result["actual_device"], "cpu")
        self.assertTrue(result["cpu_fallback"])
        self.assertIn("auto selected CPU", result["fallback_reason"])

    def test_mps_silent_operation_fallback_is_rejected(self):
        with patch.dict(os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}):
            with self.assertRaisesRegex(RuntimeError, "silently"):
                devices.resolve_device(fake_torch(mps=True), "mps")

    def test_neural_probe_failure_cannot_turn_into_cpu_success(self):
        info = {"torch_device": "cuda:0", "actual_device": "rocm"}
        with patch.object(devices, "_neural_probe", side_effect=RuntimeError("unsupported GPU kernel")), patch.object(devices, "_fft_probe") as fft:
            with self.assertRaisesRegex(RuntimeError, "unsupported GPU kernel"):
                devices.probe_device(None, info, "apollo")
            fft.assert_not_called()

    def test_only_fft_moves_to_cpu_and_is_disclosed(self):
        info = {"torch_device": "cuda:0", "actual_device": "rocm"}
        with patch.object(devices, "_neural_probe", return_value={"passed": True, "device": "cuda:0"}), patch.object(devices, "_fft_probe", side_effect=[RuntimeError("unsupported complex FFT"), {"passed": True, "device": "cpu"}]) as fft:
            result = devices.probe_device(None, info, "apollo")
        self.assertEqual(result["actual_device"], "rocm")
        self.assertEqual(result["fft_device"], "cpu")
        self.assertIn("only STFT/iSTFT", result["fft_fallback_reason"])
        self.assertEqual([call.args[1] for call in fft.call_args_list], ["cuda:0", "cpu"])

    def test_explicit_device_fft_failure_is_error(self):
        with patch.object(devices, "_neural_probe", return_value={"passed": True}), patch.object(devices, "_fft_probe", side_effect=RuntimeError("bad FFT")):
            with self.assertRaisesRegex(RuntimeError, "FFT probe failed"):
                devices.probe_device(None, {"torch_device": "cuda:0", "actual_device": "rocm"}, "apollo", "device")


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch is not installed in lightweight CI.")
class RealCpuProbeTests(unittest.TestCase):
    def test_neural_device_guard_includes_registered_buffers(self):
        import torch
        model = torch.nn.Linear(2, 2)
        model.register_buffer("scale", torch.ones(()))
        devices.assert_model_device(model, "cpu")
        # PyTorch accepts cpu:0 but CPU tensor devices have no numbered index.
        devices.assert_model_device(model, "cpu:0")
        # Meta tensors exercise a real mismatched buffer without pretending
        # that this CPU-only test has executed a CUDA/ROCm kernel.
        model.scale = torch.ones((), device="meta")
        with self.assertRaisesRegex(RuntimeError, "buffer scale on meta"):
            devices.assert_model_device(model, "cpu")

    def test_actual_cpu_neural_and_fft_operations(self):
        _, result = devices.configure_device("cpu", 2, 42, "mpascnet")
        self.assertTrue(result["kernel_probe"]["passed"])
        self.assertFalse(result["kernel_probe"]["physical_gpu_tested"])
        self.assertLess(result["kernel_probe"]["fft"]["roundtrip_max_error"], 3e-5)

    def test_actual_cpu_only_runtime_refuses_rocm(self):
        import torch
        if torch.version.hip and torch.cuda.is_available():
            self.skipTest("This machine has a real HIP device; this case exercises its absence.")
        with self.assertRaisesRegex(RuntimeError, "No CPU inference was started"):
            devices.configure_device("rocm", 2, 42, "apollo")


if __name__ == "__main__":
    unittest.main()
