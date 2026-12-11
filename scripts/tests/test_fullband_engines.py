"""Lightweight tests for integration-test assertions; no model downloads/Torch."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location("fullband_script", Path(__file__).parents[1] / "test_fullband_engines.py")
integration = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(integration)


class FullBandAssertions(unittest.TestCase):
    def setUp(self):
        self.source = integration.synthetic_fixture(0.25)

    def test_fixture_reproducible_stereo_and_time_varying(self):
        np.testing.assert_array_equal(self.source, integration.synthetic_fixture(0.25))
        self.assertTrue(np.isfinite(self.source).all())
        self.assertGreater(integration.rms((self.source[:, 0] - self.source[:, 1]) / 2), 0.005)
        self.assertLessEqual(float(np.max(np.abs(self.source))), 0.320001)
        self.assertGreater(integration.rms(self.source[:6000] - self.source[6000:]), 0.025)

    @staticmethod
    def result(device="cpu"):
        return {"requested_device": device, "actual_device": device, "backend": device,
                "torch_device": "cpu" if device == "cpu" else "cuda:0",
                "fft_device": "cpu", "gpu_name": None if device == "cpu" else "Synthetic test double",
                "cpu_fallback": False, "torch_hip_version": "7.2" if device == "rocm" else None,
                "torch_cuda_version": "12.8" if device == "cuda" else None,
                "kernel_probe": {"passed": True, "neural": {"passed": True, "device": "cpu" if device == "cpu" else "cuda:0"}, "fft": {"passed": True, "device": "cpu"},
                                 "physical_gpu_tested": device != "cpu"}}

    def test_actual_device_must_match_explicit_request(self):
        for device in ("cpu", "cuda", "rocm"):
            integration.validate_backend(self.result(device), device)
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            integration.validate_backend(self.result("cpu"), "rocm")

    def test_cpu_fallback_and_cuda_hip_confusion_rejected(self):
        result = self.result()
        result["cpu_fallback"] = True
        with self.assertRaisesRegex(RuntimeError, "silently changed"):
            integration.validate_backend(result, "cpu")
        result = self.result("cuda")
        result["torch_hip_version"] = "7.2"
        with self.assertRaisesRegex(RuntimeError, "NVIDIA"):
            integration.validate_backend(result, "cuda")

    def test_gpu_probe_must_describe_actual_requested_device(self):
        result = self.result("rocm")
        result["kernel_probe"]["neural"]["device"] = "cpu"
        with self.assertRaisesRegex(RuntimeError, "devices disagree"):
            integration.validate_backend(result, "rocm")

    def test_audiosr_stale_conditioning_scale_fails_even_with_loaded_checkpoint(self):
        adapter = {"latent_scale_factor": 0.25, "conditioning_scale_factor": 0.25,
                   "conditioning_scale_shared_reference": True}
        result = {"provenance": {"adapter": adapter}}
        self.assertTrue(integration.validate_audiosr_conditioning(result)["passed"])
        adapter["conditioning_scale_factor"] = 1.0
        with self.assertRaisesRegex(RuntimeError, "stale"):
            integration.validate_audiosr_conditioning(result)
        adapter["conditioning_scale_factor"] = 0.25
        adapter["conditioning_scale_shared_reference"] = False
        with self.assertRaisesRegex(RuntimeError, "detached"):
            integration.validate_audiosr_conditioning(result)
        for invalid in (None, float("nan"), float("inf"), 0.0, -0.25, True):
            adapter["latent_scale_factor"] = invalid
            with self.assertRaisesRegex(RuntimeError, "valid loaded"):
                integration.validate_audiosr_conditioning(result)

    def test_grossly_corrupted_synthetic_candidate_cannot_pass_shape_checks_alone(self):
        self.assertTrue(integration.validate_candidate_diagnostics({"candidate_diagnostics": {"flags": []}}, "audiosr")["passed"])
        for flag in ("candidate_nearly_silent", "extreme_high_band_dominance", "gross_input_band_spectral_shift"):
            with self.subTest(flag=flag), self.assertRaisesRegex(RuntimeError, "gross spectral corruption"):
                integration.validate_candidate_diagnostics({"candidate_diagnostics": {"flags": [flag]}}, "audiosr")
        with self.assertRaisesRegex(RuntimeError, "did not report"):
            integration.validate_candidate_diagnostics({}, "audiosr")
        for engine in ("apollo", "mpascnet"):
            report = integration.validate_candidate_diagnostics({"candidate_diagnostics": {"flags": []}}, engine)
            self.assertFalse(report["applicable"])
            self.assertNotIn("passed", report)

    @staticmethod
    def report(mode="full_band", gain=0):
        return {"options": {"mode": mode, "strength": 0.25, "remove_dc": False, "ceiling_dbfs": -1},
                "output_gain_db": gain}

    def test_common_mid_residual_retains_side_after_global_gain(self):
        output = (self.source * 0.5 + 0.001).astype(np.float32)
        checks = integration.inspect_fusion(self.source, output, 48000,
                                             self.report(gain=20 * np.log10(0.5)), "full-band", True)
        self.assertLess(checks["side_max_absolute_error_after_linked_gain"], 1e-7)
        self.assertGreater(checks["difference_rms_after_linked_gain"], 0.0009)

    def test_channel_independent_residual_cannot_claim_side_preservation(self):
        output = self.source.copy()
        output[:, 0] += 0.01
        with self.assertRaisesRegex(RuntimeError, "Side was changed"):
            integration.inspect_fusion(self.source, output, 48000, self.report(), "full-band", True)
        # Stereo FullBand may intentionally change Side; HighBand may not.
        integration.inspect_fusion(self.source, output, 48000, self.report(), "full-band", False)
        with self.assertRaisesRegex(RuntimeError, "Side was changed"):
            integration.inspect_fusion(self.source, output, 48000,
                                        self.report("high_band"), "high-band", False)

    def test_identity_nonfinite_and_frame_loss_fail(self):
        with self.assertRaisesRegex(RuntimeError, "identical"):
            integration.inspect_fusion(self.source, self.source.copy(), 48000, self.report(), "full-band", True)
        changed = self.source.copy()
        changed[10, 0] = np.nan
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            integration.inspect_fusion(self.source, changed, 48000, self.report(), "full-band", True)
        with self.assertRaisesRegex(RuntimeError, "duration"):
            integration.inspect_fusion(self.source, self.source[:-1], 48000, self.report(), "full-band", True)

    def test_padding_and_reduced_runs_are_reported_honestly(self):
        result = {"chunk_seconds": 4.096, "overlap_seconds": 1.024, "context_seconds": 0.512,
                  "steps": 50, "sample_rate": 48000}
        info = integration.configuration("audiosr", result, 96000)
        self.assertTrue(info["default_steps_and_blocks_used"])
        self.assertEqual(info["upstream_padded_seconds_per_block"], 5.12)
        self.assertTrue(info["fixture_shorter_than_default_retained_chunk"])
        result["steps"] = 1
        self.assertFalse(integration.configuration("audiosr", result, 96000)["default_steps_and_blocks_used"])
        result.update(chunk_seconds=0.1, context_seconds=0, overlap_seconds=0, sample_rate=48000)
        self.assertEqual(integration.configuration("universr", result, 4800)["upstream_padded_frames_per_block"], 32768)

    def test_band_power_partition_matches_total_rms(self):
        low = integration.band_rms(self.source, 48000, 0, 10000)
        high = integration.band_rms(self.source, 48000, 10000, 24001)
        self.assertAlmostEqual(low * low + high * high, integration.rms(self.source) ** 2, places=12)


class WorkerProtocol(unittest.TestCase):
    def run_fake(self, code, timeout=10):
        with tempfile.TemporaryDirectory(prefix="sonora-protocol-test-") as directory:
            return integration.run_worker([sys.executable, "-c", code], Path(directory), timeout, 0)

    def test_exactly_one_result_required(self):
        result, measurements = self.run_fake("print('{\"event\": \"result\", \"engine\": \"fake\"}')")
        self.assertEqual(result["engine"], "fake")
        self.assertGreaterEqual(measurements["wall_seconds"], 0)
        with self.assertRaisesRegex(RuntimeError, "2 result events"):
            self.run_fake("print('{\"event\": \"result\"}'); print('{\"event\": \"result\"}')")

    def test_zero_exit_with_error_event_is_failure(self):
        with self.assertRaisesRegex(RuntimeError, "bad output"):
            self.run_fake("print('{\"event\": \"error\", \"message\": \"bad output\"}'); print('{\"event\": \"result\"}')")

    def test_non_json_stdout_is_failure(self):
        with self.assertRaises(json.JSONDecodeError):
            self.run_fake("print('unframed model diagnostic')")

    def test_timeout_terminates_worker(self):
        with self.assertRaises(TimeoutError):
            self.run_fake("import time; time.sleep(30)", timeout=0.1)


if __name__ == "__main__":
    unittest.main()
