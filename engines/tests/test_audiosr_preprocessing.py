"""Real upstream preprocessing regressions; optional model package, no weights.

The inference-dispatch test uses a capture model only to verify that a boundary
condition still reaches generate_batch. It is not a model-quality test.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("audiosr"), "Optional AudioSR package is not installed.")
class AudioSRPreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import audiosr.pipeline as pipeline

        torch.set_num_threads(2)
        cls.pipeline = pipeline

    def wrapper(self):
        from engines.audiosr_preprocessing import make_pipeline

        return make_pipeline(self.pipeline)

    def batch(self, cutoff_bin=256, *, frames=4096):
        import numpy as np
        import torch

        t = np.arange(frames) / 48000
        audio = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 4200 * t)).astype(np.float32)
        stft = torch.zeros((2, 1024), dtype=torch.float32)
        # The official cumulative estimator returns the preceding empty bin.
        stft[:, min(cutoff_bin + 1, 1023)] = 1.0
        return {"sampling_rate": 48000, "waveform": torch.from_numpy(audio[None]), "stft": stft}

    def test_upstream_low_band_fallback_reproduces_the_reported_exception(self):
        for cutoff_bin in (0, 9, 40):
            with self.subTest(cutoff_bin=cutoff_bin):
                with self.assertRaisesRegex(ValueError, "0 < Wn < 1"):
                    self.pipeline.lowpass_filtering_prepare_inference(self.batch(cutoff_bin))

    def test_nyquist_sentinel_is_an_exact_identity_copy_and_consumes_one_choice(self):
        import numpy as np
        import torch

        wrapped = self.wrapper()
        for cutoff_bin in (0, 9, 40, 42):
            with self.subTest(cutoff_bin=cutoff_bin):
                batch = self.batch(cutoff_bin)
                original = batch["waveform"].clone()
                np.random.seed(17)
                np.random.choice(["butter", "cheby1", "ellip", "bessel"])
                expected_random = np.random.random(8)
                np.random.seed(17)
                result = wrapped.lowpass_filtering_prepare_inference(batch)["waveform_lowpass"]
                self.assertTrue(torch.equal(result, original))
                self.assertNotEqual(result.data_ptr(), batch["waveform"].data_ptr())
                self.assertTrue(torch.equal(batch["waveform"], original))
                np.testing.assert_array_equal(np.random.random(8), expected_random)
        self.assertEqual(wrapped.preprocessing["identity_conditioning_calls"], 4)
        self.assertEqual(wrapped.preprocessing["normal_filter_calls"], 0)
        self.assertEqual(wrapped.preprocessing["identity_estimate_min_hz"], 0.0)
        self.assertEqual(wrapped.preprocessing["identity_estimate_max_hz"], 984.375)

    def test_all_filter_families_keep_normal_samples_and_rng_bit_identical(self):
        import numpy as np
        import torch

        seeds = {}
        for seed in range(100):
            np.random.seed(seed)
            seeds.setdefault(np.random.choice(["butter", "cheby1", "ellip", "bessel"]), seed)
        self.assertEqual(set(seeds), {"butter", "cheby1", "ellip", "bessel"})
        wrapped = self.wrapper()
        for family, seed in seeds.items():
            for cutoff_bin in (43, 256, 1022):
                with self.subTest(family=family, cutoff_bin=cutoff_bin):
                    batch = self.batch(cutoff_bin)
                    np.random.seed(seed)
                    expected = self.pipeline.lowpass_filtering_prepare_inference(batch)["waveform_lowpass"]
                    random_after = np.random.random(8)
                    np.random.seed(seed)
                    observed = wrapped.lowpass_filtering_prepare_inference(batch)["waveform_lowpass"]
                    self.assertTrue(torch.equal(expected, observed))
                    np.testing.assert_array_equal(random_after, np.random.random(8))
        self.assertEqual(wrapped.preprocessing["normal_filter_calls"], 12)
        self.assertEqual(wrapped.preprocessing["identity_conditioning_calls"], 0)

    def test_bad_feature_inputs_are_rejected_without_drawing_randomness(self):
        import numpy as np
        import torch

        cases = []
        for value in (float("nan"), float("inf"), -float("inf")):
            for key in ("waveform", "stft"):
                batch = self.batch()
                batch[key].view(-1)[0] = value
                cases.append((f"{key}:{value}", batch))
        batch = self.batch()
        batch["stft"][0, 0] = -1
        cases.append(("negative magnitude", batch))
        for rate in (0, 44100, float("nan")):
            batch = self.batch()
            batch["sampling_rate"] = rate
            cases.append((f"rate:{rate}", batch))
        batch = self.batch()
        batch["waveform"] = batch["waveform"].double()
        cases.append(("waveform dtype", batch))
        for shape in ((0, 1024), (2, 1025), (1024,)):
            batch = self.batch()
            batch["stft"] = torch.zeros(shape)
            cases.append((f"stft shape:{shape}", batch))
        wrapped = self.wrapper()
        for name, batch in cases:
            with self.subTest(name=name):
                np.random.seed(123)
                expected = np.random.random(4)
                np.random.seed(123)
                with self.assertRaises(ValueError):
                    wrapped.lowpass_filtering_prepare_inference(batch)
                np.testing.assert_array_equal(expected, np.random.random(4))
        self.assertEqual(wrapped.preprocessing["normal_filter_calls"], 0)
        self.assertEqual(wrapped.preprocessing["identity_conditioning_calls"], 0)

    def test_private_bindings_do_not_change_installed_pipeline_or_share_counters(self):
        original_batch = self.pipeline.make_batch_for_super_resolution
        original_helper = self.pipeline.lowpass_filtering_prepare_inference
        original_super = self.pipeline.super_resolution
        first, second = self.wrapper(), self.wrapper()
        first.lowpass_filtering_prepare_inference(self.batch(9))
        self.assertIs(self.pipeline.make_batch_for_super_resolution, original_batch)
        self.assertIs(self.pipeline.lowpass_filtering_prepare_inference, original_helper)
        self.assertIs(self.pipeline.super_resolution, original_super)
        self.assertIs(original_super.__globals__["make_batch_for_super_resolution"], original_batch)
        self.assertIs(original_batch.__globals__["lowpass_filtering_prepare_inference"], original_helper)
        self.assertEqual(second.preprocessing["identity_conditioning_calls"], 0)

    def test_normal_full_batch_matches_upstream_tensors_duration_and_rng(self):
        import numpy as np
        import soundfile as sf
        import torch

        time = np.arange(48000) / 48000
        audio = (0.25 * np.sin(2 * np.pi * 4000 * time)).astype(np.float32)
        wrapped = self.wrapper()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "normal.wav"
            sf.write(path, audio, 48000, subtype="FLOAT")
            np.random.seed(43)
            expected, expected_duration = self.pipeline.make_batch_for_super_resolution(str(path))
            expected_random = np.random.random(8)
            np.random.seed(43)
            actual, actual_duration = wrapped.make_batch_for_super_resolution(str(path))
            np.testing.assert_array_equal(expected_random, np.random.random(8))
        self.assertEqual(expected_duration, actual_duration)
        self.assertEqual(expected.keys(), actual.keys())
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, actual[key]), key)
            else:
                self.assertEqual(value, actual[key], key)
        self.assertEqual(wrapped.preprocessing["normal_filter_calls"], 1)
        self.assertEqual(wrapped.preprocessing["identity_conditioning_calls"], 0)

    def test_changed_pipeline_structure_fails_closed(self):
        from engines.audiosr_preprocessing import _bind, make_pipeline

        fake = SimpleNamespace(lowpass_filtering_prepare_inference=lambda batch: batch)
        with self.assertRaisesRegex(RuntimeError, "audited Nyquist-sentinel structure"):
            make_pipeline(fake)
        with self.assertRaisesRegex(RuntimeError, "dependency changed"):
            _bind(self.pipeline.super_resolution, missing_dependency=lambda: None)
        with self.assertRaisesRegex(RuntimeError, "dependency changed"):
            # Existing globals are not enough: the original code must actually
            # reference the dependency being rebound.
            _bind(self.pipeline.super_resolution, yaml=None)

    def test_real_waveform_preprocessing_keeps_bass_silence_dc_and_short_inputs_finite(self):
        import numpy as np
        import soundfile as sf
        import torch

        rate = 48000
        time = np.arange(rate * 2) / rate
        examples = {
            "bass": 0.25 * np.sin(2 * np.pi * 220 * time),
            "quiet_bass": 1e-7 * np.sin(2 * np.pi * 220 * time),
            "silence": np.zeros_like(time),
            "dc": np.full_like(time, 0.125),
            "short": np.linspace(-0.2, 0.2, 101),
        }
        wrapped = self.wrapper()
        with tempfile.TemporaryDirectory() as directory:
            for name, values in examples.items():
                with self.subTest(name=name):
                    path = Path(directory) / f"{name}.wav"
                    sf.write(path, values.astype(np.float32), rate, subtype="FLOAT")
                    batch, duration = wrapped.make_batch_for_super_resolution(str(path))
                    self.assertEqual(duration, 5.12)
                    self.assertEqual(tuple(batch["waveform"].shape), (1, 1, 245760))
                    for key in ("waveform", "waveform_lowpass", "stft", "log_mel_spec", "lowpass_mel"):
                        self.assertTrue(torch.isfinite(batch[key]).all().item(), key)
                    if name != "short":
                        self.assertTrue(torch.equal(batch["waveform"], batch["waveform_lowpass"]))
        self.assertEqual(wrapped.preprocessing["identity_conditioning_calls"], 4)
        self.assertEqual(wrapped.preprocessing["normal_filter_calls"], 1)

    def test_boundary_conditioning_still_enters_model_generation(self):
        import numpy as np
        import soundfile as sf
        import torch

        class CaptureModel:
            def __init__(self):
                self.calls = []

            def generate_batch(self, batch, **kwargs):
                self.calls.append((batch, kwargs))
                return batch["waveform"].numpy()

        wrapped = self.wrapper()
        model = CaptureModel()
        samples = np.arange(96000) / 48000
        audio = (0.2 * np.sin(2 * np.pi * 220 * samples)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bass.wav"
            sf.write(path, audio, 48000, subtype="FLOAT")
            output = wrapped.super_resolution(model, str(path), seed=42, ddim_steps=50, guidance_scale=3.5)
        self.assertEqual(len(model.calls), 1)
        batch, settings = model.calls[0]
        self.assertTrue(torch.equal(batch["waveform"], batch["waveform_lowpass"]))
        self.assertEqual(settings, {"unconditional_guidance_scale": 3.5, "ddim_steps": 50, "duration": 5.12})
        self.assertEqual(output.shape, (1, 1, 245760))
        self.assertEqual(wrapped.preprocessing["identity_conditioning_calls"], 1)


if __name__ == "__main__":
    unittest.main()
