"""Controlled signal checks, not learned music-quality thresholds."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from engines import candidate_diagnostics as diagnostics


class CandidateDiagnosticsTests(unittest.TestCase):
    rate = 48000

    def setUp(self):
        frames = self.rate * 2
        t = np.arange(frames) / self.rate
        mid = 0.09 * np.sin(2 * np.pi * (173 * t + 18 * t * t))
        mid += 0.04 * np.sin(2 * np.pi * (377 * t + 29 * t * t))
        side = 0.02 * np.sin(2 * np.pi * 901 * t)
        self.mid = mid.astype(np.float32)
        self.source = np.column_stack((mid + side, mid - side)).astype(np.float32)

    def noise(self, low, high):
        rng = np.random.default_rng(42)
        spectrum = np.fft.rfft(rng.standard_normal(len(self.mid)))
        frequencies = np.fft.rfftfreq(len(self.mid), 1 / self.rate)
        spectrum[(frequencies < low) | (frequencies >= high)] = 0
        noise = np.fft.irfft(spectrum, n=len(self.mid))
        return (noise / np.sqrt(np.mean(noise ** 2))).astype(np.float32)

    def analyze(self, candidate, **kwargs):
        return diagnostics.analyze_candidate(self.source, candidate, self.rate,
                                             engine="audiosr", cutoff_hz=12000, **kwargs)

    def test_gain_identical_mono_and_stereo_are_not_flagged(self):
        for audio in (self.mid, self.source):
            for gain in (0.2, 1.0, 4.0):
                with self.subTest(channels=audio.ndim, gain=gain):
                    report = self.analyze(audio * gain)
                    self.assertEqual(report["flags"], [])
                    self.assertLess(report["configured_input_band_shape"]["normalized_total_variation"], 1e-6)
                    json.dumps(report, allow_nan=False)

    def test_high_frequency_noise_with_correlated_music_is_flagged(self):
        candidate = self.mid * 0.2 + self.noise(14000, 24000) * 0.2
        report = self.analyze(candidate)
        self.assertIn("extreme_high_band_dominance", report["flags"])
        self.assertGreater(report["candidate"]["high_band_fraction_of_ac_power"], 0.99)

    def test_large_two_to_six_kilohertz_corruption_is_flagged(self):
        candidate = self.mid * 0.2 + self.noise(2000, 6000) * 0.2
        report = self.analyze(candidate)
        self.assertIn("gross_input_band_spectral_shift", report["flags"])
        self.assertNotIn("extreme_high_band_dominance", report["flags"])

    def test_modest_new_high_band_is_allowed_and_not_a_quality_claim(self):
        candidate = self.mid + self.noise(14000, 24000) * 0.025
        report = self.analyze(candidate)
        self.assertEqual(report["flags"], [])
        self.assertIn("does not establish perceptual quality", report["purpose"])

    def test_silence_nonfinite_and_changed_frame_count(self):
        self.assertIn("candidate_nearly_silent", self.analyze(np.zeros_like(self.mid))["flags"])
        for value in (np.nan, np.inf):
            bad = self.mid.copy()
            bad[-1] = value
            with self.assertRaisesRegex(ValueError, "NaN or infinity"):
                self.analyze(bad)
        with self.assertRaisesRegex(ValueError, "frame counts"):
            self.analyze(self.mid[:-1])
        silent = diagnostics.analyze_candidate(np.zeros(5), np.zeros(5), self.rate,
                                               engine="audiosr", cutoff_hz=12000)
        self.assertEqual(silent["flags"], [])
        json.dumps(silent, allow_nan=False)

    def test_restoration_models_get_metrics_without_sr_flags(self):
        report = diagnostics.analyze_candidate(self.source, self.noise(14000, 24000), self.rate,
                                               engine="apollo", cutoff_hz=12000)
        self.assertEqual(report["flags"], [])
        self.assertIsNone(report["configured_input_band_shape"])
        self.assertGreater(report["candidate"]["high_band_fraction_of_ac_power"], 0.99)

    def test_fft_work_is_bounded_and_band_powers_partition_total(self):
        # More windows than the fixed budget; do not turn a whole song into a
        # single huge FFT or ask scipy to materialize a full-song spectrogram.
        calls = []
        original = diagnostics.welch

        def checked(values, **kwargs):
            calls.append(len(values))
            self.assertLessEqual(len(values), diagnostics.FFT_SIZE)
            self.assertEqual(kwargs["nfft"], diagnostics.FFT_SIZE)
            return original(values, **kwargs)

        # tile the frame axis rather than the stereo axis.
        source = np.tile(self.source, (8, 1))
        with patch.object(diagnostics, "welch", side_effect=checked):
            report = diagnostics.analyze_candidate(source, source, self.rate,
                                                   engine="audiosr", cutoff_hz=12000)
        self.assertEqual(len(calls), 2 * diagnostics.MAX_WINDOWS)
        self.assertFalse(report["method"]["whole_track_coverage"])
        for side in ("reference", "candidate"):
            self.assertAlmostEqual(sum(b["power"] for b in report[side]["bands"]),
                                   report[side]["sampled_mid_power"], places=12)


if __name__ == "__main__":
    unittest.main()
