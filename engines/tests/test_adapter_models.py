"""Opt-in checks against prepared official weights, with no downloads.

SONORA_TEST_MODEL_DIR=/path/to/model-cache python -m unittest
engines.tests.test_adapter_models -v

CPU agreement validates the split-transform equations, not GPU hardware.
"""
import contextlib
import os
from pathlib import Path
import sys
import unittest


@unittest.skipUnless(os.environ.get("SONORA_TEST_MODEL_DIR"), "Set SONORA_TEST_MODEL_DIR to opt into real-model adapter validation.")
class ApolloHybridTests(unittest.TestCase):
    def test_split_fft_forward_matches_official_cpu_forward(self):
        import torch
        from engines.adapters import ApolloAdapter
        from engines.devices import configure_device
        from engines.model_store import offline, verify_engine

        cache = Path(os.environ["SONORA_TEST_MODEL_DIR"])
        verify_engine(cache, "apollo")
        configure_device("cpu", 4, 42, "apollo", fft_preference="cpu")
        time = torch.arange(22050, dtype=torch.float32) / 44100
        value = (0.1 * torch.sin(2 * torch.pi * 440 * time) + 0.035 * torch.sin(2 * torch.pi * 7040 * time)).reshape(1, 1, -1)
        with offline(), contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
            adapter = ApolloAdapter(cache / "apollo", "cpu", 42, 4, 12000, fft_device="cpu")
            expected = adapter.model(value)
            actual = adapter._hybrid_forward(value)
        self.assertEqual(actual.shape, expected.shape)
        self.assertLess(float((actual - expected).abs().max()), 2e-6)


if __name__ == "__main__":
    unittest.main()
