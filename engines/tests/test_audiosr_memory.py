"""Optional equivalence check using actual upstream encoder implementations."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("audiosr"), "Optional AudioSR package is not installed.")
class AudioSRMemoryTests(unittest.TestCase):
    def test_conditioning_encoder_is_the_original_forward_and_state(self):
        import torch
        from audiosr.latent_encoder.autoencoder import AutoencoderKL
        from engines.audiosr_memory import ConditioningEncoderOnly

        torch.set_num_threads(2)
        torch.manual_seed(42)
        config = dict(double_z=True, mel_bins=16, z_channels=4, resolution=16,
                      downsample_time=False, in_channels=1, out_ch=1, ch=32,
                      ch_mult=[1, 2], num_res_blocks=1, attn_resolutions=[], dropout=0.0)
        # image_key only chooses the unused waveform decoder. Avoid allocating
        # a full-sized vocoder in a small encoder equivalence unit test.
        original = AutoencoderKL(ddconfig=config, embed_dim=4, image_key="stft").eval()
        compact = ConditioningEncoderOnly(ddconfig=config, embed_dim=4, image_key="stft").eval()
        active = {key: value for key, value in original.state_dict().items() if key.startswith(("encoder.", "quant_conv."))}
        compact.load_state_dict(active, strict=True)
        self.assertIs(ConditioningEncoderOnly.encode, AutoencoderKL.encode)
        self.assertEqual(set(compact.state_dict()), set(active))
        value = torch.linspace(-1, 1, 512).reshape(1, 1, 32, 16)
        with torch.inference_mode():
            expected = original.encode(value)
            actual = compact.encode(value)
        self.assertTrue(torch.equal(expected.mean, actual.mean))
        self.assertTrue(torch.equal(expected.logvar, actual.logvar))
        with self.assertRaisesRegex(RuntimeError, "encode-only"):
            compact.decode(actual.mean)


if __name__ == "__main__":
    unittest.main()
