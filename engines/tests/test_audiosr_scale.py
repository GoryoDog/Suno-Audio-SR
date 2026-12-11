"""Regression for AudioSR's live conditioning scale after assign=True.

Runs actual upstream LatentDiffusion/DiffusionWrapper/UNet constructors with
small dimensions and real Torch tensors. No checkpoint or network download is
needed. The managed AudioSR package is required; the core-only suite skips it.
"""
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("audiosr"), "Optional AudioSR package is not installed.")
class AudioSRScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from audiosr.utils import default_audioldm_config

        torch.set_num_threads(2)
        cls.config = default_audioldm_config("basic")
        params = cls.config["model"]["params"]
        params.update(use_ema=False, device="cpu", timesteps=10, channels=2,
                      latent_t_size=8, latent_f_size=8, scale_by_std=True)
        params["unet_config"]["params"] = dict(
            image_size=8, in_channels=4, out_channels=2, model_channels=32,
            num_res_blocks=1, attention_resolutions=[], channel_mult=[1],
            num_heads=1, extra_sa_layer=False, use_spatial_transformer=False,
        )
        small_vae = dict(
            embed_dim=2, image_key="stft", sampling_rate=48000, subband=1,
            ddconfig=dict(double_z=True, mel_bins=16, z_channels=2,
                          resolution=16, downsample_time=False, in_channels=1,
                          out_ch=1, ch=32, ch_mult=[1], num_res_blocks=1,
                          attn_resolutions=[], dropout=0.0),
        )
        params["first_stage_config"]["params"] = deepcopy(small_vae)
        params["cond_stage_config"]["concat_lowpass_cond"]["params"]["first_stage_config"]["params"] = deepcopy(small_vae)

    def new_model(self):
        from audiosr.latent_diffusion.models import ddpm

        # The unused CLAP is removed in the managed wheel. This guard also
        # prevents a plain upstream install from constructing/downloading it;
        # none of its methods participate in the inference path under test.
        with patch.object(ddpm, "CLAPAudioEmbeddingClassifierFreev2", return_value=None):
            return ddpm.LatentDiffusion(**deepcopy(self.config["model"]["params"])).eval()

    def condition_seen_by_unet(self, model):
        """Observe the actual wrapper's concatenated UNet input, then stop."""
        import torch

        class CapturedInput(Exception):
            pass

        captured = []

        def capture(_module, inputs):
            captured.append(inputs[0].detach().clone())
            raise CapturedInput

        x = torch.zeros((1, 2, 4, 4))
        condition = torch.linspace(-2.0, 3.0, 32).reshape_as(x)
        hook = model.model.diffusion_model.register_forward_pre_hook(capture)
        try:
            with self.assertRaises(CapturedInput), torch.inference_mode():
                model.model(x, torch.ones(1, dtype=torch.long), {"concat_lowpass_cond": condition})
        finally:
            hook.remove()
        return captured[0][:, 2:], condition

    def test_assign_reproduces_wrong_conditioning_and_rebinding_matches_copy_load(self):
        import torch
        from engines.audiosr_memory import bind_conditioning_scale

        original = self.new_model()
        self.assertIs(original.model.scale_factor, original.scale_factor)
        self.assertNotIn("model.scale_factor", original.state_dict())
        state = {key: tensor.clone() for key, tensor in original.state_dict().items()}
        state["scale_factor"] = torch.tensor(0.25)
        original.load_state_dict(state, strict=True)  # Official copying loader.
        expected, condition = self.condition_seen_by_unet(original)
        self.assertTrue(torch.equal(expected, condition * 0.25))

        assigned = self.new_model()
        assigned.load_state_dict(state, strict=True, assign=True)
        assigned.to("cpu")
        self.assertEqual(float(assigned.scale_factor), 0.25)
        self.assertEqual(float(assigned.model.scale_factor), 1.0)
        self.assertIsNot(assigned.model.scale_factor, assigned.scale_factor)
        broken, _ = self.condition_seen_by_unet(assigned)
        self.assertTrue(torch.equal(broken, condition))
        self.assertFalse(torch.equal(broken, expected))

        self.assertEqual(bind_conditioning_scale(assigned), 0.25)
        self.assertIs(assigned.model.scale_factor, assigned.scale_factor)
        corrected, _ = self.condition_seen_by_unet(assigned)
        self.assertTrue(torch.equal(corrected, expected))

    def test_adapter_binds_after_assign_loading(self):
        import torch
        from audiosr.latent_diffusion.models import ddpm
        from engines.adapters import AudioSRAdapter

        state = {key: tensor.clone() for key, tensor in self.new_model().state_dict().items()}
        state["scale_factor"] = torch.tensor(0.25)
        # Only configuration size and checkpoint IO are substituted. The
        # adapter performs its real assign load, compact encoder construction,
        # device placement, scale binding and active-key checks.
        with patch("audiosr.utils.default_audioldm_config", return_value=deepcopy(self.config)), \
             patch("engines.adapters.load_tensor_checkpoint", return_value={"state_dict": state}), \
             patch("importlib.metadata.version", return_value="0.0.7+sonora.4"), \
             patch.object(ddpm, "CLAPAudioEmbeddingClassifierFreev2", return_value=None):
            adapter = AudioSRAdapter(Path("unused-local-checkpoint"), "cpu", 42, 50, 12000)
        self.assertIs(adapter.model.model.scale_factor, adapter.model.scale_factor)
        seen, condition = self.condition_seen_by_unet(adapter.model)
        self.assertTrue(torch.equal(seen, condition * 0.25))
        self.assertEqual(adapter.provenance["latent_scale_factor"], 0.25)
        self.assertEqual(adapter.provenance["conditioning_scale_factor"], 0.25)
        self.assertTrue(adapter.provenance["conditioning_scale_shared_reference"])

    def test_rebind_after_buffer_conversion_and_reject_invalid_scale(self):
        import torch
        from engines.audiosr_memory import bind_conditioning_scale

        model = self.new_model()
        model.scale_factor.fill_(0.25)
        old_reference = model.model.scale_factor
        # A dtype conversion replaces buffers through the same Module._apply
        # mechanism as a CPU -> GPU transfer, without requiring GPU hardware.
        model.to(dtype=torch.float64)
        self.assertIs(model.model.scale_factor, old_reference)
        self.assertIsNot(model.model.scale_factor, model.scale_factor)
        self.assertEqual(bind_conditioning_scale(model), 0.25)
        self.assertIs(model.model.scale_factor, model.scale_factor)
        self.assertEqual(model.model.scale_factor.dtype, torch.float64)

        for invalid in (float("nan"), float("inf"), 0.0, -0.25):
            with self.subTest(value=invalid):
                model.scale_factor.fill_(invalid)
                with self.assertRaisesRegex(RuntimeError, "finite and positive"):
                    bind_conditioning_scale(model)
        model.scale_factor = torch.tensor([0.25], dtype=torch.float64)
        with self.assertRaisesRegex(RuntimeError, "scalar floating-point"):
            bind_conditioning_scale(model)
        model.scale_factor = torch.tensor(0.25, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "device and dtype"):
            bind_conditioning_scale(model)


@unittest.skipUnless(importlib.util.find_spec("audiosr"), "Optional AudioSR package is not installed.")
class AudioSRScheduleTests(unittest.TestCase):
    def test_supported_steps_exactly_match_real_upstream_schedules(self):
        import torch
        from audiosr.latent_diffusion.modules.diffusionmodules.util import (
            make_ddim_sampling_parameters,
            make_ddim_timesteps,
        )
        from engines.inference_contracts import AUDIOSR_SUPPORTED_STEPS, validate_audiosr_steps

        alphas = torch.linspace(0.999, 0.001, 1000)
        exact_and_valid = []
        # Derive valid requests from the real upstream implementation rather
        # than assuming any integer accepted by the GUI is a valid schedule.
        for requested in range(1, 201):
            schedule = make_ddim_timesteps("uniform", requested, 1000, verbose=False)
            valid = len(schedule) == requested and int(schedule.min()) >= 0 and int(schedule.max()) < 1000
            with self.subTest(steps=requested):
                if valid:
                    exact_and_valid.append(requested)
                    self.assertEqual(validate_audiosr_steps(requested), requested)
                    for value in make_ddim_sampling_parameters(alphas, schedule, eta=1.0, verbose=False):
                        self.assertTrue(bool(torch.isfinite(torch.as_tensor(value)).all()))
                else:
                    with self.assertRaises(ValueError):
                        validate_audiosr_steps(requested)
        self.assertEqual(tuple(exact_and_valid), AUDIOSR_SUPPORTED_STEPS)
        self.assertEqual(make_ddim_timesteps("uniform", 1, 1000, verbose=False).tolist(), [1])

    def test_old_arbitrary_step_acceptance_crashes_or_misreports_work(self):
        import torch
        from audiosr.latent_diffusion.modules.diffusionmodules.util import (
            make_ddim_sampling_parameters,
            make_ddim_timesteps,
        )

        alphas = torch.linspace(0.999, 0.001, 1000)
        for requested in (3, 9, 101):
            with self.subTest(steps=requested):
                schedule = make_ddim_timesteps("uniform", requested, 1000, verbose=False)
                self.assertEqual(int(schedule[-1]), 1000)
                with self.assertRaises(IndexError):
                    make_ddim_sampling_parameters(alphas, schedule, eta=1.0, verbose=False)
        for requested, actual in ((49, 50), (99, 100)):
            with self.subTest(steps=requested):
                schedule = make_ddim_timesteps("uniform", requested, 1000, verbose=False)
                self.assertEqual(len(schedule), actual)
                self.assertNotEqual(len(schedule), requested)


if __name__ == "__main__":
    unittest.main()
