from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from engines.audio_runtime import (
    convert_rate,
    load_audio,
    process_chunks,
    save_exclusive,
    validate_audio,
    validate_paths,
)


class ChunkAudioTests(unittest.TestCase):
    def test_identity_survives_boundaries_final_partial_and_stereo(self):
        random = np.random.default_rng(123)
        for frames in (1, 3, 11, 17, 18, 23, 128, 131):
            audio = random.uniform(-0.8, 0.8, size=(frames, 2)).astype(np.float32)
            for overlap in (0, 1, 3, 5):
                with self.subTest(frames=frames, overlap=overlap):
                    output = process_chunks(audio, lambda block, _: block, chunk=11, overlap=overlap, context=4)
                    np.testing.assert_array_equal(output, audio)

    def test_constant_model_has_no_chunk_seam_gain(self):
        audio = np.ones((997, 2), np.float32) * 0.2
        output = process_chunks(audio, lambda block, _: block * 2, chunk=200, overlap=61, context=45)
        np.testing.assert_allclose(output, 0.4, atol=1e-7)

    def test_rejects_changed_shape_and_nonfinite_model(self):
        audio = np.zeros((20, 1), np.float32)
        with self.assertRaisesRegex(RuntimeError, "shape"):
            process_chunks(audio, lambda block, _: block[:-1], chunk=10, overlap=2, context=2)
        with self.assertRaisesRegex(RuntimeError, "NaN"):
            process_chunks(audio, lambda block, _: block + np.nan, chunk=10, overlap=2, context=2)

    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            process_chunks(np.zeros((20, 1)), lambda block, _: block, chunk=10, overlap=6, context=1)

    def test_silence_remains_silent_through_resampling(self):
        output = convert_rate(np.zeros((441, 2), np.float32), 44100, 48000)
        self.assertEqual(output.shape, (480, 2))
        self.assertEqual(np.count_nonzero(output), 0)

    def test_nonintegral_resampling_frame_count(self):
        output = convert_rate(np.ones((123, 1), np.float32), 44100, 48000)
        self.assertEqual(len(output), (123 * 48000 + 44099) // 44100)

    def test_rejects_nan_channels_and_rates(self):
        for audio, rate in (([[np.nan]], 48000), (np.zeros((10, 6)), 48000), ([[0]], 7999)):
            with self.assertRaises(ValueError):
                validate_audio(audio, rate)

    def test_oversized_decode_is_rejected_before_reading_audio(self):
        with patch("engines.audio_runtime.sf.info", return_value=SimpleNamespace(frames=50_000_001, channels=1)):
            with patch("engines.audio_runtime.sf.read") as read:
                with self.assertRaisesRegex(ValueError, "50 million"):
                    load_audio(Path("metadata-only-fixture.wav"))
                read.assert_not_called()

    def test_upsampling_checks_expanded_memory_before_allocating(self):
        with patch("engines.audio_runtime.MAX_AUDIO_SAMPLES", 10):
            with patch("engines.audio_runtime.resample_poly") as resample:
                with self.assertRaisesRegex(ValueError, "50 million"):
                    convert_rate(np.zeros((2, 1), np.float32), 8000, 48000)
                resample.assert_not_called()


class OutputTests(unittest.TestCase):
    def test_truncated_pcm_containers_are_rejected_before_losing_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = np.zeros((24000, 2), np.float32)
            for format_name, endian in [("WAV", "LITTLE"), ("WAV", "BIG"), ("RF64", "LITTLE"), ("AIFF", "FILE")]:
                path = Path(directory) / f"complete-{format_name}-{endian}.audio"
                sf.write(path, audio, 48000, format=format_name, subtype="FLOAT", endian=endian)
                complete = path.read_bytes()
                for patch_container_length in (False, True):
                    truncated = bytearray(complete[:-4000])
                    if patch_container_length:
                        if format_name == "RF64":
                            truncated[20:28] = (len(truncated) - 8).to_bytes(8, "little")
                        else:
                            byteorder = "big" if format_name == "AIFF" or endian == "BIG" else "little"
                            truncated[4:8] = (len(truncated) - 8).to_bytes(4, byteorder)
                    path.write_bytes(truncated)
                    with self.subTest(format=format_name, endian=endian, patch_container_length=patch_container_length):
                        with self.assertRaisesRegex(ValueError, "Truncated (WAV|AIFF)"):
                            load_audio(path)
                path.write_bytes(complete)
                restored, rate = load_audio(path)
                np.testing.assert_array_equal(restored, audio)
                self.assertEqual(rate, 48000)

    def test_lossless_decoder_cannot_silently_return_a_shorter_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "complete.flac"
            sf.write(path, np.zeros((256, 1), np.float32), 48000)
            with patch("engines.audio_runtime.sf.read", return_value=(np.zeros((240, 1), np.float32), 48000)):
                with self.assertRaisesRegex(ValueError, "decoded 240 frames, expected 256"):
                    load_audio(path)

    def test_float_export_exact_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.wav"
            audio = np.array([[0.1, -0.1], [1.1, -1.1], [0.0, 0.0]], np.float32)
            save_exclusive(path, audio, 48000)
            restored, rate = load_audio(path)
            self.assertEqual(rate, 48000)
            np.testing.assert_array_equal(restored, audio)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                save_exclusive(path, audio * 0, 48000)
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(list(path.parent.glob(".sonora-*")))

    def test_refuses_input_alias_and_invalid_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "original.wav"
            save_exclusive(path, np.zeros((10, 1), np.float32), 48000)
            with self.assertRaises(ValueError):
                validate_paths(path, path.parent / "." / path.name)
            with self.assertRaises(ValueError):
                save_exclusive(path.with_suffix(".mp3"), np.zeros((10, 1), np.float32), 48000)


if __name__ == "__main__":
    unittest.main()
