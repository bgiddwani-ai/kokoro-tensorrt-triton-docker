import unittest

import numpy as np

from kokoro_triton.audio_quality import signal_metrics


class AudioSignalTests(unittest.TestCase):
    def test_signal_levels_distinguish_speech_silence_and_clipping(self):
        rate = 24000
        wave = 0.2 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
        measured = signal_metrics(wave, rate)
        self.assertAlmostEqual(measured["seconds"], 1)
        self.assertAlmostEqual(measured["rms"], 0.2 / np.sqrt(2), places=4)
        self.assertEqual(measured["clipped_sample_fraction"], 0)
        self.assertEqual(measured["silent_frame_fraction"], 0)
        self.assertEqual(
            signal_metrics(np.zeros(rate), rate)["silent_frame_fraction"], 1
        )
        self.assertEqual(
            signal_metrics(np.ones(rate), rate)["clipped_sample_fraction"], 1
        )

    def test_rejects_invalid_audio(self):
        for value, rate in [
            (np.array([]), 24000),
            (np.array([np.nan]), 24000),
            (np.array([np.inf]), 24000),
            (np.zeros((8, 2)), 24000),
            (np.ones(8), 0),
        ]:
            with (
                self.subTest(shape=value.shape, rate=rate),
                self.assertRaises(ValueError),
            ):
                signal_metrics(value, rate)
