import unittest
import numpy as np

from src.stage1_input import AudioReader, DefaultAudioReader, create_audio_reader


class TestAudioReader(unittest.TestCase):
    """Test cho Stage 1: AudioReader / DefaultAudioReader & create_audio_reader."""

    def test_factory_and_inheritance(self) -> None:
        reader = create_audio_reader("default", dummy_len=48000)
        self.assertIsInstance(reader, AudioReader)
        self.assertIsInstance(reader, DefaultAudioReader)

        with self.assertRaises(ValueError):
            create_audio_reader("unknown_kind")

    def test_load_output_shape_and_dtype(self) -> None:
        reader = create_audio_reader("default", dummy_len=48000)
        x_raw, label = reader.load("dummy.flac", label=1)
        self.assertIsInstance(x_raw, np.ndarray)
        self.assertEqual(x_raw.shape, (48000,))
        self.assertEqual(x_raw.dtype, np.float32)
        self.assertEqual(label, 1)


if __name__ == "__main__":
    unittest.main()
