import unittest
import numpy as np
import torch

from src.stage2_preprocess import AudioPreprocessor, DefaultAudioPreprocessor, create_preprocessor


class TestAudioPreprocessor(unittest.TestCase):
    """Test cho Stage 2: AudioPreprocessor / DefaultAudioPreprocessor & create_preprocessor."""

    def test_factory_and_inheritance(self) -> None:
        preproc = create_preprocessor("default", max_len=64000)
        self.assertIsInstance(preproc, AudioPreprocessor)
        self.assertIsInstance(preproc, DefaultAudioPreprocessor)

        with self.assertRaises(ValueError):
            create_preprocessor("unknown_kind")

    def test_modes_output_shape_and_dtype(self) -> None:
        preproc = create_preprocessor("default", max_len=64000)
        x_raw = np.ones((80000,), dtype=np.float32)

        x_train = preproc(x_raw, mode="train")
        self.assertIsInstance(x_train, torch.Tensor)
        self.assertEqual(tuple(x_train.shape), (64000,))
        self.assertEqual(x_train.dtype, torch.float32)

        x_4s = preproc(x_raw, mode="4s")
        self.assertEqual(tuple(x_4s.shape), (64000,))

        x_full = preproc(x_raw, mode="full")
        self.assertEqual(tuple(x_full.shape), (80000,))

        with self.assertRaises(ValueError):
            preproc(x_raw, mode="invalid")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
