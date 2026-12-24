import importlib.util
import unittest
from unittest import mock
import numpy as np
import torch

from src.stage2_preprocess import (
    AudioPreprocessor,
    DefaultAudioPreprocessor,
    RawBoostPreprocessor,
    create_preprocessor,
    process_rawboost_feature,
)
from src.stage2_preprocess.rawboost import normWav


HAS_SCIPY = importlib.util.find_spec("scipy") is not None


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


class TestRawBoostPreprocessor(unittest.TestCase):
    """Test cho Stage 2 thật: RawBoostPreprocessor & helper RawBoost."""

    def test_factory_and_validation(self) -> None:
        preproc = create_preprocessor("rawboost", sample_rate=16000, max_len=64000, algo=8)
        self.assertIsInstance(preproc, AudioPreprocessor)
        self.assertIsInstance(preproc, RawBoostPreprocessor)
        self.assertEqual(preproc.rawboost_config.algo, 8)

        with self.assertRaises(ValueError):
            create_preprocessor("rawboost", sample_rate=0)
        with self.assertRaises(ValueError):
            create_preprocessor("rawboost", max_len=-1)

    def test_pad_random_and_pad_eval_lengths(self) -> None:
        preproc = create_preprocessor("rawboost", sample_rate=16000, max_len=100, algo=0)

        short = np.arange(30, dtype=np.float32)
        exact = np.arange(100, dtype=np.float32)
        long_sig = np.arange(250, dtype=np.float32)

        np.random.seed(42)
        out_short = preproc.pad_random(short)
        out_exact = preproc.pad_random(exact)
        out_long = preproc.pad_random(long_sig)

        self.assertEqual(out_short.shape, (100,))
        self.assertEqual(out_exact.shape, (100,))
        self.assertEqual(out_long.shape, (100,))
        np.testing.assert_array_equal(out_exact, exact)

        eval_short = preproc.pad_eval(short)
        eval_long = preproc.pad_eval(long_sig)
        self.assertEqual(eval_short.shape, (100,))
        np.testing.assert_array_equal(eval_short[:30], short)
        np.testing.assert_array_equal(eval_long, long_sig[:100])

        with self.assertRaises(ValueError):
            preproc.pad_random(np.array([], dtype=np.float32))
        with self.assertRaises(ValueError):
            preproc.pad_eval(np.array([], dtype=np.float32))

    def test_modes_and_algo_zero_no_augment(self) -> None:
        preproc = create_preprocessor("rawboost", sample_rate=16000, max_len=128, algo=0)
        x_raw = np.linspace(-0.5, 0.5, 200, dtype=np.float32)

        x_full = preproc(x_raw, mode="full")
        self.assertEqual(tuple(x_full.shape), (200,))
        self.assertEqual(x_full.dtype, torch.float32)
        np.testing.assert_allclose(x_full.numpy(), x_raw)

        x_4s = preproc(x_raw, mode="4s")
        self.assertEqual(tuple(x_4s.shape), (128,))
        np.testing.assert_allclose(x_4s.numpy(), x_raw[:128])

        np.random.seed(42)
        x_train_a = preproc(x_raw, mode="train")
        np.random.seed(42)
        x_train_b = preproc(x_raw, mode="train")
        self.assertEqual(tuple(x_train_a.shape), (128,))
        np.testing.assert_allclose(x_train_a.numpy(), x_train_b.numpy())

        with self.assertRaises(ValueError):
            preproc(x_raw, mode="invalid")  # type: ignore[arg-type]

    def test_algo8_runs_parallel_lnl_and_isd(self) -> None:
        x_raw = np.full((64,), 0.25, dtype=np.float32)
        with mock.patch(
            "src.stage2_preprocess.rawboost.LnL_convolutive_noise",
            return_value=np.full((64,), 0.5, dtype=np.float64),
        ) as mock_lnl, mock.patch(
            "src.stage2_preprocess.rawboost.ISD_additive_noise",
            return_value=np.full((64,), 0.75, dtype=np.float64),
        ) as mock_isd:
            out = process_rawboost_feature(x_raw, sr=16000, algo=8)

        mock_lnl.assert_called_once()
        mock_isd.assert_called_once()
        self.assertEqual(out.shape, (64,))
        self.assertEqual(out.dtype, np.float32)
        # (0.5 + 0.75) = 1.25 -> normWav(..., False) -> 1.0
        np.testing.assert_allclose(out, np.ones((64,), dtype=np.float32))

    def test_norm_wav_guards_zero_signal(self) -> None:
        zeros = np.zeros((32,), dtype=np.float32)
        np.testing.assert_array_equal(normWav(zeros, True), zeros)
        np.testing.assert_array_equal(normWav(zeros, False), zeros)

    def test_apply_rawboost_preserves_instance_algo_when_dict_omits_algo(self) -> None:
        preproc = create_preprocessor("rawboost", sample_rate=16000, max_len=64, algo=0)
        x_raw = np.linspace(-0.2, 0.2, 64, dtype=np.float32)
        out = preproc.apply_rawboost(x_raw, rawboost_args={"P": 5})
        np.testing.assert_array_equal(out, x_raw)

    @unittest.skipUnless(HAS_SCIPY, "scipy chưa được cài trong môi trường CI nhẹ")
    def test_algo8_with_real_scipy(self) -> None:
        preproc = create_preprocessor("rawboost", sample_rate=16000, max_len=1600, algo=8)
        t = np.linspace(0, 0.1, 1600, endpoint=False, dtype=np.float32)
        x_raw = 0.5 * np.sin(2 * np.pi * 440.0 * t)

        np.random.seed(42)
        out_a = preproc(x_raw, mode="train")
        np.random.seed(42)
        out_b = preproc(x_raw, mode="train")

        self.assertEqual(tuple(out_a.shape), (1600,))
        self.assertTrue(torch.isfinite(out_a).all())
        self.assertLessEqual(float(out_a.abs().max()), 1.0 + 1e-6)
        np.testing.assert_allclose(out_a.numpy(), out_b.numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
