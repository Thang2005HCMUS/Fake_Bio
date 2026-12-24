import os
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np

from src.stage1_input import (
    AudioReader,
    DefaultAudioReader,
    LibrosaAudioReader,
    create_audio_reader,
)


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


class TestLibrosaAudioReader(unittest.TestCase):
    """Test cho Stage 1 thật: LibrosaAudioReader (mock librosa để chạy nhẹ trên CI)."""

    def test_factory_and_validation(self) -> None:
        reader = create_audio_reader("librosa", target_sr=16000, mono=True)
        self.assertIsInstance(reader, AudioReader)
        self.assertIsInstance(reader, LibrosaAudioReader)

        with self.assertRaises(ValueError):
            create_audio_reader("librosa", target_sr=0)

    def test_missing_file_raises(self) -> None:
        reader = create_audio_reader("librosa")
        with self.assertRaises(FileNotFoundError):
            reader.load("/nonexistent/path/missing.flac")

    def test_load_resamples_and_returns_float32_1d(self) -> None:
        reader = create_audio_reader("librosa", target_sr=16000, mono=True)
        fake_librosa = mock.MagicMock()
        fake_librosa.load.return_value = (np.linspace(-0.5, 0.5, 32000, dtype=np.float64), 16000)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            with mock.patch.dict(sys.modules, {"librosa": fake_librosa}):
                x_raw, label = reader.load(tmp_path, label=0)

            fake_librosa.load.assert_called_once_with(tmp_path, sr=16000, mono=True)
            self.assertIsInstance(x_raw, np.ndarray)
            self.assertEqual(x_raw.shape, (32000,))
            self.assertEqual(x_raw.dtype, np.float32)
            self.assertTrue(x_raw.flags["C_CONTIGUOUS"])
            self.assertEqual(label, 0)
        finally:
            os.remove(tmp_path)

    def test_load_rejects_empty_or_non_finite_audio(self) -> None:
        reader = create_audio_reader("librosa")
        with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            for bad_wave in (
                np.array([], dtype=np.float32),
                np.array([0.1, np.nan, 0.2], dtype=np.float32),
            ):
                fake_librosa = mock.MagicMock()
                fake_librosa.load.return_value = (bad_wave, 16000)
                with mock.patch.dict(sys.modules, {"librosa": fake_librosa}):
                    with self.assertRaises(ValueError):
                        reader.load(tmp_path)
        finally:
            os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main()
