from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np


class AudioReader(ABC):
    """Stage 1 (Abstract): Khuôn mẫu đọc file âm thanh thô và chuẩn hóa tần số lấy mẫu.

    Input:
        file_path (str): Đường dẫn tới file `.flac` hoặc `.wav` với thời lượng bất kỳ.
        label (Optional[int]): Nhãn tùy chọn (`1` = bonafide, `0` = spoof).
    Output:
        Tuple[np.ndarray, Optional[int]]:
            - x_raw: `np.ndarray` 1D shape `(L_raw,)`, dtype `float32`,
              với `L_raw = None` (động = `target_sr * số_giây_của_file`).
            - label: `int` hoặc `None`.
    """

    @abstractmethod
    def load(
        self, file_path: str, label: Optional[int] = None
    ) -> Tuple[np.ndarray, Optional[int]]:
        """Đọc và resample file âm thanh về `16000 Hz`, `mono=True`."""
        ...


class DefaultAudioReader(AudioReader):
    """Stage 1 (Default Mock): Trả về sóng âm giả lập đúng định dạng để test pipeline."""

    def __init__(self, dummy_len: int = 64000) -> None:
        self.dummy_len = dummy_len

    def load(
        self, file_path: str, label: Optional[int] = None
    ) -> Tuple[np.ndarray, Optional[int]]:
        # Trả về mảng 1D shape (L_raw,) giả lập (mặc định 64000 mẫu = 4s @ 16kHz)
        x_raw = np.ones((self.dummy_len,), dtype=np.float32)
        return x_raw, label


def create_audio_reader(kind: str = "default", **kwargs) -> AudioReader:
    """Factory tạo instance cho Stage 1 (`AudioReader`)."""
    registry = {
        "default": DefaultAudioReader,
    }
    if kind not in registry:
        raise ValueError(f"Unknown AudioReader kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
