import os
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


class LibrosaAudioReader(AudioReader):
    """Stage 1 (Real): Đọc file âm thanh bằng `librosa`, chuẩn hóa `target_sr` và `mono`.

    Tương thích với bước đọc file trong `datasetsrawboost_TC.py` của repo gốc
    (`https://github.com/Liu-Tianchi/Nes2Net`, Apache-2.0 License):
    `librosa.load(file_path, sr=16000, mono=True)`.

    `librosa` được import lười bên trong `load()` để môi trường CI nhẹ không cần
    cài thêm thư viện audio vẫn import được module này.
    """

    def __init__(self, target_sr: int = 16000, mono: bool = True) -> None:
        if target_sr <= 0:
            raise ValueError(f"target_sr phải dương, nhận được: {target_sr}")
        self.target_sr = int(target_sr)
        self.mono = bool(mono)

    def load(
        self, file_path: str, label: Optional[int] = None
    ) -> Tuple[np.ndarray, Optional[int]]:
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Không tìm thấy file âm thanh: {file_path}")

        try:
            import librosa
        except ImportError as exc:
            raise ImportError(
                "Cần cài đặt 'librosa' để sử dụng LibrosaAudioReader "
                "(xem requirements.txt)."
            ) from exc

        try:
            waveform, _ = librosa.load(file_path, sr=self.target_sr, mono=self.mono)
        except Exception as exc:
            raise RuntimeError(f"Lỗi đọc file âm thanh '{file_path}': {exc}") from exc

        x_raw = np.asarray(waveform, dtype=np.float32)
        if x_raw.ndim > 1:
            if self.mono:
                x_raw = np.mean(x_raw, axis=0, dtype=np.float32)
            else:
                raise ValueError(
                    f"Hợp đồng Stage 1 yêu cầu mảng 1D (mono=True), "
                    f"nhưng '{file_path}' trả về shape {x_raw.shape}."
                )
        if x_raw.size == 0:
            raise ValueError(f"File âm thanh rỗng (0 mẫu): {file_path}")
        if not np.all(np.isfinite(x_raw)):
            raise ValueError(f"File âm thanh chứa giá trị NaN/Inf: {file_path}")

        x_raw = np.ascontiguousarray(x_raw.reshape(-1), dtype=np.float32)
        return x_raw, label


def create_audio_reader(kind: str = "default", **kwargs) -> AudioReader:
    """Factory tạo instance cho Stage 1 (`AudioReader`)."""
    registry = {
        "default": DefaultAudioReader,
        "librosa": LibrosaAudioReader,
    }
    if kind not in registry:
        raise ValueError(f"Unknown AudioReader kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
