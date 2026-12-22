from abc import ABC, abstractmethod
from typing import Literal, Optional
import numpy as np
import torch


class AudioPreprocessor(ABC):
    """Stage 2 (Abstract): Khuôn mẫu tiền xử lý sóng âm (RawBoost + cắt/pad + Tensor).

    Input:
        x_raw (np.ndarray): Mảng 1D từ Stage 1, shape `(L_raw,)`, dtype `float32` (`L_raw = None`).
    Output:
        torch.Tensor:
            - Mode `"train"` hoặc `"4s"`: shape cố định `(64000,)`, dtype `torch.float32`.
            - Mode `"full"` (dev/eval): shape động `(L_raw,)`, dtype `torch.float32`.
    """

    @abstractmethod
    def apply_rawboost(
        self, x_raw: np.ndarray, rawboost_args: Optional[object] = None
    ) -> np.ndarray:
        """Thêm nhiễu tăng cường dữ liệu RawBoost (chỉ dùng khi train)."""
        ...

    @abstractmethod
    def pad_random(self, x: np.ndarray) -> np.ndarray:
        """Cắt ngẫu nhiên hoặc lặp lại để cố định độ dài về `(64000,)` khi train."""
        ...

    @abstractmethod
    def pad_eval(self, x: np.ndarray) -> np.ndarray:
        """Cắt từ đầu hoặc lặp lại để cố định độ dài về `(64000,)` khi eval `4s`."""
        ...

    @abstractmethod
    def __call__(
        self,
        x_raw: np.ndarray,
        mode: Literal["train", "4s", "full"] = "train",
        rawboost_args: Optional[object] = None,
    ) -> torch.Tensor:
        """Chạy toàn bộ bước tiền xử lý cho 1 mẫu âm thanh."""
        ...


class DefaultAudioPreprocessor(AudioPreprocessor):
    """Stage 2 (Default Mock): Trả về tensor đúng định dạng `(64000,)` hoặc `(L_raw,)`."""

    def __init__(self, max_len: int = 64000) -> None:
        self.max_len = max_len

    def apply_rawboost(
        self, x_raw: np.ndarray, rawboost_args: Optional[object] = None
    ) -> np.ndarray:
        return x_raw  # giữ nguyên shape (L_raw,)

    def pad_random(self, x: np.ndarray) -> np.ndarray:
        return np.ones((self.max_len,), dtype=np.float32)  # shape (64000,)

    def pad_eval(self, x: np.ndarray) -> np.ndarray:
        return np.ones((self.max_len,), dtype=np.float32)  # shape (64000,)

    def __call__(
        self,
        x_raw: np.ndarray,
        mode: Literal["train", "4s", "full"] = "train",
        rawboost_args: Optional[object] = None,
    ) -> torch.Tensor:
        if mode in ("train", "4s"):
            return torch.ones((self.max_len,), dtype=torch.float32)
        if mode == "full":
            return torch.ones((x_raw.shape[0],), dtype=torch.float32)
        raise ValueError(f"Unsupported mode: {mode}")


def create_preprocessor(kind: str = "default", **kwargs) -> AudioPreprocessor:
    """Factory tạo instance cho Stage 2 (`AudioPreprocessor`)."""
    registry = {
        "default": DefaultAudioPreprocessor,
    }
    if kind not in registry:
        raise ValueError(f"Unknown AudioPreprocessor kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
