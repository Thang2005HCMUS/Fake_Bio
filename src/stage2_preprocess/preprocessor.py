from abc import ABC, abstractmethod
from typing import Literal, Optional
import numpy as np
import torch

from .rawboost import RawBoostConfig, process_rawboost_feature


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


class RawBoostPreprocessor(AudioPreprocessor):
    """Stage 2 (Real): Tiền xử lý thật kế thừa `datasetsrawboost_TC.py` của Nes2Net.

    - `mode == "train"`: RawBoost (`algo=8` = song song `(1||2)`) -> `pad_random` -> `(64000,)`.
    - `mode == "4s"`: không RawBoost -> `pad_eval` (lặp/cắt từ đầu) -> `(64000,)`.
    - `mode == "full"`: không RawBoost, không cắt/pad -> giữ nguyên `(L_raw,)`.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        max_len: int = 64000,
        algo: int = 8,
        **rawboost_kwargs,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate phải dương, nhận được: {sample_rate}")
        if max_len <= 0:
            raise ValueError(f"max_len phải dương, nhận được: {max_len}")
        self.sample_rate = int(sample_rate)
        self.max_len = int(max_len)
        self.algo = int(algo)
        self.rawboost_config = RawBoostConfig(algo=self.algo, **rawboost_kwargs)

    @staticmethod
    def _validate_waveform(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Sóng âm đầu vào phải là mảng 1D, nhận được shape {arr.shape}.")
        if arr.size == 0:
            raise ValueError("Sóng âm đầu vào rỗng (0 mẫu).")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Sóng âm đầu vào chứa giá trị NaN hoặc Inf.")
        return arr

    def apply_rawboost(
        self, x_raw: np.ndarray, rawboost_args: Optional[object] = None
    ) -> np.ndarray:
        arr = self._validate_waveform(x_raw)
        if rawboost_args is None:
            cfg = self.rawboost_config
            algo = self.algo
        else:
            cfg = RawBoostConfig.from_obj(rawboost_args)
            has_explicit_algo = (
                isinstance(rawboost_args, RawBoostConfig)
                or (isinstance(rawboost_args, dict) and "algo" in rawboost_args)
                or hasattr(rawboost_args, "algo")
            )
            algo = cfg.algo if has_explicit_algo else self.algo
        if algo == 0:
            return arr.copy()
        augmented = process_rawboost_feature(arr, self.sample_rate, args=cfg, algo=algo)
        return np.asarray(augmented, dtype=np.float32)

    def pad_random(self, x: np.ndarray) -> np.ndarray:
        """Cắt ngẫu nhiên hoặc lặp lại (`np.tile`) về đúng độ dài `self.max_len`.

        Khớp logic `pad_random` trong `datasetsrawboost_TC.py`; xử lý an toàn trường
        hợp `x_len == 0` (báo lỗi) và `x_len == max_len` (trả về bản sao trực tiếp).
        """
        arr = self._validate_waveform(x)
        x_len = arr.shape[0]
        if x_len == self.max_len:
            return arr.copy()
        if x_len > self.max_len:
            stt = int(np.random.randint(x_len - self.max_len))
            return np.ascontiguousarray(arr[stt : stt + self.max_len], dtype=np.float32)
        num_repeats = int(self.max_len / x_len) + 1
        padded_x = np.tile(arr, num_repeats)
        return self.pad_random(padded_x)

    def pad_eval(self, x: np.ndarray) -> np.ndarray:
        """Cắt từ đầu hoặc lặp lại (`np.tile`) về đúng độ dài `self.max_len` (tất định)."""
        arr = self._validate_waveform(x)
        x_len = arr.shape[0]
        if x_len >= self.max_len:
            return np.ascontiguousarray(arr[: self.max_len], dtype=np.float32)
        num_repeats = int(np.ceil(self.max_len / x_len))
        padded_x = np.tile(arr, num_repeats)
        return np.ascontiguousarray(padded_x[: self.max_len], dtype=np.float32)

    def __call__(
        self,
        x_raw: np.ndarray,
        mode: Literal["train", "4s", "full"] = "train",
        rawboost_args: Optional[object] = None,
    ) -> torch.Tensor:
        arr = self._validate_waveform(x_raw)
        if mode == "train":
            x_aug = self.apply_rawboost(arr, rawboost_args=rawboost_args)
            x_out = self.pad_random(x_aug)
            return torch.tensor(x_out, dtype=torch.float32)
        if mode == "4s":
            x_out = self.pad_eval(arr)
            return torch.tensor(x_out, dtype=torch.float32)
        if mode == "full":
            return torch.tensor(np.ascontiguousarray(arr, dtype=np.float32), dtype=torch.float32)
        raise ValueError(f"Unsupported mode: {mode}")


def create_preprocessor(kind: str = "default", **kwargs) -> AudioPreprocessor:
    """Factory tạo instance cho Stage 2 (`AudioPreprocessor`)."""
    registry = {
        "default": DefaultAudioPreprocessor,
        "rawboost": RawBoostPreprocessor,
    }
    if kind not in registry:
        raise ValueError(f"Unknown AudioPreprocessor kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
