from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np


class SpoofingMetrics(ABC):
    """Stage 6 (Abstract): Khuôn mẫu tính chỉ số đánh giá (EER và minDCF).

    Input:
        pos_scores (np.ndarray): Điểm dự đoán lớp bonafide (`label == 1`),
            shape `(N_pos,)`, với `N_pos = None` (động theo số mẫu thật).
        neg_scores (np.ndarray): Điểm dự đoán lớp spoof (`label == 0`),
            shape `(N_neg,)`, với `N_neg = None` (động theo số mẫu giả).
    Output:
        Tuple[float, float]: `(eer, mindcf)` — hai giá trị số thực vô hướng.
    """

    @abstractmethod
    def compute_eer(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
        ...

    @abstractmethod
    def compute_mindcf(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
        prior: float = 0.5,
        cost_fn: float = 1.0,
    ) -> float:
        ...

    @abstractmethod
    def evaluate(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> Tuple[float, float]:
        ...


class DefaultSpoofingMetrics(SpoofingMetrics):
    """Stage 6 (Default Mock): Trả về `(0.0, 0.0)` đúng định dạng đầu ra."""

    def compute_eer(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
        return 0.0

    def compute_mindcf(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
        prior: float = 0.5,
        cost_fn: float = 1.0,
    ) -> float:
        return 0.0

    def evaluate(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> Tuple[float, float]:
        return self.compute_eer(pos_scores, neg_scores), self.compute_mindcf(pos_scores, neg_scores)


def create_metrics(kind: str = "default", **kwargs) -> SpoofingMetrics:
    """Factory tạo instance cho Stage 6 (`SpoofingMetrics`)."""
    registry = {
        "default": DefaultSpoofingMetrics,
    }
    if kind not in registry:
        raise ValueError(f"Unknown SpoofingMetrics kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
