"""Stage 6 (HM4): Tính toán các chỉ số đánh giá sinh trắc học & chống giả mạo (DET, EER, minDCF, TAR@FAR).

Tham chiếu:
- `utils.py` (`compute_det_curve`, `compute_eer`) và `EER_minDCF.py` từ repo gốc
  `https://github.com/Liu-Tianchi/Nes2Net` (T. Liu et al., IEEE TIFS, 2025; Apache-2.0 License).
- Chỉ dùng `numpy` thuần (không phụ thuộc cứng `scikit-learn`/`pandas`) để chạy nhẹ trên mọi môi trường.
"""

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np


def _validate_scores_1d(scores: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} không được rỗng (cần ít nhất 1 mẫu để tính metric).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} chứa giá trị không hữu hạn (NaN hoặc Inf).")
    return arr


def compute_det_curve(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tính đường cong DET `(frr, far, thresholds)` khớp hàm `compute_det_curve` trong `utils.py` gốc.

    Quy ước: điểm càng cao càng nghiêng về lớp thật (`bonafide`, `label == 1`).
    Tại ngưỡng `t`:
    - Mẫu bị từ chối nếu `score < t` (hoặc `<= t` theo bước nhảy rời rạc trên mảng đã sắp xếp).
    - `frr` (False Rejection Rate / FNR): tỉ lệ mẫu thật bị từ chối nhầm.
    - `far` (False Acceptance Rate / FPR): tỉ lệ mẫu giả được chấp nhận nhầm.
    """
    target = _validate_scores_1d(pos_scores, "pos_scores")
    nontarget = _validate_scores_1d(neg_scores, "neg_scores")

    n_scores = target.size + nontarget.size
    all_scores = np.concatenate((target, nontarget))
    labels = np.concatenate((np.ones(target.size, dtype=np.float64), np.zeros(nontarget.size, dtype=np.float64)))

    indices = np.argsort(all_scores, kind="mergesort")
    sorted_scores = all_scores[indices]
    sorted_labels = labels[indices]

    tar_trial_sums = np.cumsum(sorted_labels)
    nontarget_trial_sums = nontarget.size - (np.arange(1, n_scores + 1) - tar_trial_sums)

    frr = np.concatenate((np.atleast_1d(0.0), tar_trial_sums / target.size))
    far = np.concatenate((np.atleast_1d(1.0), nontarget_trial_sums / nontarget.size))
    thresholds = np.concatenate((np.atleast_1d(sorted_scores[0] - 0.001), sorted_scores))

    # Gộp các điểm có ngưỡng trùng nhau (ties): khi nhiều mẫu có cùng đúng giá trị score `s`,
    # ngưỡng quyết định thực tế chỉ đánh giá tại biên của từng giá trị `unique`
    if sorted_scores.size > 1:
        # Giữ điểm đầu tiên (ngưỡng dưới min) và điểm cuối của mỗi nhóm giá trị bằng nhau
        change_mask = np.ones(thresholds.size, dtype=bool)
        # thresholds[1:] là sorted_scores; nếu sorted_scores[k] == sorted_scores[k+1],
        # trạng thái sau khi dịch qua tất cả các phần tử bằng `s` mới là ngưỡng `> s`.
        dup = sorted_scores[:-1] == sorted_scores[1:]
        change_mask[1:-1] = ~dup
        frr = frr[change_mask]
        far = far[change_mask]
        thresholds = thresholds[change_mask]

    return frr, far, thresholds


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


class EERMinDCFMetrics(SpoofingMetrics):
    """Stage 6 (Real): Tính EER, minDCF, FAR/FRR và TAR@FAR từ đường cong DET.

    - `normalize_dcf=False` (mặc định): khớp trực tiếp `calculate_mindcf` trong `EER_minDCF.py`
      của tác giả (`min_t [prior * cost_fp * FAR(t) + (1 - prior) * cost_fn * FRR(t)]` khi `prior=0.5`).
    - `normalize_dcf=True`: chia chuẩn hóa cho `min(prior * cost_fn, (1 - prior) * cost_fp)` theo chuẩn ASVspoof.
    """

    def __init__(
        self,
        prior: float = 0.5,
        cost_fn: float = 1.0,
        cost_fp: float = 1.0,
        normalize_dcf: bool = False,
    ) -> None:
        if not (0.0 < prior < 1.0):
            raise ValueError(f"prior phải thuộc khoảng (0.0, 1.0), nhận {prior}.")
        if cost_fn <= 0.0 or cost_fp <= 0.0:
            raise ValueError(f"cost_fn và cost_fp phải > 0, nhận ({cost_fn}, {cost_fp}).")

        self.prior = float(prior)
        self.cost_fn = float(cost_fn)
        self.cost_fp = float(cost_fp)
        self.normalize_dcf = bool(normalize_dcf)

    def compute_eer_with_threshold(
        self, pos_scores: np.ndarray, neg_scores: np.ndarray
    ) -> Tuple[float, float]:
        """Trả về `(eer, eer_threshold)` tại điểm `|FRR - FAR|` nhỏ nhất."""
        frr, far, thresholds = compute_det_curve(pos_scores, neg_scores)
        min_idx = int(np.nanargmin(np.abs(frr - far)))
        eer = float((frr[min_idx] + far[min_idx]) / 2.0)
        return eer, float(thresholds[min_idx])

    def compute_eer(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
        eer, _ = self.compute_eer_with_threshold(pos_scores, neg_scores)
        return eer

    def compute_mindcf(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
        prior: float | None = None,
        cost_fn: float | None = None,
    ) -> float:
        p = self.prior if prior is None else float(prior)
        c_fn = self.cost_fn if cost_fn is None else float(cost_fn)
        if not (0.0 < p < 1.0):
            raise ValueError(f"prior phải thuộc khoảng (0.0, 1.0), nhận {p}.")
        if c_fn <= 0.0:
            raise ValueError(f"cost_fn phải > 0, nhận {c_fn}.")

        frr, far, _ = compute_det_curve(pos_scores, neg_scores)
        # Khi p = 0.5, c_fn = c_fp = 1.0 => dcf = 0.5 * far + 0.5 * frr (khớp EER_minDCF.py của tác giả)
        dcf = p * c_fn * frr + (1.0 - p) * self.cost_fp * far
        min_dcf = float(np.min(dcf))
        if self.normalize_dcf:
            denom = min(p * c_fn, (1.0 - p) * self.cost_fp)
            min_dcf = float(min_dcf / denom)
        return min_dcf

    def compute_far_frr_at_threshold(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
        threshold: float,
    ) -> Tuple[float, float]:
        """Tính `(far, frr)` tại một ngưỡng quyết định `score > threshold` (khớp DET thresholds)."""
        target = _validate_scores_1d(pos_scores, "pos_scores")
        nontarget = _validate_scores_1d(neg_scores, "neg_scores")
        far = float(np.mean(nontarget > threshold))
        frr = float(np.mean(target <= threshold))
        return far, frr

    def compute_tar_at_far(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
        target_far: float = 0.01,
    ) -> Tuple[float, float]:
        """Tính `(tar, threshold)` lớn nhất thỏa mãn `FAR <= target_far` (`TAR = 1 - FRR`)."""
        if not (0.0 <= target_far <= 1.0):
            raise ValueError(f"target_far phải thuộc [0.0, 1.0], nhận {target_far}.")
        frr, far, thresholds = compute_det_curve(pos_scores, neg_scores)
        valid = np.where(far <= target_far)[0]
        if valid.size == 0:
            best_idx = int(np.argmin(far))
        else:
            tar_candidates = 1.0 - frr[valid]
            best_idx = int(valid[int(np.argmax(tar_candidates))])
        return float(1.0 - frr[best_idx]), float(thresholds[best_idx])

    def evaluate(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> Tuple[float, float]:
        return (
            self.compute_eer(pos_scores, neg_scores),
            self.compute_mindcf(pos_scores, neg_scores),
        )


def create_metrics(kind: str = "default", **kwargs) -> SpoofingMetrics:
    """Factory tạo instance cho Stage 6 (`SpoofingMetrics`)."""
    registry = {
        "default": DefaultSpoofingMetrics,
        "eer_mindcf": EERMinDCFMetrics,
        "det_eer": EERMinDCFMetrics,
    }
    if kind not in registry:
        raise ValueError(f"Unknown SpoofingMetrics kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
