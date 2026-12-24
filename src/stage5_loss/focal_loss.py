"""Stage 5 (HM2): Hàm mất mát Binary Focal Loss.

Tham chiếu công thức gốc của tác giả:
- `BinaryFocalLoss` trong `https://github.com/Liu-Tianchi/Nes2Net/blob/main/train.py`
  (T. Liu et al., IEEE TIFS, 2025; Apache-2.0 License)
- T.-Y. Lin et al., "Focal Loss for Dense Object Detection," ICCV 2017.
"""

from abc import ABC, abstractmethod
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module, ABC):
    """Stage 5 (Abstract): Khuôn mẫu hàm mất mát Binary Focal Loss.

    Input:
        logits (torch.Tensor): Dự đoán từ Stage 4, shape `(B, 1)` (Train: `(34, 1)`).
        targets (torch.Tensor): Nhãn làm mượt từ Stage 3, shape `(B, 1)` (`0.05` hoặc `0.95`).
    Output:
        torch.Tensor: Scalar loss 0 chiều, shape `()`, dtype `torch.float32`.
    """

    @abstractmethod
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ...


class DefaultBinaryFocalLoss(BinaryFocalLoss):
    """Stage 5 (Default Mock): Trả về scalar tensor `()` có giữ graph để test `backward()`."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return (logits - targets).pow(2).mean() * 0.0 + torch.tensor(
            0.5, device=logits.device, dtype=torch.float32
        )


class FocalLossBinary(BinaryFocalLoss):
    """Stage 5 (Real): Binary Focal Loss khớp tuyệt đối công thức trong `train.py` của Nes2Net.

    Công thức:
        `bce = BCEWithLogits(logits, targets)` (hoặc `BCE` khi `use_logits=False`)
        `pt = exp(-bce)`
        `focal = alpha * (1 - pt) ** gamma * bce`
    """

    SUPPORTED_REDUCTIONS = ("mean", "sum", "none")

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        use_logits: bool = True,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma phải >= 0.0, nhận {gamma}.")
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha phải thuộc (0.0, 1.0], nhận {alpha}.")
        if reduction not in self.SUPPORTED_REDUCTIONS:
            raise ValueError(
                f"reduction không hợp lệ: {reduction!r}. Chọn từ {self.SUPPORTED_REDUCTIONS}."
            )

        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.use_logits = bool(use_logits)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
            raise TypeError("logits và targets đều phải là torch.Tensor.")
        if logits.numel() == 0 or targets.numel() == 0:
            raise ValueError("logits và targets không được rỗng (0 phần tử).")

        # Đồng bộ `(B,)` -> `(B, 1)` nếu một trong hai ở dạng 1D cùng kích thước batch
        if logits.ndim == 2 and logits.shape[1] == 1 and targets.ndim == 1:
            if targets.shape[0] != logits.shape[0]:
                raise ValueError(
                    f"Kích thước batch không khớp: logits={tuple(logits.shape)} vs targets={tuple(targets.shape)}."
                )
            targets = targets.unsqueeze(1)
        elif targets.ndim == 2 and targets.shape[1] == 1 and logits.ndim == 1:
            if logits.shape[0] != targets.shape[0]:
                raise ValueError(
                    f"Kích thước batch không khớp: logits={tuple(logits.shape)} vs targets={tuple(targets.shape)}."
                )
            logits = logits.unsqueeze(1)
        elif tuple(logits.shape) != tuple(targets.shape):
            raise ValueError(
                f"Shape của logits {tuple(logits.shape)} và targets {tuple(targets.shape)} phải khớp nhau."
            )

        logits_f = logits.float()
        targets_f = targets.to(device=logits.device, dtype=torch.float32)

        if self.use_logits:
            bce_loss = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        else:
            if bool((logits_f < 0.0).any() or (logits_f > 1.0).any()):
                raise ValueError(
                    "Khi use_logits=False, dự đoán đầu vào phải nằm trong đoạn xác suất [0.0, 1.0]."
                )
            bce_loss = F.binary_cross_entropy(
                logits_f.clamp(min=1e-7, max=1.0 - 1e-7),
                targets_f,
                reduction="none",
            )

        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * ((1.0 - pt) ** self.gamma) * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


def create_loss(kind: str = "default", **kwargs) -> BinaryFocalLoss:
    """Factory tạo instance cho Stage 5 (`BinaryFocalLoss`)."""
    registry = {
        "default": DefaultBinaryFocalLoss,
        "binary_focal": FocalLossBinary,
        "focal": FocalLossBinary,
    }
    if kind not in registry:
        raise ValueError(f"Unknown BinaryFocalLoss kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
