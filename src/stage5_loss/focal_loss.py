from abc import ABC, abstractmethod
import torch
import torch.nn as nn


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


def create_loss(kind: str = "default", **kwargs) -> BinaryFocalLoss:
    """Factory tạo instance cho Stage 5 (`BinaryFocalLoss`)."""
    registry = {
        "default": DefaultBinaryFocalLoss,
    }
    if kind not in registry:
        raise ValueError(f"Unknown BinaryFocalLoss kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
