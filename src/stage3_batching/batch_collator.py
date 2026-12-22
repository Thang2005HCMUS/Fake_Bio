from abc import ABC, abstractmethod
from typing import List, Tuple
import torch


class BatchCollator(ABC):
    """Stage 3 (Abstract): Khuôn mẫu gom batch từ Stage 2 và tạo nhãn làm mượt (soft label).

    Input:
        samples (List[Tuple[torch.Tensor, int]]): Danh sách `B` phần tử `(x_inp, label)`:
            - Train: `B = 34`, mỗi `x_inp` có shape cố định `(64000,)`.
            - Dev/Eval: `B = 1`, mỗi `x_inp` có shape động `(L_raw,)`.
    Output:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - x_batch: shape `(B, L)` — Train: `(34, 64000)`, Eval: `(1, L_raw)`.
            - label_batch: shape `(B,)`, dtype `torch.int64` (`0` hoặc `1`).
            - soft_label: shape `(B, 1)`, dtype `torch.float32` (`0.05` hoặc `0.95`).
    """

    @abstractmethod
    def build_soft_labels(self, labels: torch.Tensor) -> torch.Tensor:
        """Chuyển nhãn cứng `{0, 1}` thành nhãn mượt `{0.05, 0.95}`."""
        ...

    @abstractmethod
    def collate(
        self, samples: List[Tuple[torch.Tensor, int]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gom batch từ danh sách các mẫu `(x_inp, label)`."""
        ...


class DefaultBatchCollator(BatchCollator):
    """Stage 3 (Default Mock): Gom các mẫu thành tensor `(B, L)` và sinh soft label `(B, 1)`."""

    def build_soft_labels(self, labels: torch.Tensor) -> torch.Tensor:
        return (labels.float() * 0.9 + 0.05).unsqueeze(1)  # shape: (B, 1)

    def collate(
        self, samples: List[Tuple[torch.Tensor, int]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_batch = torch.stack([s[0] for s in samples], dim=0).float()  # shape: (B, L)
        label_batch = torch.tensor([s[1] for s in samples], dtype=torch.int64)  # shape: (B,)
        soft_label = self.build_soft_labels(label_batch)  # shape: (B, 1)
        return x_batch, label_batch, soft_label


def create_collator(kind: str = "default", **kwargs) -> BatchCollator:
    """Factory tạo instance cho Stage 3 (`BatchCollator`)."""
    registry = {
        "default": DefaultBatchCollator,
    }
    if kind not in registry:
        raise ValueError(f"Unknown BatchCollator kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
