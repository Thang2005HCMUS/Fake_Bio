from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class SEModule(nn.Module, ABC):
    """Khuôn mẫu lớp Squeeze-and-Excitation 1D (nằm bên trong Bottle2neck).

    Input:
        x (torch.Tensor): Shape `(B, C, T)`.
    Output:
        torch.Tensor: Shape `(B, C, T)`.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ...


class DefaultSEModule(SEModule):
    """Default Mock cho SEModule: trả về nguyên dạng `(B, C, T)`."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x  # shape: (B, C, T)


class ASTP(nn.Module, ABC):
    """Khuôn mẫu Attentive Statistics Pooling (nằm trong NestedRes2NetTDNN).

    Input:
        x (torch.Tensor): Shape `(B, 1024, T)`.
    Output:
        torch.Tensor: Shape `(B, 2048)` (ghép `[mean, std]` theo trục thời gian).
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ...


class DefaultASTP(ASTP):
    """Default Mock cho ASTP: trả về `(B, 2 * in_dim)`."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        return torch.ones((b, c * 2), device=x.device, dtype=torch.float32)


class Bottle2neck(nn.Module, ABC):
    """Khuôn mẫu Nested Layer (khối lõi trong từng nhánh của NestedRes2NetTDNN).

    Input:
        x (torch.Tensor): Nhánh đặc trưng con từ Outer Layer, shape `(B, C, T)`
            (mặc định `C = 1024 // 8 = 128`).
    Output:
        torch.Tensor: Shape `(B, C, T)` (mặc định `(B, 128, T)`).
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ...


class DefaultBottle2neck(Bottle2neck):
    """Default Mock cho Bottle2neck: trả về nguyên dạng `(B, C, T)`."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x  # shape: (B, C, T)


class NestedRes2NetTDNN(nn.Module, ABC):
    """Stage 4b (Abstract): Khuôn mẫu Back-end Classifier (Outer Layer + Pooling + FC).

    Input:
        x (torch.Tensor): Đặc trưng từ Stage 4a (`SSLFrontend`), shape `(B, 1024, T)`.
    Output:
        torch.Tensor: Logit dự đoán thật/giả, shape `(B, 1)` (`(34, 1)` khi train, `(1, 1)` khi eval).
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ...


class DefaultNestedRes2NetTDNN(NestedRes2NetTDNN):
    """Stage 4b (Default Mock): Trả về logit `(B, 1)` có hỗ trợ `backward()`."""

    def __init__(self) -> None:
        super().__init__()
        self._dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        return torch.ones((b, 1), device=x.device, dtype=torch.float32) + self._dummy_param * 0.0


def create_backend(kind: str = "default", **kwargs) -> NestedRes2NetTDNN:
    """Factory tạo instance cho Stage 4b (`NestedRes2NetTDNN`)."""
    registry = {
        "default": DefaultNestedRes2NetTDNN,
    }
    if kind not in registry:
        raise ValueError(f"Unknown NestedRes2NetTDNN kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
