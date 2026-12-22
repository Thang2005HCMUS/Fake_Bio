from abc import ABC, abstractmethod
from typing import Dict, List
import torch
import torch.nn as nn


class SSLFrontend(nn.Module, ABC):
    """Stage 4a (Abstract): Khuôn mẫu Speech Foundation Model (WavLM) + Feature Aggregation.

    Input:
        x (torch.Tensor): Batch sóng âm thô từ Stage 3, shape `(B, L)`:
            - Train: `(34, 64000)`.
            - Eval: `(1, L_raw)`.
    Output:
        torch.Tensor: Đặc trưng đã gộp từ 25 tầng ẩn và đảo trục, shape `(B, 1024, T)`:
            - Với `T` động theo `L` (`T ≈ 199` khi `L = 64000`).
    """

    @abstractmethod
    def _se_merge(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """Gộp 25 tầng ẩn bằng Squeeze-and-Excitation Aggregation (SEA)."""
        ...

    @abstractmethod
    def _weighted_sum(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """Gộp 25 tầng ẩn bằng tổng có trọng số học được."""
        ...

    @abstractmethod
    def _att_merge(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """Gộp 25 tầng ẩn bằng Attentive Merging (AttM)."""
        ...

    @abstractmethod
    def extract_hidden_states(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        """Trích xuất danh sách hidden states từ SSL backbone."""
        ...

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Trích xuất, gộp đặc trưng SSL và đảo trục sang `(B, 1024, T)`."""
        ...


class DefaultSSLFrontend(SSLFrontend):
    """Stage 4a (Default Mock): Sinh tensor giả lập `(B, 1024, T)` đúng chuẩn đầu ra."""

    def __init__(self, n_layer: int = 25, out_dim: int = 1024) -> None:
        super().__init__()
        self.n_layer = n_layer
        self.out_dim = out_dim

    def _se_merge(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        return hidden_states[-1]  # shape: (B, T, 1024)

    def _weighted_sum(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        return hidden_states[-1]  # shape: (B, T, 1024)

    def _att_merge(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        return hidden_states[-1]  # shape: (B, T, 1024)

    def extract_hidden_states(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        b, length = x.shape
        t_frames = max(1, length // 320)
        return {
            "hidden_states": [
                torch.ones((b, t_frames, self.out_dim), device=x.device, dtype=torch.float32)
                for _ in range(self.n_layer)
            ]
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, length = x.shape
        t_frames = max(1, length // 320)
        return torch.ones((b, self.out_dim, t_frames), device=x.device, dtype=torch.float32)


def create_ssl_frontend(kind: str = "default", **kwargs) -> SSLFrontend:
    """Factory tạo instance cho Stage 4a (`SSLFrontend`)."""
    registry = {
        "default": DefaultSSLFrontend,
    }
    if kind not in registry:
        raise ValueError(f"Unknown SSLFrontend kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
