from abc import ABC, abstractmethod
import torch
import torch.nn as nn

from .ssl_frontend import SSLFrontend, create_ssl_frontend
from .nes2net_backend import NestedRes2NetTDNN, create_backend


class WavLMNes2Net(nn.Module, ABC):
    """Stage 4 (Abstract End-to-End Model): Khuôn mẫu ghép SSLFrontend (4a) + NestedRes2NetTDNN (4b).

    Input:
        x (torch.Tensor): Batch sóng âm thô từ Stage 3, shape `(B, L)`:
            - Train: `(34, 64000)`.
            - Eval: `(1, L_raw)`.
    Output:
        torch.Tensor: Logit dự đoán thật/giả, shape `(B, 1)`.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor, ssl_freeze: bool = False) -> torch.Tensor:
        ...


class DefaultWavLMNes2Net(WavLMNes2Net):
    """Stage 4 (Default Mock): Ghép DefaultSSLFrontend (4a) + DefaultNestedRes2NetTDNN (4b)."""

    def __init__(
        self,
        ssl_model: SSLFrontend | None = None,
        backend: NestedRes2NetTDNN | None = None,
    ) -> None:
        super().__init__()
        self.ssl_model = ssl_model or create_ssl_frontend("default")
        self.backend = backend or create_backend("default")

    def forward(self, x: torch.Tensor, ssl_freeze: bool = False) -> torch.Tensor:
        if ssl_freeze:
            with torch.no_grad():
                x_ssl_feat = self.ssl_model(x)  # (B, 1024, T)
        else:
            x_ssl_feat = self.ssl_model(x)  # (B, 1024, T)
        return self.backend(x_ssl_feat)  # (B, 1)


def create_model(kind: str = "default", **kwargs) -> WavLMNes2Net:
    """Factory tạo instance cho Stage 4 (`WavLMNes2Net`)."""
    registry = {
        "default": DefaultWavLMNes2Net,
    }
    if kind not in registry:
        raise ValueError(f"Unknown WavLMNes2Net kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
