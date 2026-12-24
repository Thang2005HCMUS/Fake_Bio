"""Stage 4 (End-to-End Model): Kết hợp `SSLFrontend` (Stage 4a) và `NestedRes2NetTDNN` (Stage 4b).

Giữ hai tên thuộc tính thành phần `self.ssl_model` và `self.backend` khớp tuyệt đối với
cơ chế ánh xạ checkpoint trong `src.stage4_model.infer.map_author_state_dict_keys`
(`Nested_Res2Net_TDNN.*` <-> `backend.*`).
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn

from .nes2net_backend import NestedRes2NetTDNN, create_backend
from .ssl_frontend import SSLFrontend, create_ssl_frontend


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


class WavLMNes2NetModel(WavLMNes2Net):
    """Stage 4 (Real End-to-End Model): Ghép `SSLFrontend` (WavLM + SEA/WeightedSum/AttM) và `Nes2Net*Backend`.

    Hỗ trợ:
    - Nhận trực tiếp `ssl_model` và `backend` đã khởi tạo từ `main.py` / `infer.py`, hoặc
      tự khởi tạo qua factory dựa trên `ssl_kind` / `backend_kind`.
    - Đóng băng linh hoạt front-end SSL qua tham số `ssl_freeze` (hoặc alias `SSL_freeze` của mã gốc)
      và hàm `set_ssl_trainable(trainable)`.
    - Thống kê số lượng tham số (`total`, `ssl`, `backend`) phục vụ báo cáo thực nghiệm.
    """

    def __init__(
        self,
        ssl_model: Optional[SSLFrontend] = None,
        backend: Optional[NestedRes2NetTDNN] = None,
        *,
        ssl_kind: str = "wavlm",
        ssl_params: Optional[Mapping[str, Any]] = None,
        backend_kind: str = "nes2net_x",
        backend_params: Optional[Mapping[str, Any]] = None,
        ssl_freeze: bool = False,
    ) -> None:
        super().__init__()
        self.ssl_model: SSLFrontend = (
            ssl_model
            if ssl_model is not None
            else create_ssl_frontend(ssl_kind, **dict(ssl_params or {}))
        )
        self.backend: NestedRes2NetTDNN = (
            backend
            if backend is not None
            else create_backend(backend_kind, **dict(backend_params or {}))
        )
        if not isinstance(self.ssl_model, SSLFrontend):
            raise TypeError(
                f"ssl_model phải kế thừa SSLFrontend, nhận {type(self.ssl_model).__name__}."
            )
        if not isinstance(self.backend, NestedRes2NetTDNN):
            raise TypeError(
                f"backend phải kế thừa NestedRes2NetTDNN, nhận {type(self.backend).__name__}."
            )

        self.default_ssl_freeze = bool(ssl_freeze)
        if self.default_ssl_freeze:
            self.set_ssl_trainable(False)

    def set_ssl_trainable(self, trainable: bool) -> None:
        """Bật hoặc tắt cập nhật gradient (`requires_grad`) cho toàn bộ `ssl_model`."""
        self.default_ssl_freeze = not trainable
        for param in self.ssl_model.parameters():
            param.requires_grad_(trainable)

    def count_parameters(self, trainable_only: bool = True) -> Dict[str, int]:
        """Đếm số tham số toàn mô hình, riêng `ssl_model` và riêng `backend`."""

        def _count(module: nn.Module) -> int:
            return sum(
                p.numel() for p in module.parameters() if (not trainable_only or p.requires_grad)
            )

        total = _count(self)
        ssl_cnt = _count(self.ssl_model)
        backend_cnt = _count(self.backend)
        return {
            "total": total,
            "ssl": ssl_cnt,
            "backend": backend_cnt,
        }

    def extract_features(
        self,
        x: torch.Tensor,
        ssl_freeze: Optional[bool] = None,
    ) -> torch.Tensor:
        """Trích xuất đặc trưng `(B, 1024, T)` từ sóng âm đầu vào qua `ssl_model`."""
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Đầu vào phải là torch.Tensor, nhận {type(x).__name__}.")
        if x.ndim not in (1, 2, 3):
            raise ValueError(
                f"Đầu vào sóng âm phải có shape (B, L) (hoặc 1D/3D tương thích), nhận {tuple(x.shape)}."
            )
        if x.numel() == 0:
            raise ValueError("Tensor sóng âm đầu vào bị rỗng (0 phần tử).")

        if not x.is_floating_point():
            x = x.float()

        freeze = self.default_ssl_freeze if ssl_freeze is None else bool(ssl_freeze)
        if freeze:
            with torch.no_grad():
                feat = self.ssl_model(x)
        else:
            feat = self.ssl_model(x)

        if feat.ndim != 3:
            raise ValueError(
                f"Đầu ra từ ssl_model phải có 3 chiều (B, C, T), nhận shape {tuple(feat.shape)}."
            )
        return feat

    def forward(
        self,
        x: torch.Tensor,
        ssl_freeze: bool = False,
        *,
        SSL_freeze: Optional[bool] = None,
    ) -> torch.Tensor:
        freeze = (
            bool(SSL_freeze)
            if SSL_freeze is not None
            else (bool(ssl_freeze) or self.default_ssl_freeze)
        )
        x_ssl_feat = self.extract_features(x, ssl_freeze=freeze)  # (B, 1024, T)
        logits = self.backend(x_ssl_feat)  # (B, 1)
        return logits


def create_model(kind: str = "default", **kwargs) -> WavLMNes2Net:
    """Factory tạo instance cho Stage 4 (`WavLMNes2Net`)."""
    registry = {
        "default": DefaultWavLMNes2Net,
        "wavlm_nes2net": WavLMNes2NetModel,
        "nes2net": lambda **kw: WavLMNes2NetModel(backend_kind="nes2net", **kw),
        "nes2net_x": lambda **kw: WavLMNes2NetModel(backend_kind="nes2net_x", **kw),
        "nes2net_x_selu": lambda **kw: WavLMNes2NetModel(backend_kind="nes2net_x_selu", **kw),
    }
    if kind not in registry:
        raise ValueError(f"Unknown WavLMNes2Net kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
