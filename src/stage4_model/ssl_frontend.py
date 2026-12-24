"""Stage 4a (HM5): Speech Foundation Model Front-end (WavLM + SEA/WeightedSum/AttM).

Kế thừa thiết kế và tên tham số từ mã nguồn gốc của tác giả để bảo đảm tương thích
trực tiếp khi nạp checkpoint WavLM + Nes2Net / Nes2Net-X:
- Nguồn gốc: https://github.com/Liu-Tianchi/Nes2Net/blob/main/models/WavLM_Nes2Net_X.py
  (T. Liu et al., IEEE TIFS, 2025; Apache-2.0 License).

Khác biệt chủ động so với `SSLModel` gốc nhằm khớp quy ước nhóm 2 và sửa lỗi tiềm ẩn:
1. `forward(x)` trả về trực tiếp tensor `(B, 1024, T)` (đã đảo trục từ `(B, T, 1024)`),
   đúng hợp đồng đầu vào của Stage 4b (`NestedRes2NetTDNN`).
2. Không tự động gọi `self.model.train()` khi chạy suy luận (mã gốc gọi `.train()` mỗi
   khi lệch thiết bị, có thể làm bật dropout ngoài ý muốn lúc eval).
3. Hỗ trợ 3 chế độ nạp backbone: `s3prl` (mặc định, khớp 100% khóa `ssl_model.model.*`),
   `torchaudio` (dự phòng khi Kaggle lỗi tương thích `s3prl`), và inject `backbone`
   tùy chỉnh (phục vụ kiểm thử nhanh trên CPU/CI không cần tải trọng số nặng).
"""

from abc import ABC, abstractmethod
from contextlib import contextmanager
import sys
import types
from typing import Any, Dict, Iterator, List, Optional
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


def ensure_torchaudio_s3prl_compat() -> None:
    """Vá tương thích cho `s3prl` trên `torchaudio >= 2.2` (như 2.11 trên Kaggle).

    `torchaudio` bản mới đã xóa các hàm cũ `set_audio_backend`, `get_audio_backend`,
    `list_audio_backends` và mô-đun `torchaudio.sox_effects`, khiến `s3prl.hub` báo lỗi
    ngay lúc import các upstream không liên quan.
    """
    try:
        import torchaudio
    except ImportError:
        return

    if not hasattr(torchaudio, "set_audio_backend"):
        torchaudio.set_audio_backend = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    if not hasattr(torchaudio, "get_audio_backend"):
        torchaudio.get_audio_backend = lambda: "soundfile"  # type: ignore[attr-defined]
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]

    if "torchaudio.sox_effects" not in sys.modules and not hasattr(torchaudio, "sox_effects"):
        sox_stub = types.ModuleType("torchaudio.sox_effects")
        sox_stub.init_sox_effects = lambda: None  # type: ignore[attr-defined]
        sox_stub.shutdown_sox_effects = lambda: None  # type: ignore[attr-defined]
        sox_stub.apply_effects_tensor = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        sox_stub.apply_effects_file = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        sys.modules["torchaudio.sox_effects"] = sox_stub
        torchaudio.sox_effects = sox_stub  # type: ignore[attr-defined]


@contextmanager
def _legacy_torch_load_context() -> Iterator[None]:
    """Tạm đặt `weights_only=False` mặc định khi `s3prl` nạp checkpoint Fairseq cũ trên PyTorch >= 2.6."""
    orig_load = torch.load

    def _compat_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _compat_load  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.load = orig_load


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


class TorchaudioWavLMWrapper(nn.Module):
    """Lớp bọc dự phòng dùng `torchaudio.pipelines.WAVLM_LARGE` khi `s3prl` lỗi trên Kaggle.

    Xuất `{"hidden_states": [h_0, h_1, ..., h_24]}` gồm 25 tầng `(B, T, 1024)`:
    - `h_0`: đặc trưng sau CNN feature extractor + feature projection.
    - `h_1..h_24`: đầu ra 24 tầng Transformer encoder.
    """

    def __init__(self, model: Optional[nn.Module] = None) -> None:
        super().__init__()
        if model is not None:
            self.wavlm = model
        else:
            try:
                import torchaudio
            except ImportError as exc:
                raise ImportError(
                    "Không thể nạp dự phòng WavLM vì chưa cài `torchaudio`. "
                    "Hãy cài `torchaudio` hoặc `s3prl` theo requirements.txt."
                ) from exc
            self.wavlm = torchaudio.pipelines.WAVLM_LARGE.get_model()

    def forward(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        # Trích đặc trưng CNN tầng 0 + 24 tầng Transformer để khớp đủ 25 hidden_states như s3prl
        if hasattr(self.wavlm, "feature_extractor") and hasattr(self.wavlm, "encoder"):
            feat, lengths = self.wavlm.feature_extractor(x, None)
            layer0 = self.wavlm.encoder.feature_projection(feat)
            transformer_layers = self.wavlm.encoder.extract_features(feat, lengths)
            if isinstance(transformer_layers, tuple):
                transformer_layers = transformer_layers[0]
            hidden_states = [layer0, *list(transformer_layers)]
        else:
            layers, _ = self.wavlm.extract_features(x)
            hidden_states = list(layers)
        return {"hidden_states": hidden_states}


class WavLMSSLFrontend(SSLFrontend):
    """Stage 4a (HM5): WavLM Large front-end kèm gộp 25 tầng đặc trưng (SEA / WeightedSum / AttM).

    Tên các thuộc tính tham số (`model`, `avg_pool`, `fc_att_merge`, `weight_hidd`,
    `W`, `W1`, `W2`, `linear_proj`) được giữ giống hệt `SSLModel` trong mã nguồn gốc
    `Liu-Tianchi/Nes2Net` để nạp trực tiếp state_dict checkpoint của tác giả.
    """

    SUPPORTED_AGG = ("SEA", "WeightedSum", "AttM")
    SUPPORTED_PROVIDERS = ("s3prl", "torchaudio", "auto")

    def __init__(
        self,
        agg: str = "SEA",
        n_layer: int = 25,
        out_dim: int = 1024,
        upstream_name: str = "wavlm_large",
        backbone_provider: str = "s3prl",
        backbone: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        if agg not in self.SUPPORTED_AGG:
            raise ValueError(
                f"Unsupported aggregation method: {agg!r}. Choose from {self.SUPPORTED_AGG}."
            )
        if n_layer < 1:
            raise ValueError(f"n_layer must be >= 1, got {n_layer}.")
        if out_dim < 1:
            raise ValueError(f"out_dim must be >= 1, got {out_dim}.")

        self.agg = agg
        self.n_layer = n_layer
        self.out_dim = out_dim
        self.upstream_name = upstream_name
        self.backbone_provider = backbone_provider

        self.model = self._build_backbone(
            backbone=backbone,
            backbone_provider=backbone_provider,
            upstream_name=upstream_name,
        )

        # Khởi tạo mô-đun gộp đặc trưng khớp kiến trúc và tên tham số mã gốc
        if self.agg == "SEA":
            bottleneck_dim = max(1, int(self.n_layer // 3))  # 25 // 3 == 8
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.fc_att_merge = nn.Sequential(
                nn.Linear(self.n_layer, bottleneck_dim, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(bottleneck_dim, self.n_layer, bias=False),
                nn.Sigmoid(),
            )
        elif self.agg == "WeightedSum":
            self.weight_hidd = nn.Parameter(torch.ones(self.n_layer))
        elif self.agg == "AttM":
            self.n_feat = self.out_dim
            bottleneck_att = max(1, int(self.n_layer // 2))  # 25 // 2 == 12
            self.W = nn.Parameter(torch.randn(self.n_feat, 1))
            self.W1 = nn.Parameter(torch.randn(self.n_layer, bottleneck_att))
            self.W2 = nn.Parameter(torch.randn(bottleneck_att, self.n_layer))
            self.hidden = int(self.n_layer * self.n_feat / 4)
            self.linear_proj = nn.Linear(self.n_layer * self.n_feat, self.n_feat)
            self.SWISH = nn.SiLU()

    @classmethod
    def _build_backbone(
        cls,
        backbone: Optional[nn.Module],
        backbone_provider: str,
        upstream_name: str,
    ) -> nn.Module:
        if backbone is not None:
            return backbone

        if backbone_provider not in cls.SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported backbone_provider: {backbone_provider!r}. "
                f"Choose from {cls.SUPPORTED_PROVIDERS}."
            )

        if backbone_provider == "s3prl":
            return cls._load_s3prl_upstream(upstream_name)

        if backbone_provider == "torchaudio":
            return TorchaudioWavLMWrapper()

        # backbone_provider == "auto": ưu tiên s3prl, dự phòng torchaudio
        try:
            return cls._load_s3prl_upstream(upstream_name)
        except Exception as exc:
            warnings.warn(
                f"Không thể nạp '{upstream_name}' qua s3prl ({exc}); "
                "chuyển sang dự phòng torchaudio WAVLM_LARGE.",
                RuntimeWarning,
                stacklevel=3,
            )
            return TorchaudioWavLMWrapper()

    @staticmethod
    def _load_s3prl_upstream(upstream_name: str) -> nn.Module:
        ensure_torchaudio_s3prl_compat()

        # Ưu tiên import trực tiếp hubconf của WavLM để tránh `s3prl.hub` nạp hàng chục
        # upstream cũ không liên quan (ví dụ ESPnet, torchaudio.sox_effects).
        if upstream_name in ("wavlm", "wavlm_base", "wavlm_base_plus", "wavlm_large"):
            try:
                from s3prl.upstream.wavlm import hubconf as wavlm_hubconf

                factory_fn = getattr(wavlm_hubconf, upstream_name)
                with _legacy_torch_load_context():
                    return factory_fn()
            except ImportError as exc:
                raise ImportError(
                    "Không tìm thấy thư viện `s3prl`. Hãy cài `s3prl>=0.4.15`, "
                    "hoặc dùng `backbone_provider='torchaudio'` / truyền `backbone` mock khi test CPU."
                ) from exc

        try:
            from s3prl import hub
        except ImportError as exc:
            raise ImportError(
                "Không tìm thấy thư viện `s3prl`. Hãy cài `s3prl>=0.4.15`, "
                "hoặc dùng `backbone_provider='torchaudio'` / truyền `backbone` mock khi test CPU."
            ) from exc

        if not hasattr(hub, upstream_name):
            raise ValueError(f"s3prl.hub không có mô hình upstream {upstream_name!r}.")
        with _legacy_torch_load_context():
            return getattr(hub, upstream_name)()

    def _weighted_sum(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        layer_num = len(hidden_states)
        if layer_num > self.n_layer:
            raise ValueError(
                f"Số tầng hidden_states ({layer_num}) vượt quá n_layer ({self.n_layer})."
            )
        stacked_feature = torch.stack(hidden_states, dim=0)  # (L_layers, B, T, D)
        _, *origin_shape = stacked_feature.shape
        stacked_feature = stacked_feature.view(layer_num, -1)
        norm_weights = F.softmax(self.weight_hidd[:layer_num], dim=-1)
        weighted_feature = (norm_weights.unsqueeze(-1) * stacked_feature).sum(dim=0)
        return weighted_feature.view(*origin_shape)  # (B, T, D)

    def _se_merge(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        if len(hidden_states) != self.n_layer:
            raise ValueError(
                f"SEA yêu cầu đúng {self.n_layer} tầng hidden_states, nhận {len(hidden_states)}."
            )
        stacked_feature = torch.stack(hidden_states, dim=1)  # (B, n_layer, T, D)
        b, c, _, _ = stacked_feature.size()
        y = self.avg_pool(stacked_feature).view(b, c)
        y = self.fc_att_merge(y).view(b, c, 1, 1)
        stacked_feature = stacked_feature * y.expand_as(stacked_feature)
        return torch.sum(stacked_feature, dim=1)  # (B, T, D)

    def _att_merge(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        if len(hidden_states) != self.n_layer:
            raise ValueError(
                f"AttM yêu cầu đúng {self.n_layer} tầng hidden_states, nhận {len(hidden_states)}."
            )
        x = torch.stack(hidden_states, dim=1)  # (B, n_layer, T, D)
        x_input = x
        x = torch.mean(x, dim=2, keepdim=True)  # (B, n_layer, 1, D)
        x = self.SWISH(torch.matmul(x, self.W))  # (B, n_layer, 1, 1)
        x = self.SWISH(torch.matmul(x.view(-1, self.n_layer), self.W1))  # (B, n_layer // 2)
        x = torch.sigmoid(torch.matmul(x, self.W2))  # (B, n_layer)
        x = x.unsqueeze(-1).unsqueeze(-1)  # (B, n_layer, 1, 1)
        x = torch.mul(x, x_input)  # (B, n_layer, T, D)
        x = x.permute(0, 2, 3, 1).contiguous().view(x.size(0), x.size(2), -1)  # (B, T, n_layer*D)
        return self.linear_proj(x)  # (B, T, D)

    def extract_hidden_states(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        if x.ndim == 1:
            input_tmp = x.unsqueeze(0)
        elif x.ndim == 2:
            input_tmp = x
        elif x.ndim == 3:
            input_tmp = x[:, :, 0]
        else:
            raise ValueError(
                f"Đầu vào sóng âm phải có 1, 2 hoặc 3 chiều (B, L), nhận shape {tuple(x.shape)}."
            )

        raw_out: Any = self.model(input_tmp)
        if isinstance(raw_out, dict):
            if "hidden_states" not in raw_out:
                raise KeyError("Đầu ra dict từ SSL backbone thiếu khóa 'hidden_states'.")
            hidden_states = list(raw_out["hidden_states"])
        elif isinstance(raw_out, (list, tuple)):
            hidden_states = list(raw_out)
        else:
            raise TypeError(
                f"Đầu ra SSL backbone không hợp lệ: {type(raw_out).__name__} "
                "(cần dict['hidden_states'] hoặc list[Tensor])."
            )

        if not hidden_states:
            raise ValueError("Danh sách hidden_states từ SSL backbone bị rỗng.")
        return {"hidden_states": hidden_states}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.extract_hidden_states(x)
        hidden_states = emb["hidden_states"]

        if self.agg == "SEA":
            merged = self._se_merge(hidden_states)  # (B, T, out_dim)
        elif self.agg == "WeightedSum":
            merged = self._weighted_sum(hidden_states)  # (B, T, out_dim)
        elif self.agg == "AttM":
            merged = self._att_merge(hidden_states)  # (B, T, out_dim)
        else:
            raise ValueError(f"Unsupported aggregation method: {self.agg!r}")

        # Đảo trục (B, T, 1024) -> (B, 1024, T) đúng hợp đồng Stage 4a -> Stage 4b
        return merged.permute(0, 2, 1).contiguous()


def create_ssl_frontend(kind: str = "default", **kwargs) -> SSLFrontend:
    """Factory tạo instance cho Stage 4a (`SSLFrontend`)."""
    registry = {
        "default": DefaultSSLFrontend,
        "wavlm": WavLMSSLFrontend,
    }
    if kind not in registry:
        raise ValueError(f"Unknown SSLFrontend kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
