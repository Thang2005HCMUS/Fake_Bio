"""Stage 4b: Nes2Net / Nes2Net-X / Nes2Net-X-SeLU Back-end Classifiers.

Cài đặt đầy đủ các lớp con (`SqueezeExcitation1D`, `AttentiveStatisticsPooling`,
`Nes2NetBottle2neck`, `Nes2NetXBottle2neck`) và 3 biến thể back-end chính thức
của bài báo:
- `Nes2NetBackend` (`kind="nes2net"`): Kiến trúc Nested Res2Net cộng dồn + Conv1d + ReLU.
- `Nes2NetXBackend` (`kind="nes2net_x"`): Nested Res2Net nâng cao dùng Concat + Conv2d + Learnable Weighted Sum + ReLU.
- `Nes2NetXSeLUBackend` (`kind="nes2net_x_selu"`): Biến thể Nes2Net-X dùng kích hoạt SeLU.

Nguồn tham chiếu gốc:
- https://github.com/Liu-Tianchi/Nes2Net/tree/main/models
  (`WavLM_Nes2Net.py`, `WavLM_Nes2Net_X.py`, `WavLM_Nes2Net_X_SeLU.py`;
   T. Liu et al., IEEE TIFS, 2025; Apache-2.0 License).

Tất cả tên thuộc tính có tham số (`se`, `linear1`, `linear2`, `conv1`, `bn1`, `convs`,
`bns`, `weighted_sum`, `conv3`, `bn3`, `Build_in_Res2Nets`, `bn`, `pooling`, `fc`)
được giữ khớp 100% với mã gốc của tác giả để nạp trực tiếp pretrained checkpoint
thông qua `src.stage4_model.infer.load_checkpoint_into_model`.
"""

from abc import ABC, abstractmethod
import math
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


def _normalize_nes_ratio(nes_ratio: Sequence[int]) -> Tuple[int, int]:
    if not isinstance(nes_ratio, (list, tuple)) or len(nes_ratio) != 2:
        raise ValueError(
            f"nes_ratio phải là list/tuple gồm 2 số nguyên [outer_s1, inner_s2], nhận {nes_ratio!r}."
        )
    s1, s2 = int(nes_ratio[0]), int(nes_ratio[1])
    if s1 < 2 or s2 < 2:
        raise ValueError(
            f"nes_ratio=[s1, s2] yêu cầu s1 >= 2 và s2 >= 2 để tách nhánh đa tỉ lệ, nhận [{s1}, {s2}]."
        )
    return s1, s2


def _normalize_se_ratio(se_ratio: Union[Sequence[int], int]) -> int:
    if isinstance(se_ratio, (list, tuple)):
        if len(se_ratio) == 0:
            raise ValueError("se_ratio dạng list/tuple không được rỗng.")
        ratio = int(se_ratio[0])
    else:
        ratio = int(se_ratio)
    if ratio < 1:
        raise ValueError(f"se_ratio phải >= 1, nhận {ratio}.")
    return ratio


def _build_activation(activation: str) -> nn.Module:
    act_key = activation.lower()
    if act_key == "relu":
        return nn.ReLU()
    if act_key == "selu":
        return nn.SELU()
    raise ValueError(f"Unsupported activation: {activation!r}. Choose from ('relu', 'selu').")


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


class SqueezeExcitation1D(SEModule):
    """Cài đặt thật của Squeeze-and-Excitation 1D (channel-wise recalibration).

    Giữ tên thuộc tính `self.se` khớp `SEModule` gốc của tác giả:
    `AdaptiveAvgPool1d(1) -> Conv1d(C, C//r, 1) -> ReLU -> Conv1d(C//r, C, 1) -> Sigmoid`.
    """

    def __init__(
        self,
        channels: int,
        se_ratio: int = 8,
        min_bottleneck: int = 1,
        *,
        SE_ratio: Optional[int] = None,
    ) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels phải >= 1, nhận {channels}.")
        if min_bottleneck < 1:
            raise ValueError(f"min_bottleneck phải >= 1, nhận {min_bottleneck}.")

        ratio = _normalize_se_ratio(SE_ratio if SE_ratio is not None else se_ratio)
        bottleneck = max(min_bottleneck, channels // ratio)

        self.channels = channels
        self.se_ratio = ratio
        self.bottleneck = bottleneck
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1, padding=0),
            nn.ReLU(),
            nn.Conv1d(bottleneck, channels, kernel_size=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"SqueezeExcitation1D yêu cầu đầu vào 3D (B, C, T), nhận shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.channels:
            raise ValueError(
                f"Số kênh đầu vào ({x.shape[1]}) không khớp channels={self.channels}."
            )
        if x.shape[2] < 1:
            raise ValueError("Chiều thời gian T phải >= 1.")
        weights = self.se(x)  # (B, C, 1)
        return x * weights  # (B, C, T)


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


class AttentiveStatisticsPooling(ASTP):
    """Cài đặt thật của Attentive Statistics Pooling (ECAPA-TDNN / Nes2Net).

    Tính trung bình và độ lệch chuẩn có trọng số chú ý theo trục thời gian `T`,
    sau đó nối `[mean, std]` theo chiều kênh `(B, C, T) -> (B, 2*C)`.
    """

    def __init__(
        self,
        in_dim: int = 1024,
        bottleneck_dim: int = 128,
        global_context_att: bool = False,
    ) -> None:
        super().__init__()
        if in_dim < 1:
            raise ValueError(f"in_dim phải >= 1, nhận {in_dim}.")
        if bottleneck_dim < 1:
            raise ValueError(f"bottleneck_dim phải >= 1, nhận {bottleneck_dim}.")

        self.in_dim = in_dim
        self.bottleneck_dim = bottleneck_dim
        self.global_context_att = global_context_att

        att_in_dim = in_dim * 3 if global_context_att else in_dim
        self.linear1 = nn.Conv1d(att_in_dim, bottleneck_dim, kernel_size=1)
        self.linear2 = nn.Conv1d(bottleneck_dim, in_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2], x.shape[3])
        if x.ndim != 3:
            raise ValueError(
                f"AttentiveStatisticsPooling yêu cầu tensor 3D (B, C, T) hoặc 4D (B, C, F, T), "
                f"nhận shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.in_dim:
            raise ValueError(
                f"Số kênh đầu vào ({x.shape[1]}) không khớp in_dim={self.in_dim}."
            )
        if x.shape[2] < 1:
            raise ValueError("Chiều thời gian T phải >= 1.")

        if self.global_context_att:
            context_mean = torch.mean(x, dim=-1, keepdim=True).expand_as(x)
            unbiased = x.shape[-1] > 1
            context_std = torch.sqrt(
                torch.var(x, dim=-1, keepdim=True, unbiased=unbiased) + 1e-10
            ).expand_as(x)
            x_in = torch.cat((x, context_mean, context_std), dim=1)
        else:
            x_in = x

        alpha = torch.tanh(self.linear1(x_in))  # (B, bottleneck_dim, T)
        alpha = torch.softmax(self.linear2(alpha), dim=2)  # (B, in_dim, T)
        mean = torch.sum(alpha * x, dim=2)  # (B, in_dim)
        var = torch.sum(alpha * (x ** 2), dim=2) - mean ** 2
        std = torch.sqrt(var.clamp(min=1e-10))  # (B, in_dim)
        return torch.cat([mean, std], dim=1)  # (B, 2 * in_dim)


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


class Nes2NetBottle2neck(Bottle2neck):
    """Nested Layer bản gốc `(a) Nes2Net` (cộng dồn phân cấp + `Conv1d` + `SEModule`).

    Khớp `Bottle2neck` trong `models/WavLM_Nes2Net.py` của tác giả.
    """

    def __init__(
        self,
        inplanes: int,
        planes: int,
        kernel_size: int = 3,
        dilation: int = 1,
        scale: int = 8,
        se_ratio: int = 8,
        activation: str = "relu",
        *,
        SE_ratio: Optional[int] = None,
    ) -> None:
        super().__init__()
        if inplanes < 1 or planes < 1:
            raise ValueError(f"inplanes và planes phải >= 1, nhận ({inplanes}, {planes}).")
        if inplanes != planes:
            raise ValueError(
                f"Bottle2neck dùng kết nối dư trực tiếp (out + x) nên cần inplanes == planes, "
                f"nhận inplanes={inplanes}, planes={planes}."
            )
        if scale < 2:
            raise ValueError(f"scale phải >= 2, nhận {scale}.")
        width = int(math.floor(planes / scale))
        if width < 1:
            raise ValueError(
                f"planes ({planes}) phải >= scale ({scale}) để mỗi nhóm kênh có width >= 1."
            )
        if kernel_size < 1 or dilation < 1:
            raise ValueError(
                f"kernel_size và dilation phải >= 1, nhận kernel_size={kernel_size}, dilation={dilation}."
            )

        ratio = _normalize_se_ratio(SE_ratio if SE_ratio is not None else se_ratio)
        min_bn = 2 if activation.lower() == "selu" else 1

        self.inplanes = inplanes
        self.planes = planes
        self.scale = scale
        self.width = width
        self.nums = scale - 1

        self.conv1 = nn.Conv1d(inplanes, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)

        num_pad = math.floor(kernel_size / 2) * dilation
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    width,
                    width,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=num_pad,
                )
                for _ in range(self.nums)
            ]
        )
        self.bns = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(self.nums)])

        self.conv3 = nn.Conv1d(width * scale, planes, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(planes)
        self.act = _build_activation(activation)
        self.se = SqueezeExcitation1D(planes, se_ratio=ratio, min_bottleneck=min_bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.inplanes:
            raise ValueError(
                f"Nes2NetBottle2neck yêu cầu tensor 3D (B, {self.inplanes}, T), "
                f"nhận shape {tuple(x.shape)}."
            )
        residual = x
        out = self.conv1(x)
        out = self.act(out)
        out = self.bn1(out)

        spx = torch.split(out, self.width, dim=1)
        sp = spx[0]
        parts: List[torch.Tensor] = []
        for i in range(self.nums):
            sp = spx[i] if i == 0 else sp + spx[i]
            sp = self.convs[i](sp)
            sp = self.act(sp)
            sp = self.bns[i](sp)
            parts.append(sp)
        parts.append(spx[self.nums])

        out = torch.cat(parts, dim=1)
        out = self.conv3(out)
        out = self.act(out)
        out = self.bn3(out)
        out = self.se(out)
        return out + residual


class Nes2NetXBottle2neck(Bottle2neck):
    """Nested Layer nâng cao `(b) Nes2Net-X` (Concat + `Conv2d` + Learnable Weighted Sum + `SEModule`).

    Khớp `Bottle2neck` trong `models/WavLM_Nes2Net_X.py` (`activation="relu"`) và
    `models/WavLM_Nes2Net_X_SeLU.py` (`activation="selu"`) của tác giả.
    """

    def __init__(
        self,
        inplanes: int,
        planes: int,
        kernel_size: int = 3,
        dilation: int = 1,
        scale: int = 8,
        se_ratio: int = 8,
        activation: str = "relu",
        *,
        SE_ratio: Optional[int] = None,
    ) -> None:
        super().__init__()
        if inplanes < 1 or planes < 1:
            raise ValueError(f"inplanes và planes phải >= 1, nhận ({inplanes}, {planes}).")
        if inplanes != planes:
            raise ValueError(
                f"Bottle2neck dùng kết nối dư trực tiếp (out + x) nên cần inplanes == planes, "
                f"nhận inplanes={inplanes}, planes={planes}."
            )
        if scale < 2:
            raise ValueError(f"scale phải >= 2, nhận {scale}.")
        width = int(math.floor(planes / scale))
        if width < 1:
            raise ValueError(
                f"planes ({planes}) phải >= scale ({scale}) để mỗi nhóm kênh có width >= 1."
            )
        if kernel_size < 1 or dilation < 1:
            raise ValueError(
                f"kernel_size và dilation phải >= 1, nhận kernel_size={kernel_size}, dilation={dilation}."
            )

        ratio = _normalize_se_ratio(SE_ratio if SE_ratio is not None else se_ratio)
        min_bn = 2 if activation.lower() == "selu" else 1

        self.inplanes = inplanes
        self.planes = planes
        self.scale = scale
        self.width = width
        self.nums = scale - 1

        self.conv1 = nn.Conv1d(inplanes, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)

        num_pad = math.floor(kernel_size / 2) * dilation
        convs: List[nn.Module] = []
        bns: List[nn.Module] = []
        weighted_sum: List[nn.Parameter] = []
        for i in range(self.nums):
            convs.append(
                nn.Conv2d(
                    width,
                    width,
                    kernel_size=(kernel_size, 1),
                    dilation=(dilation, 1),
                    padding=(num_pad, 0),
                )
            )
            bns.append(nn.BatchNorm2d(width))
            init_weights = torch.ones(1, 1, 1, i + 2) * (1.0 / (i + 2))
            weighted_sum.append(nn.Parameter(init_weights, requires_grad=True))

        self.weighted_sum = nn.ParameterList(weighted_sum)
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

        self.conv3 = nn.Conv1d(width * scale, planes, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(planes)
        self.act = _build_activation(activation)
        self.se = SqueezeExcitation1D(planes, se_ratio=ratio, min_bottleneck=min_bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.inplanes:
            raise ValueError(
                f"Nes2NetXBottle2neck yêu cầu tensor 3D (B, {self.inplanes}, T), "
                f"nhận shape {tuple(x.shape)}."
            )
        residual = x
        out = self.conv1(x)
        out = self.act(out)
        out = self.bn1(out).unsqueeze(-1)  # (B, width * scale, T, 1)

        spx = torch.split(out, self.width, dim=1)
        sp = spx[self.nums]
        parts: List[torch.Tensor] = []
        for i in range(self.nums):
            sp = torch.cat((sp, spx[i]), dim=-1)  # (B, width, T, i + 2)
            sp = self.bns[i](self.act(self.convs[i](sp)))
            sp_s = torch.sum(sp * self.weighted_sum[i], dim=-1, keepdim=False)  # (B, width, T)
            parts.append(sp_s)
        parts.append(spx[self.nums].squeeze(-1))

        out = torch.cat(parts, dim=1)  # (B, width * scale, T)
        out = self.conv3(out)
        out = self.act(out)
        out = self.bn3(out)
        out = self.se(out)
        return out + residual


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


class _BaseNes2NetTDNN(NestedRes2NetTDNN):
    """Khung cài đặt chung cho Outer Layer + Temporal Pooling + FC của họ mô hình Nes2Net."""

    SUPPORTED_POOL_FUNCS = ("mean", "ASTP")
    BLOCK_CLS = Nes2NetBottle2neck
    ACTIVATION = "relu"

    def __init__(
        self,
        nes_ratio: Sequence[int] = (8, 8),
        input_channel: int = 1024,
        dilation: int = 1,
        pool_func: str = "mean",
        se_ratio: Union[Sequence[int], int] = (1,),
        kernel_size: int = 3,
        bottleneck_dim: int = 128,
        global_context_att: bool = False,
        *,
        Nes_ratio: Optional[Sequence[int]] = None,
        SE_ratio: Optional[Union[Sequence[int], int]] = None,
    ) -> None:
        super().__init__()
        outer_ratio, inner_ratio = _normalize_nes_ratio(
            Nes_ratio if Nes_ratio is not None else nes_ratio
        )
        ratio_se = _normalize_se_ratio(SE_ratio if SE_ratio is not None else se_ratio)

        if input_channel < outer_ratio or input_channel % outer_ratio != 0:
            raise ValueError(
                f"input_channel ({input_channel}) phải chia hết cho nes_ratio[0] ({outer_ratio})."
            )
        c_sub = input_channel // outer_ratio
        if c_sub < inner_ratio:
            raise ValueError(
                f"Số kênh mỗi nhánh Outer Layer C={c_sub} phải >= nes_ratio[1]={inner_ratio}."
            )
        if pool_func not in self.SUPPORTED_POOL_FUNCS:
            raise ValueError(
                f"Unsupported pool_func: {pool_func!r}. Choose from {self.SUPPORTED_POOL_FUNCS}."
            )

        self.input_channel = input_channel
        self.Nes_ratio = outer_ratio
        self.inner_ratio = inner_ratio
        self.C = c_sub
        self.pool_func = pool_func

        # Giữ tên thuộc tính `Build_in_Res2Nets`, `bns`, `bn`, `pooling`, `fc` khớp 100% mã tác giả
        self.Build_in_Res2Nets = nn.ModuleList(
            [
                self.BLOCK_CLS(
                    c_sub,
                    c_sub,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    scale=inner_ratio,
                    se_ratio=ratio_se,
                    activation=self.ACTIVATION,
                )
                for _ in range(outer_ratio - 1)
            ]
        )
        self.bns = nn.ModuleList([nn.BatchNorm1d(c_sub) for _ in range(outer_ratio - 1)])
        self.bn = nn.BatchNorm1d(input_channel)
        self.act = _build_activation(self.ACTIVATION)

        if pool_func == "mean":
            self.fc = nn.Linear(input_channel, 1)
        else:
            self.pooling = AttentiveStatisticsPooling(
                in_dim=input_channel,
                bottleneck_dim=bottleneck_dim,
                global_context_att=global_context_att,
            )
            self.fc = nn.Linear(input_channel * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"{self.__class__.__name__} yêu cầu đầu vào 3D (B, {self.input_channel}, T), "
                f"nhận shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.input_channel:
            raise ValueError(
                f"Số kênh đầu vào ({x.shape[1]}) không khớp input_channel={self.input_channel}."
            )
        if x.shape[2] < 1:
            raise ValueError("Chiều thời gian T của đặc trưng SSL phải >= 1.")

        spx = torch.split(x, self.C, dim=1)
        sp = spx[0]
        parts: List[torch.Tensor] = []
        for i in range(self.Nes_ratio - 1):
            sp = spx[i] if i == 0 else sp + spx[i]
            sp = self.Build_in_Res2Nets[i](sp)
            sp = self.act(sp)
            sp = self.bns[i](sp)
            parts.append(sp)
        parts.append(spx[-1])

        out = torch.cat(parts, dim=1)  # (B, input_channel, T)
        out = self.bn(out)
        out = self.act(out)

        if self.pool_func == "mean":
            out = torch.mean(out, dim=-1)  # (B, input_channel)
        else:
            out = self.pooling(out)  # (B, 2 * input_channel)

        return self.fc(out)  # (B, 1)


class Nes2NetBackend(_BaseNes2NetTDNN):
    """Stage 4b: Back-end **Nes2Net** gốc (`WavLM_Nes2Net.py` — cộng dồn + Conv1d + ReLU)."""

    BLOCK_CLS = Nes2NetBottle2neck
    ACTIVATION = "relu"


class Nes2NetXBackend(_BaseNes2NetTDNN):
    """Stage 4b: Back-end **Nes2Net-X** (`WavLM_Nes2Net_X.py` — Concat + Conv2d + Weighted Sum + ReLU)."""

    BLOCK_CLS = Nes2NetXBottle2neck
    ACTIVATION = "relu"


class Nes2NetXSeLUBackend(_BaseNes2NetTDNN):
    """Stage 4b: Biến thể **Nes2Net-X-SeLU** (`WavLM_Nes2Net_X_SeLU.py` — Concat + Conv2d + Weighted Sum + SeLU)."""

    BLOCK_CLS = Nes2NetXBottle2neck
    ACTIVATION = "selu"


def create_se_module(kind: str = "default", **kwargs) -> SEModule:
    """Factory tạo instance cho sub-layer `SEModule`."""
    registry = {
        "default": DefaultSEModule,
        "se1d": SqueezeExcitation1D,
    }
    if kind not in registry:
        raise ValueError(f"Unknown SEModule kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)


def create_astp(kind: str = "default", **kwargs) -> ASTP:
    """Factory tạo instance cho sub-layer `ASTP`."""
    registry = {
        "default": DefaultASTP,
        "astp": AttentiveStatisticsPooling,
    }
    if kind not in registry:
        raise ValueError(f"Unknown ASTP kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)


def create_bottle2neck(kind: str = "default", **kwargs) -> Bottle2neck:
    """Factory tạo instance cho Nested Layer `Bottle2neck`."""
    registry = {
        "default": DefaultBottle2neck,
        "nes2net": Nes2NetBottle2neck,
        "nes2net_x": Nes2NetXBottle2neck,
        "nes2net_x_selu": lambda **kw: Nes2NetXBottle2neck(activation="selu", **kw),
    }
    if kind not in registry:
        raise ValueError(f"Unknown Bottle2neck kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)


def create_backend(kind: str = "default", **kwargs) -> NestedRes2NetTDNN:
    """Factory tạo instance cho Stage 4b (`NestedRes2NetTDNN`)."""
    registry = {
        "default": DefaultNestedRes2NetTDNN,
        "nes2net": Nes2NetBackend,
        "nes2net_x": Nes2NetXBackend,
        "nes2net_x_selu": Nes2NetXSeLUBackend,
        "WavLM_Nes2Net": Nes2NetBackend,
        "WavLM_Nes2Net_X": Nes2NetXBackend,
        "WavLM_Nes2Net_X_SeLU": Nes2NetXSeLUBackend,
    }
    if kind not in registry:
        raise ValueError(f"Unknown NestedRes2NetTDNN kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
