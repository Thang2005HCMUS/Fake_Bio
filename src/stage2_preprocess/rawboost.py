"""Cài đặt tăng cường dữ liệu RawBoost cho Nes2Net trên CtrSVDD (HM3 – Stage 2).

Nguồn kế thừa:
- `RawBoost.py` và `datasetsrawboost_TC.py` từ repo gốc Nes2Net:
  https://github.com/Liu-Tianchi/Nes2Net (Apache-2.0 License)
- Thư viện gốc RawBoost (Hemlata Tak et al., ICASSP 2022):
  https://github.com/TakHemlata/RawBoost-antispoofing

Ghi chú kỹ thuật:
- `algo = 8` là chế độ **parallel (1||2)** kết hợp nhiễu tích chập tuyến tính/phi tuyến
  (`LnL_convolutive_noise`) và nhiễu xung phụ thuộc tín hiệu (`ISD_additive_noise`),
  cộng song song rồi chuẩn hóa bằng `normWav(..., 0)`. Đây là cấu hình mặc định trong
  `train.py` và `config/nes2net_x.json`.
- `scipy.signal` được import lười để môi trường CI nhẹ (chỉ cài `numpy`, `torch`,
  `pytest`) vẫn có thể import module này mà không gặp lỗi `ModuleNotFoundError`.
- Sửa tương thích nhỏ so với mã gốc: dùng `float(y.item())` / `int(y.item())` thay vì
  `int(y)` (an toàn với NumPy 2.x) và bảo vệ chia cho 0 trong `normWav` khi sóng âm
  toàn số 0.
"""

import copy
import random
from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional, Union
import numpy as np


@dataclass
class RawBoostConfig:
    """Tham số RawBoost mặc định theo `Liu-Tianchi/Nes2Net/train.py`."""

    algo: int = 8
    LnL_ratio: float = 1.0
    ISD_ratio: float = 1.0

    # LnL_convolutive_noise parameters (algo 1)
    nBands: int = 5
    minF: int = 20
    maxF: int = 8000
    minBW: int = 100
    maxBW: int = 1000
    minCoeff: int = 10
    maxCoeff: int = 100
    minG: int = 0
    maxG: int = 0
    minBiasLinNonLin: int = 5
    maxBiasLinNonLin: int = 20
    N_f: int = 5

    # ISD_additive_noise parameters (algo 2)
    P: int = 10
    g_sd: int = 2

    # SSI_additive_noise parameters (algo 3)
    SNRmin: int = 10
    SNRmax: int = 40

    @classmethod
    def from_obj(cls, obj: Optional[Any]) -> "RawBoostConfig":
        """Chuyển đổi từ `None`, `RawBoostConfig`, `dict` hoặc `argparse.Namespace`."""
        if obj is None:
            return cls()
        if isinstance(obj, cls):
            return obj
        valid_names = {f.name for f in fields(cls)}
        if isinstance(obj, Mapping):
            kwargs = {k: v for k, v in obj.items() if k in valid_names}
            return cls(**kwargs)
        kwargs = {name: getattr(obj, name) for name in valid_names if hasattr(obj, name)}
        return cls(**kwargs)


def randRange(x1: float, x2: float, integer: bool) -> Union[int, float]:
    """Lấy ngẫu nhiên một giá trị trong `[x1, x2)` (tương thích NumPy 1.x & 2.x)."""
    y = np.random.uniform(low=x1, high=x2, size=(1,))
    if integer:
        return int(y.item())
    return float(y.item())


def normWav(x: np.ndarray, always: bool) -> np.ndarray:
    """Chuẩn hóa biên độ sóng âm; tránh chia 0 nếu tín hiệu im lặng hoàn toàn."""
    max_abs = float(np.amax(np.abs(x))) if x.size > 0 else 0.0
    if max_abs == 0.0:
        return x
    if always or max_abs > 1.0:
        return x / max_abs
    return x


def genNotchCoeffs(
    nBands: int,
    minF: float,
    maxF: float,
    minBW: float,
    maxBW: float,
    minCoeff: int,
    maxCoeff: int,
    minG: float,
    maxG: float,
    fs: int,
) -> np.ndarray:
    """Sinh hệ số bộ lọc FIR dải chắn (notch/bandpass cascade)."""
    try:
        from scipy import signal
    except ImportError as exc:
        raise ImportError(
            "Cần cài đặt 'scipy' để chạy RawBoost (xem requirements.txt)."
        ) from exc

    b: Union[int, np.ndarray] = 1
    for _ in range(0, nBands):
        fc = randRange(minF, maxF, False)
        bw = randRange(minBW, maxBW, False)
        c = int(randRange(minCoeff, maxCoeff, True))
        if c % 2 == 0:
            c = c + 1
        f1 = max(fc - bw / 2.0, 1.0 / 1000.0)
        f2 = min(fc + bw / 2.0, fs / 2.0 - 1.0 / 1000.0)
        if f1 >= f2:
            f1 = 1.0 / 1000.0
            f2 = fs / 2.0 - 1.0 / 1000.0
        b = np.convolve(
            signal.firwin(c, [float(f1), float(f2)], window="hamming", fs=fs),
            b,
        )

    G = randRange(minG, maxG, False)
    _, h = signal.freqz(b, 1, fs=fs)
    peak = float(np.amax(np.abs(h)))
    if peak > 0.0:
        b = (10.0 ** (G / 20.0)) * b / peak
    return np.asarray(b)


def filterFIR(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Lọc tín hiệu 1D qua bộ lọc FIR `b` giữ nguyên độ dài đầu vào."""
    try:
        from scipy import signal
    except ImportError as exc:
        raise ImportError(
            "Cần cài đặt 'scipy' để chạy RawBoost (xem requirements.txt)."
        ) from exc

    N = b.shape[0] + 1
    xpad = np.pad(x, (0, N), "constant")
    y = signal.lfilter(b, 1, xpad)
    y = y[int(N / 2) : int(y.shape[0] - N / 2)]
    return np.asarray(y)


def LnL_convolutive_noise(
    x: np.ndarray,
    N_f: int,
    nBands: int,
    minF: float,
    maxF: float,
    minBW: float,
    maxBW: float,
    minCoeff: int,
    maxCoeff: int,
    minG: float,
    maxG: float,
    minBiasLinNonLin: float,
    maxBiasLinNonLin: float,
    fs: int,
) -> np.ndarray:
    """Nhiễu tích chập tuyến tính và phi tuyến (RawBoost algo 1)."""
    y = np.zeros(x.shape[0], dtype=np.float64)
    cur_min_g = minG
    cur_max_g = maxG
    for i in range(0, N_f):
        if i == 1:
            cur_min_g = cur_min_g - minBiasLinNonLin
            cur_max_g = cur_max_g - maxBiasLinNonLin
        b = genNotchCoeffs(
            nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, cur_min_g, cur_max_g, fs
        )
        y = y + filterFIR(np.power(x, i + 1), b)
    y = y - np.mean(y)
    return normWav(y, False)


def ISD_additive_noise(x: np.ndarray, P: float, g_sd: float) -> np.ndarray:
    """Nhiễu xung phụ thuộc tín hiệu (RawBoost algo 2)."""
    beta = randRange(0, P, False)
    y = copy.deepcopy(x).astype(np.float64, copy=False)
    x_len = x.shape[0]
    n = int(x_len * (beta / 100.0))
    if n > 0:
        p = np.random.permutation(x_len)[:n]
        f_r = np.multiply(
            (2.0 * np.random.rand(p.shape[0])) - 1.0,
            (2.0 * np.random.rand(p.shape[0])) - 1.0,
        )
        r = g_sd * x[p] * f_r
        y[p] = x[p] + r
    return normWav(y, False)


def SSI_additive_noise(
    x: np.ndarray,
    SNRmin: float,
    SNRmax: float,
    nBands: int,
    minF: float,
    maxF: float,
    minBW: float,
    maxBW: float,
    minCoeff: int,
    maxCoeff: int,
    minG: float,
    maxG: float,
    fs: int,
) -> np.ndarray:
    """Nhiễu cộng màu dừng độc lập tín hiệu (RawBoost algo 3)."""
    noise = np.random.normal(0, 1, x.shape[0])
    b = genNotchCoeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs)
    noise = filterFIR(noise, b)
    noise = normWav(noise, True)
    noise_norm = float(np.linalg.norm(noise, 2))
    sig_norm = float(np.linalg.norm(x, 2))
    if noise_norm == 0.0 or sig_norm == 0.0:
        return x
    snr = randRange(SNRmin, SNRmax, False)
    noise = noise / noise_norm * sig_norm / (10.0 ** (0.05 * snr))
    return x + noise


def process_rawboost_feature(
    feature: np.ndarray,
    sr: int,
    args: Optional[Any] = None,
    algo: Optional[int] = None,
) -> np.ndarray:
    """Áp dụng thuật toán RawBoost tương ứng với `algo` (0..10) lên sóng âm 1D.

    Mô tả `algo` (theo `datasetsrawboost_TC.py` gốc):
    - `0`: Không tăng cường dữ liệu.
    - `1`: `LnL_convolutive_noise`
    - `2`: `ISD_additive_noise`
    - `3`: `SSI_additive_noise`
    - `4`: Nối tiếp `(1+2+3)`
    - `5`: Nối tiếp `(1+2)`
    - `6`: Nối tiếp `(1+3)`
    - `7`: Nối tiếp `(2+3)`
    - `8`: **Song song `(1||2)`** (mặc định của bài báo Nes2Net)
    - `9`: Song song `(1||2||3)`
    - `10`: Song song `(1||2)` theo xác suất (`LnL_ratio`, `ISD_ratio`)
    """
    cfg = RawBoostConfig.from_obj(args)
    selected_algo = cfg.algo if algo is None else int(algo)
    out = np.asarray(feature, dtype=np.float64)

    def _lnl(x: np.ndarray) -> np.ndarray:
        return LnL_convolutive_noise(
            x,
            cfg.N_f,
            cfg.nBands,
            cfg.minF,
            cfg.maxF,
            cfg.minBW,
            cfg.maxBW,
            cfg.minCoeff,
            cfg.maxCoeff,
            cfg.minG,
            cfg.maxG,
            cfg.minBiasLinNonLin,
            cfg.maxBiasLinNonLin,
            sr,
        )

    def _isd(x: np.ndarray) -> np.ndarray:
        return ISD_additive_noise(x, cfg.P, cfg.g_sd)

    def _ssi(x: np.ndarray) -> np.ndarray:
        return SSI_additive_noise(
            x,
            cfg.SNRmin,
            cfg.SNRmax,
            cfg.nBands,
            cfg.minF,
            cfg.maxF,
            cfg.minBW,
            cfg.maxBW,
            cfg.minCoeff,
            cfg.maxCoeff,
            cfg.minG,
            cfg.maxG,
            sr,
        )

    if selected_algo == 1:
        out = _lnl(out)
    elif selected_algo == 2:
        out = _isd(out)
    elif selected_algo == 3:
        out = _ssi(out)
    elif selected_algo == 4:
        out = _ssi(_isd(_lnl(out)))
    elif selected_algo == 5:
        out = _isd(_lnl(out))
    elif selected_algo == 6:
        out = _ssi(_lnl(out))
    elif selected_algo == 7:
        out = _ssi(_isd(out))
    elif selected_algo == 8:
        out = normWav(_lnl(out) + _isd(out), False)
    elif selected_algo == 9:
        out = normWav(_lnl(out) + _isd(out) + _ssi(out), False)
    elif selected_algo == 10:
        lnl_prob = random.random()
        isd_prob = random.random()
        use_lnl = lnl_prob <= cfg.LnL_ratio
        use_isd = isd_prob <= cfg.ISD_ratio
        if use_lnl and use_isd:
            out = normWav(_lnl(out) + _isd(out), False)
        elif use_lnl:
            out = _lnl(out)
        elif use_isd:
            out = _isd(out)
    # algo == 0 hoặc khác: giữ nguyên tín hiệu gốc

    return np.asarray(out, dtype=np.float32)
