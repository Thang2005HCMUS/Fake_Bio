"""Dataset CtrSVDD cho pipeline Nes2Net (HM3 – Dữ liệu).

Tham chiếu:
- `datasetsrawboost_TC.py` từ repo gốc `https://github.com/Liu-Tianchi/Nes2Net`
  (Apache-2.0 License).
- Quy ước chung nhóm (Seminar 2):
  - Train: cắt ngẫu nhiên hoặc lặp thành 4 giây (`64000` mẫu @ 16 kHz), có RawBoost,
    trả về `(x_inp, label, file_name)`; nhãn `1` là bona fide, `0` là spoof.
  - Dev / Test: giữ toàn bộ độ dài gốc (`mode="full"`), không tăng cường dữ liệu,
    dùng `batch_size=1`.
"""

import os
from typing import Literal, Optional, Sequence, Tuple
import torch
from torch.utils.data import Dataset

from src.stage1_input import AudioReader, create_audio_reader
from src.stage2_preprocess import AudioPreprocessor, create_preprocessor
from .protocol import (
    DEFAULT_AUDIO_EXTENSIONS,
    CtrSVDDRecord,
    filter_protocol_records,
    load_protocol,
    resolve_audio_path,
)


class CtrSVDDDataset(Dataset):
    """PyTorch Dataset đọc mẫu âm thanh CtrSVDD theo Stage 1 (`AudioReader`) & Stage 2 (`AudioPreprocessor`)."""

    def __init__(
        self,
        base_dir: Optional[str] = None,
        partition: Literal["train", "dev", "test"] = "train",
        records: Optional[Sequence[CtrSVDDRecord]] = None,
        label_path: Optional[str] = None,
        audio_dir: Optional[str] = None,
        reader: Optional[AudioReader] = None,
        preprocessor: Optional[AudioPreprocessor] = None,
        mode: Optional[Literal["train", "4s", "full"]] = None,
        protocol: Literal["all", "wo_acesinger", "w_acesinger"] = "all",
        extensions: Sequence[str] = DEFAULT_AUDIO_EXTENSIONS,
        strict_missing: bool = True,
    ) -> None:
        if partition not in ("train", "dev", "test"):
            raise ValueError(
                f"partition phải thuộc ('train', 'dev', 'test'), nhận được: {partition!r}"
            )
        self.partition = partition
        self.extensions = tuple(extensions)
        self.strict_missing = bool(strict_missing)

        if audio_dir is not None:
            self.audio_dir = audio_dir
        elif base_dir is not None:
            candidate = os.path.join(base_dir, f"{partition}_set")
            self.audio_dir = candidate if os.path.isdir(candidate) else base_dir
        else:
            raise ValueError("Cần truyền ít nhất `base_dir` hoặc `audio_dir`.")

        if records is not None:
            loaded_records = list(records)
        else:
            if label_path is None:
                if base_dir is None:
                    raise ValueError("Cần truyền `records`, `label_path` hoặc `base_dir`.")
                label_path = os.path.join(base_dir, f"{partition}.txt")
            loaded_records = load_protocol(label_path)

        self.records = filter_protocol_records(loaded_records, protocol=protocol)
        self.protocol = protocol
        self.reader = reader if reader is not None else create_audio_reader("librosa")
        self.preprocessor = (
            preprocessor if preprocessor is not None else create_preprocessor("rawboost")
        )
        self.mode: Literal["train", "4s", "full"] = (
            mode if mode is not None else ("train" if partition == "train" else "full")
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, str]:
        record = self.records[index]
        file_path = resolve_audio_path(self.audio_dir, record.filename, self.extensions)
        if file_path is None:
            if self.strict_missing:
                raise FileNotFoundError(
                    f"Thiếu file âm thanh cho mẫu '{record.filename}' trong '{self.audio_dir}' "
                    f"(đuôi hỗ trợ: {self.extensions})."
                )
            max_len = getattr(self.preprocessor, "max_len", 64000)
            return torch.zeros((max_len,), dtype=torch.float32), record.label, record.filename

        x_raw, label = self.reader.load(file_path, label=record.label)
        x_inp = self.preprocessor(x_raw, mode=self.mode)
        return x_inp, int(label if label is not None else record.label), record.filename
