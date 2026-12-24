"""Đọc và lọc file protocol CtrSVDD (chỉ dùng thư viện chuẩn Python).

Định dạng 6 cột tương thích với `train.txt`, `dev.txt` (Zenodo 10467648),
`test.txt` (Zenodo 12703261) và module đánh giá HM4 (`src/stage6_evaluation/evaluate.py`):
    `<datasetname> <singer_id> <filename> - <attack_id> <label>`

Quy ước nhãn:
- `bonafide` (hoặc `bona_fide`, `real`, `1`) -> `1`
- `deepfake` / `spoof` (hoặc `fake`, `0`) -> `0`

Quy ước giao thức CtrSVDD (bài báo Nes2Net, IEEE TIFS 2025):
- `wo_acesinger` (chính): loại bỏ `datasetname == 'acesinger'` và `attack_id == 'A14'`.
- `w_acesinger`: loại bỏ `attack_id == 'A14'`.
- `all`: giữ nguyên tất cả mẫu (bao gồm cả `A14`).
"""

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


DEFAULT_AUDIO_EXTENSIONS: Tuple[str, ...] = (".flac", ".wav")
VALID_PROTOCOLS: Tuple[str, ...] = ("all", "wo_acesinger", "w_acesinger")


@dataclass(frozen=True)
class CtrSVDDRecord:
    """Một bản ghi mẫu âm thanh trong file nhãn CtrSVDD."""

    datasetname: str
    singer_id: str
    filename: str
    attack_id: str
    label: int  # 1 = bona fide, 0 = spoof


def parse_label(label_str: str, line_no: int = 0) -> int:
    """Chuẩn hóa nhãn văn bản về số nguyên `1` (bona fide) hoặc `0` (spoof)."""
    norm = label_str.strip().lower()
    if norm in ("bonafide", "bona_fide", "real", "1"):
        return 1
    if norm in ("deepfake", "spoof", "fake", "0"):
        return 0
    loc = f" tại dòng {line_no}" if line_no else ""
    raise ValueError(f"Nhãn không hợp lệ{loc}: {label_str!r}")


def load_protocol(label_path: str) -> List[CtrSVDDRecord]:
    """Đọc toàn bộ file protocol 6 cột của CtrSVDD."""
    if not os.path.isfile(label_path):
        raise FileNotFoundError(f"Không tìm thấy file nhãn CtrSVDD: {label_path}")

    records: List[CtrSVDDRecord] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 6:
                raise ValueError(
                    f"Dòng {line_no} trong '{label_path}' thiếu cột (cần 6 cột): {raw_line!r}"
                )
            datasetname, singer_id, filename, _, attack_id, label_str = parts[:6]
            records.append(
                CtrSVDDRecord(
                    datasetname=datasetname,
                    singer_id=singer_id,
                    filename=os.path.splitext(filename)[0],
                    attack_id=attack_id,
                    label=parse_label(label_str, line_no=line_no),
                )
            )
    return records


def filter_protocol_records(
    records: Sequence[CtrSVDDRecord],
    protocol: str = "all",
) -> List[CtrSVDDRecord]:
    """Lọc danh sách bản ghi theo giao thức `all`, `wo_acesinger` hoặc `w_acesinger`."""
    if protocol == "all":
        return list(records)
    if protocol == "wo_acesinger":
        return [
            r
            for r in records
            if r.datasetname.lower() != "acesinger" and r.attack_id != "A14"
        ]
    if protocol == "w_acesinger":
        return [r for r in records if r.attack_id != "A14"]
    raise ValueError(
        f"Giao thức không hỗ trợ: {protocol!r}. Chọn một trong {VALID_PROTOCOLS}."
    )


def resolve_audio_path(
    audio_dir: str,
    filename: str,
    extensions: Sequence[str] = DEFAULT_AUDIO_EXTENSIONS,
) -> Optional[str]:
    """Tìm đường dẫn file âm thanh thực tế cho `filename` trong `audio_dir`."""
    stem = os.path.splitext(filename)[0]
    for ext in extensions:
        candidate = os.path.join(audio_dir, stem + ext)
        if os.path.isfile(candidate):
            return candidate
    exact = os.path.join(audio_dir, filename)
    if os.path.isfile(exact):
        return exact
    return None
