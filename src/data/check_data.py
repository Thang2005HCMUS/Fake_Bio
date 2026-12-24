"""Script kiểm tra, thống kê và trích tập mẫu nhỏ CtrSVDD (HM3 – Dữ liệu).

Chỉ sử dụng thư viện chuẩn Python nên chạy được trên cả máy cá nhân, CI và Kaggle
mà không cần cài thêm `torch`, `numpy` hay `librosa`.

Chức năng:
1. Thống kê số ca sĩ, tổng mẫu, bona fide, spoof cho cả 5 hàng của bảng mục 5
   (Train, Dev, Test gồm A14, Test có ACESinger, Test không ACESinger).
2. Kiểm tra tính rời nhau của ca sĩ giữa các tập (`train`, `dev`, `test`).
3. Phát hiện file âm thanh còn thiếu (bao gồm thống kê theo `datasetname`, hữu ích
   để nhận diện 4 bộ Oniku, Ofuton, Kiritan, JVS-MuSiC thiếu trên Zenodo 10467648).
4. Tạo manifest tập mẫu nhỏ cân bằng (bona fide / spoof) dùng chung trên Kaggle
   Dataset riêng tư cho HM2 và HM5.
"""

import argparse
import json
import os
import random
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .protocol import (
    DEFAULT_AUDIO_EXTENSIONS,
    CtrSVDDRecord,
    filter_protocol_records,
    load_protocol,
    resolve_audio_path,
)


def summarize_records(records: Sequence[CtrSVDDRecord]) -> Dict[str, Any]:
    """Thống kê số ca sĩ, tổng mẫu, bona fide, spoof và phân bố dataset/attack."""
    singers = {r.singer_id for r in records}
    n_bonafide = sum(1 for r in records if r.label == 1)
    n_spoof = sum(1 for r in records if r.label == 0)
    by_dataset = dict(sorted(Counter(r.datasetname for r in records).items()))
    by_attack = dict(sorted(Counter(r.attack_id for r in records).items()))
    return {
        "n_singers": len(singers),
        "n_samples": len(records),
        "n_bonafide": n_bonafide,
        "n_spoof": n_spoof,
        "by_dataset": by_dataset,
        "by_attack": by_attack,
    }


def check_singer_overlap(
    splits: Mapping[str, Sequence[CtrSVDDRecord]],
) -> Dict[str, List[str]]:
    """Kiểm tra trùng ca sĩ giữa từng cặp tập dữ liệu (ví dụ `train_vs_dev`)."""
    names = list(splits.keys())
    singer_sets = {name: {r.singer_id for r in splits[name]} for name in names}
    overlaps: Dict[str, List[str]] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            shared = sorted(singer_sets[a] & singer_sets[b])
            overlaps[f"{a}_vs_{b}"] = shared
    return overlaps


def check_missing_files(
    records: Sequence[CtrSVDDRecord],
    audio_dir: str,
    extensions: Sequence[str] = DEFAULT_AUDIO_EXTENSIONS,
) -> Dict[str, Any]:
    """Phát hiện file âm thanh thiếu trong `audio_dir` và gom nhóm theo `datasetname`."""
    found = 0
    missing_files: List[str] = []
    missing_by_dataset: Counter = Counter()

    for rec in records:
        if resolve_audio_path(audio_dir, rec.filename, extensions) is not None:
            found += 1
        else:
            missing_files.append(rec.filename)
            missing_by_dataset[rec.datasetname] += 1

    return {
        "audio_dir": audio_dir,
        "total_expected": len(records),
        "found": found,
        "missing_count": len(missing_files),
        "missing_by_dataset": dict(sorted(missing_by_dataset.items())),
        "missing_examples": missing_files[:20],
    }


def build_subset_manifest(
    records: Sequence[CtrSVDDRecord],
    n_bonafide: int = 50,
    n_spoof: int = 50,
    seed: int = 42,
    protocol: str = "wo_acesinger",
) -> List[CtrSVDDRecord]:
    """Lấy mẫu ngẫu nhiên có kiểm soát seed tạo tập con cân bằng dùng chung trên Kaggle."""
    if n_bonafide < 0 or n_spoof < 0:
        raise ValueError("n_bonafide và n_spoof phải không âm.")

    filtered = filter_protocol_records(records, protocol=protocol)
    pos = [r for r in filtered if r.label == 1]
    neg = [r for r in filtered if r.label == 0]
    if n_bonafide > len(pos):
        raise ValueError(f"Yêu cầu {n_bonafide} mẫu bona fide nhưng chỉ có {len(pos)}.")
    if n_spoof > len(neg):
        raise ValueError(f"Yêu cầu {n_spoof} mẫu spoof nhưng chỉ có {len(neg)}.")

    rng = random.Random(seed)
    chosen = rng.sample(pos, n_bonafide) + rng.sample(neg, n_spoof)
    chosen.sort(key=lambda r: (r.datasetname, r.singer_id, r.filename))
    return chosen


def write_protocol_file(records: Sequence[CtrSVDDRecord], output_path: str) -> None:
    """Ghi danh sách `CtrSVDDRecord` ra định dạng protocol 6 cột."""
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in records:
            label_str = "bonafide" if r.label == 1 else "deepfake"
            f.write(f"{r.datasetname} {r.singer_id} {r.filename} - {r.attack_id} {label_str}\n")


def generate_report(
    train_records: Optional[Sequence[CtrSVDDRecord]] = None,
    dev_records: Optional[Sequence[CtrSVDDRecord]] = None,
    test_records: Optional[Sequence[CtrSVDDRecord]] = None,
    audio_root: Optional[str] = None,
    extensions: Sequence[str] = DEFAULT_AUDIO_EXTENSIONS,
) -> Dict[str, Any]:
    """Tạo báo cáo thống kê đầy đủ tương ứng mục 5 của kế hoạch Seminar 2."""
    splits: Dict[str, Sequence[CtrSVDDRecord]] = {}
    summary: Dict[str, Dict[str, Any]] = {}

    if train_records is not None:
        splits["train"] = train_records
        summary["train"] = summarize_records(train_records)
    if dev_records is not None:
        splits["dev"] = dev_records
        summary["dev"] = summarize_records(dev_records)
    if test_records is not None:
        splits["test"] = test_records
        summary["test_all"] = summarize_records(test_records)
        summary["test_w_acesinger"] = summarize_records(
            filter_protocol_records(test_records, protocol="w_acesinger")
        )
        summary["test_wo_acesinger"] = summarize_records(
            filter_protocol_records(test_records, protocol="wo_acesinger")
        )

    overlaps = check_singer_overlap(splits) if len(splits) >= 2 else {}

    missing_report: Dict[str, Dict[str, Any]] = {}
    if audio_root is not None:
        for name, recs in splits.items():
            split_dir = os.path.join(audio_root, f"{name}_set")
            target_dir = split_dir if os.path.isdir(split_dir) else audio_root
            missing_report[name] = check_missing_files(recs, target_dir, extensions=extensions)

    return {
        "summary": summary,
        "singer_overlap": overlaps,
        "has_singer_overlap": any(len(v) > 0 for v in overlaps.values()),
        "missing_files": missing_report,
    }


def format_report(report: Mapping[str, Any]) -> str:
    """Định dạng báo cáo kiểm tra dữ liệu dễ đọc theo bảng mục 5."""
    display_names = {
        "train": "Train",
        "dev": "Dev",
        "test_all": "Test (gồm A14)",
        "test_w_acesinger": "Test, có ACESinger (bỏ A14)",
        "test_wo_acesinger": "Test, không ACESinger (bỏ A14)",
    }
    lines = [
        "=== Thống kê bộ dữ liệu CtrSVDD ===",
        f"{'Tập':<32} | {'Ca sĩ':>6} | {'Tổng mẫu':>9} | {'Bona fide':>10} | {'Spoof':>9}",
        "-" * 78,
    ]
    for key, stats in report["summary"].items():
        label = display_names.get(key, key)
        lines.append(
            f"{label:<32} | {stats['n_singers']:>6} | {stats['n_samples']:>9} | "
            f"{stats['n_bonafide']:>10} | {stats['n_spoof']:>9}"
        )

    overlaps = report.get("singer_overlap", {})
    if overlaps:
        lines.append("")
        lines.append("=== Kiểm tra trùng ca sĩ giữa các tập ===")
        for pair, shared in overlaps.items():
            status = "OK (0 trùng)" if not shared else f"CẢNH BÁO ({len(shared)} trùng: {shared[:10]})"
            lines.append(f"- {pair}: {status}")

    missing_files = report.get("missing_files", {})
    if missing_files:
        lines.append("")
        lines.append("=== Kiểm tra thiếu file âm thanh ===")
        for split_name, info in missing_files.items():
            lines.append(
                f"- {split_name} ({info['audio_dir']}): có {info['found']}/{info['total_expected']}, "
                f"thiếu {info['missing_count']}"
            )
            if info["missing_by_dataset"]:
                lines.append(f"  Theo nguồn thiếu: {info['missing_by_dataset']}")

    return "\n".join(lines)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kiểm tra & thống kê dữ liệu CtrSVDD (HM3)")
    parser.add_argument("--train_labels", type=str, default=None, help="Đường dẫn train.txt")
    parser.add_argument("--dev_labels", type=str, default=None, help="Đường dẫn dev.txt")
    parser.add_argument("--test_labels", type=str, default=None, help="Đường dẫn test.txt")
    parser.add_argument(
        "--audio_root",
        type=str,
        default=None,
        help="Thư mục gốc chứa train_set/ dev_set/ test_set/ để kiểm tra file thiếu",
    )
    parser.add_argument("--output_json", type=str, default=None, help="Xuất báo cáo JSON")
    parser.add_argument(
        "--subset_manifest",
        type=str,
        default=None,
        help="Xuất manifest tập mẫu nhỏ (ưu tiên lấy từ test_labels, fallback dev/train)",
    )
    parser.add_argument("--subset_bonafide", type=int, default=50)
    parser.add_argument("--subset_spoof", type=int, default=50)
    parser.add_argument("--subset_protocol", type=str, default="wo_acesinger")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Tuple[int, Dict[str, Any]]:
    args = _parse_args(argv)
    if not any((args.train_labels, args.dev_labels, args.test_labels)):
        raise SystemExit("Cần truyền ít nhất một trong --train_labels, --dev_labels, --test_labels.")

    train_records = load_protocol(args.train_labels) if args.train_labels else None
    dev_records = load_protocol(args.dev_labels) if args.dev_labels else None
    test_records = load_protocol(args.test_labels) if args.test_labels else None

    report = generate_report(
        train_records=train_records,
        dev_records=dev_records,
        test_records=test_records,
        audio_root=args.audio_root,
    )
    print(format_report(report))

    if args.output_json:
        parent = os.path.dirname(args.output_json)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    if args.subset_manifest:
        source_records = test_records or dev_records or train_records
        assert source_records is not None
        subset = build_subset_manifest(
            source_records,
            n_bonafide=args.subset_bonafide,
            n_spoof=args.subset_spoof,
            seed=args.seed,
            protocol=args.subset_protocol,
        )
        write_protocol_file(subset, args.subset_manifest)
        print(f"\nĐã ghi manifest tập mẫu nhỏ ({len(subset)} mẫu) tới: {args.subset_manifest}")

    exit_code = 1 if report["has_singer_overlap"] else 0
    return exit_code, report


if __name__ == "__main__":
    code, _ = main()
    raise SystemExit(code)
