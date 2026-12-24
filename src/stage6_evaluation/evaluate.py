"""Chấm điểm & tổng hợp báo cáo CtrSVDD từ file điểm `<filename> <score>` và file nhãn 6 cột.

Tương thích tuyệt đối với:
- Đầu ra của `src.stage4_model.infer.write_score_file` (`<filename> <score>`)
- Định dạng báo cáo của `EER_minDCF.py` trong repo gốc `Liu-Tianchi/Nes2Net`:
  1. Pooled EER & minDCF theo giao thức `w_acesinger` (loại `A14`)
  2. Pooled EER & minDCF theo giao thức chính `wo_acesinger` (loại `acesinger` và `A14`)
  3. EER & minDCF riêng cho từng tập con (`m4singer`, `kising`, ...) và từng loại tấn công (`A09`..`A13`).
"""

import argparse
import json
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.data.protocol import CtrSVDDRecord, load_protocol
from .metrics import EERMinDCFMetrics


def read_score_file(scores_path: str) -> Dict[str, float]:
    """Đọc file điểm `<filename> <score>` thành từ điển `{filename_stem: score}`."""
    if not os.path.isfile(scores_path):
        raise FileNotFoundError(f"Không tìm thấy file điểm: '{scores_path}'.")

    scores: Dict[str, float] = {}
    with open(scores_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"Dòng {line_no} trong file điểm '{scores_path}' sai định dạng '<filename> <score>': {raw_line!r}"
                )
            stem = os.path.splitext(parts[0])[0]
            val = float(parts[1])
            if not math.isfinite(val):
                raise ValueError(f"Điểm không hữu hạn tại dòng {line_no} ('{stem}'): {val!r}")
            scores[stem] = val

    if not scores:
        raise ValueError(f"File điểm '{scores_path}' rỗng.")
    return scores


def _split_pos_neg(
    items: Sequence[Tuple[CtrSVDDRecord, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    pos = np.array([s for r, s in items if r.label == 1], dtype=np.float64)
    neg = np.array([s for r, s in items if r.label == 0], dtype=np.float64)
    return pos, neg


def _compute_subset_summary(
    items: Sequence[Tuple[CtrSVDDRecord, float]],
    metrics: EERMinDCFMetrics,
) -> Optional[Dict[str, Any]]:
    pos, neg = _split_pos_neg(items)
    if pos.size == 0 or neg.size == 0:
        return None
    eer, thr = metrics.compute_eer_with_threshold(pos, neg)
    mindcf = metrics.compute_mindcf(pos, neg)
    tar_1pct, _ = metrics.compute_tar_at_far(pos, neg, target_far=0.01)
    return {
        "num_samples": int(pos.size + neg.size),
        "num_bonafide": int(pos.size),
        "num_spoof": int(neg.size),
        "eer": float(eer),
        "eer_percent": float(eer * 100.0),
        "eer_threshold": float(thr),
        "mindcf": float(mindcf),
        "tar_at_far_1pct": float(tar_1pct),
    }


def evaluate_ctrsvdd_scores(
    scores: Mapping[str, float],
    records: Sequence[CtrSVDDRecord],
    metrics: Optional[EERMinDCFMetrics] = None,
    strict_missing: bool = False,
    attack_ids: Sequence[str] = ("A09", "A10", "A11", "A12", "A13"),
) -> Dict[str, Any]:
    """Ghép điểm dự đoán với nhãn CtrSVDD và tính toàn bộ chỉ số EER / minDCF / TAR@FAR."""
    evaluator = metrics if metrics is not None else EERMinDCFMetrics()

    matched: List[Tuple[CtrSVDDRecord, float]] = []
    missing_files: List[str] = []
    for rec in records:
        if rec.filename in scores:
            matched.append((rec, float(scores[rec.filename])))
        else:
            missing_files.append(rec.filename)

    if strict_missing and missing_files:
        preview = ", ".join(missing_files[:5])
        raise KeyError(
            f"Thiếu điểm dự đoán cho {len(missing_files)} mẫu trong file nhãn (ví dụ: {preview})."
        )
    if not matched:
        raise ValueError("Không ghép được bất kỳ mẫu nào giữa file điểm và file nhãn.")

    ex_a14 = [(r, s) for r, s in matched if r.attack_id != "A14"]
    ex_ace_a14 = [
        (r, s) for r, s in ex_a14 if r.datasetname.lower() != "acesinger"
    ]

    # Theo từng dataset con (trừ acesinger vốn chỉ có bonafide, giống EER_minDCF.py)
    by_dataset: Dict[str, Any] = {}
    dataset_names = sorted({r.datasetname for r, _ in matched if r.datasetname.lower() != "acesinger"})
    for ds_name in dataset_names:
        ds_items = [(r, s) for r, s in matched if r.datasetname == ds_name]
        summary = _compute_subset_summary(ds_items, evaluator)
        if summary is not None:
            by_dataset[ds_name] = summary

    # Theo từng loại tấn công A09..A13 dưới giao thức chính `wo_acesinger`
    by_attack: Dict[str, Any] = {}
    for atk in attack_ids:
        atk_items = [(r, s) for r, s in ex_ace_a14 if r.attack_id == atk or r.label == 1]
        summary = _compute_subset_summary(atk_items, evaluator)
        if summary is not None:
            by_attack[atk] = summary

    return {
        "num_matched": len(matched),
        "num_missing": len(missing_files),
        "all": _compute_subset_summary(matched, evaluator),
        "w_acesinger": _compute_subset_summary(ex_a14, evaluator),
        "wo_acesinger": _compute_subset_summary(ex_ace_a14, evaluator),
        "by_dataset": by_dataset,
        "by_attack": by_attack,
    }


def format_ctrsvdd_report(report: Mapping[str, Any]) -> str:
    """Định dạng bảng kết quả tương tự `EER_minDCF.py` của tác giả."""
    lines = ["---------------------------------------------------------"]
    for ds_name, stats in report.get("by_dataset", {}).items():
        lines.append(
            f"dataset {ds_name} - EER: {stats['eer_percent']:.4f}%  minDCF: {stats['mindcf']:.6f}"
        )
    lines.append("---------------------------------------------------------")

    w_ace = report.get("w_acesinger")
    if w_ace is not None:
        lines.append(f"excluding A14 only (w/ ACESinger), #: {w_ace['num_samples']}")
        lines.append(
            f"- EER: {w_ace['eer_percent']:.4f}%  minDCF: {w_ace['mindcf']:.6f}  "
            f"TAR@1%FAR: {w_ace['tar_at_far_1pct'] * 100.0:.2f}%"
        )
        lines.append("---------------------------------------------------------")

    wo_ace = report.get("wo_acesinger")
    if wo_ace is not None:
        lines.append(f"excluding both acesinger and A14 (w/o ACESinger), #: {wo_ace['num_samples']}")
        lines.append(
            f"- EER: {wo_ace['eer_percent']:.4f}%  minDCF: {wo_ace['mindcf']:.6f}  "
            f"TAR@1%FAR: {wo_ace['tar_at_far_1pct'] * 100.0:.2f}%"
        )
        for atk, stats in report.get("by_attack", {}).items():
            lines.append(
                f"(atkID {atk}) - EER: {stats['eer_percent']:.4f}%  minDCF: {stats['mindcf']:.6f}"
            )
        lines.append("---------------------------------------------------------")

    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Tính EER, minDCF và TAR@FAR từ file điểm và file nhãn CtrSVDD (Stage 6)."
    )
    parser.add_argument("--scores_file", "--path", dest="scores_file", type=str, required=True)
    parser.add_argument("--labels_file", type=str, required=True)
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--strict_missing", action="store_true")
    args = parser.parse_args(argv)

    scores = read_score_file(args.scores_file)
    records = load_protocol(args.labels_file)
    report = evaluate_ctrsvdd_scores(
        scores=scores,
        records=records,
        strict_missing=args.strict_missing,
    )
    print(format_ctrsvdd_report(report))

    if args.output_json:
        parent = os.path.dirname(os.path.abspath(args.output_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
