import json
import os
import tempfile
import unittest

import numpy as np

from src.stage6_evaluation import (
    DefaultSpoofingMetrics,
    EERMinDCFMetrics,
    SpoofingMetrics,
    compute_det_curve,
    create_metrics,
    evaluate_ctrsvdd_scores,
    format_ctrsvdd_report,
    read_score_file,
)
from src.stage6_evaluation.evaluate import main as evaluate_cli_main
from src.data.protocol import load_protocol


class TestSpoofingMetrics(unittest.TestCase):
    """Test cho Stage 6 Mock: DefaultSpoofingMetrics."""

    def test_factory_and_inheritance(self) -> None:
        metrics = create_metrics("default")
        self.assertIsInstance(metrics, SpoofingMetrics)
        self.assertIsInstance(metrics, DefaultSpoofingMetrics)

        with self.assertRaises(ValueError):
            create_metrics("unknown_kind")

    def test_evaluate_returns_floats(self) -> None:
        metrics = create_metrics("default")
        pos = np.ones((5,), dtype=np.float32)
        neg = np.zeros((7,), dtype=np.float32)
        eer, mindcf = metrics.evaluate(pos, neg)
        self.assertIsInstance(eer, float)
        self.assertIsInstance(mindcf, float)


class TestEERMinDCFMetrics(unittest.TestCase):
    """Test cho Stage 6 Real: EERMinDCFMetrics (`eer_mindcf`)."""

    def test_perfect_inverted_and_constant_scores(self) -> None:
        metrics = create_metrics("eer_mindcf", prior=0.5, cost_fn=1.0)
        self.assertIsInstance(metrics, SpoofingMetrics)
        self.assertIsInstance(metrics, EERMinDCFMetrics)

        # Tách biệt hoàn hảo: toàn bộ bonafide > spoof -> EER = 0, minDCF = 0, TAR@1%FAR = 1
        pos = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        neg = np.array([-3.0, -2.0, -1.0, 0.0], dtype=np.float32)
        eer, mindcf = metrics.evaluate(pos, neg)
        self.assertAlmostEqual(eer, 0.0, places=6)
        self.assertAlmostEqual(mindcf, 0.0, places=6)
        tar, _ = metrics.compute_tar_at_far(pos, neg, target_far=0.01)
        self.assertAlmostEqual(tar, 1.0, places=6)

        # Ngược hoàn toàn: toàn bộ bonafide < spoof -> EER = 1.0
        eer_inv = metrics.compute_eer(neg, pos)
        self.assertAlmostEqual(eer_inv, 1.0, places=6)

        # Toàn bộ điểm bằng nhau (constant model): EER = 0.5, minDCF = 0.5
        const_pos = np.ones(10, dtype=np.float32)
        const_neg = np.ones(10, dtype=np.float32)
        eer_const, dcf_const = metrics.evaluate(const_pos, const_neg)
        self.assertAlmostEqual(eer_const, 0.5, places=6)
        self.assertAlmostEqual(dcf_const, 0.5, places=6)

    def test_matches_author_det_and_eer_formula_and_normalized_dcf(self) -> None:
        rng = np.random.default_rng(123)
        pos = rng.normal(loc=1.5, scale=1.0, size=200).astype(np.float64)
        neg = rng.normal(loc=-0.5, scale=1.0, size=300).astype(np.float64)

        # Công thức gốc trong utils.py của tác giả
        n_scores = pos.size + neg.size
        all_s = np.concatenate((pos, neg))
        lbls = np.concatenate((np.ones(pos.size), np.zeros(neg.size)))
        idx = np.argsort(all_s, kind="mergesort")
        lbls = lbls[idx]
        tar_sums = np.cumsum(lbls)
        nontar_sums = neg.size - (np.arange(1, n_scores + 1) - tar_sums)
        frr_ref = np.concatenate((np.atleast_1d(0.0), tar_sums / pos.size))
        far_ref = np.concatenate((np.atleast_1d(1.0), nontar_sums / neg.size))
        min_i = int(np.argmin(np.abs(frr_ref - far_ref)))
        eer_ref = float((frr_ref[min_i] + far_ref[min_i]) / 2.0)
        dcf_ref = float(np.min(0.5 * far_ref + 0.5 * frr_ref))

        metrics_raw = EERMinDCFMetrics(prior=0.5, cost_fn=1.0, normalize_dcf=False)
        eer_ours, thr_ours = metrics_raw.compute_eer_with_threshold(pos, neg)
        dcf_ours = metrics_raw.compute_mindcf(pos, neg)
        self.assertAlmostEqual(eer_ours, eer_ref, places=10)
        self.assertAlmostEqual(dcf_ours, dcf_ref, places=10)

        far_at_thr, frr_at_thr = metrics_raw.compute_far_frr_at_threshold(pos, neg, thr_ours)
        self.assertAlmostEqual((far_at_thr + frr_at_thr) / 2.0, eer_ours, places=10)

        # Bản chuẩn hóa chia cho min(0.5, 0.5) = 0.5 -> gấp đôi bản thô
        metrics_norm = EERMinDCFMetrics(prior=0.5, cost_fn=1.0, normalize_dcf=True)
        self.assertAlmostEqual(metrics_norm.compute_mindcf(pos, neg), dcf_ours * 2.0, places=10)

    def test_invalid_inputs_raise_value_error(self) -> None:
        metrics = EERMinDCFMetrics()
        with self.assertRaises(ValueError):
            compute_det_curve(np.array([]), np.array([1.0]))
        with self.assertRaises(ValueError):
            metrics.compute_eer(np.array([float("nan")]), np.array([0.1]))
        with self.assertRaises(ValueError):
            EERMinDCFMetrics(prior=1.0)


class TestCtrSVDDEvaluator(unittest.TestCase):
    """Test cho bộ chấm điểm CtrSVDD 6 cột (`src.stage6_evaluation.evaluate`)."""

    def test_ctrsvdd_protocols_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_path = os.path.join(tmpdir, "test.txt")
            scores_path = os.path.join(tmpdir, "scores.txt")
            json_out = os.path.join(tmpdir, "report.json")

            label_lines = [
                "m4singer s01 utt_bona_m4 - - bonafide",
                "kising s02 utt_bona_ki - - bonafide",
                "acesinger s03 utt_bona_ace - - bonafide",
                "m4singer s01 utt_a09 - A09 spoof",
                "kising s02 utt_a10 - A10 deepfake",
                "m4singer s01 utt_a14 - A14 spoof",
            ]
            with open(labels_path, "w", encoding="utf-8") as f:
                f.write("\n".join(label_lines) + "\n")

            score_lines = [
                "utt_bona_m4 3.5",
                "utt_bona_ki 2.8",
                "utt_bona_ace 4.0",
                "utt_a09 -1.2",
                "utt_a10 -2.1",
                "utt_a14 9.9",  # A14 điểm cao nhưng phải bị loại ở cả w_acesinger và wo_acesinger
            ]
            with open(scores_path, "w", encoding="utf-8") as f:
                f.write("\n".join(score_lines) + "\n")

            scores = read_score_file(scores_path)
            records = load_protocol(labels_path)
            report = evaluate_ctrsvdd_scores(scores=scores, records=records, strict_missing=True)

            # w_acesinger: loại A14 -> còn 5 mẫu (3 bona + 2 spoof), phân tách hoàn hảo -> EER = 0
            self.assertEqual(report["w_acesinger"]["num_samples"], 5)
            self.assertAlmostEqual(report["w_acesinger"]["eer"], 0.0, places=6)

            # wo_acesinger: loại cả acesinger và A14 -> còn 4 mẫu (2 bona + 2 spoof), EER = 0
            self.assertEqual(report["wo_acesinger"]["num_samples"], 4)
            self.assertAlmostEqual(report["wo_acesinger"]["eer"], 0.0, places=6)
            self.assertIn("A09", report["by_attack"])
            self.assertIn("A10", report["by_attack"])

            text = format_ctrsvdd_report(report)
            self.assertIn("w/o ACESinger", text)

            evaluate_cli_main(
                [
                    "--scores_file",
                    scores_path,
                    "--labels_file",
                    labels_path,
                    "--output_json",
                    json_out,
                    "--strict_missing",
                ]
            )
            self.assertTrue(os.path.isfile(json_out))
            with open(json_out, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["wo_acesinger"]["num_samples"], 4)


if __name__ == "__main__":
    unittest.main()
