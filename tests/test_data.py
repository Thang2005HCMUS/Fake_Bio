import importlib.util
import os
import tempfile
import unittest

from src.data.check_data import (
    build_subset_manifest,
    check_missing_files,
    check_singer_overlap,
    format_report,
    generate_report,
    summarize_records,
    write_protocol_file,
)
from src.data.protocol import (
    CtrSVDDRecord,
    filter_protocol_records,
    load_protocol,
    parse_label,
)

HAS_TORCH_AND_NUMPY = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("numpy") is not None
)


class TestCtrSVDDProtocol(unittest.TestCase):
    """Test đọc nhãn 6 cột và lọc giao thức CtrSVDD."""

    def test_parse_label_variants(self) -> None:
        self.assertEqual(parse_label("bonafide"), 1)
        self.assertEqual(parse_label("deepfake"), 0)
        self.assertEqual(parse_label("spoof"), 0)
        with self.assertRaises(ValueError):
            parse_label("unknown_label")

    def test_load_and_filter_protocol(self) -> None:
        lines = [
            "m4singer s1 tr_001.flac - - bonafide",
            "acesinger s2 te_002 - A09 deepfake",
            "opencpop s3 te_003 - A14 deepfake",
            "acesinger s4 te_004 - - bonafide",
            "",
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("\n".join(lines))
            path = f.name
        try:
            records = load_protocol(path)
            self.assertEqual(len(records), 4)
            self.assertEqual(records[0].filename, "tr_001")
            self.assertEqual(records[0].label, 1)
            self.assertEqual(records[1].attack_id, "A09")
            self.assertEqual(records[1].label, 0)

            wo_ace = filter_protocol_records(records, "wo_acesinger")
            w_ace = filter_protocol_records(records, "w_acesinger")
            self.assertEqual([r.filename for r in wo_ace], ["tr_001"])
            self.assertEqual([r.filename for r in w_ace], ["tr_001", "te_002", "te_004"])

            with self.assertRaises(ValueError):
                filter_protocol_records(records, "invalid")
        finally:
            os.remove(path)

    def test_load_protocol_rejects_malformed_line(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("only three columns\n")
            path = f.name
        try:
            with self.assertRaises(ValueError):
                load_protocol(path)
        finally:
            os.remove(path)


class TestCheckData(unittest.TestCase):
    """Test thống kê bảng 5, phát hiện trùng ca sĩ, thiếu file và trích tập mẫu nhỏ."""

    def setUp(self) -> None:
        self.train = [
            CtrSVDDRecord("oniku", "s1", "tr_1", "-", 1),
            CtrSVDDRecord("oniku", "s1", "tr_2", "A01", 0),
        ]
        self.dev = [
            CtrSVDDRecord("kiritan", "s2", "dv_1", "-", 1),
            CtrSVDDRecord("kiritan", "s2", "dv_2", "A05", 0),
        ]
        self.test = [
            CtrSVDDRecord("opencpop", "s3", "te_1", "-", 1),
            CtrSVDDRecord("opencpop", "s3", "te_2", "A09", 0),
            CtrSVDDRecord("acesinger", "s4", "te_3", "-", 1),
            CtrSVDDRecord("acesinger", "s4", "te_4", "A14", 0),
        ]

    def test_summary_and_no_overlap_report(self) -> None:
        report = generate_report(self.train, self.dev, self.test)
        self.assertFalse(report["has_singer_overlap"])
        self.assertEqual(report["summary"]["train"]["n_singers"], 1)
        self.assertEqual(report["summary"]["test_all"]["n_samples"], 4)
        self.assertEqual(report["summary"]["test_w_acesinger"]["n_samples"], 3)
        self.assertEqual(report["summary"]["test_wo_acesinger"]["n_samples"], 2)

        text = format_report(report)
        self.assertIn("Test, không ACESinger (bỏ A14)", text)
        self.assertIn("OK (0 trùng)", text)

        stats = summarize_records(self.test)
        self.assertEqual(stats["by_dataset"], {"acesinger": 2, "opencpop": 2})

    def test_detects_singer_overlap(self) -> None:
        bad_dev = [CtrSVDDRecord("kiritan", "s1", "dv_1", "-", 1)]
        overlaps = check_singer_overlap({"train": self.train, "dev": bad_dev})
        self.assertEqual(overlaps["train_vs_dev"], ["s1"])

    def test_detects_missing_audio_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, "tr_1.flac"), "wb").close()
            result = check_missing_files(self.train, tmpdir)
            self.assertEqual(result["found"], 1)
            self.assertEqual(result["missing_count"], 1)
            self.assertEqual(result["missing_by_dataset"], {"oniku": 1})

    def test_build_and_write_subset_manifest_deterministic(self) -> None:
        sub1 = build_subset_manifest(self.test, n_bonafide=1, n_spoof=1, seed=42, protocol="wo_acesinger")
        sub2 = build_subset_manifest(self.test, n_bonafide=1, n_spoof=1, seed=42, protocol="wo_acesinger")
        self.assertEqual(sub1, sub2)
        self.assertEqual(len(sub1), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "subset.txt")
            write_protocol_file(sub1, out_path)
            reloaded = load_protocol(out_path)
            self.assertEqual(reloaded, sub1)


@unittest.skipUnless(HAS_TORCH_AND_NUMPY, "Cần torch & numpy (được kiểm tra trên CI)")
class TestCtrSVDDDataset(unittest.TestCase):
    """Test PyTorch Dataset CtrSVDD với reader/preprocessor mock."""

    def test_train_and_eval_modes(self) -> None:
        from src.data.dataset import CtrSVDDDataset
        from src.stage1_input import create_audio_reader
        from src.stage2_preprocess import create_preprocessor

        records = [
            CtrSVDDRecord("opencpop", "s1", "ut_1", "-", 1),
            CtrSVDDRecord("opencpop", "s1", "ut_2", "A09", 0),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, "ut_1.flac"), "wb").close()
            open(os.path.join(tmpdir, "ut_2.flac"), "wb").close()

            reader = create_audio_reader("default", dummy_len=80000)
            preproc = create_preprocessor("default", max_len=64000)

            ds_train = CtrSVDDDataset(
                audio_dir=tmpdir,
                partition="train",
                records=records,
                reader=reader,
                preprocessor=preproc,
            )
            x_tr, y_tr, name_tr = ds_train[0]
            self.assertEqual(tuple(x_tr.shape), (64000,))
            self.assertEqual(y_tr, 1)
            self.assertEqual(name_tr, "ut_1")

            ds_dev = CtrSVDDDataset(
                audio_dir=tmpdir,
                partition="dev",
                records=records,
                reader=reader,
                preprocessor=preproc,
            )
            x_dv, y_dv, name_dv = ds_dev[1]
            self.assertEqual(tuple(x_dv.shape), (80000,))
            self.assertEqual(y_dv, 0)
            self.assertEqual(name_dv, "ut_2")

    def test_missing_file_behavior(self) -> None:
        from src.data.dataset import CtrSVDDDataset
        from src.stage1_input import create_audio_reader
        from src.stage2_preprocess import create_preprocessor

        records = [CtrSVDDRecord("oniku", "s1", "missing_01", "-", 1)]
        with tempfile.TemporaryDirectory() as tmpdir:
            ds_strict = CtrSVDDDataset(
                audio_dir=tmpdir,
                partition="train",
                records=records,
                reader=create_audio_reader("default"),
                preprocessor=create_preprocessor("default", max_len=64000),
                strict_missing=True,
            )
            with self.assertRaises(FileNotFoundError):
                _ = ds_strict[0]

            ds_soft = CtrSVDDDataset(
                audio_dir=tmpdir,
                partition="train",
                records=records,
                reader=create_audio_reader("default"),
                preprocessor=create_preprocessor("default", max_len=64000),
                strict_missing=False,
            )
            x_zero, y_zero, fname = ds_soft[0]
            self.assertEqual(tuple(x_zero.shape), (64000,))
            self.assertEqual(float(x_zero.abs().sum()), 0.0)
            self.assertEqual(y_zero, 1)
            self.assertEqual(fname, "missing_01")


if __name__ == "__main__":
    unittest.main()
