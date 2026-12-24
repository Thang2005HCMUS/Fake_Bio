import json
import os
import tempfile
import unittest
import wave

import numpy as np
import torch

from main import build_pipeline_from_config, load_config, main as cli_main
from src.stage1_input import AudioReader
from src.train import Nes2NetTrainer, TrainConfig, should_validate_epoch


class _WaveStdlibAudioReader(AudioReader):
    """AudioReader nhẹ đọc file `.wav` 16 kHz bằng stdlib `wave` (không cần cài `librosa` cục bộ)."""

    def load(self, file_path: str, label: int | None = None):
        with wave.open(file_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return arr, label


def _write_mini_ctrsvdd_dataset(root_dir: str) -> None:
    """Tạo bộ dữ liệu CtrSVDD thu nhỏ gồm `train_set/`, `dev_set/`, `test_set/` và 3 file `.txt`."""
    rng = np.random.default_rng(7)
    for part in ("train", "dev", "test"):
        part_dir = os.path.join(root_dir, f"{part}_set")
        os.makedirs(part_dir, exist_ok=True)
        lines = []
        for idx in range(4):
            is_bona = idx % 2 == 0
            fname = f"{part}_utt_{idx:02d}"
            atk = "-" if is_bona else "A09"
            lbl = "bonafide" if is_bona else "spoof"
            lines.append(f"m4singer singer_{part}_{idx} {fname} - {atk} {lbl}")

            # Độ dài khác nhau (0.5s .. 1.0s) để kiểm thử cả pad 4s (train) và full length (dev/test)
            n_samples = 8000 + idx * 1600
            amp = 0.4 if is_bona else 0.1
            sig = np.clip(rng.normal(0.0, amp, size=n_samples), -0.99, 0.99)
            pcm = (sig * 32767.0).astype("<i2")
            with wave.open(os.path.join(part_dir, fname + ".wav"), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm.tobytes())

        with open(os.path.join(root_dir, f"{part}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


class TestTrainScheduleAndConfig(unittest.TestCase):
    """Kiểm thử lịch kiểm định CosineAnnealing (`check_condition`) và nạp `TrainConfig`."""

    def test_should_validate_epoch_matches_author_check_condition(self) -> None:
        # Với T_max = 5 và total_epochs = 75: validate tại 1, (14,15,16), (24,25,26), ..., (74,75)
        val_epochs = [
            e
            for e in range(1, 76)
            if should_validate_epoch(e, t_max=5, total_epochs=75, schedule="cosine_min")
        ]
        expected = [1, 14, 15, 16, 24, 25, 26, 34, 35, 36, 44, 45, 46, 54, 55, 56, 64, 65, 66, 74, 75]
        self.assertEqual(val_epochs, expected)

        # Với bài chạy ngắn 3 epochs, epoch cuối (3) vẫn luôn được validate
        short_epochs = [
            e
            for e in range(1, 4)
            if should_validate_epoch(e, t_max=5, total_epochs=3, schedule="cosine_min")
        ]
        self.assertEqual(short_epochs, [1, 3])

    def test_train_config_from_pipeline_json(self) -> None:
        cfg = load_config("config/nes2net_x.json")
        t_cfg = TrainConfig.from_pipeline_config(cfg)
        self.assertEqual(t_cfg.epochs, 75)
        self.assertAlmostEqual(t_cfg.lr, 1e-6)
        self.assertAlmostEqual(t_cfg.min_lr, 1e-9)
        self.assertEqual(t_cfg.t_max, 5)
        self.assertEqual(t_cfg.train_batch_size, 34)
        self.assertEqual(t_cfg.eval_batch_size, 1)


class TestNes2NetTrainer(unittest.TestCase):
    """Kiểm thử toàn diện vòng lặp train, validation, lưu/resume checkpoint và CLI `main.py`."""

    def test_trainer_fit_checkpoints_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = os.path.join(tmpdir, "SVDD2024")
            log_dir = os.path.join(tmpdir, "logs")
            _write_mini_ctrsvdd_dataset(data_dir)

            cfg = load_config("config/nes2net_x.json")
            # Dùng DefaultAudioReader hoặc _WaveStdlibAudioReader để không cần cài librosa trên máy test
            pipeline = build_pipeline_from_config(cfg, dummy_ssl_backbone=True)
            pipeline.reader = _WaveStdlibAudioReader()

            train_cfg = TrainConfig(
                epochs=2,
                lr=1e-4,
                min_lr=1e-6,
                t_max=2,
                seed=42,
                ssl_freeze_epoch=1,  # Epoch 1 đóng băng SSL, Epoch 2 mở khóa SSL
                train_batch_size=2,
                eval_batch_size=1,
                num_workers=0,
                log_dir=log_dir,
                run_name="exp_unit",
                validate_schedule="every_epoch",
                device="cpu",
            )

            trainer = Nes2NetTrainer(pipeline=pipeline, config=train_cfg)
            summary = trainer.fit(base_dir=data_dir)

            self.assertEqual(len(summary["history"]), 2)
            self.assertIsNotNone(summary["best_model_path"])
            self.assertTrue(os.path.isfile(summary["best_model_path"]))
            self.assertTrue(os.path.isfile(summary["resume_checkpoint_path"]))
            self.assertTrue(os.path.isfile(os.path.join(summary["run_dir"], "history.json")))

            # Kiểm tra resume từ epoch 2 lên epoch 3
            pipeline_resumed = build_pipeline_from_config(cfg, dummy_ssl_backbone=True)
            pipeline_resumed.reader = _WaveStdlibAudioReader()
            resume_cfg = TrainConfig(
                epochs=3,
                lr=1e-4,
                min_lr=1e-6,
                t_max=2,
                seed=42,
                train_batch_size=2,
                eval_batch_size=1,
                num_workers=0,
                log_dir=log_dir,
                run_name="exp_resumed",
                resume_checkpoint_path=summary["resume_checkpoint_path"],
                validate_schedule="every_epoch",
                device="cpu",
            )
            trainer_resumed = Nes2NetTrainer(pipeline=pipeline_resumed, config=resume_cfg)
            resumed_summary = trainer_resumed.fit(base_dir=data_dir)
            # Chỉ chạy đúng 1 epoch còn lại (epoch 3)
            self.assertEqual(len(resumed_summary["history"]), 1)
            self.assertEqual(resumed_summary["history"][0]["epoch"], 3)

            # Kiểm tra CLI `main.py --mode train --base_dir ...` (dùng config/default.json) và `--mode eval`
            cli_log_dir = os.path.join(tmpdir, "cli_logs")
            cli_scores = os.path.join(tmpdir, "test_scores.txt")
            cli_main(
                [
                    "--config",
                    "config/default.json",
                    "--mode",
                    "train",
                    "--base_dir",
                    data_dir,
                    "--epochs",
                    "2",
                    "--num_workers",
                    "0",
                    "--log_dir",
                    cli_log_dir,
                    "--device",
                    "cpu",
                ]
            )
            cli_main(
                [
                    "--config",
                    "config/default.json",
                    "--mode",
                    "eval",
                    "--base_dir",
                    data_dir,
                    "--output_scores",
                    cli_scores,
                    "--device",
                    "cpu",
                ]
            )
            self.assertTrue(os.path.isfile(cli_scores))
            with open(cli_scores, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            self.assertEqual(len(lines), 4)


if __name__ == "__main__":
    unittest.main()
