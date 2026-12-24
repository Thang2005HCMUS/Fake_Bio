import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import unittest
import wave

import numpy as np

from main import build_pipeline_from_config, load_config, main as cli_main
from src.train import Nes2NetTrainer, TrainConfig
from src.wandb_logger import WandbConfig, WandbLogger


class _FakeWandbTable:
    def __init__(self, columns: List[str], data: List[List[Any]]) -> None:
        self.columns = columns
        self.data = data


class _FakeWandbRun:
    def __init__(self, init_kwargs: Dict[str, Any]) -> None:
        self.init_kwargs = init_kwargs
        self.logged: List[Tuple[Dict[str, Any], Optional[int]]] = []
        self.defined_metrics: List[Tuple[str, Optional[str]]] = []
        self.summary: Dict[str, Any] = {}
        self.finished = False

    def define_metric(self, name: str, step_metric: Optional[str] = None) -> None:
        self.defined_metrics.append((name, step_metric))

    def log(self, data: Dict[str, Any], step: Optional[int] = None) -> None:
        self.logged.append((dict(data), step))

    def finish(self) -> None:
        self.finished = True


class _FakeWandbModule:
    Table = _FakeWandbTable

    def __init__(self) -> None:
        self.runs: List[_FakeWandbRun] = []

    def init(self, **kwargs: Any) -> _FakeWandbRun:
        run = _FakeWandbRun(kwargs)
        self.runs.append(run)
        return run


def _write_mini_wav_dataset(root_dir: str) -> None:
    rng = np.random.default_rng(11)
    for part in ("train", "dev", "test"):
        part_dir = os.path.join(root_dir, f"{part}_set")
        os.makedirs(part_dir, exist_ok=True)
        lines = []
        for idx in range(4):
            is_bona = idx % 2 == 0
            fname = f"{part}_wb_{idx:02d}"
            atk = "-" if is_bona else "A09"
            lbl = "bonafide" if is_bona else "spoof"
            lines.append(f"m4singer s_{part}_{idx} {fname} - {atk} {lbl}")
            pcm = (np.clip(rng.normal(0.0, 0.25, size=8000), -0.99, 0.99) * 32767.0).astype("<i2")
            with wave.open(os.path.join(part_dir, fname + ".wav"), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm.tobytes())
        with open(os.path.join(root_dir, f"{part}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


class TestWandbLogger(unittest.TestCase):
    """Kiểm thử WandbLogger cho cả Huấn luyện, Đánh giá CtrSVDD và Suy luận (offline mock)."""

    def test_disabled_logger_is_noop_without_wandb_installed(self) -> None:
        cfg = load_config("config/default.json")
        wb_cfg = WandbConfig.from_pipeline_config(cfg)
        self.assertFalse(wb_cfg.enabled)

        logger = WandbLogger(config=wb_cfg)
        self.assertIsNone(logger.start(run_config=cfg))
        self.assertFalse(logger.is_active)
        logger.log({"train/loss": 0.5}, step=1)
        logger.log_summary({"best_val_eer": 0.02})
        logger.finish()

    def test_nan_filtering_inference_table_and_eval_report(self) -> None:
        fake_wb = _FakeWandbModule()
        wb_cfg = WandbConfig(enabled=True, project="TestProj", name="run-infer", max_table_rows=2)
        with WandbLogger(config=wb_cfg, wandb_module=fake_wb) as logger:
            logger.start(run_config={"test": True})
            self.assertTrue(logger.is_active)

            # Giá trị NaN/Inf phải bị lọc bỏ tự động
            logger.log({"valid": 1.25, "bad_nan": float("nan"), "bad_inf": float("inf")}, step=1)
            self.assertEqual(logger.run.logged[-1][0], {"valid": 1.25})

            # Ghi log kết quả suy luận kèm Table giới hạn max_table_rows=2
            records = [("utt1", 1.5), ("utt2", -0.8), ("utt3", 0.3)]
            logger.log_inference_results(records, elapsed_sec=0.15, threshold=0.0)
            last_payload = logger.run.logged[-1][0]
            self.assertEqual(last_payload["infer/num_files"], 3)
            self.assertEqual(last_payload["infer/pred_bonafide_count"], 2)
            self.assertEqual(last_payload["infer/pred_spoof_count"], 1)
            self.assertIn("infer/predictions", last_payload)
            table = last_payload["infer/predictions"]
            self.assertIsInstance(table, _FakeWandbTable)
            self.assertEqual(len(table.data), 2)

        self.assertEqual(len(fake_wb.runs), 1)
        self.assertTrue(fake_wb.runs[0].finished)

    def test_training_eval_and_infer_cli_log_to_wandb(self) -> None:
        fake_wb = _FakeWandbModule()
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = os.path.join(tmpdir, "SVDD2024")
            log_dir = os.path.join(tmpdir, "logs")
            scores_out = os.path.join(tmpdir, "scores.txt")
            _write_mini_wav_dataset(data_dir)

            # 1. Train loop với Nes2NetTrainer + WandbLogger
            cfg = load_config("config/default.json")
            pipeline = build_pipeline_from_config(cfg)
            train_cfg = TrainConfig(
                epochs=2,
                lr=1e-4,
                t_max=2,
                train_batch_size=2,
                eval_batch_size=1,
                num_workers=0,
                log_dir=log_dir,
                validate_schedule="every_epoch",
                device="cpu",
            )
            wb_logger = WandbLogger(
                config=WandbConfig(
                    enabled=True, project="BioTest", name="train-test", log_every_n_steps=1
                ),
                wandb_module=fake_wb,
            )
            trainer = Nes2NetTrainer(
                pipeline=pipeline,
                config=train_cfg,
                wandb_logger=wb_logger,
                pipeline_config=cfg,
            )
            trainer.fit(base_dir=data_dir)

            train_run = fake_wb.runs[0]
            self.assertTrue(train_run.finished)
            train_wb_config = train_run.init_kwargs["config"]
            for sec in ("model", "preprocessor", "dataset", "loss", "train_resolved", "runtime"):
                self.assertIn(sec, train_wb_config)
            logged_keys = {k for payload, _ in train_run.logged for k in payload.keys()}
            self.assertIn("train/step_loss", logged_keys)
            self.assertIn("train/step_avg_loss", logged_keys)
            self.assertIn("train/loss", logged_keys)
            self.assertIn("val/loss", logged_keys)
            self.assertIn("val/eer", logged_keys)
            self.assertIn("best_val_eer", train_run.summary)
            self.assertIn(("epoch", None), train_run.defined_metrics)
            self.assertIn(("train/loss", "epoch"), train_run.defined_metrics)
            self.assertIn(("val/*", "epoch"), train_run.defined_metrics)
            self.assertIn(("train/step_*", "train/global_step"), train_run.defined_metrics)

            # 2. Eval CLI với --wandb
            cli_main(
                [
                    "--config",
                    "config/default.json",
                    "--mode",
                    "eval",
                    "--base_dir",
                    data_dir,
                    "--output_scores",
                    scores_out,
                    "--device",
                    "cpu",
                    "--wandb",
                    "--wandb_project",
                    "BioTest",
                    "--wandb_name",
                    "eval-test",
                ],
                wandb_module=fake_wb,
            )
            eval_run = fake_wb.runs[1]
            self.assertTrue(eval_run.finished)
            self.assertEqual(eval_run.init_kwargs["project"], "BioTest")
            self.assertEqual(eval_run.init_kwargs["name"], "eval-test")
            self.assertIn("eval/wo_acesinger_eer_pct", eval_run.summary)
            self.assertIn("infer/num_files", eval_run.summary)

            # 3. Infer CLI đơn lẻ với --wandb
            sample_wav = os.path.join(data_dir, "test_set", "test_wb_00.wav")
            cli_main(
                [
                    "--config",
                    "config/default.json",
                    "--mode",
                    "infer",
                    "--file_to_test",
                    sample_wav,
                    "--device",
                    "cpu",
                    "--wandb",
                    "--wandb_mode",
                    "offline",
                ],
                wandb_module=fake_wb,
            )
            infer_run = fake_wb.runs[2]
            self.assertTrue(infer_run.finished)
            self.assertEqual(infer_run.init_kwargs["mode"], "offline")
            self.assertIn("cli_args", infer_run.init_kwargs["config"])
            self.assertIn("runtime", infer_run.init_kwargs["config"])
            self.assertIn("model", infer_run.init_kwargs["config"])
            self.assertEqual(infer_run.summary["infer/num_files"], 1)
            self.assertIn("infer/avg_latency_ms", infer_run.summary)


if __name__ == "__main__":
    unittest.main()
