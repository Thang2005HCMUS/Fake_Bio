import glob
import unittest
import numpy as np
import torch

from main import build_pipeline_from_config, load_config
from src.pipeline import Nes2NetPipeline


class TestPipelineSmoke(unittest.TestCase):
    """Smoke test chạy thông luồng từ các file config/*.json qua toàn bộ 6 stage."""

    def test_end_to_end_smoke_default_config(self) -> None:
        cfg = load_config("config/default.json")
        pipeline = build_pipeline_from_config(cfg)
        self.assertIsInstance(pipeline, Nes2NetPipeline)

        # 1. Train step + backward
        dummy_batch = [("bonafide_01.flac", 1), ("spoof_01.flac", 0), ("bonafide_02.flac", 1)]
        loss = pipeline.run_train_step(dummy_batch)
        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(tuple(loss.shape), ())
        loss.backward()

        # 2. Inference step
        score_pos = pipeline.run_inference("bonafide_01.flac")
        score_neg = pipeline.run_inference("spoof_01.flac")
        self.assertIsInstance(score_pos, float)
        self.assertIsInstance(score_neg, float)

        # 3. Evaluation metrics
        eer, mindcf = pipeline.metrics.evaluate(
            np.array([score_pos], dtype=np.float32),
            np.array([score_neg], dtype=np.float32),
        )
        self.assertIsInstance(eer, float)
        self.assertIsInstance(mindcf, float)

    def test_all_configs_instantiate_and_forward_with_lightweight_ssl(self) -> None:
        config_paths = sorted(glob.glob("config/*.json"))
        self.assertGreaterEqual(len(config_paths), 4)
        for path in config_paths:
            with self.subTest(config=path):
                cfg = load_config(path)
                pipeline = build_pipeline_from_config(cfg, dummy_ssl_backbone=True)
                self.assertIsInstance(pipeline, Nes2NetPipeline)

                # Kiểm tra forward + backward qua model + loss của từng config
                x_batch = torch.randn(2, 16000, dtype=torch.float32)
                targets = torch.tensor([[0.95], [0.05]], dtype=torch.float32)
                logits = pipeline.model(x_batch)
                self.assertEqual(tuple(logits.shape), (2, 1))
                loss = pipeline.criterion(logits, targets)
                self.assertEqual(tuple(loss.shape), ())
                loss.backward()

    def test_pipeline_respects_train_and_eval_mode_from_config(self) -> None:
        cfg = load_config("config/default.json")
        cfg["preprocessor"]["train_mode"] = "4s"
        cfg["preprocessor"]["eval_mode"] = "4s"
        pipeline = build_pipeline_from_config(cfg)
        self.assertEqual(pipeline.train_mode, "4s")
        self.assertEqual(pipeline.eval_mode, "4s")
        score = pipeline.run_inference("sample.flac")
        self.assertIsInstance(score, float)


if __name__ == "__main__":
    unittest.main()
