import unittest
import numpy as np
import torch

from main import build_pipeline_from_config, load_config
from src.pipeline import Nes2NetPipeline


class TestPipelineSmoke(unittest.TestCase):
    """Smoke test chạy thông luồng từ config/default.json qua toàn bộ 6 stage."""

    def test_end_to_end_smoke(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
