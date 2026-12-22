import unittest
import numpy as np

from src.stage6_evaluation import DefaultSpoofingMetrics, SpoofingMetrics, create_metrics


class TestSpoofingMetrics(unittest.TestCase):
    """Test cho Stage 6: SpoofingMetrics / DefaultSpoofingMetrics & create_metrics."""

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


if __name__ == "__main__":
    unittest.main()
