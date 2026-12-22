import unittest
import torch

from src.stage3_batching import BatchCollator, DefaultBatchCollator, create_collator


class TestBatchCollator(unittest.TestCase):
    """Test cho Stage 3: BatchCollator / DefaultBatchCollator & create_collator."""

    def test_factory_and_inheritance(self) -> None:
        collator = create_collator("default")
        self.assertIsInstance(collator, BatchCollator)
        self.assertIsInstance(collator, DefaultBatchCollator)

        with self.assertRaises(ValueError):
            create_collator("unknown_kind")

    def test_collate_output_shapes_and_soft_labels(self) -> None:
        collator = create_collator("default")
        samples = [
            (torch.ones((64000,), dtype=torch.float32), 1),
            (torch.ones((64000,), dtype=torch.float32), 0),
        ]
        x_batch, label_batch, soft_label = collator.collate(samples)

        self.assertEqual(tuple(x_batch.shape), (2, 64000))
        self.assertEqual(x_batch.dtype, torch.float32)
        self.assertEqual(tuple(label_batch.shape), (2,))
        self.assertEqual(label_batch.dtype, torch.int64)
        self.assertEqual(tuple(soft_label.shape), (2, 1))
        self.assertEqual(soft_label.dtype, torch.float32)
        self.assertAlmostEqual(float(soft_label[0, 0]), 0.95, places=5)
        self.assertAlmostEqual(float(soft_label[1, 0]), 0.05, places=5)


if __name__ == "__main__":
    unittest.main()
