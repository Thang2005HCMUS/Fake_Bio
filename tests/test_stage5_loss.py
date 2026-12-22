import unittest
import torch

from src.stage5_loss import BinaryFocalLoss, DefaultBinaryFocalLoss, create_loss


class TestBinaryFocalLoss(unittest.TestCase):
    """Test cho Stage 5: BinaryFocalLoss / DefaultBinaryFocalLoss & create_loss."""

    def test_factory_and_inheritance(self) -> None:
        criterion = create_loss("default")
        self.assertIsInstance(criterion, BinaryFocalLoss)
        self.assertIsInstance(criterion, DefaultBinaryFocalLoss)

        with self.assertRaises(ValueError):
            create_loss("unknown_kind")

    def test_loss_scalar_and_backward(self) -> None:
        criterion = create_loss("default")
        logits = torch.ones((4, 1), dtype=torch.float32, requires_grad=True)
        targets = torch.full((4, 1), 0.95, dtype=torch.float32)
        loss = criterion(logits, targets)

        self.assertEqual(tuple(loss.shape), ())
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertIsNotNone(logits.grad)


if __name__ == "__main__":
    unittest.main()
