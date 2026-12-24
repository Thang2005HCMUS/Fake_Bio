import unittest
import torch
import torch.nn.functional as F

from src.stage5_loss import (
    BinaryFocalLoss,
    DefaultBinaryFocalLoss,
    FocalLossBinary,
    create_loss,
)


class TestBinaryFocalLoss(unittest.TestCase):
    """Test cho Stage 5 Mock: DefaultBinaryFocalLoss & create_loss('default')."""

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


class TestFocalLossBinary(unittest.TestCase):
    """Test cho Stage 5 Real: FocalLossBinary (`binary_focal`)."""

    def test_factory_and_exact_author_formula_with_logits(self) -> None:
        criterion = create_loss("binary_focal", gamma=2.0, alpha=0.25, use_logits=True)
        self.assertIsInstance(criterion, BinaryFocalLoss)
        self.assertIsInstance(criterion, FocalLossBinary)

        torch.manual_seed(42)
        logits = torch.randn((34, 1), dtype=torch.float32, requires_grad=True)
        hard_labels = torch.randint(0, 2, (34, 1)).float()
        soft_targets = hard_labels * 0.9 + 0.05

        loss = criterion(logits, soft_targets)
        self.assertEqual(tuple(loss.shape), ())
        self.assertEqual(loss.dtype, torch.float32)

        # Đối chiếu công thức gốc trong train.py của tác giả
        bce_ref = F.binary_cross_entropy_with_logits(logits, soft_targets, reduction="none")
        pt_ref = torch.exp(-bce_ref)
        expected = (0.25 * (1.0 - pt_ref) ** 2.0 * bce_ref).mean()
        self.assertTrue(torch.allclose(loss, expected, atol=1e-7))

        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_probabilities_mode_and_1d_broadcasting(self) -> None:
        criterion = FocalLossBinary(gamma=2.0, alpha=0.25, use_logits=False)
        probs = torch.tensor([[0.9], [0.1], [0.8], [0.2]], dtype=torch.float32, requires_grad=True)
        targets_1d = torch.tensor([0.95, 0.05, 0.95, 0.05], dtype=torch.float32)
        loss = criterion(probs, targets_1d)
        self.assertEqual(tuple(loss.shape), ())
        loss.backward()
        self.assertIsNotNone(probs.grad)

        # Ngoài đoạn [0, 1] khi use_logits=False phải báo lỗi
        with self.assertRaises(ValueError):
            criterion(torch.tensor([[1.5], [-0.2]]), torch.tensor([[1.0], [0.0]]))

    def test_invalid_hyperparams_and_mismatched_shapes(self) -> None:
        with self.assertRaises(ValueError):
            FocalLossBinary(gamma=-0.5)
        with self.assertRaises(ValueError):
            FocalLossBinary(alpha=0.0)
        with self.assertRaises(ValueError):
            FocalLossBinary(alpha=1.5)
        with self.assertRaises(ValueError):
            FocalLossBinary(reduction="invalid")  # type: ignore[arg-type]

        criterion = FocalLossBinary()
        with self.assertRaises(ValueError):
            criterion(torch.ones(4, 1), torch.ones(3, 1))
        with self.assertRaises(ValueError):
            criterion(torch.empty(0, 1), torch.empty(0, 1))


if __name__ == "__main__":
    unittest.main()
