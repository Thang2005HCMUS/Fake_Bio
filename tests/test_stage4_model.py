import unittest
import torch

from src.stage4_model import (
    ASTP,
    Bottle2neck,
    DefaultASTP,
    DefaultBottle2neck,
    DefaultNestedRes2NetTDNN,
    DefaultSEModule,
    DefaultSSLFrontend,
    DefaultWavLMNes2Net,
    NestedRes2NetTDNN,
    SEModule,
    SSLFrontend,
    WavLMNes2Net,
    create_backend,
    create_model,
    create_ssl_frontend,
)


class TestSSLFrontend(unittest.TestCase):
    """Test cho Stage 4a: SSLFrontend."""

    def test_factory_and_forward_shape(self) -> None:
        ssl = create_ssl_frontend("default")
        self.assertIsInstance(ssl, SSLFrontend)
        self.assertIsInstance(ssl, DefaultSSLFrontend)

        x = torch.ones((4, 64000), dtype=torch.float32)
        feat = ssl(x)
        self.assertEqual(feat.ndim, 3)
        self.assertEqual(feat.shape[0], 4)
        self.assertEqual(feat.shape[1], 1024)
        self.assertGreater(feat.shape[2], 0)

        with self.assertRaises(ValueError):
            create_ssl_frontend("unknown_kind")


class TestSEModule(unittest.TestCase):
    """Test cho sub-layer SEModule."""

    def test_forward_preserves_shape(self) -> None:
        se = DefaultSEModule()
        self.assertIsInstance(se, SEModule)
        x = torch.ones((4, 128, 200), dtype=torch.float32)
        self.assertEqual(tuple(se(x).shape), (4, 128, 200))


class TestASTP(unittest.TestCase):
    """Test cho sub-layer ASTP."""

    def test_forward_doubles_channels(self) -> None:
        astp = DefaultASTP()
        self.assertIsInstance(astp, ASTP)
        x = torch.ones((4, 1024, 200), dtype=torch.float32)
        self.assertEqual(tuple(astp(x).shape), (4, 2048))


class TestBottle2neck(unittest.TestCase):
    """Test cho Nested Layer Bottle2neck."""

    def test_forward_preserves_shape(self) -> None:
        b2n = DefaultBottle2neck()
        self.assertIsInstance(b2n, Bottle2neck)
        x = torch.ones((4, 128, 200), dtype=torch.float32)
        self.assertEqual(tuple(b2n(x).shape), (4, 128, 200))


class TestNestedRes2NetTDNN(unittest.TestCase):
    """Test cho Stage 4b: NestedRes2NetTDNN."""

    def test_factory_and_forward_shape(self) -> None:
        backend = create_backend("default")
        self.assertIsInstance(backend, NestedRes2NetTDNN)
        self.assertIsInstance(backend, DefaultNestedRes2NetTDNN)

        feat = torch.ones((4, 1024, 200), dtype=torch.float32)
        logits = backend(feat)
        self.assertEqual(tuple(logits.shape), (4, 1))
        self.assertEqual(logits.dtype, torch.float32)

        with self.assertRaises(ValueError):
            create_backend("unknown_kind")


class TestWavLMNes2Net(unittest.TestCase):
    """Test cho Stage 4 End-to-End: WavLMNes2Net."""

    def test_factory_and_forward_shape(self) -> None:
        model = create_model("default")
        self.assertIsInstance(model, WavLMNes2Net)
        self.assertIsInstance(model, DefaultWavLMNes2Net)

        x = torch.ones((4, 64000), dtype=torch.float32)
        out = model(x)
        self.assertEqual(tuple(out.shape), (4, 1))
        self.assertEqual(out.dtype, torch.float32)

        with self.assertRaises(ValueError):
            create_model("unknown_kind")


if __name__ == "__main__":
    unittest.main()
