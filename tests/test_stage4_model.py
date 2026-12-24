import os
import tempfile
from typing import Dict, List
import unittest

import torch
import torch.nn as nn

from src.stage4_model import (
    ASTP,
    AttentiveStatisticsPooling,
    Bottle2neck,
    DefaultASTP,
    DefaultBottle2neck,
    DefaultNestedRes2NetTDNN,
    DefaultSEModule,
    DefaultSSLFrontend,
    DefaultWavLMNes2Net,
    Nes2NetBackend,
    Nes2NetBottle2neck,
    Nes2NetXBackend,
    Nes2NetXBottle2neck,
    Nes2NetXSeLUBackend,
    NestedRes2NetTDNN,
    SEModule,
    SSLFrontend,
    SqueezeExcitation1D,
    WavLMNes2Net,
    WavLMNes2NetModel,
    WavLMSSLFrontend,
    create_astp,
    create_backend,
    create_bottle2neck,
    create_model,
    create_se_module,
    create_ssl_frontend,
    load_checkpoint_into_model,
)


class _MiniSSLBackbone(nn.Module):
    """Backbone nhẹ trả về `n_layer` hidden states `(B, T, out_dim)` phục vụ kiểm thử CPU."""

    def __init__(self, n_layer: int = 25, out_dim: int = 1024, stride: int = 320) -> None:
        super().__init__()
        self.n_layer = n_layer
        self.out_dim = out_dim
        self.stride = stride
        self.proj = nn.Linear(1, out_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        b, length = x.shape
        t_frames = max(1, length // self.stride)
        trimmed = x[:, : t_frames * self.stride]
        if trimmed.shape[1] < t_frames * self.stride:
            pad_len = t_frames * self.stride - trimmed.shape[1]
            trimmed = nn.functional.pad(trimmed, (0, pad_len))
        energy = trimmed.view(b, t_frames, self.stride).mean(dim=-1, keepdim=True)
        base = self.proj(energy)
        return {"hidden_states": [base * (1.0 + 0.01 * i) for i in range(self.n_layer)]}


class TestSSLFrontend(unittest.TestCase):
    """Test cho Stage 4a: SSLFrontend (Default & WavLM)."""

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

        real_ssl = create_ssl_frontend(
            "wavlm", agg="SEA", n_layer=25, out_dim=1024, backbone=_MiniSSLBackbone()
        )
        self.assertIsInstance(real_ssl, WavLMSSLFrontend)
        self.assertEqual(tuple(real_ssl(x).shape), (4, 1024, 200))

        with self.assertRaises(ValueError):
            create_ssl_frontend("unknown_kind")


class TestSEModule(unittest.TestCase):
    """Test cho sub-layer SEModule (`DefaultSEModule` & `SqueezeExcitation1D`)."""

    def test_default_and_factory(self) -> None:
        se_default = create_se_module("default")
        self.assertIsInstance(se_default, SEModule)
        self.assertIsInstance(se_default, DefaultSEModule)
        x = torch.ones((4, 128, 200), dtype=torch.float32)
        self.assertEqual(tuple(se_default(x).shape), (4, 128, 200))

        with self.assertRaises(ValueError):
            create_se_module("invalid_se")

    def test_real_se1d_shape_keys_and_grad(self) -> None:
        se = create_se_module("se1d", channels=128, se_ratio=8)
        self.assertIsInstance(se, SEModule)
        self.assertIsInstance(se, SqueezeExcitation1D)
        self.assertEqual(se.bottleneck, 16)

        state = se.state_dict()
        self.assertIn("se.1.weight", state)
        self.assertIn("se.3.weight", state)
        self.assertEqual(tuple(state["se.1.weight"].shape), (16, 128, 1))
        self.assertEqual(tuple(state["se.3.weight"].shape), (128, 16, 1))

        x = torch.randn((3, 128, 199), requires_grad=True)
        out = se(x)
        self.assertEqual(tuple(out.shape), (3, 128, 199))
        out.mean().backward()
        self.assertIsNotNone(x.grad)

        # Kiểm tra min_bottleneck=2 (khớp bản X_SeLU khi channels // se_ratio < 2)
        se_clamped = SqueezeExcitation1D(channels=8, se_ratio=8, min_bottleneck=2)
        self.assertEqual(se_clamped.bottleneck, 2)

        with self.assertRaises(ValueError):
            SqueezeExcitation1D(channels=0, se_ratio=1)
        with self.assertRaises(ValueError):
            se(torch.randn(3, 64, 10))


class TestASTP(unittest.TestCase):
    """Test cho sub-layer ASTP (`DefaultASTP` & `AttentiveStatisticsPooling`)."""

    def test_default_and_factory(self) -> None:
        astp_default = create_astp("default")
        self.assertIsInstance(astp_default, ASTP)
        self.assertIsInstance(astp_default, DefaultASTP)
        x = torch.ones((4, 1024, 200), dtype=torch.float32)
        self.assertEqual(tuple(astp_default(x).shape), (4, 2048))

        with self.assertRaises(ValueError):
            create_astp("invalid_astp")

    def test_real_astp_standard_and_global_context(self) -> None:
        for global_ctx in (False, True):
            astp = create_astp(
                "astp", in_dim=1024, bottleneck_dim=128, global_context_att=global_ctx
            )
            self.assertIsInstance(astp, ASTP)
            self.assertIsInstance(astp, AttentiveStatisticsPooling)

            x = torch.randn((2, 1024, 150), requires_grad=True)
            out = astp(x)
            self.assertEqual(tuple(out.shape), (2, 2048))
            self.assertTrue(torch.isfinite(out).all())
            out.sum().backward()
            self.assertIsNotNone(x.grad)

            # Kiểm tra an toàn khi T = 1 frame (không sinh NaN)
            out_t1 = astp(torch.randn(1, 1024, 1))
            self.assertEqual(tuple(out_t1.shape), (1, 2048))
            self.assertTrue(torch.isfinite(out_t1).all())

        # Hỗ trợ reshape 4D (B, C, F, T) -> (B, C*F, T) như mã gốc
        astp_4d = AttentiveStatisticsPooling(in_dim=64, bottleneck_dim=16)
        out_4d = astp_4d(torch.randn(2, 8, 8, 25))
        self.assertEqual(tuple(out_4d.shape), (2, 128))


class TestBottle2neck(unittest.TestCase):
    """Test cho Nested Layer Bottle2neck (`Default`, `Nes2NetBottle2neck`, `Nes2NetXBottle2neck`)."""

    def test_default_and_real_variants(self) -> None:
        b2n_default = create_bottle2neck("default")
        self.assertIsInstance(b2n_default, Bottle2neck)
        self.assertIsInstance(b2n_default, DefaultBottle2neck)
        self.assertEqual(tuple(b2n_default(torch.ones((4, 128, 200))).shape), (4, 128, 200))

        # Bản (a) Nes2Net: cộng dồn + Conv1d
        b2n_std = create_bottle2neck("nes2net", inplanes=128, planes=128, scale=8, se_ratio=1)
        self.assertIsInstance(b2n_std, Nes2NetBottle2neck)
        x = torch.randn((2, 128, 199), requires_grad=True)
        y_std = b2n_std(x)
        self.assertEqual(tuple(y_std.shape), (2, 128, 199))
        y_std.mean().backward()
        self.assertIsNotNone(x.grad)

        # Bản (b) Nes2Net-X & Nes2Net-X-SeLU: Concat + Conv2d + Weighted Sum
        for kind in ("nes2net_x", "nes2net_x_selu"):
            b2n_x = create_bottle2neck(kind, inplanes=128, planes=128, scale=8, se_ratio=1)
            self.assertIsInstance(b2n_x, Nes2NetXBottle2neck)
            self.assertEqual(len(b2n_x.weighted_sum), 7)
            for idx, w in enumerate(b2n_x.weighted_sum):
                self.assertEqual(tuple(w.shape), (1, 1, 1, idx + 2))

            x_in = torch.randn((2, 128, 120), requires_grad=True)
            y_x = b2n_x(x_in)
            self.assertEqual(tuple(y_x.shape), (2, 128, 120))
            y_x.mean().backward()
            self.assertIsNotNone(b2n_x.weighted_sum[0].grad)

        with self.assertRaises(ValueError):
            Nes2NetBottle2neck(inplanes=128, planes=64, scale=8)
        with self.assertRaises(ValueError):
            create_bottle2neck("unknown_b2n")


class TestNestedRes2NetTDNN(unittest.TestCase):
    """Test cho Stage 4b: NestedRes2NetTDNN (Default & 3 biến thể Nes2Net/Nes2Net-X/Nes2Net-X-SeLU)."""

    def test_default_factory(self) -> None:
        backend = create_backend("default")
        self.assertIsInstance(backend, NestedRes2NetTDNN)
        self.assertIsInstance(backend, DefaultNestedRes2NetTDNN)

        feat = torch.ones((4, 1024, 200), dtype=torch.float32)
        logits = backend(feat)
        self.assertEqual(tuple(logits.shape), (4, 1))
        self.assertEqual(logits.dtype, torch.float32)

        with self.assertRaises(ValueError):
            create_backend("unknown_kind")

    def test_all_real_backends_mean_and_astp_and_param_budget(self) -> None:
        expected_cls = {
            "nes2net": Nes2NetBackend,
            "nes2net_x": Nes2NetXBackend,
            "nes2net_x_selu": Nes2NetXSeLUBackend,
            "WavLM_Nes2Net": Nes2NetBackend,
            "WavLM_Nes2Net_X": Nes2NetXBackend,
            "WavLM_Nes2Net_X_SeLU": Nes2NetXSeLUBackend,
        }
        for kind, cls_type in expected_cls.items():
            for pool_func in ("mean", "ASTP"):
                backend = create_backend(
                    kind,
                    nes_ratio=[8, 8],
                    input_channel=1024,
                    dilation=1,
                    pool_func=pool_func,
                    se_ratio=[1],
                )
                self.assertIsInstance(backend, NestedRes2NetTDNN)
                self.assertIsInstance(backend, cls_type)

                # Kiểm tra chạy với nhiều độ dài T động (train ~199, eval full bất kỳ)
                for t_len in (50, 199):
                    feat = torch.randn((2, 1024, t_len), dtype=torch.float32, requires_grad=True)
                    logits = backend(feat)
                    self.assertEqual(tuple(logits.shape), (2, 1))
                    self.assertEqual(logits.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(logits).all())
                    logits.mean().backward()
                    self.assertIsNotNone(feat.grad)

                if pool_func == "mean":
                    n_params = sum(p.numel() for p in backend.parameters())
                    expected_params = 510_769 if cls_type is Nes2NetBackend else 511_014
                    self.assertEqual(n_params, expected_params)

    def test_invalid_backend_configs(self) -> None:
        with self.assertRaises(ValueError):
            create_backend("nes2net_x", nes_ratio=[8, 8], input_channel=1023)
        with self.assertRaises(ValueError):
            create_backend("nes2net_x", nes_ratio=[1, 8], input_channel=1024)
        with self.assertRaises(ValueError):
            create_backend("nes2net_x", pool_func="max")


class TestWavLMNes2Net(unittest.TestCase):
    """Test cho Stage 4 End-to-End: WavLMNes2Net (`DefaultWavLMNes2Net` & `WavLMNes2NetModel`)."""

    def test_default_factory_and_forward_shape(self) -> None:
        model = create_model("default")
        self.assertIsInstance(model, WavLMNes2Net)
        self.assertIsInstance(model, DefaultWavLMNes2Net)

        x = torch.ones((4, 64000), dtype=torch.float32)
        out = model(x)
        self.assertEqual(tuple(out.shape), (4, 1))
        self.assertEqual(out.dtype, torch.float32)

        with self.assertRaises(ValueError):
            create_model("unknown_kind")

    def test_real_end_to_end_freeze_param_count_and_strict_author_ckpt_load(self) -> None:
        for backend_kind in ("nes2net", "nes2net_x", "nes2net_x_selu"):
            ssl = create_ssl_frontend(
                "wavlm",
                agg="SEA",
                n_layer=25,
                out_dim=1024,
                backbone=_MiniSSLBackbone(n_layer=25, out_dim=1024),
            )
            backend = create_backend(
                backend_kind,
                nes_ratio=[8, 8],
                input_channel=1024,
                dilation=1,
                pool_func="mean",
                se_ratio=[1],
            )
            model = create_model("wavlm_nes2net", ssl_model=ssl, backend=backend)
            self.assertIsInstance(model, WavLMNes2Net)
            self.assertIsInstance(model, WavLMNes2NetModel)

            counts = model.count_parameters(trainable_only=True)
            self.assertEqual(counts["total"], counts["ssl"] + counts["backend"])
            self.assertGreater(counts["backend"], 450_000)

            # Kiểm tra forward + backward khi ssl_freeze=True (SSL không nhận grad, backend có grad)
            x = torch.randn(2, 16000)
            logits = model(x, ssl_freeze=True)
            self.assertEqual(tuple(logits.shape), (2, 1))
            logits.sum().backward()
            ssl_has_grad = any(p.grad is not None for p in model.ssl_model.parameters())
            backend_has_grad = any(p.grad is not None for p in model.backend.parameters())
            self.assertFalse(ssl_has_grad)
            self.assertTrue(backend_has_grad)

            # Kiểm tra set_ssl_trainable(False) -> count_parameters giảm đúng về backend
            model.set_ssl_trainable(False)
            frozen_counts = model.count_parameters(trainable_only=True)
            self.assertEqual(frozen_counts["ssl"], 0)
            self.assertEqual(frozen_counts["total"], frozen_counts["backend"])
            model.set_ssl_trainable(True)

            # Kiểm tra nạp strict=True với định dạng checkpoint gốc của tác giả
            # (`module.ssl_model.*` và `module.Nested_Res2Net_TDNN.*`)
            author_style_state = {}
            for k, v in model.state_dict().items():
                if k.startswith("backend."):
                    author_k = "module.Nested_Res2Net_TDNN." + k[len("backend.") :]
                else:
                    author_k = "module." + k
                author_style_state[author_k] = v.clone()

            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_path = os.path.join(tmpdir, f"{backend_kind}_author.pt")
                torch.save(author_style_state, ckpt_path)
                report = load_checkpoint_into_model(
                    model=model,
                    checkpoint_path=ckpt_path,
                    device=torch.device("cpu"),
                    strict=True,
                )
                self.assertEqual(len(report["missing"]), 0)
                self.assertEqual(len(report["unexpected"]), 0)
                self.assertEqual(len(report["shape_mismatch"]), 0)


if __name__ == "__main__":
    unittest.main()
