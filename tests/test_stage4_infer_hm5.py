"""Unit tests cho HM5 – Suy luận (`WavLMSSLFrontend` và `src.stage4_model.infer`).

Chạy hoàn toàn trên CPU bằng backbone mock & file WAV tạm (không cần tải checkpoint
WavLM hay cài `s3prl`/`librosa`), tương thích cả máy cá nhân và GitHub Actions CI.
"""

import math
import os
import tempfile
import unittest
import wave
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.stage4_model import (
    DefaultNestedRes2NetTDNN,
    DefaultWavLMNes2Net,
    SSLFrontend,
    TorchaudioWavLMWrapper,
    WavLMSSLFrontend,
    create_ssl_frontend,
)
from src.stage4_model.infer import (
    collect_audio_files,
    load_audio_waveform,
    load_checkpoint_into_model,
    main as infer_cli_main,
    map_author_state_dict_keys,
    pad_audio_eval,
    parse_ctrsvdd_protocol_filenames,
    run_batch_inference,
    score_audio_file,
    score_waveform,
    write_score_file,
)


class _DummySSLBackbone(nn.Module):
    """Backbone giả lập s3prl WavLM trả về `n_layer` tensor `(B, T, out_dim)`."""

    def __init__(self, n_layer: int = 25, out_dim: int = 1024, stride: int = 320) -> None:
        super().__init__()
        self.n_layer = n_layer
        self.out_dim = out_dim
        self.stride = stride
        self.proj = nn.Linear(1, out_dim)
        self.last_input_shape = None

    def forward(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        self.last_input_shape = tuple(x.shape)
        b, length = x.shape
        t_frames = max(1, length // self.stride)
        pooled = x[:, : t_frames * self.stride]
        if pooled.shape[1] < t_frames * self.stride:
            pad_size = t_frames * self.stride - pooled.shape[1]
            pooled = F.pad(pooled, (0, pad_size))
        frame_energy = pooled.view(b, t_frames, self.stride).mean(dim=-1, keepdim=True)
        base = self.proj(frame_energy)  # (B, T, out_dim)
        hidden_states = [base * (1.0 + 0.01 * i) for i in range(self.n_layer)]
        return {"hidden_states": hidden_states}


class _DummyTorchaudioEncoder(nn.Module):
    def __init__(self, out_dim: int = 1024, n_transformer_layers: int = 24) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.n_transformer_layers = n_transformer_layers

    def feature_projection(self, feat: torch.Tensor) -> torch.Tensor:
        return feat

    def extract_features(self, feat: torch.Tensor, lengths=None) -> List[torch.Tensor]:
        return [feat * (1.0 + 0.02 * (i + 1)) for i in range(self.n_transformer_layers)]


class _DummyTorchaudioWavLM(nn.Module):
    def __init__(self, out_dim: int = 1024, n_transformer_layers: int = 24) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.encoder = _DummyTorchaudioEncoder(
            out_dim=out_dim, n_transformer_layers=n_transformer_layers
        )

    def feature_extractor(self, x: torch.Tensor, lengths=None):
        b, length = x.shape
        t_frames = max(1, length // 320)
        feat = torch.ones((b, t_frames, self.out_dim), dtype=x.dtype, device=x.device)
        return feat, None


class _LinearScoreModel(nn.Module):
    """Mô hình End-to-End nhẹ ghi nhận shape đầu vào và trả về logit hữu hạn."""

    def __init__(self, emit_nan: bool = False) -> None:
        super().__init__()
        self.emit_nan = emit_nan
        self.seen_shapes: List[tuple] = []
        self.scale = nn.Parameter(torch.tensor(2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_shapes.append(tuple(x.shape))
        if self.emit_nan:
            return torch.full((x.shape[0], 1), float("nan"), device=x.device)
        return x.mean(dim=-1, keepdim=True) * self.scale


def _write_pcm16_wav(path: str, samples: np.ndarray, sample_rate: int = 16000, channels: int = 1) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


class TestWavLMSSLFrontend(unittest.TestCase):
    """Kiểm thử Stage 4a thật: WavLMSSLFrontend (SEA, WeightedSum, AttM, fallback)."""

    def test_factory_and_sea_forward_shape_and_keys(self) -> None:
        backbone = _DummySSLBackbone(n_layer=25, out_dim=1024)
        frontend = create_ssl_frontend("wavlm", agg="SEA", n_layer=25, out_dim=1024, backbone=backbone)
        self.assertIsInstance(frontend, SSLFrontend)
        self.assertIsInstance(frontend, WavLMSSLFrontend)

        # Kiểm tra khớp đúng tên & shape khóa checkpoint tác giả (25 -> 8 -> 25, bias=False)
        state = frontend.state_dict()
        self.assertIn("fc_att_merge.0.weight", state)
        self.assertIn("fc_att_merge.2.weight", state)
        self.assertNotIn("fc_att_merge.0.bias", state)
        self.assertNotIn("fc_att_merge.2.bias", state)
        self.assertEqual(tuple(state["fc_att_merge.0.weight"].shape), (8, 25))
        self.assertEqual(tuple(state["fc_att_merge.2.weight"].shape), (25, 8))

        # Kiểm tra đầu ra (B, 1024, T) cho nhiều độ dài và số chiều (1D, 2D, 3D)
        x_2d = torch.randn(2, 64000)
        feat = frontend(x_2d)
        self.assertEqual(tuple(feat.shape), (2, 1024, 200))

        feat_1d = frontend(torch.randn(16000))
        self.assertEqual(tuple(feat_1d.shape), (1, 1024, 50))

        feat_3d = frontend(torch.randn(1, 32000, 1))
        self.assertEqual(tuple(feat_3d.shape), (1, 1024, 100))

    def test_sea_numerical_matches_author_formula(self) -> None:
        torch.manual_seed(42)
        backbone = _DummySSLBackbone(n_layer=25, out_dim=16)
        frontend = WavLMSSLFrontend(agg="SEA", n_layer=25, out_dim=16, backbone=backbone)
        frontend.eval()

        hidden_states = [torch.randn(2, 10, 16) for _ in range(25)]
        out = frontend._se_merge(hidden_states)

        # Công thức đối chiếu từ Liu-Tianchi/Nes2Net/models/WavLM_Nes2Net_X.py
        stacked = torch.stack(hidden_states, dim=1)  # (2, 25, 10, 16)
        y = F.adaptive_avg_pool2d(stacked, 1).view(2, 25)
        y = frontend.fc_att_merge(y).view(2, 25, 1, 1)
        expected = torch.sum(stacked * y.expand_as(stacked), dim=1)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))

    def test_weighted_sum_and_att_merge_and_backward(self) -> None:
        for agg in ("SEA", "WeightedSum", "AttM"):
            backbone = _DummySSLBackbone(n_layer=25, out_dim=32)
            frontend = WavLMSSLFrontend(agg=agg, n_layer=25, out_dim=32, backbone=backbone)
            x = torch.randn(2, 3200)
            feat = frontend(x)
            self.assertEqual(tuple(feat.shape), (2, 32, 10))
            loss = feat.mean()
            loss.backward()
            has_grad = any(p.grad is not None for p in frontend.parameters())
            self.assertTrue(has_grad, f"Không lan truyền gradient cho agg={agg}")

    def test_eval_mode_not_overridden_to_train(self) -> None:
        backbone = _DummySSLBackbone(n_layer=25, out_dim=32)
        frontend = WavLMSSLFrontend(agg="SEA", n_layer=25, out_dim=32, backbone=backbone)
        frontend.eval()
        _ = frontend(torch.randn(1, 3200))
        self.assertFalse(frontend.training)
        self.assertFalse(frontend.model.training)

    def test_torchaudio_wrapper_returns_25_hidden_states(self) -> None:
        wrapper = TorchaudioWavLMWrapper(model=_DummyTorchaudioWavLM(out_dim=64, n_transformer_layers=24))
        frontend = WavLMSSLFrontend(agg="SEA", n_layer=25, out_dim=64, backbone=wrapper)
        feat = frontend(torch.randn(1, 6400))
        self.assertEqual(tuple(feat.shape), (1, 64, 20))

    def test_s3prl_torchaudio_compat_shim_and_legacy_load_context(self) -> None:
        import sys
        import types
        from src.stage4_model.ssl_frontend import (
            _legacy_torch_load_context,
            ensure_torchaudio_s3prl_compat,
        )

        # Giả lập torchaudio 2.11 không còn set_audio_backend và sox_effects
        fake_ta = types.ModuleType("torchaudio")
        prev_ta = sys.modules.get("torchaudio")
        prev_sox = sys.modules.get("torchaudio.sox_effects")
        sys.modules["torchaudio"] = fake_ta
        sys.modules.pop("torchaudio.sox_effects", None)
        try:
            ensure_torchaudio_s3prl_compat()
            self.assertTrue(hasattr(fake_ta, "set_audio_backend"))
            self.assertTrue(hasattr(fake_ta, "get_audio_backend"))
            self.assertTrue(hasattr(fake_ta, "list_audio_backends"))
            self.assertIn("torchaudio.sox_effects", sys.modules)
            fake_ta.set_audio_backend("soundfile")  # không báo lỗi
        finally:
            if prev_ta is None:
                sys.modules.pop("torchaudio", None)
            else:
                sys.modules["torchaudio"] = prev_ta
            if prev_sox is None:
                sys.modules.pop("torchaudio.sox_effects", None)
            else:
                sys.modules["torchaudio.sox_effects"] = prev_sox

        # Đảm bảo _legacy_torch_load_context khôi phục torch.load gốc sau khi thoát
        orig_load = torch.load
        with _legacy_torch_load_context():
            self.assertIsNot(torch.load, orig_load)
        self.assertIs(torch.load, orig_load)

    def test_invalid_arguments_raise_value_error(self) -> None:
        backbone = _DummySSLBackbone(n_layer=25, out_dim=32)
        with self.assertRaises(ValueError):
            WavLMSSLFrontend(agg="INVALID", backbone=backbone)
        with self.assertRaises(ValueError):
            WavLMSSLFrontend(agg="SEA", backbone_provider="invalid_provider")

        frontend = WavLMSSLFrontend(agg="SEA", n_layer=25, out_dim=32, backbone=backbone)
        with self.assertRaises(ValueError):
            frontend._se_merge([torch.ones(1, 5, 32) for _ in range(10)])
        with self.assertRaises(ValueError):
            frontend.extract_hidden_states(torch.ones(1, 1, 1, 10))


class TestInferenceModuleHM5(unittest.TestCase):
    """Kiểm thử mô-đun suy luận, nạp checkpoint và xuất file điểm cho HM4."""

    def test_pad_audio_eval_repeat_and_crop(self) -> None:
        short = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        padded = pad_audio_eval(short, max_len=8)
        self.assertEqual(padded.shape, (8,))
        np.testing.assert_array_equal(padded, np.array([1, 2, 3, 1, 2, 3, 1, 2], dtype=np.float32))

        long_sig = np.arange(100, dtype=np.float32)
        cropped = pad_audio_eval(long_sig, max_len=20)
        self.assertEqual(cropped.shape, (20,))
        np.testing.assert_array_equal(cropped, np.arange(20, dtype=np.float32))

        with self.assertRaises(ValueError):
            pad_audio_eval(np.array([], dtype=np.float32), max_len=16)

    def test_checkpoint_key_mapping_and_loading(self) -> None:
        backbone = _DummySSLBackbone(n_layer=25, out_dim=1024)
        frontend = WavLMSSLFrontend(agg="SEA", n_layer=25, out_dim=1024, backbone=backbone)
        backend = DefaultNestedRes2NetTDNN()
        model = DefaultWavLMNes2Net(ssl_model=frontend, backend=backend)

        # Tạo state_dict giả lập định dạng tác giả (có `module.` và `Nested_Res2Net_TDNN.`)
        author_ckpt = {}
        for k, v in model.state_dict().items():
            if k.startswith("backend."):
                author_key = "module.Nested_Res2Net_TDNN." + k[len("backend.") :]
            else:
                author_key = "module." + k
            author_ckpt[author_key] = torch.full_like(v, 0.25)
        author_ckpt["module.unused_extra_key"] = torch.tensor([1.0])

        mapped = map_author_state_dict_keys(author_ckpt, model.state_dict().keys())
        self.assertIn("ssl_model.fc_att_merge.0.weight", mapped)
        self.assertIn("backend._dummy_param", mapped)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "author_mock.pt")
            torch.save({"model_state_dict": author_ckpt}, ckpt_path)

            report = load_checkpoint_into_model(
                model=model, checkpoint_path=ckpt_path, device=torch.device("cpu"), strict=False
            )
            self.assertEqual(len(report["missing"]), 0)
            self.assertEqual(len(report["shape_mismatch"]), 0)
            self.assertIn("unused_extra_key", report["unexpected"])
            self.assertTrue(
                torch.allclose(
                    model.ssl_model.fc_att_merge[0].weight,
                    torch.full((8, 25), 0.25),
                )
            )

            with self.assertRaises(RuntimeError):
                load_checkpoint_into_model(
                    model=model, checkpoint_path=ckpt_path, device=torch.device("cpu"), strict=True
                )

    def test_score_waveform_full_vs_4s_and_nan_rejection(self) -> None:
        model = _LinearScoreModel()
        audio = np.full((24000,), 0.5, dtype=np.float32)

        score_full = score_waveform(model, audio, device=torch.device("cpu"), test_mode="full")
        self.assertAlmostEqual(score_full, 1.0, places=5)
        self.assertEqual(model.seen_shapes[-1], (1, 24000))  # batch_size=1, giữ nguyên độ dài

        score_4s = score_waveform(
            model, audio, device=torch.device("cpu"), test_mode="4s", max_len=64000
        )
        self.assertAlmostEqual(score_4s, 1.0, places=5)
        self.assertEqual(model.seen_shapes[-1], (1, 64000))

        nan_model = _LinearScoreModel(emit_nan=True)
        with self.assertRaises(ValueError):
            score_waveform(nan_model, audio, device=torch.device("cpu"), test_mode="full")

    def test_end_to_end_audio_dir_protocol_and_hm4_score_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_dir = os.path.join(tmpdir, "audio")
            os.makedirs(audio_dir, exist_ok=True)

            wav_bona = os.path.join(audio_dir, "ctrsvdd_0001.wav")
            wav_spoof = os.path.join(audio_dir, "ctrsvdd_0002.wav")
            _write_pcm16_wav(wav_bona, np.full(16000, 0.5, dtype=np.float32), sample_rate=16000)
            _write_pcm16_wav(wav_spoof, np.full(20000, -0.25, dtype=np.float32), sample_rate=16000)

            # Kiểm tra đọc WAV chuẩn 1D float32
            loaded = load_audio_waveform(wav_bona, target_sr=16000)
            self.assertEqual(loaded.ndim, 1)
            self.assertEqual(loaded.dtype, np.float32)
            self.assertEqual(loaded.shape[0], 16000)

            # Kiểm tra protocol CtrSVDD 6 cột
            proto_path = os.path.join(tmpdir, "test.txt")
            with open(proto_path, "w", encoding="utf-8") as f:
                f.write("ds1 singer01 ctrsvdd_0002 - A09 spoof\n")
                f.write("ds1 singer02 ctrsvdd_0001 - - bonafide\n")

            stems = parse_ctrsvdd_protocol_filenames(proto_path)
            self.assertEqual(stems, ["ctrsvdd_0002", "ctrsvdd_0001"])

            files = collect_audio_files(audio_dir=audio_dir, protocol_file=proto_path)
            self.assertEqual([os.path.basename(p) for p in files], ["ctrsvdd_0002.wav", "ctrsvdd_0001.wav"])

            # Chấm điểm batch_size=1 và ghi file điểm chuẩn HM4
            model = _LinearScoreModel()
            scores_path = os.path.join(tmpdir, "out", "scores.txt")
            results = run_batch_inference(
                model=model,
                audio_paths=files,
                device=torch.device("cpu"),
                output_scores=scores_path,
                test_mode="full",
            )
            self.assertEqual(len(results), 2)
            # Mẫu bona (0.5 * 2 = 1.0) > mẫu spoof (-0.25 * 2 = -0.5)
            score_map = dict(results)
            self.assertGreater(score_map["ctrsvdd_0001"], score_map["ctrsvdd_0002"])

            # Kiểm tra định dạng file điểm tương thích tuyệt đối với HM4 evaluate.py
            with open(scores_path, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            self.assertEqual(len(lines), 2)
            parsed_ids = set()
            for ln in lines:
                parts = ln.split()
                self.assertEqual(len(parts), 2)
                self.assertNotIn(".", parts[0])  # chỉ stem, không đuôi .wav/.flac
                self.assertTrue(math.isfinite(float(parts[1])))
                parsed_ids.add(parts[0])
            self.assertEqual(parsed_ids, {"ctrsvdd_0001", "ctrsvdd_0002"})

            # Kiểm tra score_audio_file đơn lẻ
            fid, s_val = score_audio_file(model, wav_bona, device=torch.device("cpu"))
            self.assertEqual(fid, "ctrsvdd_0001")
            self.assertGreater(s_val, 0.0)

            # Kiểm tra từ chối trùng tên file khi ghi file điểm
            with self.assertRaises(ValueError):
                write_score_file([("dup_01", 0.1), ("dup_01", 0.2)], scores_path)

    def test_cli_smoke_with_default_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "sample_demo.wav")
            out_scores = os.path.join(tmpdir, "cli_scores.txt")
            _write_pcm16_wav(wav_path, np.zeros(8000, dtype=np.float32), sample_rate=16000)

            infer_cli_main(
                [
                    "--config",
                    "config/default.json",
                    "--file_to_test",
                    wav_path,
                    "--output_scores",
                    out_scores,
                    "--threshold",
                    "0.0",
                    "--device",
                    "cpu",
                ]
            )
            self.assertTrue(os.path.isfile(out_scores))
            with open(out_scores, "r", encoding="utf-8") as f:
                content = f.read().strip()
            parts = content.split()
            self.assertEqual(len(parts), 2)
            self.assertEqual(parts[0], "sample_demo")
            self.assertTrue(math.isfinite(float(parts[1])))


if __name__ == "__main__":
    unittest.main()
