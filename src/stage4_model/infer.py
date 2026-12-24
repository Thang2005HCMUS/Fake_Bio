"""Mô-đun suy luận & chấm điểm file âm thanh (HM5 – Stage 4).

Kế thừa quy trình suy luận từ mã nguồn gốc của tác giả:
- Nguồn gốc:
  * https://github.com/Liu-Tianchi/Nes2Net/blob/main/easy_inference_demo.py
  * https://github.com/Liu-Tianchi/Nes2Net/blob/main/eval.py
  (T. Liu et al., IEEE TIFS, 2025; Apache-2.0 License).

Cải tiến & chuẩn hóa cho Nhóm 2:
1. Quy ước suy luận dev/test: mặc định `test_mode="full"` (giữ toàn bộ độ dài
   âm thanh, `batch_size = 1`, không tăng cường dữ liệu), tùy chọn `"4s"` khi đối chiếu.
2. Nạp checkpoint minh bạch: tự tách tiền tố `module.` (DataParallel), ánh xạ tự động
   khóa back-end `Nested_Res2Net_TDNN.` <-> `backend.` và báo cáo rõ số khóa khớp/thiếu.
3. Xuất file điểm đúng định dạng cho HM4 (`evaluate.py`): mỗi dòng `<filename> <score>`,
   điểm càng cao càng giống giọng thật (`bona fide`), ghi đè sạch (tránh lỗi append
   gây trùng dòng như `eval.py` gốc) và từ chối mọi điểm `NaN`/`Inf`.
"""

import argparse
import json
import math
import os
import time
import wave
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.wandb_logger import WandbConfig, WandbLogger, collect_runtime_env_info
from .nes2net_backend import create_backend
from .nes2net_model import WavLMNes2Net, create_model
from .ssl_frontend import create_ssl_frontend

DEFAULT_AUDIO_EXTENSIONS = (".flac", ".wav")


def pad_audio_eval(x: np.ndarray, max_len: int = 64000) -> np.ndarray:
    """Cắt từ đầu hoặc lặp tuần hoàn sóng âm 1D về đúng `max_len` mẫu (mode `4s`)."""
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    x_len = arr.shape[0]
    if x_len == 0:
        raise ValueError("Tín hiệu âm thanh rỗng (0 mẫu), không thể pad hoặc suy luận.")
    if max_len < 1:
        raise ValueError(f"max_len phải >= 1, nhận {max_len}.")
    if x_len >= max_len:
        return arr[:max_len].copy()
    num_repeats = int(max_len // x_len) + 1
    return np.tile(arr, num_repeats)[:max_len].astype(np.float32, copy=False)


def _load_wav_stdlib(file_path: str, target_sr: int) -> np.ndarray:
    """Dự phòng đọc file PCM `.wav` bằng thư viện chuẩn `wave` (hữu ích khi test CI nhẹ)."""
    with wave.open(file_path, "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sample_rate != target_sr:
        raise RuntimeError(
            f"File '{file_path}' có tần số lấy mẫu {sample_rate} Hz != {target_sr} Hz. "
            "Cần cài `librosa` hoặc `scipy` để resample."
        )
    if sampwidth == 2:
        data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Không hỗ trợ sample width = {sampwidth} bytes cho '{file_path}'.")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data.astype(np.float32, copy=False)


def load_audio_waveform(file_path: str, target_sr: int = 16000) -> np.ndarray:
    """Đọc file âm thanh (`.flac`/`.wav`) về mảng 1D mono `float32` ở `target_sr` (16 kHz)."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Không tìm thấy file âm thanh: '{file_path}'.")

    # Ưu tiên librosa để khớp hoàn toàn bước nạp âm thanh trong easy_inference_demo.py & eval.py
    try:
        import librosa

        audio, _ = librosa.load(file_path, sr=target_sr, mono=True)
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    except ImportError:
        try:
            import soundfile as sf

            data, sr = sf.read(file_path, dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != target_sr:
                raise RuntimeError(
                    f"File '{file_path}' có sr={sr} Hz != {target_sr} Hz; "
                    "hãy cài `librosa` để resample tự động."
                )
            audio = np.asarray(data, dtype=np.float32).reshape(-1)
        except ImportError:
            if file_path.lower().endswith(".wav"):
                audio = _load_wav_stdlib(file_path, target_sr=target_sr)
            else:
                raise ImportError(
                    f"Cần cài `librosa` hoặc `soundfile` để đọc file '{file_path}'."
                )

    if audio.size == 0:
        raise ValueError(f"File âm thanh '{file_path}' không chứa dữ liệu (0 mẫu).")
    return audio


def _extract_state_dict(checkpoint_obj: Any) -> Mapping[str, Any]:
    """Tách `state_dict` từ đối tượng checkpoint lưu bằng `torch.save`."""
    if isinstance(checkpoint_obj, Mapping):
        for wrapper_key in ("model_state_dict", "state_dict", "model"):
            nested = checkpoint_obj.get(wrapper_key)
            if isinstance(nested, Mapping):
                return nested
        return checkpoint_obj
    raise TypeError(
        f"Định dạng checkpoint không hợp lệ: {type(checkpoint_obj).__name__} (cần dict/Mapping)."
    )


def map_author_state_dict_keys(
    raw_state_dict: Mapping[str, Any],
    target_keys: Iterable[str],
) -> Dict[str, Any]:
    """Ánh xạ khóa checkpoint tác giả (`Liu-Tianchi/Nes2Net`) sang khóa mô hình hiện tại.

    Hỗ trợ:
    - Bỏ tiền tố `module.` sinh ra từ `torch.nn.DataParallel`.
    - Quy đổi hai chiều giữa `Nested_Res2Net_TDNN.` (mã gốc) và `backend.` (khung Nhóm 2).
    - Giữ nguyên tiền tố `ssl_model.` (khớp tên thuộc tính của `WavLMSSLFrontend`).
    """
    target_set = set(target_keys)
    mapped: Dict[str, Any] = {}

    for raw_key, value in raw_state_dict.items():
        key = raw_key[len("module.") :] if raw_key.startswith("module.") else raw_key

        if key in target_set:
            mapped[key] = value
            continue

        if key.startswith("Nested_Res2Net_TDNN."):
            alt_key = "backend." + key[len("Nested_Res2Net_TDNN.") :]
            if alt_key in target_set:
                mapped[alt_key] = value
                continue

        if key.startswith("backend."):
            alt_key = "Nested_Res2Net_TDNN." + key[len("backend.") :]
            if alt_key in target_set:
                mapped[alt_key] = value
                continue

        mapped[key] = value

    return mapped


def load_checkpoint_into_model(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
    strict: bool = False,
) -> Dict[str, List[str]]:
    """Nạp checkpoint `.pt` vào `model`, kiểm tra shape từng khóa và trả về báo cáo chi tiết."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Không tìm thấy file checkpoint: '{checkpoint_path}'.")

    try:
        checkpoint_obj = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        checkpoint_obj = torch.load(checkpoint_path, map_location=device, weights_only=False)

    raw_state_dict = _extract_state_dict(checkpoint_obj)
    model_state_dict = model.state_dict()
    mapped_state_dict = map_author_state_dict_keys(raw_state_dict, model_state_dict.keys())

    matched: List[str] = []
    unexpected: List[str] = []
    shape_mismatch: List[str] = []
    filtered_state: Dict[str, torch.Tensor] = {}

    for key, value in mapped_state_dict.items():
        if key not in model_state_dict:
            unexpected.append(key)
            continue
        if isinstance(value, torch.Tensor) and tuple(value.shape) != tuple(model_state_dict[key].shape):
            shape_mismatch.append(
                f"{key}: ckpt={tuple(value.shape)} vs model={tuple(model_state_dict[key].shape)}"
            )
            continue
        filtered_state[key] = value
        matched.append(key)

    missing = [k for k in model_state_dict.keys() if k not in filtered_state]

    if not matched:
        raise RuntimeError(
            f"Không khớp bất kỳ khóa tham số nào giữa checkpoint '{checkpoint_path}' và mô hình hiện tại."
        )
    if strict and (missing or unexpected or shape_mismatch):
        raise RuntimeError(
            f"Nạp checkpoint thất bại ở chế độ strict: missing={len(missing)}, "
            f"unexpected={len(unexpected)}, shape_mismatch={len(shape_mismatch)}."
        )

    model_state_dict.update(filtered_state)
    model.load_state_dict(model_state_dict)

    return {
        "matched": matched,
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": shape_mismatch,
    }


def score_waveform(
    model: nn.Module,
    audio: np.ndarray,
    device: torch.device,
    test_mode: str = "full",
    max_len: int = 64000,
) -> float:
    """Chấm điểm một sóng âm 1D ở chế độ `eval`, `batch_size = 1`, không tăng cường dữ liệu."""
    if test_mode not in ("full", "4s"):
        raise ValueError(f"test_mode phải là 'full' hoặc '4s', nhận {test_mode!r}.")

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Sóng âm đầu vào rỗng (0 mẫu).")
    if test_mode == "4s":
        arr = pad_audio_eval(arr, max_len=max_len)

    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(arr, dtype=torch.float32, device=device).unsqueeze(0)  # (1, L)
        pred = model(x)
        if not isinstance(pred, torch.Tensor):
            raise TypeError(f"Mô hình phải trả về torch.Tensor, nhận {type(pred).__name__}.")
        score = float(pred.reshape(-1)[0].item())

    if not math.isfinite(score):
        raise ValueError(f"Điểm suy luận không hữu hạn (NaN/Inf): {score!r}.")
    return score


def score_audio_file(
    model: nn.Module,
    file_path: str,
    device: torch.device,
    target_sr: int = 16000,
    test_mode: str = "full",
    max_len: int = 64000,
) -> Tuple[str, float]:
    """Đọc 1 file âm thanh và trả về `(filename_stem, score)`."""
    audio = load_audio_waveform(file_path, target_sr=target_sr)
    score = score_waveform(
        model=model,
        audio=audio,
        device=device,
        test_mode=test_mode,
        max_len=max_len,
    )
    file_id = os.path.splitext(os.path.basename(file_path))[0]
    return file_id, score


def parse_ctrsvdd_protocol_filenames(protocol_path: str) -> List[str]:
    """Đọc danh sách tên file (cột thứ 3) từ file nhãn CtrSVDD (`dev.txt` / `test.txt`)."""
    if not os.path.isfile(protocol_path):
        raise FileNotFoundError(f"Không tìm thấy file protocol: '{protocol_path}'.")

    filenames: List[str] = []
    seen = set()
    with open(protocol_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                raise ValueError(
                    f"Dòng {line_no} trong protocol '{protocol_path}' không đủ cột: {raw_line!r}"
                )
            stem = os.path.splitext(parts[2])[0]
            if stem not in seen:
                seen.add(stem)
                filenames.append(stem)
    return filenames


def collect_audio_files(
    file_to_test: Optional[str] = None,
    audio_dir: Optional[str] = None,
    protocol_file: Optional[str] = None,
    audio_exts: Tuple[str, ...] = DEFAULT_AUDIO_EXTENSIONS,
) -> List[str]:
    """Thu thập danh sách file âm thanh cần chấm điểm theo thứ tự xác định."""
    if file_to_test is not None:
        if not os.path.isfile(file_to_test):
            raise FileNotFoundError(f"Không tìm thấy file kiểm thử: '{file_to_test}'.")
        return [file_to_test]

    if audio_dir is None:
        raise ValueError("Phải cung cấp ít nhất một trong hai tham số: file_to_test hoặc audio_dir.")
    if not os.path.isdir(audio_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục âm thanh: '{audio_dir}'.")

    normalized_exts = tuple(ext.lower() for ext in audio_exts)
    index_by_stem: Dict[str, str] = {}
    all_files: List[str] = []

    for name in sorted(os.listdir(audio_dir)):
        full_path = os.path.join(audio_dir, name)
        if not os.path.isfile(full_path):
            continue
        if name.lower().endswith(normalized_exts):
            all_files.append(full_path)
            stem = os.path.splitext(name)[0]
            if stem not in index_by_stem:
                index_by_stem[stem] = full_path

    if protocol_file is None:
        if not all_files:
            raise ValueError(
                f"Không tìm thấy file âm thanh ({normalized_exts}) trong '{audio_dir}'."
            )
        return all_files

    requested_stems = parse_ctrsvdd_protocol_filenames(protocol_file)
    resolved: List[str] = []
    missing: List[str] = []
    for stem in requested_stems:
        if stem in index_by_stem:
            resolved.append(index_by_stem[stem])
        else:
            missing.append(stem)

    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"Thiếu {len(missing)} file âm thanh trong '{audio_dir}' theo protocol '{protocol_file}' "
            f"(ví dụ: {preview})."
        )
    return resolved


def write_score_file(
    records: Sequence[Tuple[str, float]],
    output_path: str,
    overwrite: bool = True,
) -> str:
    """Ghi file điểm chuẩn cho HM4: mỗi dòng `<filename> <score>`, không trùng lặp, không NaN/Inf."""
    if not overwrite and os.path.exists(output_path):
        raise FileExistsError(f"File điểm đã tồn tại và overwrite=False: '{output_path}'.")

    seen = set()
    lines: List[str] = []
    for file_id, score in records:
        clean_id = os.path.splitext(str(file_id).strip())[0]
        if not clean_id or any(ch.isspace() for ch in clean_id):
            raise ValueError(f"Tên file trong file điểm không hợp lệ: {file_id!r}.")
        if clean_id in seen:
            raise ValueError(f"Phát hiện tên file bị trùng khi ghi file điểm: '{clean_id}'.")
        score_val = float(score)
        if not math.isfinite(score_val):
            raise ValueError(f"Điểm cho '{clean_id}' không hữu hạn (NaN/Inf): {score!r}.")
        seen.add(clean_id)
        lines.append(f"{clean_id} {score_val}\n")

    parent_dir = os.path.dirname(os.path.abspath(output_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return output_path


def run_batch_inference(
    model: nn.Module,
    audio_paths: Sequence[str],
    device: torch.device,
    output_scores: Optional[str] = None,
    target_sr: int = 16000,
    test_mode: str = "full",
    max_len: int = 64000,
    overwrite: bool = True,
    wandb_logger: Optional[WandbLogger] = None,
    threshold: Optional[float] = None,
) -> List[Tuple[str, float]]:
    """Chấm điểm danh sách file âm thanh (`batch_size = 1`), xuất file điểm cho HM4 và ghi log W&B nếu bật."""
    model.to(device)
    model.eval()

    t0 = time.perf_counter()
    results: List[Tuple[str, float]] = []
    for path in audio_paths:
        file_id, score = score_audio_file(
            model=model,
            file_path=path,
            device=device,
            target_sr=target_sr,
            test_mode=test_mode,
            max_len=max_len,
        )
        results.append((file_id, score))
    elapsed = time.perf_counter() - t0

    if output_scores is not None:
        write_score_file(results, output_path=output_scores, overwrite=overwrite)
    if wandb_logger is not None and wandb_logger.is_active:
        wandb_logger.log_inference_results(results, elapsed_sec=elapsed, threshold=threshold)
    return results


def build_model_from_config(cfg: Mapping[str, Any]) -> WavLMNes2Net:
    """Khởi tạo mô hình End-to-End (`SSLFrontend` + `NestedRes2NetTDNN`) từ cấu hình JSON."""
    model_cfg = cfg["model"]
    ssl_frontend = create_ssl_frontend(
        kind=model_cfg["ssl_frontend"]["kind"],
        **model_cfg["ssl_frontend"].get("params", {}),
    )
    backend = create_backend(
        kind=model_cfg["backend"]["kind"],
        **model_cfg["backend"].get("params", {}),
    )
    wrapper_cfg = model_cfg.get("wrapper", {"kind": "default", "params": {}})
    return create_model(
        kind=wrapper_cfg["kind"],
        ssl_model=ssl_frontend,
        backend=backend,
        **wrapper_cfg.get("params", {}),
    )


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Suy luận và chấm điểm âm thanh chống giả mạo giọng hát (HM5 - Stage 4)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.json",
        help="Đường dẫn file cấu hình JSON cho mô hình (mặc định: config/default.json).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Đường dẫn checkpoint `.pt` cần nạp vào mô hình (tùy chọn).",
    )
    parser.add_argument(
        "--strict_checkpoint",
        action="store_true",
        help="Báo lỗi nếu checkpoint thiếu hoặc thừa bất kỳ khóa tham số nào.",
    )
    parser.add_argument(
        "--file_to_test",
        type=str,
        default=None,
        help="Đường dẫn một file âm thanh (`.flac`/`.wav`) để chấm điểm nhanh.",
    )
    parser.add_argument(
        "--audio_dir",
        type=str,
        default=None,
        help="Thư mục chứa nhiều file âm thanh để chấm điểm hàng loạt.",
    )
    parser.add_argument(
        "--protocol_file",
        type=str,
        default=None,
        help="File nhãn CtrSVDD (`dev.txt`/`test.txt`) để lọc đúng danh sách file trong --audio_dir.",
    )
    parser.add_argument(
        "--output_scores",
        type=str,
        default=None,
        help="Đường dẫn file xuất điểm `<filename> <score>` tương thích đầu vào HM4.",
    )
    parser.add_argument(
        "--test_mode",
        type=str,
        default="full",
        choices=["full", "4s"],
        help="Chế độ độ dài đầu vào: `full` (mặc định, giữ toàn bộ độ dài) hoặc `4s` (64.000 mẫu).",
    )
    parser.add_argument(
        "--target_sr",
        type=int,
        default=16000,
        help="Tần số lấy mẫu mục tiêu (mặc định: 16000 Hz).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Ngưỡng quyết định (chọn trên tập dev) để in nhãn dự đoán bona fide / spoof.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị chạy (`auto`, `cpu`, `cuda`).",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Bật ghi log kết quả suy luận lên Weights & Biases.",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="Ghi đè tên project trên Weights & Biases.",
    )
    parser.add_argument(
        "--wandb_name",
        type=str,
        default=None,
        help="Ghi đè tên run trên Weights & Biases.",
    )
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default=None,
        choices=["online", "offline", "disabled"],
        help="Chế độ chạy Weights & Biases (`online`, `offline`, `disabled`).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_argparser()
    args = parser.parse_args(argv)

    if args.file_to_test is None and args.audio_dir is None:
        parser.error("Phải truyền --file_to_test hoặc --audio_dir.")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    wb_cfg = WandbConfig.from_pipeline_config(cfg, default_job_type="infer")
    if args.wandb:
        wb_cfg.enabled = True
    if args.wandb_project is not None:
        wb_cfg.project = args.wandb_project
    if args.wandb_name is not None:
        wb_cfg.name = args.wandb_name
    if args.wandb_mode is not None:
        wb_cfg.mode = args.wandb_mode

    device = resolve_device(args.device)
    model = build_model_from_config(cfg).to(device)

    with WandbLogger(config=wb_cfg) as wb_logger:
        infer_setup_cfg: Dict[str, Any] = dict(cfg)
        infer_setup_cfg["cli_args"] = {
            "config_path": args.config,
            "checkpoint": args.checkpoint,
            "strict_checkpoint": args.strict_checkpoint,
            "file_to_test": args.file_to_test,
            "audio_dir": args.audio_dir,
            "protocol_file": args.protocol_file,
            "output_scores": args.output_scores,
            "test_mode": args.test_mode,
            "target_sr": args.target_sr,
            "threshold": args.threshold,
        }
        infer_setup_cfg["runtime"] = collect_runtime_env_info(device)
        if hasattr(model, "count_parameters"):
            infer_setup_cfg["parameters"] = model.count_parameters(trainable_only=False)
        wb_logger.start(run_config=infer_setup_cfg)

        if args.checkpoint is not None:
            report = load_checkpoint_into_model(
                model=model,
                checkpoint_path=args.checkpoint,
                device=device,
                strict=args.strict_checkpoint,
            )
            print(
                f"[Checkpoint] matched={len(report['matched'])}, "
                f"missing={len(report['missing'])}, "
                f"unexpected={len(report['unexpected'])}, "
                f"shape_mismatch={len(report['shape_mismatch'])}"
            )
            wb_logger.log_summary(
                {
                    "checkpoint/matched_keys": len(report["matched"]),
                    "checkpoint/missing_keys": len(report["missing"]),
                }
            )

        audio_paths = collect_audio_files(
            file_to_test=args.file_to_test,
            audio_dir=args.audio_dir,
            protocol_file=args.protocol_file,
        )
        results = run_batch_inference(
            model=model,
            audio_paths=audio_paths,
            device=device,
            output_scores=args.output_scores,
            target_sr=args.target_sr,
            test_mode=args.test_mode,
            wandb_logger=wb_logger,
            threshold=args.threshold,
        )

        for file_id, score in results:
            if args.threshold is not None:
                verdict = "bona fide" if score >= args.threshold else "spoof"
                print(f"{file_id} {score:.6f} -> {verdict} (threshold={args.threshold:.6f})")
            else:
                print(f"{file_id} {score:.6f}")

        if args.output_scores is not None:
            print(f"Đã xuất {len(results)} dòng điểm tới: {args.output_scores}")


if __name__ == "__main__":
    main()
