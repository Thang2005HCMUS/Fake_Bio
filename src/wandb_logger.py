"""Bộ ghi log Weights & Biases (`wandb`) tùy chọn cho Huấn luyện, Đánh giá và Suy luận.

Thiết kế:
- **Lazy import**: Chỉ import `wandb` khi `enabled=True` và `mode != "disabled"`.
  Nhờ vậy CI/CD (`requirements-ci.txt`) hoàn toàn không cần cài `wandb`.
- Hỗ trợ inject `wandb_module` giả lập để kiểm thử đơn vị 100% offline trên CPU.
- Tự lọc bỏ các giá trị `NaN`/`Inf` trước khi đẩy lên W&B và luôn đóng phiên an toàn qua `finish()`.
"""

from dataclasses import dataclass
import math
import platform
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class WandbConfig:
    """Cấu hình phiên làm việc Weights & Biases."""

    enabled: bool = False
    project: str = "Nes2Net-CtrSVDD"
    entity: Optional[str] = None
    name: Optional[str] = None
    group: Optional[str] = None
    job_type: str = "train"
    tags: Tuple[str, ...] = ()
    mode: Literal["online", "offline", "disabled"] = "online"
    dir: Optional[str] = None
    log_every_n_steps: int = 10
    max_table_rows: int = 500

    @classmethod
    def from_pipeline_config(
        cls,
        cfg: Mapping[str, Any],
        default_job_type: str = "train",
    ) -> "WandbConfig":
        """Trích xuất `WandbConfig` từ mục `"wandb"` trong `config/*.json`."""
        wb = cfg.get("wandb", {}) or {}
        mode_raw = str(wb.get("mode", "online"))
        if mode_raw not in ("online", "offline", "disabled"):
            raise ValueError(
                f"wandb.mode không hợp lệ: {mode_raw!r}. Chọn từ ('online', 'offline', 'disabled')."
            )
        tags_raw = wb.get("tags", ()) or ()
        log_steps = int(wb.get("log_every_n_steps", 10))
        if log_steps < 1:
            raise ValueError(f"wandb.log_every_n_steps phải >= 1, nhận {log_steps}.")

        return cls(
            enabled=bool(wb.get("enabled", False)),
            project=str(wb.get("project", "Nes2Net-CtrSVDD")),
            entity=wb.get("entity") or None,
            name=wb.get("name") or None,
            group=wb.get("group") or None,
            job_type=str(wb.get("job_type", default_job_type)),
            tags=tuple(str(t) for t in tags_raw),
            mode=mode_raw,  # type: ignore[arg-type]
            dir=wb.get("dir") or None,
            log_every_n_steps=log_steps,
            max_table_rows=max(0, int(wb.get("max_table_rows", 500))),
        )


def collect_runtime_env_info(device: Optional[Any] = None) -> Dict[str, Any]:
    """Thu thập thông tin môi trường phần cứng / PyTorch để lưu kèm cấu hình setup trên W&B."""
    info: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if device is not None:
        info["device"] = str(device)
    if torch.cuda.is_available():
        try:
            info["cuda_device_count"] = int(torch.cuda.device_count())
            info["gpu_name"] = str(torch.cuda.get_device_name(0))
        except Exception:
            pass
    return info


def _sanitize_metrics(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """Lọc các số thực không hữu hạn (`NaN`/`Inf`) và chuẩn hóa kiểu NumPy scalar."""
    clean: Dict[str, Any] = {}
    for key, val in metrics.items():
        if val is None:
            continue
        if isinstance(val, (np.floating, float)):
            fval = float(val)
            if math.isfinite(fval):
                clean[key] = fval
        elif isinstance(val, (np.integer, int)) and not isinstance(val, bool):
            clean[key] = int(val)
        else:
            clean[key] = val
    return clean


class WandbLogger:
    """Wrapper quản lý vòng đời `wandb.init` -> `log` -> `summary` -> `finish`."""

    def __init__(
        self,
        config: Optional[WandbConfig] = None,
        wandb_module: Optional[Any] = None,
    ) -> None:
        self.config = config if config is not None else WandbConfig()
        self._wandb = wandb_module
        self.run: Optional[Any] = None

    @property
    def is_active(self) -> bool:
        return self.run is not None

    def _resolve_wandb(self) -> Any:
        if self._wandb is not None:
            return self._wandb
        try:
            import wandb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Đã bật ghi log Weights & Biases (`wandb.enabled=True` hoặc `--wandb`), "
                "nhưng môi trường hiện tại chưa cài `wandb`. Hãy chạy: `pip install wandb>=0.16.0`."
            ) from exc
        self._wandb = wandb
        return wandb

    def start(self, run_config: Optional[Mapping[str, Any]] = None) -> Optional[Any]:
        """Khởi tạo phiên `wandb.init(...)` nếu `enabled=True` và `mode != 'disabled'`."""
        if not self.config.enabled or self.config.mode == "disabled":
            return None
        if self.run is not None:
            return self.run

        wandb = self._resolve_wandb()
        init_kwargs: Dict[str, Any] = {
            "project": self.config.project,
            "entity": self.config.entity,
            "name": self.config.name,
            "group": self.config.group,
            "job_type": self.config.job_type,
            "tags": list(self.config.tags) if self.config.tags else None,
            "mode": self.config.mode,
            "dir": self.config.dir,
            "config": dict(run_config) if run_config is not None else None,
            "reinit": True,
        }
        self.run = wandb.init(**init_kwargs)
        self._define_default_metrics()
        return self.run

    def _define_default_metrics(self) -> None:
        """Tách riêng trục hoành biểu đồ theo `train/global_step` và theo `epoch` trên W&B."""
        if self.run is None or not hasattr(self.run, "define_metric"):
            return
        self.run.define_metric("train/global_step")
        self.run.define_metric("train/step_*", step_metric="train/global_step")
        self.run.define_metric("epoch")
        self.run.define_metric("train/lr", step_metric="epoch")
        self.run.define_metric("train/loss", step_metric="epoch")
        self.run.define_metric("train/eer", step_metric="epoch")
        self.run.define_metric("val/*", step_metric="epoch")

    def log(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
        """Ghi một dict chỉ số theo bước hoặc theo epoch lên W&B."""
        if self.run is None:
            return
        payload = _sanitize_metrics(metrics)
        if not payload:
            return
        if step is not None:
            self.run.log(payload, step=step)
        else:
            self.run.log(payload)

    def log_summary(self, summary_metrics: Mapping[str, Any]) -> None:
        """Cập nhật bảng `run.summary` cuối phiên chạy."""
        if self.run is None:
            return
        payload = _sanitize_metrics(summary_metrics)
        if not payload:
            return
        summary_obj = getattr(self.run, "summary", None)
        if summary_obj is not None:
            if hasattr(summary_obj, "update"):
                summary_obj.update(payload)
            else:
                for k, v in payload.items():
                    summary_obj[k] = v

    def log_inference_results(
        self,
        records: Sequence[Tuple[str, float]],
        elapsed_sec: Optional[float] = None,
        threshold: Optional[float] = None,
    ) -> None:
        """Ghi thống kê suy luận (điểm số, độ trễ trung bình và bảng mẫu dự đoán) lên W&B."""
        if self.run is None or not records:
            return

        scores = np.array([float(s) for _, s in records], dtype=np.float64)
        n_files = int(scores.size)
        metrics: Dict[str, Any] = {
            "infer/num_files": n_files,
            "infer/score_mean": float(np.mean(scores)),
            "infer/score_std": float(np.std(scores)),
            "infer/score_min": float(np.min(scores)),
            "infer/score_max": float(np.max(scores)),
        }
        if elapsed_sec is not None and elapsed_sec >= 0.0:
            metrics["infer/total_time_sec"] = float(elapsed_sec)
            metrics["infer/avg_latency_ms"] = float((elapsed_sec * 1000.0) / max(1, n_files))

        if threshold is not None:
            n_bona = int(np.sum(scores >= threshold))
            metrics["infer/threshold"] = float(threshold)
            metrics["infer/pred_bonafide_count"] = n_bona
            metrics["infer/pred_spoof_count"] = n_files - n_bona

        if self.config.max_table_rows > 0 and self._wandb is not None and hasattr(self._wandb, "Table"):
            capped = list(records)[: self.config.max_table_rows]
            if threshold is not None:
                columns = ["filename", "score", "verdict"]
                data = [
                    [fid, float(sc), "bonafide" if float(sc) >= threshold else "spoof"]
                    for fid, sc in capped
                ]
            else:
                columns = ["filename", "score"]
                data = [[fid, float(sc)] for fid, sc in capped]
            metrics["infer/predictions"] = self._wandb.Table(columns=columns, data=data)

        self.log(metrics)
        self.log_summary({k: v for k, v in metrics.items() if k != "infer/predictions"})

    def log_ctrsvdd_eval_report(self, report: Mapping[str, Any]) -> None:
        """Ghi báo cáo đánh giá CtrSVDD (`wo_acesinger`, `w_acesinger`, dataset & attack) lên W&B."""
        if self.run is None:
            return

        flat: Dict[str, Any] = {
            "eval/num_matched": report.get("num_matched"),
            "eval/num_missing": report.get("num_missing"),
        }
        for proto_key in ("wo_acesinger", "w_acesinger", "all"):
            stats = report.get(proto_key)
            if isinstance(stats, Mapping):
                flat[f"eval/{proto_key}_eer"] = stats.get("eer")
                flat[f"eval/{proto_key}_eer_pct"] = stats.get("eer_percent")
                flat[f"eval/{proto_key}_mindcf"] = stats.get("mindcf")
                flat[f"eval/{proto_key}_tar_at_far_1pct"] = stats.get("tar_at_far_1pct")
                flat[f"eval/{proto_key}_threshold"] = stats.get("eer_threshold")

        for ds_name, stats in (report.get("by_dataset") or {}).items():
            if isinstance(stats, Mapping):
                flat[f"eval/dataset_{ds_name}_eer_pct"] = stats.get("eer_percent")
                flat[f"eval/dataset_{ds_name}_mindcf"] = stats.get("mindcf")

        for atk_id, stats in (report.get("by_attack") or {}).items():
            if isinstance(stats, Mapping):
                flat[f"eval/attack_{atk_id}_eer_pct"] = stats.get("eer_percent")
                flat[f"eval/attack_{atk_id}_mindcf"] = stats.get("mindcf")

        self.log(flat)
        self.log_summary(flat)

    def finish(self) -> None:
        """Kết thúc phiên W&B an toàn."""
        if self.run is not None:
            try:
                self.run.finish()
            finally:
                self.run = None

    def __enter__(self) -> "WandbLogger":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        self.finish()
