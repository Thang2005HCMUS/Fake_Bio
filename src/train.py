"""Vòng lặp huấn luyện & kiểm định mô hình Nes2Net (HM2 – Huấn luyện).

Tham chiếu chiến lược huấn luyện gốc của bài báo trên CtrSVDD:
- `train.py` & `utils.py` từ `https://github.com/Liu-Tianchi/Nes2Net`
  (T. Liu et al., IEEE TIFS, 2025; Apache-2.0 License):
  * Optimizer: `AdamW(lr=1e-6, weight_decay=1e-4, betas=(0.9, 0.999))`
  * Scheduler: `CosineAnnealingLR(T_max=5, eta_min=1e-9)` (chu kỳ 2 * T_max = 10 epochs)
  * Loss: `BinaryFocalLoss(gamma=2.0, alpha=0.25)` trên nhãn làm mượt `0.05 / 0.95`
  * Lịch validation (`check_condition`): kiểm định tại epoch 1 và cụm 3 epoch quanh đáy
    learning rate `(m-1, m, m+1)` sau chu kỳ đầu (ví dụ `T_max=5` -> `1, 14, 15, 16, 24, 25, 26, ..., 74, 75`).
  * Lưu checkpoint resume cuối mỗi epoch (`newest_checkpoint_for_resume.pth`) và lưu
    `best_model.pt` + `model_{epoch}_EER_{val_eer:.6f}.pt` theo EER trên tập dev.
"""

from dataclasses import asdict, dataclass
import datetime
import json
import math
import os
import random
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader, Dataset

from src.data.dataset import CtrSVDDDataset
from src.pipeline import DefaultNes2NetPipeline, Nes2NetPipeline
from src.stage3_batching import BatchCollator
from src.wandb_logger import WandbLogger, collect_runtime_env_info


def set_seed(seed: int) -> None:
    """Cố định seed cho `random`, `numpy`, `torch` và `cudnn` để tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Khởi tạo seed tất định cho từng worker của PyTorch DataLoader."""
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def should_validate_epoch(
    epoch: int,
    t_max: int = 5,
    total_epochs: Optional[int] = None,
    schedule: Literal["cosine_min", "every_epoch"] = "cosine_min",
) -> bool:
    """Xác định epoch cần chạy validation trên tập dev.

    - `"every_epoch"`: chạy validation ở mọi epoch.
    - `"cosine_min"`: khớp hàm `check_condition(i, m)` trong `train.py` gốc (epoch 1 và
      3 epoch quanh điểm cực tiểu learning rate của CosineAnnealingLR), đồng thời luôn
      validate ở epoch cuối cùng `total_epochs` để các bài chạy ngắn vẫn xuất `best_model.pt`.
    """
    if epoch < 1:
        raise ValueError(f"epoch phải >= 1, nhận {epoch}.")
    if t_max < 1:
        raise ValueError(f"t_max phải >= 1, nhận {t_max}.")

    if schedule == "every_epoch":
        return True
    if schedule != "cosine_min":
        raise ValueError(
            f"validate_schedule không hợp lệ: {schedule!r}. Chọn 'cosine_min' hoặc 'every_epoch'."
        )

    if total_epochs is not None and epoch == total_epochs:
        return True
    return epoch == 1 or (
        epoch > 2 * t_max + 1 and (epoch - t_max) % (2 * t_max) in (2 * t_max - 1, 0, 1)
    )


def resolve_device(device_spec: str = "auto") -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


@dataclass
class TrainConfig:
    """Cấu hình đầy đủ cho bộ huấn luyện `Nes2NetTrainer`."""

    epochs: int = 75
    lr: float = 1e-6
    min_lr: float = 1e-9
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    t_max: int = 5
    seed: int = 42
    ssl_freeze_epoch: int = -1
    train_batch_size: int = 34
    eval_batch_size: int = 1
    num_workers: int = 0
    log_dir: str = "logs"
    run_name: Optional[str] = None
    resume_checkpoint_path: Optional[str] = None
    validate_schedule: Literal["cosine_min", "every_epoch"] = "cosine_min"
    max_steps_per_epoch: Optional[int] = None
    max_grad_norm: Optional[float] = None
    device: str = "auto"
    train_partition: str = "train"
    dev_partition: str = "dev"
    protocol: Literal["all", "wo_acesinger", "w_acesinger"] = "all"
    strict_missing: bool = True

    @classmethod
    def from_pipeline_config(cls, cfg: Mapping[str, Any]) -> "TrainConfig":
        """Trích xuất `TrainConfig` từ dict cấu hình tổng `config/*.json`."""
        train_sec = cfg.get("train", {})
        batch_sec = cfg.get("batching", {})
        data_sec = cfg.get("dataset", {})

        raw_resume = train_sec.get("resume_checkpoint_path")
        if raw_resume in ("", "unavailable", None):
            resume_path = None
        else:
            resume_path = str(raw_resume)

        betas_raw = train_sec.get("betas", [0.9, 0.999])
        betas = (float(betas_raw[0]), float(betas_raw[1]))

        return cls(
            epochs=int(train_sec.get("epochs", 75)),
            lr=float(train_sec.get("lr", 1e-6)),
            min_lr=float(train_sec.get("min_lr", 1e-9)),
            weight_decay=float(train_sec.get("weight_decay", 1e-4)),
            betas=betas,
            t_max=int(train_sec.get("T_max", train_sec.get("t_max", 5))),
            seed=int(train_sec.get("seed", 42)),
            ssl_freeze_epoch=int(
                train_sec.get("ssl_freeze_epoch", train_sec.get("SSL_freeze_epoch", -1))
            ),
            train_batch_size=int(batch_sec.get("train_batch_size", 34)),
            eval_batch_size=int(batch_sec.get("eval_batch_size", 1)),
            num_workers=int(batch_sec.get("num_workers", 0)),
            log_dir=str(train_sec.get("log_dir", "logs")),
            run_name=train_sec.get("run_name"),
            resume_checkpoint_path=resume_path,
            validate_schedule=train_sec.get("validate_schedule", "cosine_min"),
            max_steps_per_epoch=(
                int(train_sec["max_steps_per_epoch"])
                if train_sec.get("max_steps_per_epoch") is not None
                else None
            ),
            max_grad_norm=(
                float(train_sec["max_grad_norm"])
                if train_sec.get("max_grad_norm") is not None
                else None
            ),
            device=str(train_sec.get("device", "auto")),
            train_partition=str(data_sec.get("train_partition", "train")),
            dev_partition=str(data_sec.get("dev_partition", "dev")),
            protocol=data_sec.get("protocol", "all"),
            strict_missing=bool(data_sec.get("strict_missing", True)),
        )


def make_dataloader_collate_fn(
    collator: BatchCollator,
) -> Callable[[Sequence[Tuple[torch.Tensor, int, str]]], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]]:
    """Bọc `Stage 3 BatchCollator` thành `collate_fn` cho `DataLoader` của `CtrSVDDDataset`."""

    def _collate(
        batch: Sequence[Tuple[torch.Tensor, int, str]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
        samples = [(item[0], int(item[1])) for item in batch]
        filenames = [str(item[2]) for item in batch]
        x_batch, label_batch, soft_label = collator.collate(samples)
        return x_batch, label_batch, soft_label, filenames

    return _collate


class Nes2NetTrainer:
    """Bộ điều phối huấn luyện, kiểm định định kỳ, lưu/khôi phục checkpoint cho `Nes2NetPipeline`."""

    def __init__(
        self,
        pipeline: Nes2NetPipeline,
        config: Optional[TrainConfig] = None,
        wandb_logger: Optional[WandbLogger] = None,
        pipeline_config: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(pipeline, DefaultNes2NetPipeline):
            raise TypeError(
                "Nes2NetTrainer yêu cầu pipeline có đầy đủ thành phần Stage 1..6 (DefaultNes2NetPipeline)."
            )
        self.pipeline = pipeline
        self.config = config if config is not None else TrainConfig()
        self.wandb_logger = wandb_logger
        self.pipeline_config = dict(pipeline_config) if pipeline_config is not None else {}
        self._global_step = 0
        if self.config.epochs < 1:
            raise ValueError(f"epochs phải >= 1, nhận {self.config.epochs}.")
        if self.config.lr <= 0.0:
            raise ValueError(f"lr phải > 0, nhận {self.config.lr}.")

        self.device = resolve_device(self.config.device)

    def build_dataloaders(
        self,
        base_dir: Optional[str] = None,
        train_dataset: Optional[Dataset] = None,
        dev_dataset: Optional[Dataset] = None,
    ) -> Tuple[DataLoader, Optional[DataLoader]]:
        """Tạo `train_loader` (`batch_size=34`) và `dev_loader` (`batch_size=1`) từ `CtrSVDDDataset`."""
        if train_dataset is None:
            if not base_dir:
                raise ValueError("Cần cung cấp `base_dir` hoặc `train_dataset` để huấn luyện.")
            train_dataset = CtrSVDDDataset(
                base_dir=base_dir,
                partition=self.config.train_partition,  # type: ignore[arg-type]
                reader=self.pipeline.reader,
                preprocessor=self.pipeline.preprocessor,
                mode=self.pipeline.train_mode,
                protocol=self.config.protocol,
                strict_missing=self.config.strict_missing,
            )

        if dev_dataset is None and base_dir:
            dev_txt = os.path.join(base_dir, f"{self.config.dev_partition}.txt")
            if os.path.isfile(dev_txt):
                dev_dataset = CtrSVDDDataset(
                    base_dir=base_dir,
                    partition=self.config.dev_partition,  # type: ignore[arg-type]
                    reader=self.pipeline.reader,
                    preprocessor=self.pipeline.preprocessor,
                    mode=self.pipeline.eval_mode,
                    protocol=self.config.protocol,
                    strict_missing=self.config.strict_missing,
                )

        collate_fn = make_dataloader_collate_fn(self.pipeline.collator)
        gen = torch.Generator()
        gen.manual_seed(self.config.seed)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.train_batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            worker_init_fn=seed_worker,
            generator=gen,
            collate_fn=collate_fn,
        )

        dev_loader: Optional[DataLoader] = None
        if dev_dataset is not None:
            dev_loader = DataLoader(
                dev_dataset,
                batch_size=self.config.eval_batch_size,
                shuffle=False,
                num_workers=self.config.num_workers,
                worker_init_fn=seed_worker,
                collate_fn=collate_fn,
            )

        return train_loader, dev_loader

    def train_one_epoch(
        self,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        epoch: int,
    ) -> Dict[str, float]:
        """Chạy 1 epoch huấn luyện qua `train_loader`."""
        self.pipeline.model.train()
        ssl_freeze = epoch <= self.config.ssl_freeze_epoch

        total_loss = 0.0
        n_steps = 0
        pos_chunks: List[np.ndarray] = []
        neg_chunks: List[np.ndarray] = []

        for step_idx, batch in enumerate(train_loader):
            if (
                self.config.max_steps_per_epoch is not None
                and step_idx >= self.config.max_steps_per_epoch
            ):
                break

            x_batch, label_batch, soft_label, _ = batch
            x_batch = x_batch.to(self.device)
            label_batch = label_batch.to(self.device)
            soft_label = soft_label.to(self.device)

            optimizer.zero_grad(set_to_none=True)
            pred, loss = self.pipeline.forward_train_batch(
                x_batch, soft_label, ssl_freeze=ssl_freeze
            )
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(
                    f"Loss không hữu hạn (NaN/Inf) tại epoch {epoch}, step {step_idx}: {loss_val!r}"
                )

            loss.backward()
            if self.config.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.pipeline.model.parameters(), self.config.max_grad_norm
                )
            optimizer.step()

            scores_np = pred.detach().cpu().numpy().reshape(-1)
            labels_np = label_batch.detach().cpu().numpy().reshape(-1)
            if np.any(labels_np == 1):
                pos_chunks.append(scores_np[labels_np == 1])
            if np.any(labels_np == 0):
                neg_chunks.append(scores_np[labels_np == 0])

            total_loss += loss_val
            n_steps += 1
            self._global_step += 1

            log_interval = (
                self.wandb_logger.config.log_every_n_steps
                if self.wandb_logger is not None
                else 50
            )
            should_log_step = (
                step_idx == 0 or self._global_step % log_interval == 0
            )
            if should_log_step:
                avg_loss = total_loss / n_steps
                total_batches = (
                    self.config.max_steps_per_epoch
                    if self.config.max_steps_per_epoch is not None
                    else len(train_loader)
                )
                print(
                    f"[Epoch {epoch}/{self.config.epochs}] "
                    f"step {step_idx + 1}/{total_batches} "
                    f"(global_step={self._global_step}) "
                    f"loss={loss_val:.6f} avg_loss={avg_loss:.6f}",
                    flush=True,
                )
                if self.wandb_logger is not None and self.wandb_logger.is_active:
                    self.wandb_logger.log(
                        {
                            "train/step_loss": loss_val,
                            "train/step_avg_loss": avg_loss,
                            "train/global_step": self._global_step,
                        }
                    )

        if n_steps == 0:
            raise ValueError("train_loader không sinh ra bất kỳ batch nào (0 steps).")

        train_eer = float("nan")
        if pos_chunks and neg_chunks:
            pos_all = np.concatenate(pos_chunks)
            neg_all = np.concatenate(neg_chunks)
            train_eer = float(self.pipeline.metrics.compute_eer(pos_all, neg_all))

        return {
            "train_loss": total_loss / n_steps,
            "train_eer": train_eer,
            "steps": float(n_steps),
        }

    def validate(self, dev_loader: DataLoader) -> Dict[str, float]:
        """Đánh giá mô hình trên `dev_loader` (`batch_size=1`, `mode='full'`, `torch.no_grad()`)."""
        self.pipeline.model.eval()

        total_loss = 0.0
        n_steps = 0
        pos_chunks: List[np.ndarray] = []
        neg_chunks: List[np.ndarray] = []

        with torch.no_grad():
            for step_idx, batch in enumerate(dev_loader):
                if (
                    self.config.max_steps_per_epoch is not None
                    and step_idx >= self.config.max_steps_per_epoch
                ):
                    break

                x_batch, label_batch, soft_label, _ = batch
                x_batch = x_batch.to(self.device)
                label_batch = label_batch.to(self.device)
                soft_label = soft_label.to(self.device)

                pred = self.pipeline.model(x_batch)
                loss = self.pipeline.criterion(pred, soft_label)

                scores_np = pred.detach().cpu().numpy().reshape(-1)
                labels_np = label_batch.detach().cpu().numpy().reshape(-1)
                if np.any(labels_np == 1):
                    pos_chunks.append(scores_np[labels_np == 1])
                if np.any(labels_np == 0):
                    neg_chunks.append(scores_np[labels_np == 0])

                total_loss += float(loss.item())
                n_steps += 1

        if n_steps == 0:
            raise ValueError("dev_loader không sinh ra bất kỳ batch nào (0 steps).")

        val_eer = float("nan")
        val_mindcf = float("nan")
        if pos_chunks and neg_chunks:
            pos_all = np.concatenate(pos_chunks)
            neg_all = np.concatenate(neg_chunks)
            val_eer, val_mindcf = self.pipeline.metrics.evaluate(pos_all, neg_all)

        return {
            "val_loss": total_loss / n_steps,
            "val_eer": float(val_eer),
            "val_mindcf": float(val_mindcf),
            "val_steps": float(n_steps),
        }

    def fit(
        self,
        base_dir: Optional[str] = None,
        train_dataset: Optional[Dataset] = None,
        dev_dataset: Optional[Dataset] = None,
    ) -> Dict[str, Any]:
        """Chạy toàn bộ vòng lặp huấn luyện từ `start_epoch` đến `config.epochs`."""
        set_seed(self.config.seed)
        self.pipeline.model.to(self.device)
        self.pipeline.criterion.to(self.device)

        train_loader, dev_loader = self.build_dataloaders(
            base_dir=base_dir,
            train_dataset=train_dataset,
            dev_dataset=dev_dataset,
        )

        optimizer = optim.AdamW(
            self.pipeline.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
            betas=self.config.betas,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.t_max,
            eta_min=self.config.min_lr,
        )

        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_folder = self.config.run_name or f"run_{timestamp}"
        run_dir = os.path.join(self.config.log_dir, run_folder)
        checkpoint_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        with open(os.path.join(run_dir, "train_config.json"), "w", encoding="utf-8") as f:
            json.dump(asdict(self.config), f, indent=2, ensure_ascii=False)

        if self.wandb_logger is not None:
            wb_cfg_payload: Dict[str, Any] = dict(self.pipeline_config)
            wb_cfg_payload["train_resolved"] = asdict(self.config)
            wb_cfg_payload["base_dir"] = base_dir
            wb_cfg_payload["run_dir"] = run_dir
            wb_cfg_payload["runtime"] = collect_runtime_env_info(self.device)
            if hasattr(self.pipeline.model, "count_parameters"):
                wb_cfg_payload["parameters"] = self.pipeline.model.count_parameters(
                    trainable_only=False
                )
            self.wandb_logger.start(run_config=wb_cfg_payload)
            if "parameters" in wb_cfg_payload:
                self.wandb_logger.log_summary(
                    {
                        "model/total_params": wb_cfg_payload["parameters"]["total"],
                        "model/ssl_params": wb_cfg_payload["parameters"]["ssl"],
                        "model/backend_params": wb_cfg_payload["parameters"]["backend"],
                    }
                )

        best_val_eer = 1.0
        best_epoch: Optional[int] = None
        best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
        resume_ckpt_out = os.path.join(checkpoint_dir, "newest_checkpoint_for_resume.pth")
        start_epoch = 1

        if self.config.resume_checkpoint_path:
            if os.path.isfile(self.config.resume_checkpoint_path):
                try:
                    ckpt = torch.load(
                        self.config.resume_checkpoint_path,
                        map_location=self.device,
                        weights_only=True,
                    )
                except Exception:
                    ckpt = torch.load(
                        self.config.resume_checkpoint_path,
                        map_location=self.device,
                        weights_only=False,
                    )
                self.pipeline.model.load_state_dict(ckpt["model_state_dict"])
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                best_val_eer = float(ckpt.get("best_val_eer", best_val_eer))
                best_epoch = ckpt.get("best_epoch")
                start_epoch = int(ckpt["epoch"]) + 1
                print(f"[Resume] Tiếp tục huấn luyện từ epoch {start_epoch} (best_val_eer={best_val_eer:.6f}).")
            else:
                print(
                    f"[Resume] Không tìm thấy '{self.config.resume_checkpoint_path}', huấn luyện từ đầu."
                )

        history: List[Dict[str, Any]] = []

        try:
            for epoch in range(start_epoch, self.config.epochs + 1):
                train_stats = self.train_one_epoch(train_loader, optimizer, epoch=epoch)
                scheduler.step()
                current_lr = float(scheduler.get_last_lr()[0])

                epoch_record: Dict[str, Any] = {
                    "epoch": epoch,
                    "lr": current_lr,
                    "train_loss": train_stats["train_loss"],
                    "train_eer": train_stats["train_eer"],
                }

                if dev_loader is not None and should_validate_epoch(
                    epoch=epoch,
                    t_max=self.config.t_max,
                    total_epochs=self.config.epochs,
                    schedule=self.config.validate_schedule,
                ):
                    val_stats = self.validate(dev_loader)
                    epoch_record.update(val_stats)
                    val_eer = val_stats["val_eer"]

                    epoch_ckpt_name = (
                        f"model_{epoch}_EER_{val_eer:.6f}.pt"
                        if math.isfinite(val_eer)
                        else f"model_{epoch}.pt"
                    )
                    torch.save(
                        self.pipeline.model.state_dict(),
                        os.path.join(checkpoint_dir, epoch_ckpt_name),
                    )

                    if math.isfinite(val_eer) and val_eer <= best_val_eer:
                        best_val_eer = val_eer
                        best_epoch = epoch
                        torch.save(self.pipeline.model.state_dict(), best_model_path)

                if self.wandb_logger is not None and self.wandb_logger.is_active:
                    wb_epoch: Dict[str, Any] = {
                        "epoch": epoch,
                        "train/lr": current_lr,
                        "train/loss": epoch_record["train_loss"],
                        "train/eer": epoch_record["train_eer"],
                    }
                    if "val_loss" in epoch_record:
                        wb_epoch["val/loss"] = epoch_record["val_loss"]
                        wb_epoch["val/eer"] = epoch_record["val_eer"]
                        wb_epoch["val/mindcf"] = epoch_record["val_mindcf"]
                        if best_epoch is not None:
                            wb_epoch["val/best_eer"] = best_val_eer
                            wb_epoch["val/best_epoch"] = best_epoch
                    self.wandb_logger.log(wb_epoch)

                resume_payload = {
                    "epoch": epoch,
                    "best_val_eer": best_val_eer,
                    "best_epoch": best_epoch,
                    "model_state_dict": self.pipeline.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                }
                torch.save(resume_payload, resume_ckpt_out)

                history.append(epoch_record)
                with open(os.path.join(run_dir, "history.json"), "w", encoding="utf-8") as f:
                    json.dump(history, f, indent=2, ensure_ascii=False)

                val_msg = (
                    f" | val_loss={epoch_record['val_loss']:.6f} val_eer={epoch_record['val_eer']:.6f}"
                    if "val_loss" in epoch_record
                    else ""
                )
                print(
                    f"[Epoch {epoch}/{self.config.epochs}] lr={current_lr:.3e} "
                    f"train_loss={train_stats['train_loss']:.6f}{val_msg}",
                    flush=True,
                )

            if self.wandb_logger is not None and self.wandb_logger.is_active:
                self.wandb_logger.log_summary(
                    {
                        "best_val_eer": best_val_eer if best_epoch is not None else None,
                        "best_epoch": best_epoch,
                        "best_model_path": best_model_path if os.path.isfile(best_model_path) else None,
                        "epochs_completed": len(history),
                    }
                )
        finally:
            if self.wandb_logger is not None:
                self.wandb_logger.finish()

        return {
            "run_dir": run_dir,
            "checkpoint_dir": checkpoint_dir,
            "best_model_path": best_model_path if os.path.isfile(best_model_path) else None,
            "resume_checkpoint_path": resume_ckpt_out,
            "best_val_eer": best_val_eer if best_epoch is not None else None,
            "best_epoch": best_epoch,
            "history": history,
        }
