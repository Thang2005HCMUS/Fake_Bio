import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.data.protocol import load_protocol
from src.pipeline import Nes2NetPipeline, create_pipeline
from src.stage1_input import create_audio_reader
from src.stage2_preprocess import create_preprocessor
from src.stage3_batching import create_collator
from src.stage4_model import (
    create_backend,
    create_model,
    create_ssl_frontend,
    load_checkpoint_into_model,
    run_batch_inference,
)
from src.stage4_model.infer import collect_audio_files, resolve_device
from src.stage5_loss import create_loss
from src.stage6_evaluation import (
    EERMinDCFMetrics,
    create_metrics,
    evaluate_ctrsvdd_scores,
    format_ctrsvdd_report,
    read_score_file,
)
from src.train import Nes2NetTrainer, TrainConfig
from src.wandb_logger import WandbConfig, WandbLogger, collect_runtime_env_info


class _LightweightSSLBackbone(nn.Module):
    """Backbone SSL giả lập nhẹ trên CPU/CI để kiểm thử `WavLMSSLFrontend` mà không tải 1.2GB checkpoint."""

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
            trimmed = nn.functional.pad(trimmed, (0, t_frames * self.stride - trimmed.shape[1]))
        energy = trimmed.view(b, t_frames, self.stride).mean(dim=-1, keepdim=True)
        base = self.proj(energy)
        return {"hidden_states": [base * (1.0 + 0.01 * i) for i in range(self.n_layer)]}


def load_config(config_path: str) -> Dict[str, Any]:
    """Đọc 1 file cấu hình JSON chứa đầy đủ thông tin toàn bộ pipeline."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_pipeline_from_config(
    cfg: Dict[str, Any],
    *,
    dummy_ssl_backbone: bool = False,
) -> Nes2NetPipeline:
    """Khởi tạo toàn bộ các stage từ 1 dict cấu hình qua các hàm factory."""
    reader_cfg = cfg["dataset"]["reader"]
    reader = create_audio_reader(
        kind=reader_cfg["kind"],
        **reader_cfg.get("params", {}),
    )

    preproc_cfg = cfg["preprocessor"]
    preprocessor = create_preprocessor(
        kind=preproc_cfg["kind"],
        **preproc_cfg.get("params", {}),
    )

    collator_cfg = cfg["batching"]["collator"]
    collator = create_collator(
        kind=collator_cfg["kind"],
        **collator_cfg.get("params", {}),
    )

    model_cfg = cfg["model"]
    ssl_params = dict(model_cfg["ssl_frontend"].get("params", {}))
    if dummy_ssl_backbone and model_cfg["ssl_frontend"]["kind"] == "wavlm":
        ssl_params.setdefault(
            "backbone",
            _LightweightSSLBackbone(
                n_layer=int(ssl_params.get("n_layer", 25)),
                out_dim=int(ssl_params.get("out_dim", 1024)),
            ),
        )
    ssl_frontend = create_ssl_frontend(
        kind=model_cfg["ssl_frontend"]["kind"],
        **ssl_params,
    )
    backend = create_backend(
        kind=model_cfg["backend"]["kind"],
        **model_cfg["backend"].get("params", {}),
    )
    wrapper_cfg = model_cfg["wrapper"]
    model = create_model(
        kind=wrapper_cfg["kind"],
        ssl_model=ssl_frontend,
        backend=backend,
        **wrapper_cfg.get("params", {}),
    )

    loss_cfg = cfg["loss"]
    criterion = create_loss(
        kind=loss_cfg["kind"],
        **loss_cfg.get("params", {}),
    )

    metrics_cfg = cfg["evaluation"]["metrics"]
    metrics = create_metrics(
        kind=metrics_cfg["kind"],
        **metrics_cfg.get("params", {}),
    )

    return create_pipeline(
        kind=cfg.get("pipeline_kind", "default"),
        reader=reader,
        preprocessor=preprocessor,
        collator=collator,
        model=model,
        criterion=criterion,
        metrics=metrics,
        train_mode=preproc_cfg.get("train_mode", "train"),
        eval_mode=preproc_cfg.get("eval_mode", "full"),
    )


def _build_wandb_logger_from_cli(
    cfg: Dict[str, Any],
    args: argparse.Namespace,
    wandb_module: Optional[Any] = None,
) -> WandbLogger:
    wb_cfg = WandbConfig.from_pipeline_config(cfg, default_job_type=args.mode)
    if args.wandb:
        wb_cfg.enabled = True
    if args.wandb_project is not None:
        wb_cfg.project = args.wandb_project
    if args.wandb_name is not None:
        wb_cfg.name = args.wandb_name
    if args.wandb_mode is not None:
        wb_cfg.mode = args.wandb_mode
    return WandbLogger(config=wb_cfg, wandb_module=wandb_module)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    wandb_module: Optional[Any] = None,
) -> None:
    parser = argparse.ArgumentParser(description="Nes2Net Modular Pipeline Entrypoint")
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.json",
        help="Đường dẫn tới 1 file .json chứa cấu hình đầy đủ",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "eval", "infer"],
        help="Chế độ chạy pipeline",
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default=None,
        help="Ghi đè đường dẫn thư mục dataset CtrSVDD (chứa train.txt, dev.txt, test.txt, *_set/)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Ghi đè số epoch huấn luyện khi chạy --mode train",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Ghi đè số worker DataLoader khi chạy --mode train",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=None,
        help="Ghi đè thư mục lưu log & checkpoint khi chạy --mode train",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Đường dẫn newest_checkpoint_for_resume.pth để tiếp tục huấn luyện",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Đường dẫn checkpoint model (.pt) khi chạy --mode eval hoặc --mode infer",
    )
    parser.add_argument(
        "--scores_file",
        type=str,
        default=None,
        help="Đường dẫn file điểm có sẵn (<filename> <score>) để chấm EER/minDCF ở --mode eval",
    )
    parser.add_argument(
        "--labels_file",
        type=str,
        default=None,
        help="Đường dẫn file nhãn CtrSVDD 6 cột khi chạy --mode eval",
    )
    parser.add_argument(
        "--output_scores",
        type=str,
        default=None,
        help="Đường dẫn xuất file điểm (<filename> <score>) khi chạy --mode eval trên dataset",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Thiết bị chạy (`auto`, `cpu`, `cuda`, `cuda:0`)",
    )
    parser.add_argument(
        "--file_to_test",
        type=str,
        default="sample.flac",
        help="Đường dẫn file audio khi chạy smoke test / --mode infer",
    )
    parser.add_argument(
        "--dummy_ssl_backbone",
        action="store_true",
        help="Dùng backbone SSL giả lập nhẹ trên CPU/CI thay vì tải checkpoint WavLM 1.2GB",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Bật ghi log Huấn luyện / Đánh giá / Suy luận lên Weights & Biases",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="Ghi đè tên project trên Weights & Biases",
    )
    parser.add_argument(
        "--wandb_name",
        type=str,
        default=None,
        help="Ghi đè tên run trên Weights & Biases",
    )
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default=None,
        choices=["online", "offline", "disabled"],
        help="Chế độ chạy Weights & Biases (`online`, `offline`, `disabled`)",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    pipeline = build_pipeline_from_config(cfg, dummy_ssl_backbone=args.dummy_ssl_backbone)
    wb_logger = _build_wandb_logger_from_cli(cfg, args, wandb_module=wandb_module)

    dataset_base_dir = args.base_dir or cfg.get("dataset", {}).get("base_dir")
    has_real_dataset = bool(
        dataset_base_dir
        and os.path.isdir(dataset_base_dir)
        and os.path.isfile(
            os.path.join(
                dataset_base_dir,
                f"{cfg.get('dataset', {}).get('train_partition', 'train')}.txt",
            )
        )
    )
    has_real_test_file = os.path.isfile(args.file_to_test)

    if args.mode == "train":
        if has_real_dataset:
            train_cfg = TrainConfig.from_pipeline_config(cfg)
            if args.epochs is not None:
                train_cfg.epochs = args.epochs
            if args.num_workers is not None:
                train_cfg.num_workers = args.num_workers
            if args.log_dir is not None:
                train_cfg.log_dir = args.log_dir
            if args.resume is not None:
                train_cfg.resume_checkpoint_path = args.resume
            if args.device is not None:
                train_cfg.device = args.device

            trainer = Nes2NetTrainer(
                pipeline=pipeline,
                config=train_cfg,
                wandb_logger=wb_logger,
                pipeline_config=cfg,
            )
            summary = trainer.fit(base_dir=dataset_base_dir)
            print(
                f"[Train done] run_dir={summary['run_dir']} "
                f"best_epoch={summary['best_epoch']} best_val_eer={summary['best_val_eer']}"
            )
        else:
            with wb_logger:
                smoke_cfg = dict(cfg)
                smoke_cfg["cli_args"] = vars(args)
                smoke_cfg["runtime"] = collect_runtime_env_info()
                wb_logger.start(run_config=smoke_cfg)
                pos_path = args.file_to_test if has_real_test_file else "sample_bonafide.flac"
                neg_path = args.file_to_test if has_real_test_file else "sample_spoof.flac"
                dummy_batch = [(pos_path, 1), (neg_path, 0)]
                loss = pipeline.run_train_step(dummy_batch)
                loss.backward()
                wb_logger.log({"train/smoke_loss": float(loss.item())}, step=1)
                print(f"[Train step] config={args.config} loss = {loss.item():.6f}")

    elif args.mode == "eval":
        device = resolve_device(args.device or "auto")
        if args.checkpoint is not None:
            load_checkpoint_into_model(pipeline.model, args.checkpoint, device=device)

        with wb_logger:
            eval_setup_cfg = dict(cfg)
            eval_setup_cfg["cli_args"] = vars(args)
            eval_setup_cfg["runtime"] = collect_runtime_env_info(device)
            if hasattr(pipeline.model, "count_parameters"):
                eval_setup_cfg["parameters"] = pipeline.model.count_parameters(
                    trainable_only=False
                )
            wb_logger.start(run_config=eval_setup_cfg)

            # Trường hợp 1: chấm trực tiếp từ file điểm có sẵn + file nhãn
            if args.scores_file is not None and args.labels_file is not None:
                scores = read_score_file(args.scores_file)
                records = load_protocol(args.labels_file)
                evaluator = (
                    pipeline.metrics
                    if isinstance(pipeline.metrics, EERMinDCFMetrics)
                    else EERMinDCFMetrics()
                )
                report = evaluate_ctrsvdd_scores(scores=scores, records=records, metrics=evaluator)
                wb_logger.log_ctrsvdd_eval_report(report)
                print(format_ctrsvdd_report(report))
                return

            # Trường hợp 2: chạy suy luận toàn tập test/dev trong base_dir rồi tính EER & minDCF
            test_part = cfg.get("dataset", {}).get("test_partition", "test")
            eval_labels = args.labels_file or (
                os.path.join(dataset_base_dir, f"{test_part}.txt") if dataset_base_dir else None
            )
            eval_audio_dir = (
                os.path.join(dataset_base_dir, f"{test_part}_set")
                if dataset_base_dir and os.path.isdir(os.path.join(dataset_base_dir, f"{test_part}_set"))
                else dataset_base_dir
            )
            if eval_labels and os.path.isfile(eval_labels) and eval_audio_dir and os.path.isdir(eval_audio_dir):
                audio_paths = collect_audio_files(audio_dir=eval_audio_dir, protocol_file=eval_labels)
                results = run_batch_inference(
                    model=pipeline.model,
                    audio_paths=audio_paths,
                    device=device,
                    output_scores=args.output_scores,
                    test_mode=cfg.get("preprocessor", {}).get("eval_mode", "full"),
                    wandb_logger=wb_logger,
                )
                score_map = dict(results)
                records = load_protocol(eval_labels)
                evaluator = (
                    pipeline.metrics
                    if isinstance(pipeline.metrics, EERMinDCFMetrics)
                    else EERMinDCFMetrics()
                )
                report = evaluate_ctrsvdd_scores(scores=score_map, records=records, metrics=evaluator)
                wb_logger.log_ctrsvdd_eval_report(report)
                print(format_ctrsvdd_report(report))
                return

            # Trường hợp 3: smoke eval nhanh
            pos_path = args.file_to_test if has_real_test_file else "bonafide.flac"
            neg_path = args.file_to_test if has_real_test_file else "spoof.flac"
            pos_scores = np.array([pipeline.run_inference(pos_path)], dtype=np.float32)
            neg_scores = np.array([pipeline.run_inference(neg_path)], dtype=np.float32)
            eer, mindcf = pipeline.metrics.evaluate(pos_scores, neg_scores)
            wb_logger.log({"eval/eer": eer, "eval/mindcf": mindcf})
            print(f"[Eval] config={args.config} EER = {eer:.6f}, minDCF = {mindcf:.6f}")

    elif args.mode == "infer":
        device = resolve_device(args.device or "auto")
        pipeline.model.to(device)
        if args.checkpoint is not None:
            load_checkpoint_into_model(pipeline.model, args.checkpoint, device=device)

        with wb_logger:
            infer_setup_cfg = dict(cfg)
            infer_setup_cfg["cli_args"] = vars(args)
            infer_setup_cfg["runtime"] = collect_runtime_env_info(device)
            if hasattr(pipeline.model, "count_parameters"):
                infer_setup_cfg["parameters"] = pipeline.model.count_parameters(
                    trainable_only=False
                )
            wb_logger.start(run_config=infer_setup_cfg)
            t0 = time.perf_counter()
            score = pipeline.run_inference(args.file_to_test)
            elapsed = time.perf_counter() - t0
            file_id = os.path.splitext(os.path.basename(args.file_to_test))[0]
            wb_logger.log_inference_results([(file_id, score)], elapsed_sec=elapsed)
            print(f"[Infer] config={args.config} {args.file_to_test} -> score = {score:.6f}")


if __name__ == "__main__":
    main()
