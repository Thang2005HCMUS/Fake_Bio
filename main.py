import argparse
import json
from typing import Any, Dict

from src.pipeline import Nes2NetPipeline, create_pipeline
from src.stage1_input import create_audio_reader
from src.stage2_preprocess import create_preprocessor
from src.stage3_batching import create_collator
from src.stage4_model import create_backend, create_model, create_ssl_frontend
from src.stage5_loss import create_loss
from src.stage6_evaluation import create_metrics


def load_config(config_path: str) -> Dict[str, Any]:
    """Đọc 1 file cấu hình JSON chứa đầy đủ thông tin toàn bộ pipeline."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_pipeline_from_config(cfg: Dict[str, Any]) -> Nes2NetPipeline:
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
    ssl_frontend = create_ssl_frontend(
        kind=model_cfg["ssl_frontend"]["kind"],
        **model_cfg["ssl_frontend"].get("params", {}),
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
    )


def main() -> None:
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
        "--file_to_test",
        type=str,
        default="sample.flac",
        help="Đường dẫn file audio khi chạy --mode infer",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    pipeline = build_pipeline_from_config(cfg)

    if args.mode == "train":
        dummy_batch = [("sample_bonafide.flac", 1), ("sample_spoof.flac", 0)]
        loss = pipeline.run_train_step(dummy_batch)
        loss.backward()
        print(f"[Train step] loss = {loss.item():.6f}")
    elif args.mode == "eval":
        import numpy as np

        pos_scores = np.array([pipeline.run_inference("bonafide.flac")], dtype=np.float32)
        neg_scores = np.array([pipeline.run_inference("spoof.flac")], dtype=np.float32)
        eer, mindcf = pipeline.metrics.evaluate(pos_scores, neg_scores)
        print(f"[Eval] EER = {eer:.6f}, minDCF = {mindcf:.6f}")
    elif args.mode == "infer":
        score = pipeline.run_inference(args.file_to_test)
        print(f"[Infer] {args.file_to_test} -> score = {score:.6f}")


if __name__ == "__main__":
    main()
