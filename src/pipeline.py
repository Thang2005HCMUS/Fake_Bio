from abc import ABC, abstractmethod
from typing import List, Literal, Optional, Tuple
import torch

from src.stage1_input import AudioReader, create_audio_reader
from src.stage2_preprocess import AudioPreprocessor, create_preprocessor
from src.stage3_batching import BatchCollator, create_collator
from src.stage4_model import WavLMNes2Net, create_model
from src.stage5_loss import BinaryFocalLoss, create_loss
from src.stage6_evaluation import SpoofingMetrics, create_metrics


class Nes2NetPipeline(ABC):
    """Khuôn mẫu Pipeline tổng thể kết nối Stage 1 -> Stage 6."""

    @abstractmethod
    def run_train_step(self, file_items: List[Tuple[str, int]]) -> torch.Tensor:
        ...

    @abstractmethod
    def run_inference(self, file_path: str) -> float:
        ...


class DefaultNes2NetPipeline(Nes2NetPipeline):
    """Pipeline lắp ráp từ các factory của từng stage (Stage 1 -> Stage 6)."""

    def __init__(
        self,
        reader: Optional[AudioReader] = None,
        preprocessor: Optional[AudioPreprocessor] = None,
        collator: Optional[BatchCollator] = None,
        model: Optional[WavLMNes2Net] = None,
        criterion: Optional[BinaryFocalLoss] = None,
        metrics: Optional[SpoofingMetrics] = None,
        train_mode: Literal["train", "4s", "full"] = "train",
        eval_mode: Literal["train", "4s", "full"] = "full",
    ) -> None:
        self.reader = reader or create_audio_reader("default")
        self.preprocessor = preprocessor or create_preprocessor("default")
        self.collator = collator or create_collator("default")
        self.model = model or create_model("default")
        self.criterion = criterion or create_loss("default")
        self.metrics = metrics or create_metrics("default")
        self.train_mode = train_mode
        self.eval_mode = eval_mode

    def forward_train_batch(
        self,
        x_batch: torch.Tensor,
        soft_label: torch.Tensor,
        ssl_freeze: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chạy forward qua Stage 4 (`model`) + Stage 5 (`criterion`) cho 1 batch tensor đã gom."""
        pred = self.model(x_batch, ssl_freeze=ssl_freeze)  # (B, 1)
        loss = self.criterion(pred, soft_label)  # ()
        return pred, loss

    def run_train_step(
        self,
        file_items: List[Tuple[str, int]],
        ssl_freeze: bool = False,
    ) -> torch.Tensor:
        samples: List[Tuple[torch.Tensor, int]] = []
        for file_path, label in file_items:
            x_raw, y = self.reader.load(file_path, label)  # (L_raw,), int
            x_inp = self.preprocessor(x_raw, mode=self.train_mode)  # (64000,)
            samples.append((x_inp, int(y if y is not None else 0)))

        x_batch, _, soft_label = self.collator.collate(samples)  # (B, 64000), (B, 1)
        device = next(self.model.parameters(), torch.empty(0)).device
        x_batch = x_batch.to(device)
        soft_label = soft_label.to(device)
        _, loss = self.forward_train_batch(x_batch, soft_label, ssl_freeze=ssl_freeze)
        return loss

    def run_inference(self, file_path: str) -> float:
        self.model.eval()
        with torch.no_grad():
            x_raw, _ = self.reader.load(file_path)  # (L_raw,)
            x_inp = self.preprocessor(x_raw, mode=self.eval_mode)  # (L_raw,) hoặc (64000,)
            x_eval, _, _ = self.collator.collate([(x_inp, 0)])  # (1, L)
            device = next(self.model.parameters(), torch.empty(0)).device
            x_eval = x_eval.to(device)
            pred = self.model(x_eval)  # (1, 1)
            return float(pred.item())


def create_pipeline(kind: str = "default", **kwargs) -> Nes2NetPipeline:
    """Factory tạo instance cho toàn bộ pipeline."""
    registry = {
        "default": DefaultNes2NetPipeline,
    }
    if kind not in registry:
        raise ValueError(f"Unknown Nes2NetPipeline kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
