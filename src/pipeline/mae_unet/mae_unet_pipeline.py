"""
MAE-UNet 预训练 Pipeline：patch 随机遮挡，仅在遮挡区域计算重建损失。
训练/验证调用 model.forward_mae；推理可用 model.forward 整图前向。
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
import wandb

from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline

logger = logging.getLogger(__name__)


@register_pipeline("mae_unet")
class MaeUnetPipeline(BasePipeline):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        pc = config.get("pipeline", {}).get("config", {})
        self.normalize_input = pc.get("normalize_input", False)

        model_cfg = config.get("model", {})
        self.img_size = int(model_cfg.get("img_size", 256))

        self.wandb_config = config.get("wandb", {})
        self.enable_wandb_logging = self.wandb_config.get("enabled", False)
        self.wandb_run = None
        self.epoch_start_time = None
        self.visualization_config = config.get("visualization", {})
        self._last_loss_dict: Optional[Dict[str, torch.Tensor]] = None

    def _init_wandb(self, mode: str = "train") -> None:
        if not self.enable_wandb_logging:
            return
        if self.wandb_run is not None:
            return
        try:
            base_project = self.wandb_config.get("project", "cellinsight")
            project_name = (
                f"{base_project}-inference" if mode == "inference" else base_project
            )
            self.wandb_run = wandb.init(
                project=project_name,
                name=self.wandb_config.get("name", None),
                tags=self.wandb_config.get("tags", []),
                config=self.config,
                entity=self.wandb_config.get("entity", None),
                reinit=True,
            )
            logger.info("wandb 初始化成功: %s", project_name)
        except Exception as e:
            logger.warning("wandb 初始化失败: %s", e)
            self.enable_wandb_logging = False

    def on_training_start(self, config: Dict[str, Any]) -> None:
        super().on_training_start(config)
        if self.enable_wandb_logging:
            self._init_wandb()

    def on_epoch_start(self, epoch: int) -> None:
        super().on_epoch_start(epoch)
        if self.enable_wandb_logging:
            self.epoch_start_time = time.time()

    def on_epoch_callback(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
    ) -> None:
        if not self.enable_wandb_logging or self.wandb_run is None:
            return
        epoch_time = None
        if self.epoch_start_time is not None:
            epoch_time = time.time() - self.epoch_start_time
        log_data: Dict[str, Any] = {
            "epoch": epoch,
            "learning_rate": self.get_current_lr(),
        }
        if "loss" in train_metrics:
            log_data["train_loss"] = train_metrics["loss"]
        if "loss" in val_metrics:
            log_data["val_loss"] = val_metrics["loss"]
        if epoch_time is not None:
            log_data["timing/epoch_time"] = epoch_time
        try:
            wandb.log(log_data, step=self.get_global_step())
        except Exception as e:
            logger.warning("wandb.log 失败: %s", e)

    def on_training_completion(self, final_results: Dict[str, Any]) -> None:
        super().on_training_completion(final_results)
        if self.enable_wandb_logging and self.wandb_run is not None:
            try:
                wandb.finish()
            except Exception as e:
                logger.warning("wandb.finish 失败: %s", e)
            finally:
                self.wandb_run = None

    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        image = data["image"]
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image)
        image = image.float().to(self.device)

        h, w = image.shape[-2:]
        if (h, w) != (self.img_size, self.img_size):
            image = F.interpolate(
                image,
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            )

        if self.normalize_input:
            b = image.shape[0]
            flat = image.view(b, -1)
            mn = flat.min(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
            mx = flat.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
            image = (image - mn) / (mx - mn + 1e-8)

        return {
            "input": image,
            "targets": {"reconstruction_target": image},
        }

    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, Any],
    ) -> torch.Tensor:
        pred = predictions["pred"]
        mask = predictions["pixel_mask"]
        target = targets["reconstruction_target"]

        m = mask.expand_as(pred)
        diff = (pred - target).pow(2) * m
        denom = m.sum().clamp_min(1.0)
        loss_mae = diff.sum() / denom

        self._last_loss_dict = {
            "loss_mae": loss_mae.detach(),
        }
        return loss_mae

    def train_step(self, batch_data: Dict[str, Any]) -> Dict[str, Any]:
        processed = self.prepare_data(batch_data)
        x = processed["input"]
        targets = processed["targets"]

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.amp.autocast(
            device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype
        ):
            out = self.model.forward_mae(x)
            loss = self.compute_loss(out, targets)

        return {
            "loss_tensor": loss,
            "predictions": out["pred"].detach(),
        }

    def validate_epoch(self, val_loader, use_ema: bool = True) -> Dict[str, float]:
        ema_applied = False
        if use_ema and self.ema is not None:
            self.ema.apply_shadow()
            ema_applied = True

        self.model.eval()
        total = 0.0
        n_batches = 0

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.no_grad():
            for batch in val_loader:
                processed = self.prepare_data(batch)
                x = processed["input"]
                targets = processed["targets"]
                with torch.amp.autocast(
                    device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype
                ):
                    out = self.model.forward_mae(x)
                    loss = self.compute_loss(out, targets)
                total += loss.item()
                n_batches += 1

        if ema_applied:
            self.ema.restore()

        avg = total / n_batches if n_batches > 0 else 0.0
        return {"loss": avg}

    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        return {"predictions": predictions.detach()}

    def inference_dataset(
        self,
        dataset_name: str,
        data_loader,
        output_dir,
    ) -> None:
        """可选：跑一轮 MAE 重建并记录平均 loss。"""
        self.model.eval()
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in data_loader:
                processed = self.prepare_data(batch)
                x = processed["input"]
                targets = processed["targets"]
                with torch.amp.autocast(
                    device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype
                ):
                    out = self.model.forward_mae(x)
                    loss = self.compute_loss(out, targets)
                total_loss += loss.item()
                n_batches += 1

        avg = total_loss / n_batches if n_batches > 0 else 0.0
        self.logger.info("[%s] MAE-UNet 平均重建损失: %.6f", dataset_name, avg)
