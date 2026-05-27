"""
Hiera MAE 预训练 Pipeline
自监督 Masked Autoencoder 预训练，输入为 csv_dataset 提供的单通道相差图（自动填充到 3 通道）。
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import wandb

from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline

logger = logging.getLogger(__name__)


@register_pipeline("mae")
class HieraMAEPipeline(BasePipeline):
    """Hiera MAE 预训练 Pipeline

    MAE 的 forward 直接返回 (loss, pred, label, mask)，
    因此需要重写 train_step / validate_epoch 来适配。
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        pipeline_cfg = config.get("pipeline", {}).get("config", {})
        self.mask_ratio = pipeline_cfg.get("mask_ratio", 0.6)
        # norm_pix_loss 由 model 配置项传入 build_hiera_mae，见 HieraMAEModel

        model_cfg = config.get("model", {})
        self.input_size = tuple(model_cfg.get("input_size", [224, 224]))

        self.wandb_config = config.get("wandb", {})
        self.enable_wandb_logging = self.wandb_config.get("enabled", True)
        self.wandb_run = None
        self.epoch_start_time = None
        self.visualization_config = config.get("visualization", {})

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
            logger.info("✅ wandb 初始化成功: %s (mode: %s)", project_name, mode)
        except Exception as e:
            logger.warning("❌ wandb 初始化失败: %s", e)
            self.enable_wandb_logging = False

    def on_training_start(self, config: Dict[str, Any]) -> None:
        super().on_training_start(config)
        if self.enable_wandb_logging:
            self._init_wandb()

    def on_epoch_start(self, epoch: int) -> None:
        super().on_epoch_start(epoch)
        if self.enable_wandb_logging:
            self.epoch_start_time = time.time()

    def on_step_callback(
        self, step: int, batch_data: Dict[str, Any], results: Dict[str, float]
    ) -> None:
        if not self.enable_wandb_logging or self.wandb_run is None:
            return
        if not self.visualization_config.get("log_metrics", True):
            return
        if "loss" not in results:
            return
        try:
            wandb.log(
                {"train_step/loss": results["loss"]},
                step=step,
            )
        except Exception as e:
            logger.warning("wandb 记录 step loss 失败: %s", e)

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
        current_lr = self.get_current_lr()
        global_step = self.get_global_step()
        log_data: Dict[str, Any] = {
            "epoch": epoch,
            "learning_rate": current_lr,
        }
        if "loss" in train_metrics:
            log_data["train_loss"] = train_metrics["loss"]
            log_data["train_metrics/loss"] = train_metrics["loss"]
        if "loss" in val_metrics:
            log_data["val_loss"] = val_metrics["loss"]
            log_data["val_metrics/loss"] = val_metrics["loss"]
        if epoch_time is not None:
            log_data["timing/epoch_time"] = epoch_time
        try:
            wandb.log(log_data, step=global_step)
        except Exception as e:
            logger.warning("wandb 记录 epoch 指标失败: %s", e)

    def on_training_completion(self, final_results: Dict[str, Any]) -> None:
        super().on_training_completion(final_results)
        if not self.enable_wandb_logging or self.wandb_run is None:
            return
        try:
            wandb.finish()
            logger.info("✅ wandb 会话已关闭")
        except Exception as e:
            logger.warning("关闭 wandb 会话失败: %s", e)
        finally:
            self.wandb_run = None

    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """将 csv_dataset 的输出转为 MAE 模型所需格式

        csv_dataset 输出:
            image: [B, 3, H, W]
            label: [B, ...] 

        MAE 模型输入:
            x: [B, 3, H, W]，如果尺寸不符则 resize 到 input_size
        """
        image = data["image"]  # [B, 3, H, W]

        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image)
        image = image.float().to(self.device)

        h, w = image.shape[-2:]
        th, tw = self.input_size
        if (h, w) != (th, tw):
            image = F.interpolate(image, size=(th, tw), mode="bilinear", align_corners=False)

        return {
            "input": image,
            "targets": {},
        }

    # ------------------------------------------------------------------ #
    #  训练步
    # ------------------------------------------------------------------ #
    def train_step(self, batch_data: Dict[str, Any]) -> Dict[str, float]:
        """MAE 训练步

        模型 forward 返回 (loss, pred, label, mask)，
        loss 已经在模型内部计算好了。
        """
        processed = self.prepare_data(batch_data)
        x = processed["input"]

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.amp.autocast(
            device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype
        ):
            loss, pred, label, mask = self.model(x, mask_ratio=self.mask_ratio)

        return {"loss_tensor": loss, "predictions": pred}

    # ------------------------------------------------------------------ #
    #  验证
    # ------------------------------------------------------------------ #
    def validate_epoch(
        self, val_loader, use_ema: bool = True, split: str = "val"
    ) -> Dict[str, float]:
        ema_applied = False
        if use_ema and self.ema is not None:
            self.ema.apply_shadow()
            ema_applied = True

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.no_grad():
            for batch in val_loader:
                processed = self.prepare_data(batch)
                x = processed["input"]

                with torch.amp.autocast(
                    device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype
                ):
                    loss, pred, label, mask = self.model(
                        x, mask_ratio=self.mask_ratio
                    )

                total_loss += loss.item()
                num_batches += 1

        if ema_applied:
            self.ema.restore()

        if num_batches == 0:
            self.logger.warning("validate_epoch: 验证 DataLoader 为空，返回 loss=0.0")
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return {"loss": avg_loss}

    # ------------------------------------------------------------------ #
    #  损失 / 后处理（MAE 内部已计算，此处仅为满足基类接口）
    # ------------------------------------------------------------------ #
    def compute_loss(
        self, predictions: torch.Tensor, targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        raise NotImplementedError(
            "MAE 的 loss 在 model.forward 内部计算，不应调用此方法"
        )

    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        return {"predictions": predictions}

    # ------------------------------------------------------------------ #
    #  推理（MAE 预训练阶段的推理主要用于可视化重建质量）
    # ------------------------------------------------------------------ #
    def inference_dataset(
        self, dataset_name: str, data_loader, output_dir: Path
    ) -> Optional[Dict[str, Any]]:
        """对数据集做一轮前向，计算平均重建 loss 并保存少量样例（原图 + 按 token 的重建误差条带）"""
        self.model.eval()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        total_loss = 0.0
        num_batches = 0
        max_vis_batches = 4

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                processed = self.prepare_data(batch)
                x = processed["input"]

                with torch.amp.autocast(
                    device_type=self.device.type,
                    enabled=amp_enabled,
                    dtype=amp_dtype,
                ):
                    loss, pred, label, mask = self.model(
                        x, mask_ratio=self.mask_ratio
                    )

                total_loss += loss.item()
                num_batches += 1

                if batch_idx < max_vis_batches:
                    self._save_reconstruction_vis(
                        x, pred, label, batch_idx, output_dir
                    )

        if num_batches == 0:
            self.logger.warning(
                "inference_dataset: DataLoader 为空，未保存可视化"
            )
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        self.logger.info(
            f"[{dataset_name}] MAE reconstruction loss: {avg_loss:.4f}"
        )
        return {"loss": avg_loss}

    def _save_reconstruction_vis(
        self,
        x: torch.Tensor,
        pred: torch.Tensor,
        label: torch.Tensor,
        batch_idx: int,
        output_dir: Path,
    ) -> None:
        """取 batch 第一张：保存原图，以及与 pred/label 同空间的逐 token 误差条带 + 上下拼接总览图。

        说明：Hiera MAE 的 forward 在 masked token 上返回展平后的 pred/label，无法直接得到整幅 RGB
        重建图，故用 (pred-label) 的逐 token 均方根作为可解释的误差可视化。
        """
        img = x[0].float().cpu()  # [3, H, W]
        img_np = img.permute(1, 2, 0).numpy()  # [H, W, 3]
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8) * 255
        img_np = img_np.astype(np.uint8)
        h, w, _ = img_np.shape

        orig_path = output_dir / f"batch{batch_idx:04d}_original.png"
        cv2.imwrite(str(orig_path), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))

        pred_t = pred.detach().float().cpu()
        label_t = label.detach().float().cpu()
        if pred_t.numel() == 0 or label_t.shape != pred_t.shape:
            return
        # 每个 token 的 RMSE
        err = (pred_t - label_t).pow(2).mean(dim=-1).sqrt().numpy()
        err = (err - err.min()) / (err.max() - err.min() + 1e-8)
        n = err.size
        bar_h = min(64, max(8, h // 8))
        bar = (err * 255.0).astype(np.uint8).reshape(1, n)
        bar = np.broadcast_to(bar, (bar_h, n))
        bar = cv2.resize(bar, (w, bar_h), interpolation=cv2.INTER_NEAREST)
        bar_bgr = cv2.applyColorMap(bar, cv2.COLORMAP_INFERNO)

        strip_path = output_dir / f"batch{batch_idx:04d}_token_error_strip.png"
        cv2.imwrite(str(strip_path), bar_bgr)

        combo = np.vstack(
            [img_np, cv2.cvtColor(bar_bgr, cv2.COLOR_BGR2RGB)]
        )
        combo = np.ascontiguousarray(combo, dtype=np.uint8)
        combo_bgr = cv2.cvtColor(combo, cv2.COLOR_RGB2BGR)
        combo_path = output_dir / f"batch{batch_idx:04d}_overview.png"
        cv2.imwrite(str(combo_path), combo_bgr)
