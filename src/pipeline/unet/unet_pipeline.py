"""
unet等输入、输出、损失都一致的模型 Pipeline (GPU优化版)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
import logging
import time
import numpy as np

logger = logging.getLogger(__name__)


@register_pipeline("unet")
class UnetPipeline(BasePipeline):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        config = self.config
        pipeline_config = config.get("pipeline", {}).get("config", {})

        self.l2_loss_fn = nn.MSELoss().to(self.device)

        self.epoch_start_time = None
        self._last_loss_dict = None

    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        准备数据：将数据移动到 GPU 并转换类型
        支持 ensemble 模式：当 label_type 为 "flow_labels" 或 "flows" 时，处理 nuc_mask 和 flows
        """
        image = data["image"]
        label = data["label"]
        label_type = data.get("label_type", "mask")

        label_type_str = (
            label_type[0] if isinstance(label_type, (list, tuple)) else label_type
        )

        if label.dtype != torch.float32:
            label = label.float()
        # dataloader 将单通道 phase 重复为 RGB；训练/推理仅需真实 phase（首通道）
        channels = int(self.config.get("model", {}).get("n_channels", 1))
        if channels not in (1, 3):
            raise ValueError("UNet supports 1 or 3 input channels")
        image = image[:, :channels].float()
        image = image.to(self.device, non_blocking=True)
        label = label.to(self.device, non_blocking=True)

        if self.ensemble_enabled and label_type_str in ["flow_labels", "flows"]:
            nuc_mask = label[:, 0:1]
            flows = label[:, 1:3]
            nuc_mask = self._normalize99_torch(nuc_mask)
            targets = {"mask": nuc_mask, "flows": flows, "input": image}
        else:
            targets = {"mask": label}

        return {"input": image, "targets": targets}

    def _normalize99_torch(self, tensor: torch.Tensor, lower: float = 0.6, upper: float = 0.99) -> torch.Tensor:
        tensor = tensor.float()
        B = tensor.shape[0]
        flat_tensor = tensor.view(B, -1)
        q = torch.tensor([lower, upper], device=tensor.device, dtype=torch.float32)
        quantiles = torch.quantile(flat_tensor, q, dim=1)
        p_lower = quantiles[0]  # [B]
        p_upper = quantiles[1]  # [B]
        diff = p_upper - p_lower  # [B]
        diff = torch.where(diff < 1e-6, torch.ones_like(diff), diff)  # [B]
        p_lower = p_lower.view(B, 1, 1, 1)
        diff = diff.view(B, 1, 1, 1)
        normalized = (tensor - p_lower) / diff
        normalized = torch.clamp(normalized, 0.0, 1.0)
        return normalized


    def log_minmax_normalize_torch(self, tensor, lower=0.1, upper=0.99):
        tensor = tensor.float()
        log_tensor = torch.log1p(tensor)
        B = log_tensor.shape[0]
        flat_tensor = log_tensor.view(B, -1)
        q = torch.tensor([lower, upper], device=tensor.device, dtype=torch.float32)
        quantiles = torch.quantile(flat_tensor, q, dim=1)
        p_lower = quantiles[0]
        p_upper = quantiles[1]
        diff = p_upper - p_lower
        diff = torch.where(diff < 1e-6, torch.ones_like(diff), diff)
        p_lower = p_lower.view(B, 1, 1, 1)
        diff = diff.view(B, 1, 1, 1)
        normalized = (log_tensor - p_lower) / diff
        normalized = torch.clamp(normalized, 0.0, 1.0)

        return normalized

    def _loss_fn_seg(self, inputs, targets, skip_normalize=False):
        """
        Weighted MSE on normalized fluorescence targets (the active training objective).
        Args:
            inputs: [B, 1, H, W] Logits (未经过 Sigmoid)
            targets: [B, 1, H, W] 目标值
            skip_normalize: 是否跳过归一化（ensemble 模式下 targets 已归一化）
        Returns:
            dict: 包含各个loss组件的字典
        """
        pred_sigmoid = torch.relu(inputs)

        if skip_normalize:
            targets_norm = targets
        else:
            with torch.no_grad():
                targets_norm = self._normalize99_torch(targets)
            targets_norm = targets_norm.detach()

        weights = torch.where(
            targets_norm > 0.2,
            torch.tensor(1.0, device=targets_norm.device),
            torch.tensor(0.1, device=targets_norm.device)
        )
        # 加权mseloss在finetune中效果更好
        loss_pixel = (weights * ((pred_sigmoid - targets_norm) ** 2)).mean()

        total_loss = loss_pixel

        return {
            "total_loss": total_loss,
            "loss_pixel": loss_pixel
        }

    def compute_loss(self, outputs: torch.Tensor, targets: Dict) -> torch.Tensor:
        """
        计算损失
        如果启用了 ensemble，除了计算 output 与 nuc_mask 的 loss，还会计算 flows loss
        """
        mask_target = targets["mask"]
        is_ensemble_mode = self.ensemble_enabled and "flows" in targets
        loss_dict = self._loss_fn_seg(outputs, mask_target, skip_normalize=is_ensemble_mode)
        if is_ensemble_mode and self.model1 is not None:
            flows_target = targets["flows"]
            inputs = targets.get("input", None)
            if inputs is None:
                logger.warning("无法获取 inputs，跳过 flows loss 计算")
                self._last_loss_dict = loss_dict
                return loss_dict["total_loss"]
            log_out = torch.relu(outputs)
            phase = inputs[:, 0:1, :, :]
            zeros_ch = torch.zeros_like(phase)
            model1_input = torch.cat(
                [phase, 0.5 * log_out, zeros_ch],
                dim=1,
            )

            self.model1.eval()
            pred_outputs = self.model1(model1_input)
            pred_flows = pred_outputs[:, 0:2, :, :]
            loss_flows = self.l2_loss_fn(pred_flows, 5*flows_target)
            loss_dict["loss_flows"] = loss_flows
            loss_dict["total_loss"] = loss_dict["total_loss"] +  0.1 * loss_flows

        self._last_loss_dict = loss_dict
        return loss_dict["total_loss"]

    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        """后处理预测结果（最小实现，仅返回原始预测值）

        Args:
            predictions: 模型预测结果 [B, 1, H, W]（或模型定义的通道数）

        Returns:
            Dict[str, Any]: 包含原始预测值的字典
        """
        return {
            "predictions": predictions.detach(),
        }

        # ensemble 模式下冻结 model 的 encoder 部分
        # if self.ensemble_enabled:
        #     self._freeze_encoder()


    def on_epoch_start(self, epoch: int):
        """Epoch 开始"""
        super().on_epoch_start(epoch)
        if self.enable_wandb_logging:
            self.epoch_start_time = time.time()

    def on_epoch_callback(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]):
        if not self.enable_wandb_logging or self.tracker.run is None:
            return

        epoch_time = None
        if self.epoch_start_time is not None:
            epoch_time = time.time() - self.epoch_start_time
        current_lr = self.get_current_lr() if hasattr(self, "get_current_lr") else 0.0
        global_step = self.get_global_step() if hasattr(self, "get_global_step") else epoch

        log_data = {
            "epoch": epoch,
            "learning_rate": current_lr,
        }

        if "loss" in train_metrics:
            log_data["train_loss"] = train_metrics["loss"]
            log_data["train_metrics/loss"] = train_metrics["loss"]

        if "loss" in val_metrics:
            log_data["val_loss"] = val_metrics["loss"]
            log_data["val_metrics/loss"] = val_metrics["loss"]
            if "loss_flows" in val_metrics:
                log_data["val_metrics/loss_flows"] = val_metrics["loss_flows"]

        if epoch_time is not None:
            log_data["timing/epoch_time"] = epoch_time

        self.tracker.log(log_data, step=global_step)


    def validate_epoch(self, val_loader, split: str = "val") -> Dict[str, float]:

        if val_loader is None or len(val_loader) == 0:
            return {}
        self.model.eval()

        total_loss = 0.0
        total_loss_pixel = 0.0
        total_loss_flows = 0.0
        num_batches_val = 0
        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                processed = self.prepare_data(batch)
                inputs = processed["input"]
                targets = processed["targets"]
                mask_target_raw = targets["mask"]

                with torch.amp.autocast(device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype):
                    outputs = self.model(inputs)
                    loss = self.compute_loss(outputs, targets)

                # ensemble 模式下 mask 已归一化，非 ensemble 模式需要归一化
                if self.ensemble_enabled and "flows" in targets:
                    target_vis = mask_target_raw  # 已归一化
                else:
                    target_vis = self.log_minmax_normalize_torch(mask_target_raw)
                total_loss += loss.item()
                if self._last_loss_dict is not None:
                    total_loss_pixel += self._last_loss_dict["loss_pixel"].item()
                    if "loss_flows" in self._last_loss_dict:
                        total_loss_flows += self._last_loss_dict["loss_flows"].item()
                num_batches_val += 1

                vis = self.config["visualization"]
                if (split == "val" and batch_idx == 0 and vis["enabled"]
                        and (self.epoch + 1) % vis["log_frequency"] == 0
                        and self.enable_wandb_logging and self.tracker.run is not None):
                    # 输出不加sigmoid，需要归一化到0-1范围以便可视化
                    preds_vis = self._normalize_preds_for_vis(outputs)
                    self._log_validation_images(inputs, target_vis, preds_vis)


        metrics = {
            "loss": total_loss / num_batches_val,
        }
        if num_batches_val > 0:
            metrics["loss_pixel"] = total_loss_pixel / num_batches_val
            if total_loss_flows > 0:
                metrics["loss_flows"] = total_loss_flows / num_batches_val
        return metrics

    def _normalize_preds_for_vis(self, preds: torch.Tensor) -> torch.Tensor:
        preds_relu = torch.relu(preds)
        preds_relu = self._normalize99_torch(preds_relu)

        return preds_relu

    def _log_validation_images(self, inputs, targets, preds):
        """
        记录验证图像到wandb
        Args:
            inputs: Phase图 [B, C, H, W]
            targets: 真实荧光 (已归一化到0-1) [B, 1, H, W]
            preds: 预测荧光 (已归一化到0-1) [B, 1, H, W]
        """
        n_vis = min(self.config["visualization"]["max_images"], inputs.shape[0])

        log_images = []
        for i in range(n_vis):
            # 处理输入图像
            img_in = inputs[i].detach().cpu().float().numpy()
            if img_in.shape[0] == 1:
                img_in = img_in[0]
            else:
                img_in = img_in[0]  # 取第一个通道

            # 归一化输入图像到0-1
            img_in = (img_in - img_in.min()) / (img_in.max() - img_in.min() + 1e-6)

            # 处理ground truth和预测
            img_gt = targets[i, 0].detach().cpu().float().numpy()
            img_pred = preds[i, 0].detach().cpu().float().numpy()

            # 确保值在0-1范围内
            img_gt = np.clip(img_gt, 0.0, 1.0)
            img_pred = np.clip(img_pred, 0.0, 1.0)

            # 拼接图像: Phase | GT | Pred
            combined = np.concatenate([img_in, img_gt, img_pred], axis=1)
            combined = np.clip(combined, 0.0, 1.0)

            caption = f"Sample {i}: Phase | GT | Pred"
            log_images.append(self.tracker.image(combined, caption=caption))

        self.tracker.log({"val_samples": log_images}, commit=False)
