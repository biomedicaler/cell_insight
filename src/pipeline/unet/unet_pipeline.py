"""
unet等输入、输出、损失都一致的模型 Pipeline
"""

import random
import time
import torch
import torch.nn as nn
import numpy as np
import wandb
from pathlib import Path
from typing import Dict, Any, Optional

from src.utils import net_utils
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
import logging

logger = logging.getLogger(__name__)


@register_pipeline("unet")
class UnetPipeline(BasePipeline):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        pipeline_config = config.get("pipeline", {}).get("config", config)
        self.normalize = pipeline_config.get("normalize", config.get("normalize", True))
        self.weight_bce = pipeline_config.get("weight_bce", config.get("weight_bce", 1.0))
        self.weight_dice = pipeline_config.get("weight_dice", config.get("weight_dice", 1.0))
        self.mean = pipeline_config.get("mean", config.get("mean", [0.485, 0.456, 0.406]))
        self.std = pipeline_config.get("std", config.get("std", [0.229, 0.224, 0.225]))
        self.bce_loss_fn = nn.BCEWithLogitsLoss().to(self.device)

        self.wandb_config = config.get("wandb", {})
        self.enable_wandb_logging = self.wandb_config.get("enabled", False)
        self.wandb_run = None
        self.epoch_start_time = None
        self._last_loss_dict = None

        vis_config = config.get("visualization", {})
        self.enable_visualization = vis_config.get("enabled", True)
        self.val_visual_images = vis_config.get("val_visual_images", 4)
        self.vis_log_frequency = vis_config.get("log_frequency", 1)

        self._train_loss_accum = None
    
    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        image = data["image"]  # [B, C, H, W]
        label = data["label"]  # [B, C, H, W] - 可能是mask或flow_labels
        label_type = data.get("label_type", "mask")

        label_type_str = (
            label_type[0] if isinstance(label_type, (list, tuple)) else label_type
        )
        if label_type_str == "flow_labels":
            mask = label[:, 0:1]  # [B, 1, H, W] - 细胞概率
            flow = label[:, 1:3]  # [B, 2, H, W] - 流场数据
        else:  
            mask = label  # [B, 1, H, W] - 传统掩码
            flow = data.get("flow", None)  # [B, 2, H, W] - 预生成的流场数据

        if isinstance(image, torch.Tensor):
            image = image.float()
            mask = mask.float()
            if flow is not None:
                flow = flow.float()
        elif isinstance(image, np.ndarray):
            # 数据是numpy格式，转换为tensor
            image = torch.from_numpy(image).float()
            mask = torch.from_numpy(mask).float()
            if flow is not None and isinstance(flow, np.ndarray):
                flow = torch.from_numpy(flow).float()
        else:
            raise ValueError(f"不支持的数据类型: {type(image)}")

        image = image.to(self.device)
        mask = (mask > 0).float()
        mask = mask.to(self.device)
        if flow is not None:
            flow = flow.to(self.device)

        if self.normalize:
            image = self._normalize_image(image)

        targets = {"mask": mask}

        return {"input": image, "targets": targets}
    
    def _normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        return image
    
    def _dice_loss(self, inputs, targets, smooth=1):
        """
        :param inputs: 模型预测值 (logits)，形状为 [B, 1, H, W]
        :param targets: 真实标签，形状为 [B, 1, H, W]
        :return: Dice Loss
        """
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(inputs.size(0), -1)
        targets = targets.view(targets.size(0), -1)
        intersection = (inputs * targets).sum(dim=1)
        dice = (2. * intersection + smooth) / (inputs.sum(dim=1) + targets.sum(dim=1) + smooth)
        return 1 - dice.mean()

    def _loss_fn_seg(self, inputs, targets):
        """计算 BCE + Dice 混合损失，返回分项与总损失。"""
        loss_bce = self.bce_loss_fn(inputs, targets)
        loss_dice = self._dice_loss(inputs, targets)
        total_loss = self.weight_bce * loss_bce + self.weight_dice * loss_dice
        return {
            "loss_bce": loss_bce,
            "loss_dice": loss_dice,
            "loss": total_loss,
        }

    def compute_loss(self, outputs: torch.Tensor, targets: Dict) -> torch.Tensor:
        """
        计算损失
        Args:
            outputs: 模型输出，形状为 [B, 1, H, W]
            targets: 真实标签，形状为 [B, 1, H, W]
        Returns:
            torch.Tensor: 损失值
        """
        mask_target = targets["mask"]
        loss_dict = self._loss_fn_seg(outputs, mask_target)
        self._last_loss_dict = loss_dict
        if self.model.training and self._train_loss_accum is not None:
            for key in ("loss_bce", "loss_dice", "loss"):
                self._train_loss_accum[key] += loss_dict[key].item()
            self._train_loss_accum["count"] += 1
        return loss_dict["loss"]

    def _reset_train_loss_accum(self):
        self._train_loss_accum = {
            "loss_bce": 0.0,
            "loss_dice": 0.0,
            "loss": 0.0,
            "count": 0,
        }

    def _train_loss_metrics_from_accum(self) -> Dict[str, float]:
        count = self._train_loss_accum["count"]
        if count == 0:
            return {}
        return {
            key: self._train_loss_accum[key] / count
            for key in ("loss_bce", "loss_dice", "loss")
        }

    def _init_wandb(self, mode: str = "train"):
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
            logger.info("wandb 初始化成功")
        except Exception as e:
            logger.warning(f"wandb 初始化失败: {e}")
            self.enable_wandb_logging = False

    def on_training_start(self, config: Dict[str, Any]):
        super().on_training_start(config)
        if self.enable_wandb_logging:
            self._init_wandb()

    def on_epoch_start(self, epoch: int):
        super().on_epoch_start(epoch)
        self._reset_train_loss_accum()
        if self.enable_wandb_logging:
            self.epoch_start_time = time.time()

    def on_epoch_callback(
        self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]
    ):
        if not self.enable_wandb_logging or self.wandb_run is None:
            return

        global_step = self.get_global_step()
        log_data = {"epoch": epoch, "learning_rate": self.get_current_lr()}

        has_detailed_train = all(
            key in train_metrics for key in ("loss_bce", "loss_dice")
        )
        if has_detailed_train:
            for key in ("loss", "loss_bce", "loss_dice"):
                log_data[f"train/{key}"] = train_metrics[key]
        else:
            accum_metrics = self._train_loss_metrics_from_accum()
            if accum_metrics:
                for key, value in accum_metrics.items():
                    log_data[f"train/{key}"] = value
            elif "loss" in train_metrics:
                log_data["train/loss"] = train_metrics["loss"]

        for key in ("loss", "loss_bce", "loss_dice"):
            if key in val_metrics:
                log_data[f"val/{key}"] = val_metrics[key]

        if self.epoch_start_time is not None:
            log_data["timing/epoch_time"] = time.time() - self.epoch_start_time

        wandb.log(log_data, step=global_step)

    def on_training_completion(self, final_results: Dict[str, Any]):
        super().on_training_completion(final_results)
        if self.enable_wandb_logging and self.wandb_run is not None:
            try:
                wandb.finish()
                logger.info("wandb 会话已关闭")
            except Exception as e:
                logger.warning(f"关闭 wandb 会话失败: {e}")
            finally:
                self.wandb_run = None

    def validate_epoch(
        self, val_loader, use_ema: bool = True, split: str = "val"
    ) -> Dict[str, float]:
        ema_applied = False
        if use_ema and self.ema is not None:
            self.ema.apply_shadow()
            ema_applied = True

        self.model.eval()
        totals = {"loss": 0.0, "loss_bce": 0.0, "loss_dice": 0.0}
        num_batches = 0

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.no_grad():
            for batch in val_loader:
                processed = self.prepare_data(batch)
                inputs = processed["input"]
                targets = processed["targets"]

                with torch.amp.autocast(
                    device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype
                ):
                    predictions = self.model(inputs)
                    self.compute_loss(predictions, targets)

                if self._last_loss_dict is not None:
                    for key in totals:
                        totals[key] += self._last_loss_dict[key].item()
                num_batches += 1

        if ema_applied:
            self.ema.restore()

        metrics = (
            {key: totals[key] / num_batches for key in totals}
            if num_batches > 0
            else {"loss": 0.0, "loss_bce": 0.0, "loss_dice": 0.0}
        )

        should_log_images = (
            split == "val"
            and self.enable_visualization
            and self.enable_wandb_logging
            and self.wandb_run is not None
            and (self.epoch + 1) % self.vis_log_frequency == 0
        )
        if should_log_images:
            self._log_val_visualizations(val_loader)

        return metrics

    @staticmethod
    def _tensor_to_vis_gray(tensor: torch.Tensor) -> np.ndarray:
        arr = tensor.detach().cpu().float().numpy()
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[0] == 1 else arr.mean(axis=0)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
        return np.clip(arr, 0.0, 1.0)

    def _log_val_visualizations(self, val_loader):
        """从验证集随机抽样，记录原图 / target / probability_map / pred_mask。"""
        if len(val_loader) == 0:
            return

        batch_idx = random.randint(0, len(val_loader) - 1)
        n_vis = self.val_visual_images
        log_images = []

        ema_applied = False
        if self.ema is not None:
            self.ema.apply_shadow()
            ema_applied = True

        self.model.eval()
        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        try:
            with torch.no_grad():
                for idx, batch in enumerate(val_loader):
                    if idx != batch_idx:
                        continue

                    processed = self.prepare_data(batch)
                    inputs = processed["input"]
                    mask_target = processed["targets"]["mask"]

                    with torch.amp.autocast(
                        device_type=self.device.type,
                        enabled=amp_enabled,
                        dtype=amp_dtype,
                    ):
                        outputs = self.model(inputs)

                    post = self.postprocess_predictions(outputs)
                    prob_map = post["probability_map"]
                    pred_mask = post["binary_mask"]

                    batch_size = inputs.shape[0]
                    sample_indices = list(range(batch_size))
                    if batch_size > n_vis:
                        sample_indices = random.sample(sample_indices, n_vis)

                    for sample_i in sample_indices:
                        img_in = self._tensor_to_vis_gray(inputs[sample_i])
                        img_gt = mask_target[sample_i, 0].detach().cpu().float().numpy()
                        img_prob = prob_map[sample_i, 0].detach().cpu().float().numpy()
                        img_pred = pred_mask[sample_i, 0].detach().cpu().float().numpy()

                        img_gt = np.clip(img_gt, 0.0, 1.0)
                        img_prob = np.clip(img_prob, 0.0, 1.0)
                        img_pred = np.clip(img_pred, 0.0, 1.0)

                        combined = np.concatenate(
                            [img_in, img_gt, img_prob, img_pred], axis=1
                        )
                        caption = (
                            f"Epoch {self.epoch + 1} sample {sample_i}: "
                            "Input | Target | Prob | Pred"
                        )
                        log_images.append(wandb.Image(combined, caption=caption))
                    break
        finally:
            if ema_applied:
                self.ema.restore()

        if log_images:
            wandb.log({"val/visualization": log_images}, step=self.get_global_step())
    
    def postprocess_predictions(self, outputs: torch.Tensor) -> torch.Tensor:
        """
        后处理模型输出，用于wandb可视化
        Args:
            outputs: 模型输出，形状为 [B, 1, H, W]
        Returns:
            torch.Tensor: 二值化掩码，形状为 [B, 1, H, W]
        """
        probs = torch.sigmoid(outputs)
        masks = (probs > 0.5).float()
        return {
            "binary_mask": masks,
            "probability_map": probs,
            'logits': outputs
        }

    def inference_dataset(self, dataset_name: str, data_loader, output_dir):
        self.model.eval()
        self.logger.info(f"开始推理 {dataset_name} 数据集...")

        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                # 准备数据
                processed_data = self.prepare_data(batch)
                inputs = processed_data["input"].to(self.device)

                # 模型大图推理
                predictions= net_utils.run_net_tiled(
                    self.model,
                    inputs,
                    batch_size=data_loader.batch_size,
                    augment=False,  # 启用 TTA 测试时增强
                    tile_overlap=0.1,
                    bsize=256,
                )
                # 保存结果
                self.save_inference_results(batch, predictions, output_dir, batch_idx)

        self.logger.info(f"{dataset_name} 数据集推理完成")

    def save_inference_results(
        self,
        batch: Dict[str, Any],
        predictions: Any,
        output_dir,
        batch_idx: int,
    ):
        import tifffile

        image_paths = batch.get("image_path", [])
        if not image_paths:
            self.logger.warning(f"批次 {batch_idx} 没有图像路径信息")
            return

        logits = self._as_numpy_logits(predictions)

        for i, image_path in enumerate(image_paths):
            logit_array = self._extract_single_channel(logits, i)
            mask_array = ((logit_array > 0.0) * 255).astype(np.uint8)
            save_path = self._cellprob_output_path(Path(image_path))
            save_path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(str(save_path), mask_array)

            self.logger.info(f"已保存binary mask: {save_path}")

    @staticmethod
    def _as_numpy_logits(predictions: Any) -> np.ndarray:
        if isinstance(predictions, torch.Tensor):
            return predictions.detach().cpu().float().numpy()
        return np.asarray(predictions, dtype=np.float32)

    @staticmethod
    def _extract_single_channel(array: np.ndarray, index: int) -> np.ndarray:
        if array.ndim == 4:
            if array.shape[-1] == 1:
                return array[index, :, :, 0]
            if array.shape[1] == 1:
                return array[index, 0]
        if array.ndim == 3:
            return array[index]
        if array.ndim == 2 and index == 0:
            return array
        raise ValueError(f"不支持的UNet推理输出维度: {array.shape}")

    @staticmethod
    def _cellprob_output_path(image_path: Path) -> Path:
        output_name = f"{image_path.stem}.tif"
        parts = list(image_path.parts)
        for idx in range(len(parts) - 2, -1, -1):
            if parts[idx].lower() in {"image", "images"}:
                parts[idx] = "cellprob"
                return Path(*parts).with_name(output_name)

        return image_path.parent / "cellprob" / output_name
