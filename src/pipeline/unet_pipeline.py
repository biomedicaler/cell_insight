"""
unet等输入、输出、损失都一致的模型 Pipeline
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional

from src.utils import net_utils
from .base_pipeline import BasePipeline
from ..models.registry import register_pipeline
import logging
import torchvision.transforms.functional as TF

logger = logging.getLogger(__name__)


@register_pipeline("unet")
class UnetPipeline(BasePipeline):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.normalize = config.get("normalize", True)
        self.weight_bce = config.get("weight_bce", 1.0)
        self.weight_dice = config.get("weight_dice", 1.0)
        self.mean = config.get("mean", [0.485, 0.456, 0.406])
        self.std = config.get("std", [0.229, 0.224, 0.225])
        self.bce_loss_fn = nn.BCEWithLogitsLoss().to(self.device)
    
    def prepare_data(self, batch_data: Dict[str, Any]) -> Dict[str, Any]:
        """准备数据，预处理图像.dataloader已经做了dataAugmentation"""
        """图像是什么就是什么，所以需要判断是否是灰度图像 or RGB图像，做转换"""
        """这里做归一化"""
        image = batch_data['image'].to(self.device)
        label = batch_data['label'].to(self.device)
        if image.shape[1] == 1:
            image = image.repeat(1, 3, 1, 1) 

        if self.normalize:
            image = TF.normalize(image, self.mean, self.std)

        return {'input': image, 'targets': {'mask': label/torch.max(label)}}
    
    def _dice_loss(self, inputs, targets, smooth=1):
        """
        :param inputs: 模型预测值 (logits)，形状为 [B, 1, H, W]
        :param targets: 真实标签，形状为 [B, 1, H, W]
        :return: Dice Loss
        """
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(inputs.size(0), -1)
        targets = targets.view(targets.size(0), -1)
        intersection = (inputs * targets).sum()
        dice = (2. * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)
        return 1 - dice

    def _loss_fn_seg(self, inputs, targets):
        """
        计算 BCE + Dice 混合损失
        """
        loss_bce = self.bce_loss_fn(inputs, targets)
        loss_dice = self._dice_loss(inputs, targets)
        
        return self.weight_bce * loss_bce + self.weight_dice * loss_dice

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
        flow_target = targets.get("flow", None)
        loss = self._loss_fn_seg(outputs, mask_target)
        # print(loss)
        return loss
    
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
                    augment=False,
                    tile_overlap=0.1,
                    bsize=256,
                )

                # 保存结果
                self.save_inference_results(batch, predictions, output_dir, batch_idx)

        self.logger.info(f"{dataset_name} 数据集推理完成")

    def save_inference_results(
        self,
        batch: Dict[str, Any],
        predictions: Dict[str, Any],
        output_dir,
        batch_idx: int,
    ):
        import cv2
        from pathlib import Path

        # 确保输出目录存在
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 获取图像路径
        image_paths = batch.get("image_path", [])
        if not image_paths:
            self.logger.warning(f"批次 {batch_idx} 没有图像路径信息")
            return
        cell_prob = predictions[:,:,:, 0]
        mask = (cell_prob > 0.5).astype(np.uint8)
        # 只保存binary_mask
        for i, image_path in enumerate(image_paths):
            # 获取原图文件名（不含扩展名）
            original_name = Path(image_path).stem
            if isinstance(mask, torch.Tensor):
                mask_array = mask[i].cpu().numpy()
            else:
                mask_array = mask[i]

            mask_array = mask_array.transpose(2, 0, 1)
            # 处理维度
            if mask_array.ndim == 3 and mask_array.shape[0] == 1:
                mask_array = mask_array[0]  # 去掉通道维度
            # 使用原图文件名保存mask
            mask_filename = f"{original_name}.png"
            cv2.imwrite(
                str(output_dir / mask_filename),
                mask_array,
            )

            self.logger.info(f"已保存mask: {mask_filename}")