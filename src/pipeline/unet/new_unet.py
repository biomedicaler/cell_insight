"""
unet等输入、输出、损失都一致的模型 Pipeline
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional

from src.utils import net_utils
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
from src.utils.transforms import normalize_img
import logging

logger = logging.getLogger(__name__)


@register_pipeline("w_unet")
class UnetPipeline(BasePipeline):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        pipeline_config = config.get("pipeline", {}).get("config", {})
        self.normalize = pipeline_config.get("normalize", True)
        self.weight_bce = pipeline_config.get("weight_bce", 1.0)
        self.weight_dice = pipeline_config.get("weight_dice", 1.0)
        self.bce_loss_fn = nn.BCEWithLogitsLoss().to(self.device)

        self.wandb_config = config.get("wandb", {})
        self.enable_wandb_logging = self.wandb_config.get("enabled", True)
        self.wandb_run = None
        self.epoch_start_time = None
    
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
            # 使用Cellpose的标准化方法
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
            'logits': outputs
        }