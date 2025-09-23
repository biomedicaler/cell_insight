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
    
    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        image = data["image"]  # [B, C, H, W]
        label = data["label"]  # [B, C, H, W] - 可能是mask或flow_labels
        label_type = data.get("label_type", "mask")

        label_type_str = (
            label_type[0] if isinstance(label_type, (list, tuple)) else label_type
        )
        if label_type_str == "flow_labels":
            # flow_labels格式: [cell_prob, flow_y, flow_x]
            mask = label[:, 0:1]  # [B, 1, H, W] - 细胞概率
            flow = label[:, 1:3]  # [B, 2, H, W] - 流场数据
        else:  
            mask = label  # [B, 1, H, W] - 传统掩码
            flow = data.get("flow", None)  # [B, 2, H, W] - 预生成的流场数据

        if isinstance(image, torch.Tensor):
            # 数据已经是tensor格式，直接使用
            # 确保数据类型正确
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
        mask = mask.to(self.device)
        if flow is not None:
            flow = flow.to(self.device)

        if self.normalize:
            # 使用Cellpose的标准化方法
            image = self._normalize_image(image)

        targets = {"mask": mask/torch.max(mask)}

        return {"input": image, "targets": targets}
    
    def _normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        image_np = image.detach().cpu().numpy()
        normalized_np = normalize_img(image_np, normalize=True, axis=0)

        if normalized_np.shape[1] == 1:  
            normalized_np = np.repeat(normalized_np, 3, axis=1)  # [B, 3, H, W]

        return torch.from_numpy(normalized_np).to(image.device)
    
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
        cell_prob = predictions
        mask = ((cell_prob > 0.5)*255).astype(np.uint8)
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