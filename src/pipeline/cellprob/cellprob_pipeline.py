"""
Cellpose Pipeline
专门处理Cellpose模型的Pipeline实现
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional

from src.utils import net_utils
from src.utils.transforms import normalize_img
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
import logging

logger = logging.getLogger(__name__)


@register_pipeline("cellpose_prob")
class CellprobPipeline(BasePipeline):
    """Cellpose Pipeline - 需要流场数据"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        # 从 pipeline.config 读取参数，如果没有则使用默认值
        pipeline_config = config.get("pipeline", {}).get("config", {})
        
        self.diameter = pipeline_config.get("diameter", 30.0)
        self.flow_threshold = pipeline_config.get("flow_threshold", 0.4)
        self.cellprob_threshold = pipeline_config.get("cellprob_threshold", 0.0)
        self.normalize = pipeline_config.get("normalize", True)

    def _loss_fn_cellprob_only(self, lbl, y, device):
        """
        Calculates only the cell probability loss between true labels lbl and prediction y.
        Assumes fixed input format: [B, 1, H, W] for both lbl and y.

        Args:
            lbl (torch.Tensor): True labels [B, 1, H, W].
            y (torch.Tensor): Predicted cell probability logits [B, 1, H, W].
            device (torch.device): Device on which the tensors are located.

        Returns:
            torch.Tensor: Cell probability loss value (BCE loss).

        """
        criterion2 = nn.BCEWithLogitsLoss(reduction="mean")

        # Both inputs are [B, 1, H, W], squeeze to [B, H, W] for loss calculation
        cell_prob_gt = (lbl.squeeze(1) > 0.5).float()  # [B, H, W]
        cell_prob_pred = y.squeeze(1)  # [B, H, W]

        loss2 = criterion2(cell_prob_pred, cell_prob_gt)
        return loss2

    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """准备Cellpose数据

        Args:
            data: 原始数据字典，包含 'image', 'mask', 'flow' 等

        Returns:
            Dict[str, Any]: 处理后的数据
        """
        # 从DataManager获取的数据格式
        image = data["image"]  # [B, C, H, W]
        label = data["label"]  # [B, C, H, W] - 可能是mask或flow_labels
        label_type = data.get("label_type", "mask")

        # 根据标签类型处理数据
        # label_type 是批次中的列表，取第一个元素判断类型
        label_type_str = (
            label_type[0] if isinstance(label_type, (list, tuple)) else label_type
        )
        if label_type_str == "flow_labels":
            # flow_labels格式: [cell_prob, flow_y, flow_x]
            mask = label[:, 0:1]  # [B, 1, H, W] - 细胞概率
            flow = label[:, 1:3]  # [B, 2, H, W] - 流场数据
        else:  # mask
            mask = label  # [B, 1, H, W] - 传统掩码
            flow = data.get("flow", None)  # [B, 2, H, W] - 预生成的流场数据

        # 检查数据格式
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

        # 确保数据在正确的设备上
        image = image.to(self.device)
        mask = mask.to(self.device)
        if flow is not None:
            flow = flow.to(self.device)

        # 预处理
        if self.normalize:
            # 标准化
            image = self._normalize_image(image)

        # 准备目标数据
        targets = {"mask": mask}

        return {"input": image, "targets": targets}

    def _normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        """Cellpose图像标准化"""
        # 将Tensor转换为NumPy进行标准化，然后转回Tensor
        image_np = image.detach().cpu().numpy()
        normalized_np = normalize_img(image_np, normalize=True, axis=0)

        # 将1通道图像转换为3通道（Cellpose期望3通道输入）
        if normalized_np.shape[1] == 1:  # [B, 1, H, W]
            # 复制单通道到3个通道
            normalized_np = np.repeat(normalized_np, 3, axis=1)  # [B, 3, H, W]

        return torch.from_numpy(normalized_np).to(image.device)

    def compute_loss(
        self, predictions: torch.Tensor, targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """计算Cellpose损失

        Args:
            predictions: 模型预测结果 [B, 3, H, W] (flow_y, flow_x, cell_prob)
            targets: 目标数据字典

        Returns:
            torch.Tensor: 损失值
        """
        mask_target = targets["mask"]

        # 使用Cellpose的原始损失函数
        loss = self._loss_fn_cellprob_only(mask_target, predictions, self.device)

        return loss

    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        cell_prob = predictions[:, 0:1]

        # 判斷 cell_prob 的型別
        if isinstance(cell_prob, torch.Tensor):
            # 如果是 PyTorch Tensor，使用 .float()
            binary_mask = (cell_prob > self.cellprob_threshold).float()
        else:
            # 否則，假設是 NumPy 陣列，使用 .astype()
            binary_mask = (cell_prob > self.cellprob_threshold).astype(np.float32)

        return {
            "cell_probability": cell_prob,
            "binary_mask": binary_mask,
            "cellprob_threshold": self.cellprob_threshold,
        }

    def inference_dataset(self, dataset_name: str, data_loader, output_dir):
        """对指定数据集进行推理（Cellprob特定实现）

        Args:
            dataset_name: 数据集名称 ("train", "val", "test")
            data_loader: 数据加载器
            output_dir: 输出目录
        """
        self.model.eval()
        self.logger.info(f"开始推理 {dataset_name} 数据集...")

        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                # 准备数据
                processed_data = self.prepare_data(batch)
                inputs = processed_data["input"].to(self.device)

                # 模型大图推理
                predictions = net_utils.run_net_tiled(
                    self.model,
                    inputs,
                    batch_size=data_loader.batch_size,
                    augment=True,  # 启用 TTA 测试时增强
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
        """保存推理结果（Cellprob特定实现）- 只保存mask

        Args:
            batch: 原始批次数据
            predictions: 模型预测结果
            output_dir: 输出目录
            batch_idx: 批次索引
        """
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
        cell_prob = predictions[:, :, :, 0:1]
        mask = ((cell_prob > self.cellprob_threshold) * 255).astype(np.uint8)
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
