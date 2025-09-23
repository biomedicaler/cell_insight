"""
Cellpose Pipeline
专门处理Cellpose模型的Pipeline实现
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional

from src.utils.transforms import normalize_img
from ..base_pipeline import BasePipeline
from ...models.registry import register_pipeline
import logging

logger = logging.getLogger(__name__)


@register_pipeline("cellpose")
class CellposePipeline(BasePipeline):
    """Cellpose Pipeline - 需要流场数据"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.diameter = config.get("diameter", 30.0)
        self.flow_threshold = config.get("flow_threshold", 0.4)
        self.cellprob_threshold = config.get("cellprob_threshold", 0.0)
        self.normalize = config.get("normalize", True)

    def _loss_fn_seg(
        self, lbl: torch.Tensor, y: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """
        Calculates the loss function between true labels lbl and prediction y.

        Args:
            lbl (torch.Tensor): True labels (cellprob, flowsY, flowsX).
            y (torch.Tensor): Predicted values (flowsY, flowsX, cellprob).
            device (torch.device): Device on which the tensors are located.

        Returns:
            torch.Tensor: Loss value.
        """
        criterion = nn.MSELoss(reduction="mean")
        criterion2 = nn.BCEWithLogitsLoss(reduction="mean")
        veci = 5.0 * lbl[:, -2:]
        loss = criterion(y[:, -3:-1], veci)
        loss /= 2.0
        loss2 = criterion2(y[:, -1], (lbl[:, -3] > 0.5).to(y.dtype))
        loss = loss + loss2
        return loss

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

        # Cellpose特定的预处理
        if self.normalize:
            # 使用Cellpose的标准化方法
            image = self._normalize_image(image)

        # 准备目标数据
        targets = {"mask": mask}

        # 添加预生成的流场数据
        if flow is not None:
            targets["flow"] = flow
            logger.debug(f"流场数据形状: {flow.shape}")
        else:
            logger.warning("未找到流场数据，Cellpose模型可能无法正常工作")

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
        flow_target = targets.get("flow", None)

        if flow_target is not None:
            # 准备标签数据 (cellprob, flowsY, flowsX)
            # 注意：Cellpose的标签格式是 [cellprob, flowsY, flowsX]
            lbl = torch.cat(
                [
                    mask_target,  # cellprob
                    flow_target[:, 0:1],  # flowsY
                    flow_target[:, 1:2],  # flowsX
                ],
                dim=1,
            )  # [B, 3, H, W]

            # 使用Cellpose的原始损失函数
            loss = self._loss_fn_seg(lbl, predictions, self.device)
        else:
            # 如果没有流场数据，只计算细胞概率损失
            criterion = nn.BCEWithLogitsLoss(reduction="mean")
            loss = criterion(predictions[:, -1:], mask_target)

        return loss

    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        """后处理Cellpose预测结果

        Args:
            predictions: 模型预测结果 [B, 3, H, W]

        Returns:
            Dict[str, Any]: 后处理后的结果
        """
        # 分离预测结果
        cell_prob = predictions[:, 0:1]
        flow_y = predictions[:, 1:2]
        flow_x = predictions[:, 2:3]

        # 二值化细胞概率
        binary_mask = (cell_prob > self.cellprob_threshold).float()

        return {
            "cell_probability": cell_prob,
            "binary_mask": binary_mask,
            "flow_y": flow_y,
            "flow_x": flow_x,
            "cellprob_threshold": self.cellprob_threshold,
            "flow_threshold": self.flow_threshold,
        }

    def inference_dataset(self, dataset_name: str, data_loader, output_dir):
        """对指定数据集进行推理（Cellpose特定实现）

        Args:
            dataset_name: 数据集名称 ("train", "val", "test")
            data_loader: 数据加载器
            output_dir: 输出目录
        """
        self.model.eval()
        self.logger.info(f"开始推理 {dataset_name} 数据集...")

        # 待实现

        self.logger.info(f"{dataset_name} 数据集推理完成")
