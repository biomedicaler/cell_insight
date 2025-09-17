"""
WandB可视化的Cellpose Pipeline
直接继承自WandBPipeline和CellposePipeline，实现WandB+Cellpose功能
"""

import torch
import numpy as np
import logging
from typing import Dict, Any, Optional

import wandb

from src.pipeline.wandb_pipeline import WandBPipeline
from src.visualization.visualization import _generate_sample_visualizations
from .cellpose_pipeline import CellposePipeline
from ..models.registry import register_pipeline

logger = logging.getLogger(__name__)


@register_pipeline("wandb_cellpose")
class WandBCellposePipeline(WandBPipeline, CellposePipeline):
    """带WandB可视化的Cellpose Pipeline"""

    def __init__(self, config: Dict[str, Any]):
        # 先初始化VisualizationPipeline
        WandBPipeline.__init__(self, config)
        # 然后初始化CellposePipeline
        CellposePipeline.__init__(self, config)

    def compute_loss(
        self, predictions: torch.Tensor, targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """计算Cellpose损失"""
        return CellposePipeline.compute_loss(self, predictions, targets)

    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        """后处理Cellpose预测结果"""
        return CellposePipeline.postprocess_predictions(self, predictions)

    def on_train_step_visualization(
        self, batch_data: Dict[str, Any], metrics: Dict[str, float], step: int
    ):
        """训练步骤可视化"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        # 随机从训练集抽取图片进行可视化
        self.model.eval()

        # 获取训练数据加载器
        train_loader = self.data_manager.create_train_loader()

        # 随机抽取指定数量的图片
        train_visual_images = self.train_visual_images

        with torch.no_grad():
            # 随机选择批次
            total_batches = len(train_loader)
            random_batch_idx = np.random.randint(0, total_batches)

            # 获取随机批次的数据
            for i, batch in enumerate(train_loader):
                if i == random_batch_idx:
                    # 准备数据（包含数据增强）
                    processed_data = self.prepare_data(batch)
                    inputs = processed_data["input"].to(self.device)
                    targets = processed_data["targets"]

                    # 模型推理
                    predictions = self.model(inputs)

                    # 后处理预测结果
                    postprocessed = self.postprocess_predictions(predictions)

                    # 转换为numpy数组用于可视化
                    train_images = []
                    train_masks = []
                    train_predictions = []

                    # 限制可视化图片数量
                    num_samples = min(train_visual_images, inputs.shape[0])

                    for j in range(num_samples):
                        # 输入图像
                        img = inputs[j].cpu().numpy()
                        if img.ndim == 3 and img.shape[0] in [1, 3]:
                            img = img[0]  # 取第一个通道
                        train_images.append(img)

                        # 真实标签
                        if isinstance(targets, dict) and "mask" in targets:
                            mask = targets["mask"][j].cpu().numpy()
                            if mask.ndim == 3 and mask.shape[0] == 1:
                                mask = mask[0]
                            train_masks.append(mask)
                        else:
                            train_masks.append(None)

                        # 预测结果
                        if "cell_probability" in postprocessed:
                            pred = postprocessed["cell_probability"][j].cpu().numpy()
                            if pred.ndim == 3 and pred.shape[0] == 1:
                                pred = pred[0]
                            train_predictions.append(pred)
                        else:
                            train_predictions.append(None)

                    break

        # 生成可视化
        train_visualizations = _generate_sample_visualizations(
            train_images,
            train_masks,
            train_predictions,
            "Train",
            train_visual_images,
            self.epoch,
            self.get_global_step(),
        )

        # 记录到WandB
        if train_visualizations:
            wandb.log(
                {
                    "train_step/visualization": train_visualizations,
                    "train_step/loss": metrics["loss"],
                },
                step=self.get_global_step(),
            )
        self.model.train()

    
