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
from ...models.registry import register_pipeline

logger = logging.getLogger(__name__)


@register_pipeline("wandb_cellpose")
class WandBCellposePipeline(WandBPipeline, CellposePipeline):
    """带WandB可视化的Cellpose Pipeline"""

    def __init__(self, config: Dict[str, Any]):
        # 先初始化VisualizationPipeline
        WandBPipeline.__init__(self, config)
        # 然后初始化CellposePipeline
        CellposePipeline.__init__(self, config)

    def on_train_step_visualization(
        self, batch_data: Dict[str, Any], metrics: Dict[str, float], step: int
    ):
        """训练步骤可视化"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        # 随机从训练集抽取图片进行可视化
        self.model.eval()

        # 获取训练数据集
        train_dataset = self.data_manager.train_dataset
        train_visual_images = self.train_visual_images

        with torch.no_grad():
            # 随机选择图片索引（使用配置的随机种子）
            total_samples = len(train_dataset)

            # 获取配置中的随机种子
            seed = self.config.get("seed")
            if seed is not None:
                # 使用当前epoch和步数创建组合种子，确保每次可视化都不同但可复现
                combined_seed = hash((seed, self.epoch)) % (2**32)
                np.random.seed(combined_seed)

            random_indices = np.random.choice(
                total_samples,
                size=min(train_visual_images, total_samples),
                replace=False,
            )

            # 准备数据列表
            train_images = []
            train_masks = []
            train_predictions = []

            for idx in random_indices:
                # 直接从数据集获取单张图片
                sample = train_dataset[idx]

                # 准备数据（包含数据增强）
                processed_data = self.prepare_data(sample)
                inputs = processed_data["input"].to(self.device)
                targets = processed_data["targets"]

                # 模型推理
                predictions = self.model(inputs)

                # 后处理预测结果
                postprocessed = self.postprocess_predictions(predictions)

                # 输入图像
                img = inputs[0].cpu().numpy()  # 单张图片，取第一个（也是唯一一个）
                if img.ndim == 3 and img.shape[0] in [1, 3]:
                    img = img[0]  # 取第一个通道
                train_images.append(img)

                # 真实标签
                if isinstance(targets, dict) and "mask" in targets:
                    mask = targets["mask"][0].cpu().numpy()  # 单张图片
                    if mask.ndim == 3 and mask.shape[0] == 1:
                        mask = mask[0]
                    train_masks.append(mask)
                else:
                    train_masks.append(None)

                # 预测结果
                if "cell_probability" in postprocessed:
                    pred = (
                        postprocessed["cell_probability"][0].cpu().numpy()
                    )  # 单张图片
                    if pred.ndim == 3 and pred.shape[0] == 1:
                        pred = pred[0]
                    train_predictions.append(pred)
                else:
                    train_predictions.append(None)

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
