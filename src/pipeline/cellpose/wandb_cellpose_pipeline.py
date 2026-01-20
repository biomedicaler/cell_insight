"""
WandB可视化的Cellpose Pipeline
直接继承自InstanceWandBPipeline和CellposePipeline，实现WandB+Cellpose功能
"""

import torch
import numpy as np
import logging
import cv2
from pathlib import Path
from typing import Dict, Any, Optional

import wandb

from src.pipeline.instance_wandb_pipeline import InstanceWandBPipeline
from src.visualization.visualization import _generate_sample_visualizations, _generate_sample_visualizations_instance
from .cellpose_pipeline import CellposePipeline
from ...models.registry import register_pipeline

logger = logging.getLogger(__name__)


@register_pipeline("wandb_cellpose")
class WandBCellposePipeline(InstanceWandBPipeline, CellposePipeline):
    """带WandB可视化的Cellpose Pipeline"""

    def __init__(self, config: Dict[str, Any]):
        # 先初始化InstanceWandBPipeline
        InstanceWandBPipeline.__init__(self, config)
        # 然后初始化CellposePipeline
        CellposePipeline.__init__(self, config)

    def _extract_visualization_data_from_dataloader(
        self, dataloader, split_name: str, max_images: int
    ) -> tuple:
        """从数据加载器中抽取可视化数据（使用高效的直接索引方法）

        Args:
            dataloader: 数据加载器（兼容旧接口，实际使用split_name）
            split_name: 数据集分割名称 (Train/Val/Test)
            max_images: 最大可视化图片数量

        Returns:
            tuple: (images, masks, predictions) 用于可视化的数据
        """
        # 使用父类的高效方法
        split_key = split_name.lower()
        return self._extract_visualization_samples_fast(split_key, max_images)

    def on_train_step_visualization(
        self, batch_data: Dict[str, Any], metrics: Dict[str, float], step: int
    ):
        """训练步骤可视化（优化：使用高效的直接索引方法）"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        # 使用高效方法抽取可视化数据（直接索引访问，无需遍历dataloader）
        train_images, train_masks, train_predictions = (
            self._extract_visualization_samples_fast("train", self.train_visual_images)
        )
        val_images, val_masks, val_predictions = (
            self._extract_visualization_samples_fast("val", self.val_visual_images)
        )
        test_images, test_masks, test_predictions = (
            self._extract_visualization_samples_fast("test", self.test_visual_images)
        )

        # 生成可视化
        train_visualizations = _generate_sample_visualizations_instance(
            train_images,
            train_masks,
            train_predictions,
            "Train",
            self.train_visual_images,
            self.epoch,
            self.get_global_step(),
        )

        val_visualizations = _generate_sample_visualizations_instance(
            val_images,
            val_masks,
            val_predictions,
            "Val",
            self.val_visual_images,
            self.epoch,
            self.get_global_step(),
        )
        test_visualizations = _generate_sample_visualizations_instance(
            test_images,
            test_masks,
            test_predictions,
            "Test",
            self.test_visual_images,
            self.epoch,
            self.get_global_step(),
        )

        # 记录可视化图片到WandB
        wandb.log(
            {
                "train_step/visualization": train_visualizations,
                "val_step/visualization": val_visualizations,
                "test_step/visualization": test_visualizations,
            },
            step=self.get_global_step(),
        )
        self.model.train()

    def on_val_visualization(self):
        """验证数据可视化"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        # 使用高效方法抽取可视化数据
        val_images, val_masks, val_predictions = (
            self._extract_visualization_samples_fast("val", self.val_visual_images)
        )

        # 生成可视化
        val_visualizations = _generate_sample_visualizations_instance(
            val_images,
            val_masks,
            val_predictions,
            "Val",
            self.val_visual_images,
            self.epoch,
            self.get_global_step(),
        )

        # 记录到WandB
        if val_visualizations:
            wandb.log(
                {"val/visualization": val_visualizations},
                step=self.get_global_step(),
            )

    def on_test_visualization(self):
        """测试数据可视化"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        # 使用高效方法抽取可视化数据
        test_images, test_masks, test_predictions = (
            self._extract_visualization_samples_fast("test", self.test_visual_images)
        )

        # 生成可视化
        test_visualizations = _generate_sample_visualizations_instance(
            test_images,
            test_masks,
            test_predictions,
            "Test",
            self.test_visual_images,
            self.epoch,
            self.get_global_step(),
        )

        # 记录到WandB
        if test_visualizations:
            wandb.log(
                {"test/visualization": test_visualizations},
                step=self.get_global_step(),
            )
