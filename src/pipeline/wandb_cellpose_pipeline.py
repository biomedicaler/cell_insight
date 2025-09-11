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


