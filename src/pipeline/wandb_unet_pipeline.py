"""
WandB可视化的Unet等模型 Pipeline
直接继承自WandBPipeline和UnetPipeline，实现WandB+Unet功能
"""

import torch
import numpy as np
import logging
from typing import Dict, Any, Optional

import wandb

from src.pipeline.wandb_pipeline import WandBPipeline
from .unet_pipeline import UnetPipeline
from ..models.registry import register_pipeline

logger = logging.getLogger(__name__)


@register_pipeline("wandb_unet")
class WandBUnetPipeline(WandBPipeline, UnetPipeline):
    def __init__(self, config: Dict[str, Any]):
        # 先初始化VisualizationPipeline
        WandBPipeline.__init__(self, config)
        # 然后初始化CellposePipeline
        UnetPipeline.__init__(self, config)

    def compute_loss(
        self, predictions: torch.Tensor, targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        return UnetPipeline.compute_loss(self, predictions, targets)

    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        return UnetPipeline.postprocess_predictions(self, predictions)
