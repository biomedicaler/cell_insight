import torch
import numpy as np
import logging
from typing import Dict, Any, Optional

import wandb

from src.pipeline.wandb_pipeline import WandBPipeline
from .deeplab_pipeline import DeeplabPipeline
from ..models.registry import register_pipeline

logger = logging.getLogger(__name__)


@register_pipeline("wandb_deeplab")
class WandBUnetPipeline(WandBPipeline, DeeplabPipeline):
    def __init__(self, config: Dict[str, Any]):
        # 先初始化VisualizationPipeline
        WandBPipeline.__init__(self, config)
        # 然后初始化CellposePipeline
        DeeplabPipeline.__init__(self, config)

    def compute_loss(
        self, predictions: torch.Tensor, targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        return DeeplabPipeline.compute_loss(self, predictions, targets)

    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        return DeeplabPipeline.postprocess_predictions(self, predictions)
