import torch
import numpy as np
import logging
from typing import Dict, Any, Optional

import wandb

from src.pipeline.unet.wandb_unet_pipeline import WandBUnetPipeline
from src.visualization.visualization import _generate_sample_visualizations
from .deeplab_pipeline import DeeplabPipeline
from ...models.registry import register_pipeline

logger = logging.getLogger(__name__)


@register_pipeline("wandb_deeplab")
class WandBUnetPipeline(WandBUnetPipeline):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)