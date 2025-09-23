"""
deeplab等输入、输出、损失都一致的模型 Pipeline
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional

from ..base_pipeline import BasePipeline
from ..unet.unet_pipeline import UnetPipeline
from ...models.registry import register_pipeline
import logging
import torchvision.transforms.functional as TF

logger = logging.getLogger(__name__)


@register_pipeline("deeplab")
class DeeplabPipeline(UnetPipeline):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
