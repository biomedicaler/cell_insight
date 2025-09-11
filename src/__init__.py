"""
CellInsight - 深度学习细胞分割项目

一个基于深度学习的细胞分割项目，专门用于处理显微镜图像中的细胞检测和分割任务。
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# 导入主要模块
from . import dataloader
from . import models
from . import evaluation
from . import visualization
from . import training
from . import utils
from . import pipeline

__all__ = [
    "dataloader",
    "models",
    "evaluation",
    "visualization",
    "training",
    "utils",
    "pipeline",
]
