"""
指标计算Pipeline基类
提供训练和验证过程中的指标计算功能
"""

import torch
import numpy as np
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Union
from .base_pipeline import BasePipeline

logger = logging.getLogger(__name__)


class MetricPipeline(BasePipeline, ABC):
    """指标计算Pipeline基类"""

    def __init__(self, config: Dict[str, Any]):
        """初始化指标计算Pipeline

        Args:
            config: 配置字典
        """
        super().__init__(config)

        # 指标计算配置
        self.metric_config = config.get("metrics", {})
        self.enable_metrics = self.metric_config.get("enabled", True)

    def calculate_batch_metrics(
        self, batch_data: Dict[str, Any], model_output: Dict[str, Any], loss: float
    ) -> Dict[str, float]:
        """计算单个批次的指标

        Args:
            batch_data: 批次数据
            model_output: 模型输出
            loss: 损失值

        Returns:
            批次指标字典
        """
        pass

    def evaluate_dataset(
        self,
        data_loader,
        max_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        """评估整个数据集或部分批次

        Args:
            data_loader: 数据加载器
            max_batches: 最大评估批次数，None表示评估全部

        Returns:
            评估指标字典
        """
        pass
