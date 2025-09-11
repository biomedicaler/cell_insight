"""
分割评估指标实现
"""

import numpy as np
from typing import List, Dict, Any
from .base_metrics import BaseMetrics


class SegmentationMetrics(BaseMetrics):
    """分割评估指标"""

    def __init__(self):
        """初始化评估指标

        Args:
            metrics: 要计算的指标列表
        """

    def calculate(
        self, prediction: np.ndarray, ground_truth: np.ndarray
    ) -> Dict[str, float]:
        """计算所有指标

        Args:
            prediction: 预测结果
            ground_truth: 真实标签

        Returns:
            Dict[str, float]: 所有指标结果
        """
        return self.calculate_all(prediction, ground_truth)

    def calculate_all(
        self, prediction: np.ndarray, ground_truth: np.ndarray
    ) -> Dict[str, float]:
        """计算所有指标
        Args:
            prediction: 预测结果
            ground_truth: 真实标签

        Returns:
            Dict[str, float]: 所有指标结果
        """
        # todo 将指标计算的代码全部迁移至此

        return

    def calculate_part(
        self, prediction: np.ndarray, ground_truth: np.ndarray, metric: list
    ) -> float:
        """计算部分指标

        Args:
            prediction: 预测结果
            ground_truth: 真实标签
            metric: 要计算的指标列表

        Returns:
            Dict[str, float]: 部分指标结果
        """
        return
