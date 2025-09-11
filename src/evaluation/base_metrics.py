"""
评估指标基类
"""

from abc import ABC, abstractmethod
from typing import Dict
import numpy as np


class BaseMetrics(ABC):
    """评估指标基类"""

    @abstractmethod
    def calculate(
        self, prediction: np.ndarray, ground_truth: np.ndarray
    ) -> Dict[str, float]:
        """计算指标

        Args:
            prediction: 预测结果
            ground_truth: 真实标签

        Returns:
            Dict[str, float]: 指标字典
        """
        pass
