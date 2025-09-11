"""
模型基类实现
"""

import torch
import torch.nn as nn
from typing import Dict, Any
import numpy as np
from .registry import AutoModelMeta


class BaseModel(nn.Module, metaclass=AutoModelMeta):
    """模型基类"""

    def __init__(self, config: dict):
        """初始化模型

        Args:
            config: 模型配置字典
        """
        super().__init__()
        self.config = config

    def _build_model(self) -> None:
        """构建模型架构"""
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入张量

        Returns:
            torch.Tensor: 输出张量
        """
        raise NotImplementedError("Subclasses must implement forward method")

    def get_model_info(self) -> dict:
        """获取模型信息

        Returns:
            dict: 模型信息字典
        """
        return {
            "model_name": self.__class__.__name__,
            "config": self.config,
            "num_parameters": self.count_parameters(),
            "model_size_mb": self._get_model_size_mb(),
        }

    def count_parameters(self) -> int:
        """计算模型参数数量

        Returns:
            int: 参数数量
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _get_model_size_mb(self) -> float:
        """获取模型大小（MB）

        Returns:
            float: 模型大小（MB）
        """
        param_size = 0
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()

        buffer_size = 0
        for buffer in self.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()

        size_all_mb = (param_size + buffer_size) / 1024**2
        return size_all_mb

    def get_device(self) -> torch.device:
        """获取模型所在设备

        Returns:
            torch.device: 设备
        """
        return next(self.parameters()).device

    def to_device(self, device: torch.device) -> "BaseModel":
        """将模型移动到指定设备

        Args:
            device: 目标设备

        Returns:
            BaseModel: 模型实例
        """
        return self.to(device)
