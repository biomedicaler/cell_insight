"""
通用可视化Pipeline基类
提供可视化功能的抽象接口，具体实现由子类完成
"""

import torch
import numpy as np
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from .metric_pipeline import MetricPipeline
from .instance_metrics_pipeline import InstanceMetricPipeline

logger = logging.getLogger(__name__)


class InstanceVisualizationPipeline(InstanceMetricPipeline, ABC):
    """通用可视化Pipeline基类"""

    def __init__(self, config: Dict[str, Any]):
        """初始化可视化Pipeline

        Args:
            config: 配置字典
        """
        super().__init__(config)

        # 可视化配置
        self.visualization_config = config.get("visualization", {})
        self.enable_visualization = self.visualization_config.get("enabled", True)
        self.log_frequency = self.visualization_config.get("log_frequency", 1)


    @abstractmethod
    def _init_visualization(self):
        """初始化可视化工具（由子类实现）"""
        pass

    @abstractmethod
    def finish(self):
        """完成可视化，清理资源"""
        pass

    @abstractmethod
    def on_train_step_visualization(
        self, batch_data: Dict[str, Any], metrics: Dict[str, float], step: int
    ):
        """训练步骤可视化（由子类实现）

        Args:
            batch_data: 批次数据
            metrics: 训练指标
            step: 当前步数
        """
        pass


    @abstractmethod
    def on_epoch_end_visualization(
        self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]
    ):
        """Epoch结束可视化（由子类实现）

        Args:
            epoch: 当前epoch
            train_metrics: 训练指标
            val_metrics: 验证指标
        """
        pass

    def should_visualize_train_step(self, step: int) -> bool:
        """判断是否应该进行训练步骤可视化"""
        if not self.enable_visualization:
            return False
        return step % self.log_frequency == 0

    def should_visualize_val_step(self, step: int) -> bool:
        """判断是否应该进行验证步骤可视化"""
        if not self.enable_visualization:
            return False
        return step % self.log_frequency == 0

    def should_visualize_epoch_end(self, epoch: int) -> bool:
        """判断是否应该进行epoch结束可视化"""
        if not self.enable_visualization:
            return False
        return True

    # 重写BasePipeline的回调方法
    def on_step_callback(
        self, step: int, batch_data: Dict[str, Any], results: Dict[str, float]
    ):
        """步数回调方法 - 分别调用日志记录和可视化"""
        # Metrics上传（独立于可视化）
        if hasattr(self, 'on_train_step_logging'):
            self.on_train_step_logging(batch_data, results, step)
        
        # 可视化（如果启用）
        if self.should_visualize_train_step(step):
            self.on_train_step_visualization(batch_data, results, step)

    def on_epoch_callback(
        self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]
    ):
        """Epoch回调方法 - 分别调用日志记录和可视化"""
        # Metrics上传（独立于可视化）
        if hasattr(self, 'on_epoch_end_logging'):
            self.on_epoch_end_logging(epoch, train_metrics, val_metrics)
        
        # 可视化（如果启用）
        if self.should_visualize_epoch_end(epoch):
            self.on_epoch_end_visualization(epoch, train_metrics, val_metrics)

    def on_training_completion(self, final_results: Dict[str, Any]):
        """训练完成回调方法 - 完成WandB会话（如果启用）"""
        # 如果启用了WandB日志记录，关闭WandB会话（不依赖可视化）
        if hasattr(self, 'enable_wandb_logging') and self.enable_wandb_logging:
            self.finish()
        elif self.enable_visualization:
            # 兼容旧代码：如果只有可视化配置，也调用finish
            self.finish()

    def on_training_start(self, config: Dict[str, Any]):
        """训练开始前回调方法 - 初始化可视化"""
        if self.enable_visualization:
            self._init_visualization()
