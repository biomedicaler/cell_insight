"""
WandB可视化Pipeline实现
继承自VisualizationPipeline，实现WandB可视化功能
"""

import torch
import numpy as np
import wandb
from typing import Dict, Any, Optional, List, Union
import logging

from src.visualization.visualization import _generate_sample_visualizations
from .visualization_pipeline import VisualizationPipeline

logger = logging.getLogger(__name__)


class WandBPipeline(VisualizationPipeline):
    """带WandB可视化的Pipeline基类"""

    def __init__(self, config: Dict[str, Any]):
        """初始化WandB Pipeline

        Args:
            config: 配置字典，应包含wandb相关配置
        """
        super().__init__(config)

        # WandB配置
        self.wandb_config = config.get("wandb", {})
        self.project_name = self.wandb_config.get("project", "cellinsight")
        self.experiment_name = self.wandb_config.get("name", None)
        self.tags = self.wandb_config.get("tags", [])
        self.max_images = self.visualization_config.get("max_images", 1)
        self.train_visual_images = self.visualization_config.get(
            "train_visual_images", 1
        )
        self.val_visual_images = self.visualization_config.get("val_visual_images", 1)
        self.test_visual_images = self.visualization_config.get("test_visual_images", 1)
        self.entity = self.wandb_config.get("entity", None)

        # 训练状态
        self.step_count = 0
        self.epoch_count = 0
        self.wandb_run = None

    def _init_visualization(self):
        """初始化可视化工具"""
        if self.enable_visualization:
            self._init_wandb()

    def _init_wandb(self):
        """初始化wandb"""
        try:
            self.wandb_run = wandb.init(
                project=self.project_name,
                name=self.experiment_name,
                tags=self.tags,
                config=self.config,
                entity=self.entity,
                reinit=True,
            )
            logger.info(f"✅ wandb初始化成功: {self.project_name}")
            self.log_model_info(self.model)
        except Exception as e:
            logger.warning(f"❌ wandb初始化失败: {e}")
            self.enable_visualization = False

    def log_model_info(self, model: torch.nn.Module):
        """记录模型信息

        Args:
            model: 模型实例
        """
        if not self.enable_visualization:
            return

        try:
            # 记录模型参数数量
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )

            wandb.summary.update(
                {
                    "model/total_parameters": total_params,
                    "model/trainable_parameters": trainable_params,
                    "model/model_size_mb": total_params
                    * 4
                    / (1024 * 1024),  # 假设float32
                }
            )

            # 记录模型结构（如果可能）
            try:
                wandb.watch(model, log="gradients", log_freq=100)
            except Exception as e:
                logger.warning(f"记录模型梯度信息失败: {e}")
                pass  # 某些模型可能不支持watch

        except Exception as e:
            logger.warning(f"记录模型信息失败: {e}")

    # 实现VisualizationPipeline的抽象方法
    def finish(self):
        """完成可视化，清理资源"""
        if self.wandb_run is not None:
            try:
                wandb.finish()
                logger.info("✅ wandb会话已关闭")
            except Exception as e:
                logger.warning(f"关闭wandb会话失败: {e}")
            finally:
                self.wandb_run = None

    def on_train_step_visualization(
        self, batch_data: Dict[str, Any], metrics: Dict[str, float], step: int
    ):
        """训练步骤可视化"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        # 使用全局步数进行记录
        wandb.log({"train_step/loss": metrics["loss"]}, step=self.get_global_step())

    def on_epoch_end_visualization(
        self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]
    ):
        """Epoch结束可视化"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        # 获取当前学习率
        current_lr = self.get_current_lr()

        # 准备日志数据
        log_data = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }

        # 记录到wandb
        wandb.log(log_data, step=self.get_global_step())

    def on_val_visualization(self):
        """验证数据可视化 - 子类可重写此方法"""
        pass

    def on_test_visualization(self):
        """测试数据可视化 - 子类可重写此方法"""
        pass

    def __del__(self):
        """析构函数，确保wandb正确关闭"""
        self.finish()
