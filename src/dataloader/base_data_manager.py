"""
数据管理器基类
定义数据管理器的通用接口和功能
"""

import os
import json
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
from torch.utils.data import DataLoader, Dataset
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseDataManager(ABC):
    """数据管理器基类"""

    def __init__(self, config: Dict[str, Any]):
        """初始化数据管理器

        Args:
            config: 数据配置
        """
        self.config = config
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.dataset_info = {}

    def set_training_mode(self, is_training: bool):
        """Only the training split may use training-time transforms."""
        def set_mode(dataset, enabled):
            if hasattr(dataset, "datasets"):
                for child in dataset.datasets:
                    set_mode(child, enabled)
            elif hasattr(dataset, "set_training_mode"):
                dataset.set_training_mode(enabled)

        for split in ("train", "val", "test"):
            loader = getattr(self, f"{split}_loader", None)
            if loader is not None:
                set_mode(loader.dataset, bool(is_training and split == "train"))

    def set_inference_mode(self):
        self.set_training_mode(False)

    @abstractmethod
    def create_train_loader(self) -> DataLoader:
        """创建训练数据加载器"""
        pass

    @abstractmethod
    def create_val_loader(self) -> DataLoader:
        """创建验证数据加载器"""
        pass

    @abstractmethod
    def create_test_loader(self) -> DataLoader:
        """创建测试数据加载器"""
        pass

    def get_sample_data(
        self, data_info: Dict[str, Any], max_samples: int = 5
    ) -> List[Dict[str, Any]]:
        """获取样本数据用于可视化

        Args:
            data_info: 数据信息字典
            max_samples: 最大样本数

        Returns:
            List[Dict[str, Any]]: 样本数据列表
        """
        samples = []
        try:
            # 这里可以根据具体的数据管理器实现来获取样本
            # 默认实现返回空列表
            logger.info(f"获取样本数据: {max_samples} 个样本")
        except Exception as e:
            logger.error(f"获取样本数据失败: {e}")

        return samples

    def save_dataset_info(self, filepath: Union[str, Path]):
        """保存数据集信息到文件

        Args:
            filepath: 保存路径
        """
        try:
            filepath = Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(self.dataset_info, f, indent=2, ensure_ascii=False)

            logger.info(f"数据集信息已保存到: {filepath}")
        except Exception as e:
            logger.error(f"保存数据集信息失败: {e}")

    def load_dataset_info(self, filepath: Union[str, Path]) -> Dict[str, Any]:
        """从文件加载数据集信息

        Args:
            filepath: 文件路径

        Returns:
            Dict[str, Any]: 数据集信息
        """
        try:
            filepath = Path(filepath)
            if not filepath.exists():
                logger.warning(f"数据集信息文件不存在: {filepath}")
                return {}

            with open(filepath, "r", encoding="utf-8") as f:
                self.dataset_info = json.load(f)

            logger.info(f"数据集信息已从 {filepath} 加载")
            return self.dataset_info
        except Exception as e:
            logger.error(f"加载数据集信息失败: {e}")
            return {}

    def get_data_stats(self) -> Dict[str, Any]:
        """获取数据统计信息

        Returns:
            Dict[str, Any]: 数据统计信息
        """
        stats = {
            "train_samples": len(self.train_loader.dataset) if self.train_loader else 0,
            "val_samples": len(self.val_loader.dataset) if self.val_loader else 0,
            "test_samples": len(self.test_loader.dataset) if self.test_loader else 0,
        }
        return stats

    def validate_data(self) -> bool:
        """验证数据完整性

        Returns:
            bool: 数据是否有效
        """
        try:
            # 检查训练数据加载器是否存在（必须）
            if not self.train_loader:
                logger.error("训练数据加载器未初始化")
                return False

            # 检查训练数据集是否为空（必须）
            if len(self.train_loader.dataset) == 0:
                logger.error("训练数据集为空")
                return False

            # val和test可以为空，只检查是否存在（不是None）
            if self.val_loader is not None and len(self.val_loader.dataset) == 0:
                logger.warning("验证集为空，训练时将跳过验证步骤")
            if self.test_loader is not None and len(self.test_loader.dataset) == 0:
                logger.warning("测试集为空")

            logger.info("数据验证通过")
            return True
        except Exception as e:
            logger.error(f"数据验证失败: {e}")
            return False

    def get_loader_info(self) -> Dict[str, Any]:
        """获取数据加载器信息

        Returns:
            Dict[str, Any]: 加载器信息
        """
        info = {
            "train_loader": {
                "exists": self.train_loader is not None,
                "batch_size": (
                    self.train_loader.batch_size if self.train_loader else None
                ),
                "num_workers": (
                    self.train_loader.num_workers if self.train_loader else None
                ),
                "shuffle": (
                    self.train_loader.dataset.shuffle
                    if hasattr(self.train_loader.dataset, "shuffle")
                    else None
                ),
            },
            "val_loader": {
                "exists": self.val_loader is not None,
                "batch_size": self.val_loader.batch_size if self.val_loader else None,
                "num_workers": self.val_loader.num_workers if self.val_loader else None,
            },
            "test_loader": {
                "exists": self.test_loader is not None,
                "batch_size": self.test_loader.batch_size if self.test_loader else None,
                "num_workers": (
                    self.test_loader.num_workers if self.test_loader else None
                ),
            },
        }
        return info
