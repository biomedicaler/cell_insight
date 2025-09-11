"""
COCO数据管理器
专门处理LiveCell COCO格式数据集
"""

import torch
from pathlib import Path
from typing import Dict, Any
from torch.utils.data import DataLoader
import logging
from .base_data_manager import BaseDataManager

logger = logging.getLogger(__name__)


class LiveCellCOCODataManager(BaseDataManager):
    """LiveCell COCO格式数据管理器"""

    def __init__(self, config: Dict[str, Any]):
        """初始化LiveCell COCO数据管理器

        Args:
            config: 数据配置，应包含COCO相关配置
        """
        super().__init__(config)
        self.coco_config = config.get("coco", {})
        self.data_dir = Path(self.coco_config.get("data_dir", "./data"))

        # 数据加载器配置
        self.loader_config = config.get("loader", {})
        self.batch_size = self.loader_config.get("batch_size", 8)
        self.num_workers = self.loader_config.get("num_workers", 4)
        self.shuffle = self.loader_config.get("shuffle", True)
        self.seed = self.loader_config.get("seed", 0)

        # 初始化数据加载器
        self._init_dataloader()

    def _init_dataloader(self):
        """初始化数据加载器"""
        try:
            from .coco_dataset import create_coco_dataloaders

            # 创建COCO数据加载器
            self.train_loader, self.val_loader, self.test_loader = (
                create_coco_dataloaders(
                    data_dir=self.data_dir,
                    batch_size=self.batch_size,
                    num_workers=self.num_workers,
                    pin_memory=True,
                    seed=self.seed,
                )
            )

            # 获取数据集信息
            train_samples = len(self.train_loader.dataset) if self.train_loader else 0
            val_samples = len(self.val_loader.dataset) if self.val_loader else 0
            test_samples = len(self.test_loader.dataset) if self.test_loader else 0

            # 更新数据集信息
            self.dataset_info = {
                "type": "livecell_coco",
                "train_samples": train_samples,
                "val_samples": val_samples,
                "test_samples": test_samples,
                "data_dir": str(self.data_dir),
                "format": "COCO",
            }

            logger.info(
                f"LiveCell COCO数据管理器初始化完成: 训练={train_samples}, "
                f"验证={val_samples}, 测试={test_samples}"
            )

        except Exception as e:
            logger.error(f"LiveCell COCO数据管理器初始化失败: {e}")
            raise

    def create_train_loader(self) -> DataLoader:
        """创建训练数据加载器"""
        return self.train_loader

    def create_val_loader(self) -> DataLoader:
        """创建验证数据加载器"""
        return self.val_loader

    def create_test_loader(self) -> DataLoader:
        """创建测试数据加载器"""
        return self.test_loader
