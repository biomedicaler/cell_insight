"""
CSV数据管理器
专门处理CSV格式的数据集，支持常规训练和混合微调模式
"""

import torch
import numpy as np
import random
from pathlib import Path
from typing import Dict, Any, Optional, Union
from torch.utils.data import DataLoader
import logging
from .base_data_manager import BaseDataManager
from .csv_dataset import create_dataloader
from torch.utils.data import ConcatDataset

logger = logging.getLogger(__name__)


def worker_init_fn(worker_id: int, base_seed: Optional[int] = None, epoch: int = 0):
    """
    DataLoader worker初始化函数，为每个worker设置可复现的随机种子

    Args:
        worker_id: worker进程ID
        base_seed: 基础随机种子
        epoch: 当前epoch
    """
    if base_seed is not None:
        # 为每个worker和epoch组合生成唯一种子
        # 使用位运算确保种子分布均匀且可复现
        worker_seed = (base_seed + worker_id + epoch * 1000) % (2**32)

        # 设置所有随机性来源的种子
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

        logger.debug(
            f"Worker {worker_id} (epoch {epoch}) initialized with seed: {worker_seed}"
        )


class WorkerInitFnWrapper:
    """worker初始化函数包装器，用于传递base_seed和epoch"""

    def __init__(self, base_seed: Optional[int] = None):
        self.base_seed = base_seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        """设置当前epoch"""
        self.epoch = epoch

    def __call__(self, worker_id: int):
        """实际的worker初始化函数"""
        worker_init_fn(worker_id, self.base_seed, self.epoch)


class CSVDataManager(BaseDataManager):
    """CSV数据管理器 - CSV格式数据集"""

    def __init__(self, config: Dict[str, Any]):
        """初始化CSV数据管理器

        Args:
            config: 数据配置，应包含CSV相关配置
        """
        super().__init__(config)

        # 设置随机种子
        self.seed = config.get("seed", None)

        # 创建worker初始化函数包装器
        self.worker_init_wrapper = WorkerInitFnWrapper(self.seed)

        # 创建PyTorch生成器用于控制采样顺序
        if self.seed is not None:
            self.generator = torch.Generator()
            self.generator.manual_seed(self.seed)
        else:
            self.generator = None

        # CSV配置
        csv_config = config.get("csv", {})
        data_config = config.get("data", {})

        # CSV文件路径配置（单个CSV文件，通过split参数区分train/val/test）
        self.csv_path = Path(csv_config.get("csv_path", data_config.get("csv_path", "./data/data.csv")))

        # 可选的辅数据集路径（用于混合微调）
        self.secondary_csv = csv_config.get("secondary_csv", None)
        if self.secondary_csv:
            self.secondary_csv = Path(self.secondary_csv)

        # 混合比例配置（如果指定了secondary_csv）
        self.mix_ratio = csv_config.get("mix_ratio", 1.0)

        # CSV列名配置
        self.image_key = csv_config.get("image_key", data_config.get("image_key", "image_path"))
        
        # 标签模式配置（需要在设置target_key之前）
        self.mode = csv_config.get("mode", data_config.get("label_type", "mask"))
        
        # 根据mode自动设置target_key
        if self.mode == 'flow':
            # flow模式：使用flow_path列
            self.target_key = csv_config.get("target_key", data_config.get("target_key", "flow_path"))
        else:
            # mask模式：使用mask_path列
            self.target_key = csv_config.get("target_key", data_config.get("target_key", "mask_path"))
        
        self.weight_key = csv_config.get("weight_key", data_config.get("weight_key", "sample_weight"))

        # 数据根目录
        self.data_root = csv_config.get("data_root", data_config.get("data_root", None))
        if self.data_root:
            self.data_root = Path(self.data_root)

        # 移除重复的mode设置（已经在上面设置了）
        # self.mode = csv_config.get("mode", data_config.get("label_type", "mask"))
        self.imread_flag = csv_config.get("imread_flag", None)  # 默认在CSVDataset中使用cv2.IMREAD_GRAYSCALE

        # 筛选配置
        self.filter_config = csv_config.get("filter_config", data_config.get("filter_config", None))

        # 数据加载器配置
        self.loader_config = config.get("training", config.get("loader", {}))
        self.batch_size = self.loader_config.get("batch_size", 4)
        self.num_workers = self.loader_config.get("num_workers", 4)
        self.shuffle = self.loader_config.get("shuffle", True)

        # 数据变换配置
        self.transform_config = config.get("transform", {})

        # 初始化数据加载器
        self._init_dataloaders()

    def _init_dataloaders(self):
        """初始化数据加载器"""
        try:
            logger.info(
                f"使用CSV数据文件: {self.csv_path} (通过split参数区分train/val/test)"
            )
            if self.secondary_csv:
                logger.info(f"辅数据集文件: {self.secondary_csv} (用于混合微调)")

            logger.info(f"标签模式: {self.mode}")

            # 准备create_dataloader的参数
            dataloader_kwargs = {
                "batch_size": self.batch_size,
                "num_workers": self.num_workers,
                "transform_config": self.transform_config,  # 改为 transform_config
                "image_key": self.image_key,
                "target_key": self.target_key,
                "data_root": self.data_root,
                "mode": self.mode,
                "weight_key": self.weight_key,
                "filter_config": self.filter_config,
                "is_training": True,  # 训练数据加载器使用训练模式
                "seed": self.seed,  # 传递随机种子
            }

            # 添加imread_flag（如果指定）
            if self.imread_flag is not None:
                dataloader_kwargs["imread_flag"] = self.imread_flag

            # 创建训练数据加载器
            train_loader = create_dataloader(
                primary_csv_path=self.csv_path,
                secondary_csv_path=self.secondary_csv,
                mix_ratio=self.mix_ratio,
                split="train",
                worker_init_fn=self.worker_init_wrapper if self.seed is not None else None,
                **dataloader_kwargs
            )

            # 设置generator（如果使用shuffle且没有使用WeightedRandomSampler）
            if self.seed is not None and self.shuffle and self.generator is not None:
                # 注意：如果使用了WeightedRandomSampler，generator可能不起作用
                # 但我们可以尝试设置
                if hasattr(train_loader, 'sampler') and train_loader.sampler is not None:
                    if hasattr(train_loader.sampler, 'generator'):
                        train_loader.sampler.generator = self.generator

            self.train_loader = train_loader

            # 创建验证数据加载器（验证时不需要数据增强）
            val_dataloader_kwargs = dataloader_kwargs.copy()
            val_dataloader_kwargs["is_training"] = False  # 验证数据加载器使用推理模式
            
            val_loader = create_dataloader(
                primary_csv_path=self.csv_path,
                secondary_csv_path=self.secondary_csv,
                mix_ratio=self.mix_ratio,
                split="val",
                worker_init_fn=self.worker_init_wrapper if self.seed is not None else None,
                **val_dataloader_kwargs
            )

            self.val_loader = val_loader

            # 创建测试数据加载器（测试时不需要数据增强）
            test_dataloader_kwargs = dataloader_kwargs.copy()
            test_dataloader_kwargs["is_training"] = False  # 测试数据加载器使用推理模式
            
            test_loader = create_dataloader(
                primary_csv_path=self.csv_path,
                secondary_csv_path=self.secondary_csv,
                mix_ratio=self.mix_ratio,
                split="test",
                worker_init_fn=self.worker_init_wrapper if self.seed is not None else None,
                **test_dataloader_kwargs
            )

            self.test_loader = test_loader

            # 获取数据集信息
            train_samples = len(self.train_loader.dataset) if self.train_loader else 0
            val_samples = len(self.val_loader.dataset) if self.val_loader else 0
            test_samples = len(self.test_loader.dataset) if self.test_loader else 0

            # 更新数据集信息
            self.dataset_info = {
                "type": "csv",
                "train_samples": train_samples,
                "val_samples": val_samples,
                "test_samples": test_samples,
                "csv_path": str(self.csv_path),
                "secondary_csv": str(self.secondary_csv) if self.secondary_csv else None,
                "mix_ratio": self.mix_ratio,
                "mode": self.mode,
                "image_key": self.image_key,
                "target_key": self.target_key,
            }

            logger.info(f"CSV数据管理器初始化完成:")
            logger.info(f"  训练样本: {train_samples}")
            if self.secondary_csv:
                logger.info(f"  训练模式: 混合微调 (主:辅 = 1:{self.mix_ratio})")
            else:
                logger.info(f"  训练模式: 常规训练")
            logger.info(f"  验证样本: {val_samples}")
            logger.info(f"  测试样本: {test_samples}")

        except Exception as e:
            logger.error(f"CSV数据管理器初始化失败: {e}")
            raise

    def create_train_loader(self) -> DataLoader:
        """创建训练数据加载器"""
        return self.train_loader

    def set_epoch(self, epoch: int):
        """设置当前epoch，用于生成可复现的随机种子

        Args:
            epoch: 当前epoch
        """
        # 更新worker初始化函数的epoch
        self.worker_init_wrapper.set_epoch(epoch)

        # 更新生成器种子（为每个epoch生成不同但可复现的采样顺序）
        if self.generator is not None:
            epoch_seed = (self.seed + epoch * 12345) % (2**32)
            self.generator.manual_seed(epoch_seed)

            # 更新sampler的generator（如果存在）
            if self.train_loader and hasattr(self.train_loader, 'sampler'):
                sampler = self.train_loader.sampler
                if sampler is not None and hasattr(sampler, 'generator'):
                    sampler.generator = self.generator

    def create_val_loader(self) -> DataLoader:
        """创建验证数据加载器"""
        return self.val_loader

    def create_test_loader(self) -> DataLoader:
        """创建测试数据加载器"""
        return self.test_loader

    def get_data_stats(self) -> Dict[str, Any]:
        """获取数据统计信息"""
        stats = {
            "train_samples": len(self.train_loader.dataset) if self.train_loader else 0,
            "val_samples": len(self.val_loader.dataset) if self.val_loader else 0,
            "test_samples": len(self.test_loader.dataset) if self.test_loader else 0,
        }
        return stats

    def get_dataset_info(self) -> Dict[str, Any]:
        """获取数据集信息

        Returns:
            Dict[str, Any]: 数据集信息字典
        """
        return self.dataset_info

    def set_training_mode(self, is_training: bool):
        """设置训练模式

        Args:
            is_training: 是否为训练模式
        """
        # 更新所有数据集的状态
        if hasattr(self, 'train_loader') and self.train_loader:
            if hasattr(self.train_loader.dataset, 'set_training_mode'):
                self.train_loader.dataset.set_training_mode(is_training)
            elif isinstance(self.train_loader.dataset, ConcatDataset):
                # 如果是ConcatDataset，需要更新所有子数据集
                for dataset in self.train_loader.dataset.datasets:
                    if hasattr(dataset, 'set_training_mode'):
                        dataset.set_training_mode(is_training)
        
        if hasattr(self, 'val_loader') and self.val_loader:
            if hasattr(self.val_loader.dataset, 'set_training_mode'):
                self.val_loader.dataset.set_training_mode(False)  # 验证集始终使用推理模式
            elif isinstance(self.val_loader.dataset, ConcatDataset):
                for dataset in self.val_loader.dataset.datasets:
                    if hasattr(dataset, 'set_training_mode'):
                        dataset.set_training_mode(False)
        
        if hasattr(self, 'test_loader') and self.test_loader:
            if hasattr(self.test_loader.dataset, 'set_training_mode'):
                self.test_loader.dataset.set_training_mode(False)  # 测试集始终使用推理模式
            elif isinstance(self.test_loader.dataset, ConcatDataset):
                for dataset in self.test_loader.dataset.datasets:
                    if hasattr(dataset, 'set_training_mode'):
                        dataset.set_training_mode(False)
        
        logger.info(f"CSV数据管理器训练模式已设置为: {'训练' if is_training else '推理'}")

    def set_visualization_mode(self):
        """设置为可视化模式（训练时使用，带数据增强）"""
        self.set_training_mode(True)
        logger.info("已设置为可视化模式（CSV数据集的数据变换在创建时已固定）")

    def set_inference_mode(self):
        """设置为推理模式（最终推理时使用，不带数据增强）"""
        self.set_training_mode(False)
        logger.info("已设置为推理模式")

