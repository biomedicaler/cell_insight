"""
图像数据管理器
专门处理预分割的图像数据集
"""

import torch
import numpy as np
import random
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Iterator
from torch.utils.data import DataLoader
import logging
from .base_data_manager import BaseDataManager
from .image_dataset import ImageDataset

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


class SeededDataLoader:
    """带种子的数据加载器包装器，确保每个epoch和batch都有不同的随机种子"""

    def __init__(self, dataloader: DataLoader, dataset: ImageDataset):
        self.dataloader = dataloader
        self.dataset = dataset
        self.current_epoch = 0
        self.batch_size = dataloader.batch_size

    def __iter__(self) -> Iterator:
        """迭代器，在每个epoch开始时设置epoch"""
        # 设置数据集的当前epoch
        self.dataset.set_epoch(self.current_epoch)

        for batch in self.dataloader:
            yield batch

    def __len__(self) -> int:
        return len(self.dataloader)

    def set_epoch(self, epoch: int):
        """设置当前epoch"""
        self.current_epoch = epoch


class ImageDataManager(BaseDataManager):
    """图像数据管理器 - 预分割数据集"""

    def __init__(self, config: Dict[str, Any]):
        """初始化图像数据管理器

        Args:
            config: 数据配置，应包含图片相关配置
            seed: 随机种子，用于可复现的数据增强。如果为None，则使用当前随机状态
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
        # 优先使用data配置中的路径，如果没有则使用image配置
        data_config = config.get("data", {})
        self.image_config = config.get("image", {})

        # 数据目录配置 - 支持基础目录或分别指定
        base_data_dir = data_config.get("data_dir")
        if base_data_dir:
            # 使用基础目录，train/val/test作为子目录
            base_path = Path(base_data_dir)
            self.train_dir = base_path / "train"
            self.val_dir = base_path / "val"
            self.test_dir = base_path / "test"
        else:
            # 分别指定各个目录
            self.train_dir = Path(
                data_config.get(
                    "train_dir", self.image_config.get("train_dir", "./data/train")
                )
            )
            self.val_dir = Path(
                data_config.get(
                    "val_dir", self.image_config.get("val_dir", "./data/val")
                )
            )
            self.test_dir = Path(
                data_config.get(
                    "test_dir", self.image_config.get("test_dir", "./data/test")
                )
            )

        # 对应的掩码和流场目录（默认在各自分割目录下）
        self.train_mask_dir = data_config.get(
            "train_mask_dir", self.train_dir / "masks"
        )
        self.val_mask_dir = data_config.get("val_mask_dir", self.val_dir / "masks")
        self.test_mask_dir = data_config.get("test_mask_dir", self.test_dir / "masks")

        self.train_flow_dir = data_config.get(
            "train_flow_dir", self.train_dir / "flows"
        )
        self.val_flow_dir = data_config.get("val_flow_dir", self.val_dir / "flows")
        self.test_flow_dir = data_config.get("test_flow_dir", self.test_dir / "flows")

        self.image_extensions = data_config.get(
            "image_formats",
            self.image_config.get(
                "extensions", [".jpg", ".jpeg", ".png", ".tiff", ".tif"]
            ),
        )
        self.label_suffix = data_config.get("label_suffix", ".npy")
        self.label_type = data_config.get("label_type", "flow_labels")

        # 数据加载器配置
        self.loader_config = config.get("training", {})
        self.batch_size = self.loader_config.get("batch_size", 8)
        self.num_workers = self.loader_config.get("num_workers", 4)
        self.shuffle = self.loader_config.get("shuffle", True)

        # 数据变换配置
        self.transform_config = config.get("transform", {})
        # 将 preprocessing 配置添加到 transform_config 中，以便数据集可以访问
        preprocessing_config = config.get("preprocessing", {})
        if preprocessing_config:
            self.transform_config["preprocessing"] = preprocessing_config

        # 初始化数据集
        self._init_datasets()

    def _init_datasets(self):
        """初始化数据集"""
        try:
            # 使用预分割的目录
            logger.info(
                f"使用预分割数据目录 - 训练: {self.train_dir}, 验证: {self.val_dir}, 测试: {self.test_dir}"
            )

            logger.info(f"标签类型: {self.label_type}")

            # 根据标签类型选择标签目录
            if self.label_type == "flow_labels":
                train_label_dir = self.train_flow_dir
                val_label_dir = self.val_flow_dir
                test_label_dir = self.test_flow_dir
            else:  # mask
                train_label_dir = self.train_mask_dir
                val_label_dir = self.val_mask_dir
                test_label_dir = self.test_mask_dir

            self.train_dataset = ImageDataset(
                data_dir=self.train_dir,
                image_extensions=self.image_extensions,
                label_dir=train_label_dir,
                label_suffix=self.label_suffix,
                label_type=self.label_type,
                transform_config=self.transform_config,
                is_training=True,  # 训练集应用数据增强
                seed=self.seed,
            )

            self.val_dataset = ImageDataset(
                data_dir=self.val_dir,
                image_extensions=self.image_extensions,
                label_dir=val_label_dir,
                label_suffix=self.label_suffix,
                label_type=self.label_type,
                transform_config=self.transform_config,
                is_training=True,
                seed=self.seed,
            )

            self.test_dataset = ImageDataset(
                data_dir=self.test_dir,
                image_extensions=self.image_extensions,
                label_dir=test_label_dir,
                label_suffix=self.label_suffix,
                label_type=self.label_type,
                transform_config=self.transform_config,
                is_training=True,
                seed=self.seed,
            )

            # 不再需要设置批次大小，因为种子生成只依赖epoch和idx

            # 创建基础数据加载器
            train_dataloader = DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=self.shuffle,
                num_workers=self.num_workers,
                pin_memory=True,
                worker_init_fn=(
                    self.worker_init_wrapper if self.seed is not None else None
                ),
                generator=(
                    self.generator if self.seed is not None and self.shuffle else None
                ),
            )

            val_dataloader = DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
                worker_init_fn=(
                    self.worker_init_wrapper if self.seed is not None else None
                ),
                generator=None,  # 验证集不需要随机采样
            )

            test_dataloader = DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
                worker_init_fn=(
                    self.worker_init_wrapper if self.seed is not None else None
                ),
                generator=None,  # 测试集不需要随机采样
            )

            # 使用带种子的数据加载器包装器
            self.train_loader = SeededDataLoader(train_dataloader, self.train_dataset)
            self.val_loader = SeededDataLoader(val_dataloader, self.val_dataset)
            self.test_loader = SeededDataLoader(test_dataloader, self.test_dataset)

            # 记录数据集信息
            self.dataset_info = {
                "train_samples": len(self.train_dataset),
                "val_samples": len(self.val_dataset),
                "test_samples": len(self.test_dataset),
                "train_dir": str(self.train_dir),
                "val_dir": str(self.val_dir),
                "test_dir": str(self.test_dir),
                "image_extensions": self.image_extensions,
                "label_suffix": self.label_suffix,
            }

            logger.info(f"数据集初始化完成:")
            logger.info(f"  训练样本: {len(self.train_dataset)}")
            logger.info(f"  验证样本: {len(self.val_dataset)}")
            logger.info(f"  测试样本: {len(self.test_dataset)}")

        except Exception as e:
            logger.error(f"数据集初始化失败: {e}")
            raise

    def create_train_loader(self) -> SeededDataLoader:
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

        # 设置数据加载器包装器的epoch
        self.train_loader.set_epoch(epoch)
        self.val_loader.set_epoch(epoch)
        self.test_loader.set_epoch(epoch)

    def create_val_loader(self) -> DataLoader:
        """创建验证数据加载器"""
        return self.val_loader

    def create_test_loader(self) -> DataLoader:
        """创建测试数据加载器"""
        return self.test_loader

    def set_training_mode(self, is_training: bool):
        """设置数据集训练模式

        Args:
            is_training: 是否为训练模式
        """
        if hasattr(self, "train_dataset"):
            self.train_dataset.set_training_mode(is_training)
        if hasattr(self, "val_dataset"):
            self.val_dataset.set_training_mode(False)
        if hasattr(self, "test_dataset"):
            self.test_dataset.set_training_mode(False)

        logger.info(
            "数据集训练模式已设置: "
            f"train={'训练' if is_training else '推理'}, val=推理, test=推理"
        )

    def set_visualization_mode(self):
        """设置为可视化模式（训练时使用，带数据增强）"""
        self.set_training_mode(True)
        logger.info("已设置为可视化模式（带数据增强）")

    def set_inference_mode(self):
        """设置为推理模式（最终推理时使用，不带数据增强）"""
        self.set_training_mode(False)
        logger.info("已设置为推理模式（不带数据增强）")

    def get_data_stats(self) -> Dict[str, Any]:
        """获取数据统计信息"""
        stats = {
            "train_samples": len(self.train_loader.dataset) if self.train_loader else 0,
            "val_samples": len(self.val_loader.dataset) if self.val_loader else 0,
            "test_samples": len(self.test_loader.dataset) if self.test_loader else 0,
        }
        return stats
