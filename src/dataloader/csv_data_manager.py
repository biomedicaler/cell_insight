"""
CSV数据管理器
专门处理CSV格式的数据集，支持常规训练和混合微调模式
"""

import torch
import numpy as np
import random
from pathlib import Path
from typing import Dict, Any, Optional, Union, Iterator
from torch.utils.data import DataLoader, ConcatDataset
import logging
from .base_data_manager import BaseDataManager
from .csv_dataset import create_dataloader

logger = logging.getLogger(__name__)


def worker_init_fn(worker_id: int, base_seed: Optional[int] = None, epoch: int = 0):
    """DataLoader worker初始化函数"""
    if base_seed is not None:
        worker_seed = (base_seed + worker_id + epoch * 1000) % (2 ** 32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)


class WorkerInitFnWrapper:
    """worker初始化函数包装器"""

    def __init__(self, base_seed: Optional[int] = None):
        self.base_seed = base_seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __call__(self, worker_id: int):
        worker_init_fn(worker_id, self.base_seed, self.epoch)


class SeededDataLoader:
    """
    带种子的数据加载器包装器 - 与 ImageDataManager 保持一致
    确保每个epoch和batch都有不同的随机种子，并处理 ConcatDataset 的情况
    """

    def __init__(self, dataloader: DataLoader):
        self.dataloader = dataloader
        self.current_epoch = 0
        self.batch_size = dataloader.batch_size
        self.dataset = dataloader.dataset

    def __iter__(self) -> Iterator:
        """迭代器，在每个epoch开始时设置epoch"""
        # 将 epoch 传递给数据集
        if isinstance(self.dataset, ConcatDataset):
            for ds in self.dataset.datasets:
                if hasattr(ds, 'set_epoch'):
                    ds.set_epoch(self.current_epoch)
        elif hasattr(self.dataset, 'set_epoch'):
            self.dataset.set_epoch(self.current_epoch)

        for batch in self.dataloader:
            yield batch

    def __len__(self) -> int:
        return len(self.dataloader)

    def set_epoch(self, epoch: int):
        """设置当前epoch"""
        self.current_epoch = epoch

    @property
    def sampler(self):
        return self.dataloader.sampler


class CSVDataManager(BaseDataManager):
    """CSV数据管理器 - CSV格式数据集"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        self.seed = config.get("seed", None)
        self.worker_init_wrapper = WorkerInitFnWrapper(self.seed)

        if self.seed is not None:
            self.generator = torch.Generator()
            self.generator.manual_seed(self.seed)
        else:
            self.generator = None

        csv_config = config.get("csv", {})
        data_config = config.get("data", {})

        self.csv_path = Path(csv_config.get("csv_path", data_config.get("csv_path", "./data/data.csv")))
        self.secondary_csv = csv_config.get("secondary_csv", None)
        if self.secondary_csv:
            self.secondary_csv = Path(self.secondary_csv)

        self.mix_ratio = csv_config.get("mix_ratio", 1.0)
        self.image_key = csv_config.get("image_key", data_config.get("image_key", "image_path"))

        # 优先使用 label_type，兼容 mode
        self.label_type = csv_config.get("label_type", data_config.get("label_type",
                                                                       csv_config.get("mode", "mask")))

        if self.label_type in ['flow', 'flow_labels']:
            self.target_key = csv_config.get("target_key", data_config.get("target_key", "flow_path"))
        else:
            self.target_key = csv_config.get("target_key", data_config.get("target_key", "mask_path"))

        self.weight_key = csv_config.get("weight_key", data_config.get("weight_key", "sample_weight"))
        # 处理data_root：空字符串应该被视为None（表示使用绝对路径）
        data_root_value = csv_config.get("data_root", data_config.get("data_root", None))
        if data_root_value == "" or data_root_value is None:
            self.data_root = None
            logger.info("data_root设置为None，将使用CSV中的绝对路径")
        else:
            self.data_root = Path(data_root_value)
            logger.info(f"data_root设置为: {self.data_root}，CSV中的路径将相对于此目录")

        self.filter_config = csv_config.get("filter_config", data_config.get("filter_config", None))

        self.repeat = csv_config.get("repeat", 1)

        self.loader_config = config.get("training", config.get("loader", {}))
        self.batch_size = self.loader_config.get("batch_size", 4)
        self.num_workers = self.loader_config.get("num_workers", 4)

        # 数据变换配置
        self.transform_config = config.get("transform", {})
        # 将 preprocessing 配置添加到 transform_config 中，以便数据集可以访问
        preprocessing_config = config.get("preprocessing", {})
        if preprocessing_config:
            self.transform_config["preprocessing"] = preprocessing_config

        self._init_dataloaders()

    def _init_dataloaders(self):
        try:
            logger.info(f"使用CSV数据文件: {self.csv_path}")
            logger.info(f"标签类型: {self.label_type}")
            logger.info(f"训练集每个样本重复次数 (repeat): {self.repeat}")
            logger.info(f"验证集和测试集 repeat: 1 (每个样本只评估一次)")

            dataloader_kwargs = {
                "batch_size": self.batch_size,
                "num_workers": self.num_workers,
                "transform_config": self.transform_config,
                "image_key": self.image_key,
                "target_key": self.target_key,
                "data_root": self.data_root,
                "label_type": self.label_type,  # 传递 label_type
                "weight_key": self.weight_key,
                "filter_config": self.filter_config,
                "is_training": True,
                "seed": self.seed,
                "repeat": self.repeat,
            }

            # 创建原始 Loader
            raw_train_loader = create_dataloader(
                primary_csv_path=self.csv_path,
                secondary_csv_path=self.secondary_csv,
                mix_ratio=self.mix_ratio,
                split="train",
                worker_init_fn=self.worker_init_wrapper if self.seed is not None else None,
                **dataloader_kwargs
            )

            # 使用 SeededDataLoader 包装
            self.train_loader = SeededDataLoader(raw_train_loader)

            val_dataloader_kwargs = dataloader_kwargs.copy()
            val_dataloader_kwargs["is_training"] = False
            val_dataloader_kwargs["repeat"] = 1

            raw_val_loader = create_dataloader(
                primary_csv_path=self.csv_path,
                secondary_csv_path=None,
                mix_ratio=self.mix_ratio,
                split="val",
                worker_init_fn=self.worker_init_wrapper if self.seed is not None else None,
                **val_dataloader_kwargs
            )
            # 验证集也包装，虽然不需要随机，但为了接口一致
            self.val_loader = SeededDataLoader(raw_val_loader)
            val_samples = len(raw_val_loader.dataset)
            if val_samples == 0:
                logger.warning("验证集为空，训练时将跳过验证步骤")

            test_dataloader_kwargs = dataloader_kwargs.copy()
            test_dataloader_kwargs["is_training"] = False
            test_dataloader_kwargs["repeat"] = 1 

            raw_test_loader = create_dataloader(
                primary_csv_path=self.csv_path,
                secondary_csv_path=None,
                mix_ratio=self.mix_ratio,
                split="test",
                worker_init_fn=self.worker_init_wrapper if self.seed is not None else None,
                **test_dataloader_kwargs
            )
            self.test_loader = SeededDataLoader(raw_test_loader)
            test_samples = len(raw_test_loader.dataset)
            if test_samples == 0:
                logger.warning("测试集为空")

            # 更新数据集信息
            self.dataset_info = {
                "type": "csv",
                "train_samples": len(raw_train_loader.dataset),
                "val_samples": val_samples,
                "test_samples": test_samples,
                "csv_path": str(self.csv_path),
                "label_type": self.label_type,
            }

            logger.info("CSV数据管理器初始化完成")

        except Exception as e:
            logger.error(f"CSV数据管理器初始化失败: {e}")
            raise

    def create_train_loader(self) -> SeededDataLoader:
        return self.train_loader

    def create_val_loader(self) -> DataLoader:
        return self.val_loader

    def create_test_loader(self) -> DataLoader:
        return self.test_loader

    def set_epoch(self, epoch: int):
        """设置当前epoch，同步到 worker 和 dataset"""
        self.worker_init_wrapper.set_epoch(epoch)

        if self.generator is not None:
            epoch_seed = (self.seed + epoch * 12345) % (2 ** 32)
            self.generator.manual_seed(epoch_seed)

            # 尝试更新 sampler 的 generator
            if hasattr(self.train_loader.sampler, 'generator'):
                self.train_loader.sampler.generator = self.generator

        # 关键：调用 SeededDataLoader.set_epoch，从而更新 Dataset 内部状态
        self.train_loader.set_epoch(epoch)
        self.val_loader.set_epoch(epoch)
        self.test_loader.set_epoch(epoch)

    def set_training_mode(self, is_training: bool):
        # 辅助函数：递归设置 dataset 模式
        def _set_mode(dataset, mode):
            if isinstance(dataset, ConcatDataset):
                for ds in dataset.datasets:
                    _set_mode(ds, mode)
            elif hasattr(dataset, 'set_training_mode'):
                dataset.set_training_mode(mode)

        if self.train_loader:
            _set_mode(self.train_loader.dataset, is_training)

        # 验证集和测试集始终保持推理模式
        if self.val_loader:
            _set_mode(self.val_loader.dataset, False)
        if self.test_loader:
            _set_mode(self.test_loader.dataset, False)

        logger.info(f"CSV数据管理器训练模式已设置为: {'训练' if is_training else '推理'}")

    def set_visualization_mode(self):
        self.set_training_mode(True)

    def set_inference_mode(self):
        self.set_training_mode(False)