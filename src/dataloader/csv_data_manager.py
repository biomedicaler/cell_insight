"""
CSV数据管理器
专门处理CSV格式的数据集，支持常规训练和混合微调模式
"""

import torch
import numpy as np
import random
import copy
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
    带种子的数据加载器包装器
    确保每个epoch和batch都有不同的随机种子，并处理 ConcatDataset 的情况
    """

    def __init__(self, dataloader: DataLoader):
        self.dataloader = dataloader
        self.current_epoch = 0
        self.batch_size = dataloader.batch_size
        self.dataset = dataloader.dataset

    def __iter__(self) -> Iterator:
        """迭代器，在每个epoch开始时设置epoch（同步到 sampler 和 dataset）"""
        if hasattr(self.dataloader.sampler, 'set_epoch'):
            self.dataloader.sampler.set_epoch(self.current_epoch)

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
        from ..utils.config import resolve_config
        name = config.get("model", {}).get("name") or config.get("pipeline", {}).get("type") or "unet"
        config = resolve_config(name, config)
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

        self.label_type = csv_config.get("label_type", data_config.get("label_type",
                                                                       csv_config.get("mode", "mask")))

        if self.label_type in ['flow', 'flow_labels']:
            self.target_key = csv_config.get("target_key", data_config.get("target_key", "flow_path"))
        else:
            self.target_key = csv_config.get("target_key", data_config.get("target_key", "mask_path"))

        self.weight_key = csv_config.get("weight_key", data_config.get("weight_key", "sample_weight"))

        data_root_value = csv_config.get("data_root", data_config.get("data_root", None))
        if data_root_value == "" or data_root_value is None:
            self.data_root = None
            logger.info("data_root设置为None，将使用CSV中的绝对路径")
        else:
            self.data_root = Path(data_root_value)
            logger.info(f"data_root设置为: {self.data_root}，CSV中的路径将相对于此目录")

        self.filter_config = csv_config.get("filter_config", data_config.get("filter_config", None))

        self.repeat = csv_config.get("repeat", 1)

        self.loader_config = config["training"]
        self.batch_size = self.loader_config.get("batch_size", 4)
        self.num_workers = self.loader_config.get("num_workers", 4)

        self.prefetch_factor = self.loader_config.get("prefetch_factor", 2 if self.num_workers > 0 else None)
        self.persistent_workers = self.loader_config.get("persistent_workers", self.num_workers > 0)
        self.epoch_samples = self.loader_config.get("epoch_samples", None)
        
        # 缓存配置
        cache_config = config.get("cache", {})
        self.enable_cache = cache_config.get("enabled", True)
        self.cache_maxsize = cache_config.get("maxsize", 1000)
        self.cache_memory_mb = cache_config.get("memory_mb", 2048.0)

        self.transform_config = copy.deepcopy(config["transform"])
        preprocessing_config = config.get("preprocessing", {})
        if preprocessing_config:
            self.transform_config["preprocessing"] = preprocessing_config

        self._init_dataloaders()

    def _no_transform_config(self) -> Dict[str, Any]:
        transform_config = copy.deepcopy(self.transform_config)
        transform_config["enable_augmentation"] = False
        return transform_config

    def _init_dataloaders(self):
        try:
            logger.info(f"使用CSV数据文件: {self.csv_path}")
            logger.info(f"标签类型: {self.label_type}")
            logger.info(f"训练集每个样本重复次数 (repeat): {self.repeat}")
            logger.info(f"验证集和测试集 repeat: 1 (每个样本只评估一次)")
            logger.info(f"DataLoader配置: num_workers={self.num_workers}, prefetch_factor={self.prefetch_factor}, persistent_workers={self.persistent_workers}")
            if self.epoch_samples is not None:
                logger.info(f"采样配置: epoch_samples={self.epoch_samples} (每个cell_type采样 epoch_samples×sample_weight 个样本)")
            logger.info(f"缓存配置: enabled={self.enable_cache}, maxsize={self.cache_maxsize}, memory_mb={self.cache_memory_mb}")

            dataloader_kwargs = {
                "batch_size": self.batch_size,
                "num_workers": self.num_workers,
                "prefetch_factor": self.prefetch_factor,
                "persistent_workers": self.persistent_workers,
                "transform_config": self.transform_config,
                "image_key": self.image_key,
                "target_key": self.target_key,
                "data_root": self.data_root,
                "label_type": self.label_type,
                "weight_key": self.weight_key,
                "filter_config": self.filter_config,
                "is_training": True,
                "seed": self.seed,
                "repeat": self.repeat,
                "epoch_samples": self.epoch_samples,
                # 缓存配置
                "enable_cache": self.enable_cache,
                "cache_maxsize": self.cache_maxsize,
                "cache_memory_mb": self.cache_memory_mb,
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
            sampler_name = type(raw_train_loader.sampler).__name__
            logger.info("Training sampler=%s, samples/epoch=%s, repeat=%s", sampler_name,
                        len(raw_train_loader.sampler), self.repeat)
            if self.epoch_samples is not None and sampler_name != "SubsamplingEpochSampler":
                logger.warning("training.epoch_samples=%s is not used by %s; grouped sampling requires a single CSV with cell_type and %s",
                               self.epoch_samples, sampler_name, self.weight_key)

            val_dataloader_kwargs = dataloader_kwargs.copy()
            val_dataloader_kwargs["is_training"] = False
            val_dataloader_kwargs["repeat"] = 1
            val_dataloader_kwargs["epoch_samples"] = None

            raw_val_loader = create_dataloader(
                primary_csv_path=self.csv_path,
                secondary_csv_path=None,
                mix_ratio=self.mix_ratio,
                split="val",
                worker_init_fn=self.worker_init_wrapper if self.seed is not None else None,
                **val_dataloader_kwargs
            )

            self.val_loader = SeededDataLoader(raw_val_loader)
            val_samples = len(raw_val_loader.dataset)
            if val_samples == 0:
                logger.warning("验证集为空，训练时将跳过验证步骤")

            test_dataloader_kwargs = dataloader_kwargs.copy()
            test_dataloader_kwargs["is_training"] = False
            test_dataloader_kwargs["repeat"] = 1
            test_dataloader_kwargs["epoch_samples"] = None
            test_dataloader_kwargs["transform_config"] = self._no_transform_config()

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

            if hasattr(self.train_loader.sampler, 'generator'):
                self.train_loader.sampler.generator = self.generator

        self.train_loader.set_epoch(epoch)
        self.val_loader.set_epoch(epoch)
        self.test_loader.set_epoch(epoch)

    def set_training_mode(self, is_training: bool):
        def _set_mode(dataset, mode):
            if isinstance(dataset, ConcatDataset):
                for ds in dataset.datasets:
                    _set_mode(ds, mode)
            elif hasattr(dataset, 'set_training_mode'):
                dataset.set_training_mode(mode)

        if self.train_loader:
            _set_mode(self.train_loader.dataset, is_training)

        if self.val_loader:
            _set_mode(self.val_loader.dataset, False)
        if self.test_loader:
            _set_mode(self.test_loader.dataset, False)

        logger.info(f"CSV数据管理器训练模式已设置为: {'训练' if is_training else '推理'}")

    def set_visualization_mode(self):
        self.set_training_mode(True)

    def set_inference_mode(self):
        self.set_training_mode(False)
        self._rebuild_loaders_for_inference()
    
    def _rebuild_loaders_for_inference(self):
        """推理时重建 train/val/test loader：全量遍历、无子采样、无transform、repeat=1"""
        inference_transform = self._no_transform_config()
        inference_transform["target_size"] = None
        inference_kwargs = {
            "batch_size": 1,
            "num_workers": self.num_workers,
            "prefetch_factor": self.prefetch_factor,
            "persistent_workers": self.persistent_workers,
            "transform_config": inference_transform,
            "image_key": self.image_key,
            "target_key": self.target_key,
            "data_root": self.data_root,
            "label_type": self.label_type,
            "weight_key": self.weight_key,
            "filter_config": self.filter_config,
            "is_training": False,
            "seed": self.seed,
            "repeat": 1,
            "epoch_samples": None,
            "enable_cache": self.enable_cache,
            "cache_maxsize": self.cache_maxsize,
            "cache_memory_mb": self.cache_memory_mb,
        }

        raw_train_loader = self._create_inference_loader("train", inference_kwargs)
        raw_val_loader = self._create_inference_loader("val", inference_kwargs)
        raw_test_loader = self._create_inference_loader("test", inference_kwargs)

        self.train_loader = SeededDataLoader(raw_train_loader)
        self.val_loader = SeededDataLoader(raw_val_loader)
        self.test_loader = SeededDataLoader(raw_test_loader)
        logger.info(
            "已为推理重建 train/val/test loader: "
            f"train={len(raw_train_loader.dataset)}, "
            f"val={len(raw_val_loader.dataset)}, "
            f"test={len(raw_test_loader.dataset)} 样本, "
            "is_training=False, repeat=1, 无子采样, 无transform"
        )

    def _create_inference_loader(self, split: str, inference_kwargs: Dict[str, Any]) -> DataLoader:
        return create_dataloader(
            primary_csv_path=self.csv_path,
            secondary_csv_path=None,
            mix_ratio=self.mix_ratio,
            split=split,
            worker_init_fn=self.worker_init_wrapper if self.seed is not None else None,
            **inference_kwargs
        )

    def log_cache_stats(self):
        """打印缓存统计信息"""
        if not self.enable_cache:
            logger.info("缓存未启用")
            return
        
        if self.train_loader and hasattr(self.train_loader, 'dataset'):
            dataset = self.train_loader.dataset
            if isinstance(dataset, ConcatDataset):
                for i, ds in enumerate(dataset.datasets):
                    if hasattr(ds, 'log_cache_stats'):
                        logger.info(f"数据集 {i} 缓存统计:")
                        ds.log_cache_stats()
                        break
            elif hasattr(dataset, 'log_cache_stats'):
                dataset.log_cache_stats()
    
    def clear_cache(self):
        """清空所有缓存"""
        from .csv_dataset import clear_all_caches
        clear_all_caches()
        logger.info("已清空所有图像缓存")
