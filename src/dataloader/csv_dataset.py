import torch
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Callable, Tuple
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
from PIL import Image
import logging
import tifffile
from functools import lru_cache
import threading
from collections import OrderedDict

from ..utils.transforms import random_rotate_and_resize, normalize_img

logger = logging.getLogger(__name__)


class ThreadSafeLRUCache:
    """线程安全的LRU缓存，用于缓存已加载的图像数据
    """
    
    def __init__(self, maxsize: int = 1000, max_memory_mb: float = 2048.0):
        """
        Args:
            maxsize: 最大缓存条目数
            max_memory_mb: 最大缓存内存(MB)，超过时会触发淘汰
        """
        self.maxsize = maxsize
        self.max_memory_bytes = max_memory_mb * 1024 * 1024
        self.cache: OrderedDict = OrderedDict()
        self.lock = threading.RLock()
        self.current_memory = 0
        self.hits = 0
        self.misses = 0
    
    def _estimate_size(self, value: np.ndarray) -> int:
        if isinstance(value, np.ndarray):
            return value.nbytes
        return 0
    
    def get(self, key: str) -> Optional[np.ndarray]:
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                self.hits += 1
                return self.cache[key].copy()  # 返回副本避免修改缓存
            self.misses += 1
            return None
    
    def put(self, key: str, value: np.ndarray):
        with self.lock:
            value_size = self._estimate_size(value)
            
            if value_size > self.max_memory_bytes * 0.1:  
                return
            
            while (len(self.cache) >= self.maxsize or 
                   self.current_memory + value_size > self.max_memory_bytes):
                if not self.cache:
                    break
                oldest_key, oldest_value = self.cache.popitem(last=False)
                self.current_memory -= self._estimate_size(oldest_value)
            
            self.cache[key] = value.copy()
            self.current_memory += value_size
    
    def clear(self):
        """清空缓存"""
        with self.lock:
            self.cache.clear()
            self.current_memory = 0
    
    def stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        with self.lock:
            total = self.hits + self.misses
            hit_rate = self.hits / total if total > 0 else 0
            return {
                "size": len(self.cache),
                "memory_mb": self.current_memory / (1024 * 1024),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": hit_rate,
            }


_global_image_cache: Optional[ThreadSafeLRUCache] = None
_global_target_cache: Optional[ThreadSafeLRUCache] = None


def get_image_cache(maxsize: int = 1000, max_memory_mb: float = 2048.0) -> ThreadSafeLRUCache:
    """获取全局图像缓存实例"""
    global _global_image_cache
    if _global_image_cache is None:
        _global_image_cache = ThreadSafeLRUCache(maxsize, max_memory_mb)
        logger.info(f"初始化全局图像缓存: maxsize={maxsize}, max_memory={max_memory_mb}MB")
    return _global_image_cache


def get_target_cache(maxsize: int = 1000, max_memory_mb: float = 1024.0) -> ThreadSafeLRUCache:
    """获取全局标签缓存实例"""
    global _global_target_cache
    if _global_target_cache is None:
        _global_target_cache = ThreadSafeLRUCache(maxsize, max_memory_mb)
        logger.info(f"初始化全局标签缓存: maxsize={maxsize}, max_memory={max_memory_mb}MB")
    return _global_target_cache


def clear_all_caches():
    """清空所有缓存"""
    global _global_image_cache, _global_target_cache
    if _global_image_cache:
        _global_image_cache.clear()
    if _global_target_cache:
        _global_target_cache.clear()
    logger.info("已清空所有图像缓存")


class CSVDataset(Dataset):
    """
    通用 CSV 数据集类 - 与 ImageDataset 接口对齐

    特性：
    - 完全参照 image_dataset.py 的处理流程
    - 支持 mask 和 flow_labels 两种标签模式
    - 输出字典包含 label_type 以兼容 Pipeline
    """

    def __init__(
            self,
            df: pd.DataFrame,
            data_root: Optional[Union[str, Path]] = None,
            image_key: str = 'image_path',
            target_key: str = 'mask_path',
            label_type: str = 'mask', 
            weight_key: str = 'sample_weight',
            transform_config: Optional[Dict[str, Any]] = None,
            is_training: bool = True,
            seed: Optional[int] = None,
            repeat: int = 1,
            enable_cache: bool = True,
            cache_maxsize: int = 1000,
            cache_memory_mb: float = 2048.0,
    ):
        """
        Args:
            df: 已筛选的 DataFrame
            data_root: 数据根目录
            image_key: CSV 中图像路径的列名
            target_key: CSV 中标签路径的列名
            label_type: 标签类型，与 ImageDataset 保持一致
                - 'mask': 读取图片格式掩码
                - 'flow_labels' (或 'flow'): 读取 .npy 流场文件
            weight_key: CSV 中样本权重的列名
            transform_config: 数据变换配置字典
            is_training: 是否为训练模式
            seed: 随机种子
            repeat: 每个样本重复的次数，用于从大图中提取多个不同的patch
            enable_cache: 是否启用LRU缓存（默认True）
            cache_maxsize: 缓存最大条目数
            cache_memory_mb: 缓存最大内存(MB)
        """
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root) if data_root else None
        self.image_key = image_key
        self.target_key = target_key
        if label_type == 'flow':
            self.label_type = 'flow_labels'
        else:
            self.label_type = label_type

        self.weight_key = weight_key
        self.transform_config = transform_config or {}
        self.preprocessing_config = self.transform_config.get("preprocessing", {})
        
        self.is_training = is_training
        self.seed = seed
        self.repeat = repeat

        self.current_epoch = 0

        if image_key not in self.df.columns:
            raise ValueError(f"Required column '{image_key}' not found in DataFrame")
        if target_key not in self.df.columns:
            raise ValueError(f"Required column '{target_key}' not found in DataFrame")

        self._target_size = self.transform_config.get("target_size", (256, 256))
        if isinstance(self._target_size, int):
            self._target_size = (self._target_size, self._target_size)
        self._enable_augmentation = self.transform_config.get("enable_augmentation", True)
        self._normalize = self.preprocessing_config.get("normalize", True)
        self._invert_preprocessing = self.preprocessing_config.get("invert", False)
        
        self._metadata_keys = ['cell_type', 'condition', 'source', 'split']
        self._image_paths = self.df[self.image_key].values
        self._target_paths = self.df[self.target_key].values
        if 'mask_path' in self.df.columns:
            self._mask_paths = self.df['mask_path'].values
        else:
            self._mask_paths = None
        self._metadata_cols = [col for col in self._metadata_keys if col in self.df.columns]
        self._skip_file_check = self.transform_config.get("skip_file_check", True)
        
        # 缓存配置
        self._enable_cache = enable_cache and transform_config.get("enable_cache", True)
        if self._enable_cache:
            self._image_cache = get_image_cache(cache_maxsize, cache_memory_mb)
            self._target_cache = get_target_cache(cache_maxsize, cache_memory_mb // 2)
        else:
            self._image_cache = None
            self._target_cache = None
        
        if self.weight_key in self.df.columns:
            self._sample_weights = self.df[self.weight_key].fillna(1.0).values.astype(np.float32)
        else:
            self._sample_weights = None
        
        # 预缓存metadata
        if self._metadata_cols:
            self._cached_metadata = {
                col: self.df[col].values for col in self._metadata_cols
            }
        else:
            self._cached_metadata = {}

        cache_status = "启用" if self._enable_cache else "禁用"
        logger.info(
            f"CSVDataset initialized: {len(self.df)} samples, repeat={repeat}, "
            f"label_type={self.label_type}, image_key={image_key}, target_key={target_key}, "
            f"is_training={is_training}, cache={cache_status}"
        )

    def _resolve_path(self, rel_path: Union[str, Path, float]) -> Tuple[Path, str]:
        """
        Returns:
            (full_path, full_path_str) 元组
        """
        if pd.isna(rel_path):
            raise ValueError(f"Path is NaN")
        rel_path = str(rel_path)
        if self.data_root:
            full_path = self.data_root / rel_path
            full_path_str = str(full_path)
        else:
            full_path = Path(rel_path)
            full_path_str = rel_path
        if not self._skip_file_check and not full_path.exists():
            raise FileNotFoundError(f"File not found: {full_path}")
        return full_path, full_path_str

    def _load_image(self, rel_path: Union[str, Path, float]) -> np.ndarray:
        full_path, full_path_str = self._resolve_path(rel_path)
        if self._enable_cache and self._image_cache is not None:
            cached = self._image_cache.get(full_path_str)
            if cached is not None:
                return cached
        
        suffix = full_path.suffix.lower()
        if suffix in [".tif", ".tiff"]:
            try:
                image = tifffile.imread(full_path_str)
            except Exception as e:
                raise IOError(f"tifffile 无法加载图像: {full_path}, 错误: {e}")
        else:
            image = cv2.imread(full_path_str, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise IOError(f"cv2.imread 无法加载图像: {full_path}")
            if len(image.shape) == 3 and image.shape[2] >= 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        image = self._normalize_image_channels(image)
        
        if self._enable_cache and self._image_cache is not None:
            self._image_cache.put(full_path_str, image)
        
        return image
    
    def _normalize_image_channels(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            image = np.stack([image, np.zeros_like(image), np.zeros_like(image)], axis=-1)
        elif len(image.shape) == 3:
            num_channels = image.shape[2]
            if num_channels < 3:
                h, w = image.shape[:2]
                result = np.zeros((h, w, 3), dtype=image.dtype)
                result[:, :, :num_channels] = image
                image = result
            elif num_channels > 3:
                image = image[:, :, :3]
        else:
            raise ValueError(f"不支持的图像维度: {image.shape}")
        
        return image

    def _load_target(self, rel_path: Union[str, Path, float]) -> np.ndarray:
        full_path, full_path_str = self._resolve_path(rel_path)

        if self._enable_cache and self._target_cache is not None:
            cached = self._target_cache.get(full_path_str)
            if cached is not None:
                return cached
        
        suffix = full_path.suffix.lower()
        try:
            if self.label_type == 'mask':
                if suffix in [".tif", ".tiff"]:
                    mask = tifffile.imread(full_path_str)
                else:
                    mask = cv2.imread(full_path_str, cv2.IMREAD_UNCHANGED)
                    if mask is None:
                        raise IOError(f"cv2.imread 无法加载mask: {full_path}")
                if len(mask.shape) == 3:
                    mask = mask[:, :, 0]
                result = mask.astype(np.uint16)
            else:  
                labels = np.load(full_path_str)
                if len(labels.shape) == 3 and labels.shape[0] == 3:
                    result = labels.astype(np.float32)
                else:
                    raise ValueError(f"不支持的流场标签格式: {labels.shape}")
            
            if self._enable_cache and self._target_cache is not None:
                self._target_cache.put(full_path_str, result)
            
            return result

        except Exception as e:
            logger.error(f"标签加载失败: {full_path}, 错误: {e}")
            raise

    def _apply_transforms(
            self,
            image: np.ndarray,
            label: np.ndarray,
            epoch: int = 0,
            idx: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:

        if self._target_size is None:
            return image, label

        if not self._enable_augmentation:
            return image, label

        if self.is_training:
            scale_range = self.transform_config.get("scale_range", 1.0)
            do_flip = self.transform_config.get("do_flip", True)
            rotate = self.transform_config.get("rotate", True)
            rescale = self.transform_config.get("rescale", None)
            invert = self.transform_config.get("invert", False)
        else:
            scale_range = 0.0  
            do_flip = False    
            rotate = False
            rescale = None
            invert = False

        if len(image.shape) == 3:
            image_transposed = np.transpose(image, (2, 0, 1))
        else:
            image_transposed = image[np.newaxis, :, :]

        if len(label.shape) == 2:
            label_transposed = label[np.newaxis, :, :]
        else:
            label_transposed = label

        if self.seed is not None:
            combined_seed = (self.seed + epoch * 50000 + idx) % (2 ** 32)
        else:
            combined_seed = None

        imgi, lbl, scale = random_rotate_and_resize(
            X=[image_transposed],
            Y=[label_transposed],
            scale_range=scale_range,
            xy=self._target_size,
            do_flip=do_flip,
            rotate=rotate,
            rescale=rescale,
            random_per_image=True,
            invert=invert,
            seed=combined_seed,
        )

        if imgi[0].shape[0] == 3:
            image = np.transpose(imgi[0], (1, 2, 0))
        else:
            image = imgi[0][0]

        label = lbl[0]

        return image, label

    def set_training_mode(self, is_training: bool):
        self.is_training = is_training
        logger.info(f"数据集训练模式已设置为: {'训练' if is_training else '推理'}")

    def set_epoch(self, epoch: int):
        """设置当前epoch，用于生成可复现的随机种子"""
        self.current_epoch = epoch

    def __len__(self) -> int:
        return len(self.df) * self.repeat

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        actual_idx = idx % len(self.df)
        image_rel_path = self._image_paths[actual_idx]
        target_rel_path = self._target_paths[actual_idx]
        
        if self.data_root:
            data_root_str = str(self.data_root)
            image_path = f"{data_root_str}/{image_rel_path}" if image_rel_path is not None and not pd.isna(image_rel_path) else ""
            label_path = f"{data_root_str}/{target_rel_path}" if target_rel_path is not None and not pd.isna(target_rel_path) else ""
        else:
            image_path = str(image_rel_path) if image_rel_path is not None and not pd.isna(image_rel_path) else ""
            label_path = str(target_rel_path) if target_rel_path is not None and not pd.isna(target_rel_path) else ""

        mask_path = ""
        if self._mask_paths is not None:
            mask_rel_path = self._mask_paths[actual_idx]
            if mask_rel_path is not None and not pd.isna(mask_rel_path):
                mask_path = f"{data_root_str}/{mask_rel_path}" if self.data_root else str(mask_rel_path)

        flows_pred_path = label_path.replace('/flows/', '/flows_pred/', 1) if label_path and '/flows/' in label_path else ""

        image = self._load_image(image_rel_path)
        
        if image.dtype != np.float32:
            image = image.astype(np.float32, copy=False)
        
        image = normalize_img(
            image,
            normalize=self._normalize,
            invert=self._invert_preprocessing,
            axis=-1,
        )

        label = self._load_target(target_rel_path)
        image, label = self._apply_transforms(image, label, self.current_epoch, idx)
        
        if not image.flags['C_CONTIGUOUS']:
            image = np.ascontiguousarray(image)
        image = torch.from_numpy(image).permute(2, 0, 1)

        if len(label.shape) == 2:
            if not label.flags['C_CONTIGUOUS']:
                label = np.ascontiguousarray(label)
            label = torch.from_numpy(label.astype(np.int32, copy=False)).unsqueeze(0)
        else:
            if not label.flags['C_CONTIGUOUS']:
                label = np.ascontiguousarray(label)
            label = torch.from_numpy(label)
        
        if self._cached_metadata:
            metadata = {key: self._cached_metadata[key][actual_idx] for key in self._cached_metadata}
        else:
            metadata = {}
        
        if self._sample_weights is not None:
            sample_weight = float(self._sample_weights[actual_idx])
        else:
            sample_weight = 1.0

        return {
            "image": image,
            "label": label,
            "image_path": image_path,
            "label_path": label_path,
            "mask_path": mask_path,                                      # 硬编码的 mask_path，仅记录地址，不加载图像
            "flows_pred_path": flows_pred_path,                           # 硬编码的 flows_pred_path，仅记录地址，不加载图像
            "label_type": self.label_type,
            "sample_weight": sample_weight,
            "metadata": metadata,
        }

    def get_weights(self) -> torch.Tensor:
        if self._sample_weights is not None:
            weights = torch.from_numpy(self._sample_weights.astype(np.float64))
            if self.repeat > 1:
                weights = weights.repeat(self.repeat)
        else:
            weights = torch.ones(len(self), dtype=torch.double)
        return weights
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        stats = {"cache_enabled": self._enable_cache}
        if self._enable_cache:
            if self._image_cache:
                stats["image_cache"] = self._image_cache.stats()
            if self._target_cache:
                stats["target_cache"] = self._target_cache.stats()
        return stats
    
    def log_cache_stats(self):
        """打印缓存统计信息"""
        if not self._enable_cache:
            logger.info("缓存未启用")
            return
        
        stats = self.get_cache_stats()
        if "image_cache" in stats:
            img_stats = stats["image_cache"]
            logger.info(
                f"图像缓存: size={img_stats['size']}, memory={img_stats['memory_mb']:.1f}MB, "
                f"hit_rate={img_stats['hit_rate']:.2%} (hits={img_stats['hits']}, misses={img_stats['misses']})"
            )
        if "target_cache" in stats:
            tgt_stats = stats["target_cache"]
            logger.info(
                f"标签缓存: size={tgt_stats['size']}, memory={tgt_stats['memory_mb']:.1f}MB, "
                f"hit_rate={tgt_stats['hit_rate']:.2%} (hits={tgt_stats['hits']}, misses={tgt_stats['misses']})"
            )


def create_dataset(
        csv_path: Union[str, Path],
        split: str = 'train',
        data_root: Optional[Union[str, Path]] = None,
        image_key: str = 'image_path',
        target_key: str = 'mask_path',
        label_type: str = 'mask',
        filter_config: Optional[Dict[str, Any]] = None,
        weight_key: str = 'sample_weight',
        transform_config: Optional[Dict[str, Any]] = None,
        is_training: bool = True,
        seed: Optional[int] = None,
        repeat: int = 1,
        enable_cache: bool = True,
        cache_maxsize: int = 1000,
        cache_memory_mb: float = 2048.0,
        **kwargs
) -> CSVDataset:
    """创建CSV数据集
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        raise ValueError(f"Failed to read CSV file: {e}")

    if 'split' in df.columns:
        df = df[df['split'] == split]
        if len(df) == 0:
            if split == 'train':
                raise ValueError(f"No samples found for split '{split}' (train集必须存在)")
            else:
                logger.warning(f"未找到split '{split}'的样本，将创建空数据集")
    else:
        logger.warning("CSV does not contain 'split' column, using all samples")

    if filter_config:
        for col, val in filter_config.items():
            if col not in df.columns:
                continue
            if isinstance(val, list):
                df = df[df[col].isin(val)]
            else:
                df = df[df[col] == val]

    return CSVDataset(
        df=df,
        data_root=data_root,
        image_key=image_key,
        target_key=target_key,
        label_type=label_type,
        weight_key=weight_key,
        transform_config=transform_config,
        is_training=is_training,
        seed=seed,
        repeat=repeat,
        enable_cache=enable_cache,
        cache_maxsize=cache_maxsize,
        cache_memory_mb=cache_memory_mb,
        **kwargs
    )


def create_dataloader(
        primary_csv_path: Union[str, Path],
        secondary_csv_path: Optional[Union[str, Path]] = None,
        mix_ratio: float = 1.0,
        batch_size: int = 16,
        num_workers: int = 4,
        image_key: str = 'image_path',
        target_key: str = 'mask_path',
        data_root: Optional[Union[str, Path]] = None,
        label_type: str = 'mask',
        weight_key: str = 'sample_weight',
        filter_config: Optional[Dict[str, Any]] = None,
        split: str = 'train',
        secondary_split: Optional[str] = None,
        worker_init_fn: Optional[Callable] = None,
        transform_config: Optional[Dict[str, Any]] = None,
        is_training: bool = True,
        seed: Optional[int] = None,
        repeat: int = 1,
        prefetch_factor: Optional[int] = None,
        persistent_workers: bool = False,
        enable_cache: bool = True,
        cache_maxsize: int = 1000,
        cache_memory_mb: float = 2048.0,
        **kwargs
) -> DataLoader:
    """创建高性能 DataLoader
    
    性能优化参数：
        prefetch_factor: 每个 worker 预取的批次数
                        - 默认 None 时使用 PyTorch 默认值 2
                        - 建议值：2-4（隐藏I/O延迟），高延迟存储可设为4-8
        persistent_workers: 是否保持 worker 进程存活
                           - 训练时建议 True（避免重复创建进程开销）
                           - 推理时可以 False
        enable_cache: 是否启用LRU图像缓存（默认True）
                     - repeat>1时强烈建议启用
                     - 可显著减少重复IO
        cache_maxsize: 缓存最大条目数（默认1000）
        cache_memory_mb: 缓存最大内存MB（默认2048）
    
    性能建议：
        1. num_workers: 建议 4-8，不超过CPU核心数
        2. prefetch_factor: 训练时2-4，大图像可设为4-8
        3. persistent_workers: 训练时True，推理时False
        4. enable_cache: repeat>1时必须启用
        5. pin_memory: 已自动启用（GPU训练加速）
    """
    if is_training and prefetch_factor is None and num_workers > 0:
        prefetch_factor = 2  # 训练时默认预取2个batch
    if is_training and num_workers > 0:
        persistent_workers = True  # 训练时默认保持worker存活
    
    ds_primary = create_dataset(
        csv_path=primary_csv_path,
        split=split,
        data_root=data_root,
        image_key=image_key,
        target_key=target_key,
        label_type=label_type,
        filter_config=filter_config,
        weight_key=weight_key,
        transform_config=transform_config,
        is_training=is_training,
        seed=seed,
        repeat=repeat,
        enable_cache=enable_cache,
        cache_maxsize=cache_maxsize,
        cache_memory_mb=cache_memory_mb,
        **kwargs
    )

    n_prim = len(ds_primary)
    if n_prim == 0:
        if split == 'train':
            raise ValueError(f"主数据集为空: {primary_csv_path}, Split: {split} (train集必须存在)")
        else:
            logger.warning(f"Split '{split}'的数据集为空，将创建空DataLoader")
            return DataLoader(
                ds_primary,  # 空数据集
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                worker_init_fn=worker_init_fn,
                prefetch_factor=prefetch_factor if num_workers > 0 else None,
                persistent_workers=persistent_workers and num_workers > 0
            )

    if secondary_csv_path is None:
        return DataLoader(
            ds_primary,
            batch_size=batch_size,
            shuffle=True if is_training else False,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=worker_init_fn,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            persistent_workers=persistent_workers and num_workers > 0
        )

    secondary_split_to_use = secondary_split if secondary_split is not None else split

    ds_secondary = create_dataset(
        csv_path=secondary_csv_path,
        split=secondary_split_to_use,
        data_root=data_root,
        image_key=image_key,
        target_key=target_key,
        label_type=label_type,
        filter_config=filter_config,
        weight_key=weight_key,
        transform_config=transform_config,
        is_training=is_training,
        seed=seed,
        repeat=repeat,
        enable_cache=enable_cache,
        cache_maxsize=cache_maxsize,
        cache_memory_mb=cache_memory_mb,
        **kwargs
    )

    n_sec = len(ds_secondary)
    full_dataset = ConcatDataset([ds_primary, ds_secondary])

    w_sec = (n_prim * mix_ratio) / n_sec
    weights = [1.0] * n_prim + [w_sec] * n_sec
    weights = torch.tensor(weights, dtype=torch.double)

    epoch_samples = int(n_prim * (1 + mix_ratio))

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=epoch_samples,
        replacement=True
    )

    return DataLoader(
        full_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=persistent_workers and num_workers > 0
    )