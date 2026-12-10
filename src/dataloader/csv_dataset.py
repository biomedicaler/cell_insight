import torch
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Callable, Tuple
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler, Sampler
from PIL import Image
import logging
import tifffile
from functools import lru_cache
import threading
from collections import OrderedDict

from ..utils.transforms import (
    random_rotate_and_resize,
    normalize_img,
    random_pixel_degradation,
    channel_shuffle_color_augment,
)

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
    
    def __getstate__(self):
        # Windows spawn must not serialize locks or duplicate a populated cache.
        return {"maxsize": self.maxsize, "max_memory_mb": self.max_memory_bytes / (1024 * 1024)}

    def __setstate__(self, state):
        self.__init__(**state)

    def _estimate_size(self, value) -> int:
        if isinstance(value, np.ndarray):
            return value.nbytes
        if (
            isinstance(value, tuple)
            and len(value) >= 1
            and isinstance(value[0], np.ndarray)
        ):
            return value[0].nbytes
        return 0
    
    def get(self, key: str) -> Optional[Union[np.ndarray, Tuple[np.ndarray, int]]]:
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                self.hits += 1
                v = self.cache[key]
                if isinstance(v, tuple):
                    return (v[0].copy(), int(v[1]))
                return v.copy()
            self.misses += 1
            return None
    
    def put(self, key: str, value: Union[np.ndarray, Tuple[np.ndarray, int]]):
        with self.lock:
            if isinstance(value, tuple) and len(value) == 2:
                arr, meta = value
                value_to_store = (arr.copy(), int(meta))
                value_size = arr.nbytes
            else:
                value_to_store = value.copy()  # type: ignore[union-attr]
                value_size = self._estimate_size(value)
            
            if value_size > self.max_memory_bytes * 0.1:  
                return
            
            while (len(self.cache) >= self.maxsize or 
                   self.current_memory + value_size > self.max_memory_bytes):
                if not self.cache:
                    break
                oldest_key, oldest_value = self.cache.popitem(last=False)
                self.current_memory -= self._estimate_size(oldest_value)
            
            self.cache[key] = value_to_store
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


from .preprocessing import evaluation_channels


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
        if 'cellprob_mask_path' in self.df.columns:
            self._semantic_mask_paths = self.df['cellprob_mask_path'].values
        else:
            self._semantic_mask_paths = None
        self._ratio_values = self.df['ratio'].values if 'ratio' in self.df.columns else None
        self._coverage_values = self.df['coverage'].values if 'coverage' in self.df.columns else None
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

    def _load_image(self, rel_path: Union[str, Path, float]) -> Tuple[np.ndarray, int]:
        """返回 (图像, 转为 3 通道前的源通道数)。"""
        full_path, full_path_str = self._resolve_path(rel_path)
        if self._enable_cache and self._image_cache is not None:
            cached = self._image_cache.get(full_path_str)
            if cached is not None:
                if isinstance(cached, tuple):
                    raw_image, src_num_channels = cached[0], int(cached[1])
                else:
                    raw_image, src_num_channels = cached, -1
                image = self._normalize_image_channels(raw_image)
                if image.dtype != np.float32:
                    image = image.astype(np.float32, copy=False)
                image = normalize_img(
                    image,
                    normalize=self._normalize,
                    invert=self._invert_preprocessing,
                    axis=-1,
                )
                return image, src_num_channels
        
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

        if len(image.shape) == 2:
            src_num_channels = 1
        else:
            src_num_channels = int(image.shape[2])

        if self._enable_cache and self._image_cache is not None:
            self._image_cache.put(full_path_str, (image, src_num_channels))

        image = self._normalize_image_channels(image)

        if image.dtype != np.float32:
            image = image.astype(np.float32, copy=False)
        image = normalize_img(
            image,
            normalize=self._normalize,
            invert=self._invert_preprocessing,
            axis=-1,
        )
        
        return image, src_num_channels
    
    def _normalize_image_channels(self, image: np.ndarray) -> np.ndarray:
        """按训练/推理策略将源图像构造成 H×W×3。"""
        if len(image.shape) == 2:
            image = image[..., np.newaxis]
        if len(image.shape) != 3:
            raise ValueError(f"不支持的图像维度: {image.shape}")

        if not self.is_training:
            return evaluation_channels(image)

        num_channels = image.shape[2]
        if num_channels == 1:
            phase = image[:, :, 0]
            zero = np.zeros_like(phase)
            if self.is_training:
                mode = int(np.random.randint(3))
                if mode == 0:
                    image = np.stack([phase, zero, zero], axis=2)
                elif mode == 1:
                    image = np.stack([phase, phase, zero], axis=2)
                else:
                    image = np.stack([phase, phase, phase], axis=2)
            else:
                image = np.stack([phase, zero, zero], axis=2)
        elif num_channels == 2:
            c0, c1 = image[:, :, 0], image[:, :, 1]
            zero = np.zeros_like(c0)
            if self.is_training:
                mode = int(np.random.randint(4))
                if mode == 0:
                    third = self._channel_average(c0, c1, image.dtype)
                elif mode == 1:
                    third = zero
                elif mode == 2:
                    third = c0
                else:
                    third = c1
            else:
                third = zero
            image = np.stack([c0, c1, third], axis=2)
        else:
            if self.is_training:
                channel_idx = np.sort(
                    np.random.choice(num_channels, size=3, replace=False)
                )
                image = image[:, :, channel_idx]
            else:
                image = image[:, :, :3]
        return image

    @staticmethod
    def _channel_average(
            c0: np.ndarray,
            c1: np.ndarray,
            dtype: np.dtype,
    ) -> np.ndarray:
        if np.issubdtype(dtype, np.integer):
            return ((c0.astype(np.int64) + c1.astype(np.int64)) // 2).astype(
                dtype
            )
        return (c0 + c1) * 0.5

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

    def _load_mask_file(self, rel_path: Union[str, Path, float]) -> np.ndarray:
        full_path, full_path_str = self._resolve_path(rel_path)

        if self._enable_cache and self._target_cache is not None:
            cached = self._target_cache.get(full_path_str)
            if cached is not None:
                return cached

        suffix = full_path.suffix.lower()
        try:
            if suffix in [".tif", ".tiff"]:
                mask = tifffile.imread(full_path_str)
            else:
                mask = cv2.imread(full_path_str, cv2.IMREAD_UNCHANGED)
                if mask is None:
                    raise IOError(f"cv2.imread 无法加载mask: {full_path}")
            if len(mask.shape) == 3:
                mask = mask[:, :, 0]
            result = mask.astype(np.float32, copy=False)

            if self._enable_cache and self._target_cache is not None:
                self._target_cache.put(full_path_str, result)

            return result
        except Exception as e:
            logger.error(f"mask加载失败: {full_path}, 错误: {e}")
            raise

    def _apply_transforms(
            self,
            image: np.ndarray,
            label: np.ndarray,
            image_src_c: int = 3,
            semantic_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:

        if self._target_size is None:
            return image, label, semantic_mask

        # Input sizing is independent of random training augmentation.
        if not self.is_training or not self._enable_augmentation:
            image = self._center_crop_or_pad_hwc(image, self._target_size)
            label = self._center_crop_or_pad_label(label, self._target_size)
            if semantic_mask is not None:
                semantic_mask = self._center_crop_or_pad_label(
                    semantic_mask, self._target_size
                )
            return image, label, semantic_mask

        scale_range = self.transform_config.get("scale_range", 1.0)
        do_flip = self.transform_config.get("do_flip", True)
        rotate = self.transform_config.get("rotate", True)
        rescale = self.transform_config.get("rescale", None)
        invert = self.transform_config.get("invert", False)

        if len(image.shape) == 3:
            image_transposed = np.transpose(image, (2, 0, 1))
        else:
            image_transposed = image[np.newaxis, :, :]

        if len(label.shape) == 2:
            label_transposed = label[np.newaxis, :, :]
        else:
            label_transposed = label

        has_semantic_mask = semantic_mask is not None
        if has_semantic_mask:
            if semantic_mask.ndim == 3:
                semantic_mask = semantic_mask[0]
            semantic_transposed = semantic_mask[np.newaxis, :, :].astype(
                np.float32, copy=False
            )
            transform_seed = int(np.random.randint(0, np.iinfo(np.uint32).max))
        else:
            semantic_transposed = None
            transform_seed = None

        imgi, lbl, scale = random_rotate_and_resize(
            X=[image_transposed],
            Y=[label_transposed],
            scale_range=scale_range,
            xy=self._target_size,
            do_flip=do_flip,
            rotate=rotate,
            rescale=rescale,
            random_per_image=True,
            seed=transform_seed,
            invert=invert,
        )

        semantic_lbl = None
        if has_semantic_mask:
            _, semantic_lbl, _ = random_rotate_and_resize(
                X=[image_transposed],
                Y=[semantic_transposed],
                scale_range=scale_range,
                xy=self._target_size,
                do_flip=do_flip,
                rotate=rotate,
                rescale=rescale,
                random_per_image=True,
                seed=transform_seed,
                invert=invert,
            )

        if imgi[0].shape[0] == 3:
            image = np.transpose(imgi[0], (1, 2, 0))
        else:
            image = imgi[0][0]

        label = lbl[0]
        if has_semantic_mask:
            semantic_mask = semantic_lbl[0, 0]

        if self.is_training:
            ch_cfg = self.transform_config.get("channel_augment", {})
            if ch_cfg.get("enabled", False):
                image = channel_shuffle_color_augment(
                    image,
                    copy_zero_channels_prob=float(
                        ch_cfg.get("copy_zero_channels_prob", 0.1)
                    ),
                    brightness_std=float(ch_cfg.get("brightness_std", 0.2)),
                    contrast_low=float(ch_cfg.get("contrast_uniform_low", -2.0)),
                    contrast_high=float(ch_cfg.get("contrast_uniform_high", 2.0)),
                    seed=None,
                )

            degradation_config = self.transform_config.get("degradation", {})
            if degradation_config.get("enabled", False) and not degradation_config.get(
                "batch_level", False
            ):
                image = random_pixel_degradation(
                    image,
                    prob=degradation_config.get("prob", 0.5),
                    poisson_noise=degradation_config.get("poisson_noise", True),
                    poisson_lam_range=tuple(degradation_config.get("poisson_lam_range", (0.5, 5.0))),
                    gaussian_blur=degradation_config.get("gaussian_blur", True),
                    gaussian_sigma_range=tuple(degradation_config.get("gaussian_sigma_range", (2.0, 8.0))),
                    downsample=degradation_config.get("downsample", True),
                    downsample_factor_range=tuple(degradation_config.get("downsample_factor_range", (2.0, 10.0))),
                    aniso_blur=degradation_config.get("aniso_blur", True),
                    aniso_factor_range=tuple(degradation_config.get("aniso_factor_range", (2.0, 12.0))),
                )

        return image, label, semantic_mask

    @staticmethod
    def _center_crop_or_pad_hwc(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        target_h, target_w = int(target_size[0]), int(target_size[1])
        h, w = image.shape[:2]
        y0 = max((h - target_h) // 2, 0)
        x0 = max((w - target_w) // 2, 0)
        cropped = image[y0:y0 + min(h, target_h), x0:x0 + min(w, target_w), ...]

        out = np.zeros((target_h, target_w) + image.shape[2:], dtype=image.dtype)
        y_out = max((target_h - cropped.shape[0]) // 2, 0)
        x_out = max((target_w - cropped.shape[1]) // 2, 0)
        out[y_out:y_out + cropped.shape[0], x_out:x_out + cropped.shape[1], ...] = cropped
        return out

    @staticmethod
    def _center_crop_or_pad_label(label: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        target_h, target_w = int(target_size[0]), int(target_size[1])
        if label.ndim == 2:
            h, w = label.shape
            y0 = max((h - target_h) // 2, 0)
            x0 = max((w - target_w) // 2, 0)
            cropped = label[y0:y0 + min(h, target_h), x0:x0 + min(w, target_w)]

            out = np.zeros((target_h, target_w), dtype=label.dtype)
            y_out = max((target_h - cropped.shape[0]) // 2, 0)
            x_out = max((target_w - cropped.shape[1]) // 2, 0)
            out[y_out:y_out + cropped.shape[0], x_out:x_out + cropped.shape[1]] = cropped
            return out

        h, w = label.shape[-2:]
        y0 = max((h - target_h) // 2, 0)
        x0 = max((w - target_w) // 2, 0)
        cropped = label[..., y0:y0 + min(h, target_h), x0:x0 + min(w, target_w)]

        out = np.zeros(label.shape[:-2] + (target_h, target_w), dtype=label.dtype)
        y_out = max((target_h - cropped.shape[-2]) // 2, 0)
        x_out = max((target_w - cropped.shape[-1]) // 2, 0)
        out[..., y_out:y_out + cropped.shape[-2], x_out:x_out + cropped.shape[-1]] = cropped
        return out

    def set_training_mode(self, is_training: bool):
        self.is_training = is_training
        logger.info(f"数据集训练模式已设置为: {'训练' if is_training else '推理'}")

    def set_epoch(self, epoch: int):
        """保留接口兼容（增强已改为完全随机，不再依赖epoch）"""
        pass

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

        semantic_mask_path = ""
        semantic_mask_rel_path = None
        if self._semantic_mask_paths is not None:
            semantic_mask_rel_path = self._semantic_mask_paths[actual_idx]
            if semantic_mask_rel_path is not None and not pd.isna(semantic_mask_rel_path):
                semantic_mask_path = (
                    f"{data_root_str}/{semantic_mask_rel_path}"
                    if self.data_root
                    else str(semantic_mask_rel_path)
                )

        flows_pred_path = label_path.replace('/flows/', '/flows_pred/', 1) if label_path and '/flows/' in label_path else ""

        image, image_src_c = self._load_image(image_rel_path)

        label = self._load_target(target_rel_path)
        semantic_mask = None
        if self._semantic_mask_paths is not None:
            if semantic_mask_path:
                semantic_mask = self._load_mask_file(semantic_mask_rel_path)
            else:
                reference_mask = label[0] if label.ndim == 3 else label
                semantic_mask = np.zeros(reference_mask.shape[-2:], dtype=np.float32)

        image, label, semantic_mask = self._apply_transforms(
            image, label, image_src_c=image_src_c, semantic_mask=semantic_mask
        )
        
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

        semantic_mask_tensor = None
        if semantic_mask is not None:
            if semantic_mask.ndim == 3:
                semantic_mask = semantic_mask[0]
            if not semantic_mask.flags['C_CONTIGUOUS']:
                semantic_mask = np.ascontiguousarray(semantic_mask)
            semantic_mask_tensor = torch.from_numpy(
                semantic_mask.astype(np.float32, copy=False)
            ).unsqueeze(0)
        
        if self._cached_metadata:
            metadata = {key: self._cached_metadata[key][actual_idx] for key in self._cached_metadata}
        else:
            metadata = {}

        cell_type_raw = metadata.get("cell_type", None) if metadata else None
        if cell_type_raw is None or (isinstance(cell_type_raw, float) and pd.isna(cell_type_raw)):
            cell_type = ""
        else:
            cell_type = str(cell_type_raw)

        if self._sample_weights is not None:
            sample_weight = float(self._sample_weights[actual_idx])
        else:
            sample_weight = 1.0

        sample = {
            "image": image,
            "label": label,
            "image_path": image_path,
            "label_path": label_path,
            "mask_path": mask_path,                                      # 硬编码的 mask_path，仅记录地址，不加载图像
            "flows_pred_path": flows_pred_path,                           # 硬编码的 flows_pred_path，仅记录地址，不加载图像
            "label_type": self.label_type,
            "sample_weight": sample_weight,
            "cell_type": cell_type,                                       # CSV 中 cell_type 列下的字符串，便于下游 image-level 分类等任务
            "metadata": metadata,
        }
        if semantic_mask_tensor is not None:
            sample["semantic_mask"] = semantic_mask_tensor
            sample["semantic_mask_path"] = semantic_mask_path
        if self._ratio_values is not None:
            ratio_value = self._ratio_values[actual_idx]
            sample["ratio"] = (
                float(ratio_value)
                if ratio_value is not None and not pd.isna(ratio_value)
                else float("nan")
            )
        if self._coverage_values is not None:
            coverage_value = self._coverage_values[actual_idx]
            sample["coverage"] = (
                float(coverage_value)
                if coverage_value is not None and not pd.isna(coverage_value)
                else float("nan")
            )
        return sample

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


class SubsamplingEpochSampler(Sampler):
    """按 cell_type 的 sample_weight 和 epoch_samples 对训练集做采样。

    采样语义：
        给定 epoch_samples=N，对每个 cell_type 采样 round(N * sample_weight) 个样本。
        若该 cell_type 的实际样本数少于所需采样数，则有放回地重复采样。
        重复的样本通过数据增强 (random_rotate_and_resize, channel_shuffle_color_augment, random_pixel_degradation 当 degradation.batch_level 为 false 时)
        产生不同的变换，保证训练多样性。

        若未指定 epoch_samples，则回退到旧逻辑：按 sample_weight × 该cell_type样本数 采样。

    每个 epoch 重新随机采样以保证训练多样性。
    """

    def __init__(self, dataset: CSVDataset, epoch_samples: Optional[int] = None, seed: Optional[int] = None):
        super().__init__(dataset)
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0
        self.n_base = len(dataset.df)
        self.repeat = dataset.repeat
        self.epoch_samples = epoch_samples

        df = dataset.df
        weight_key = dataset.weight_key

        self._groups: Dict[str, tuple] = {}
        if 'cell_type' in df.columns and weight_key in df.columns:
            for ct in df['cell_type'].unique():
                ct_mask = df['cell_type'] == ct
                ct_indices = np.where(ct_mask)[0]
                rate = float(df.loc[ct_mask, weight_key].iloc[0])
                if pd.isna(rate):
                    rate = 1.0
                rate = max(rate, 0.0)
                self._groups[ct] = (ct_indices, rate)
        else:
            self._groups['_all'] = (np.arange(self.n_base), 1.0)

        total_sampled = self._count_sampled()
        if epoch_samples is not None:
            logger.info(
                f"SubsamplingEpochSampler: epoch_samples={epoch_samples}, "
                f"~{total_sampled} sampled/epoch, repeat={self.repeat}"
            )
            for ct, (indices, rate) in sorted(self._groups.items()):
                n = self._group_count(len(indices), rate)
                replace_hint = " (with replacement)" if n > len(indices) else ""
                logger.info(
                    f"  {ct}: {len(indices)} available, weight={rate:.2f}, "
                    f"{epoch_samples}×{rate:.2f}={n}/epoch{replace_hint}"
                )
        else:
            total_base = sum(len(idx) for idx, _ in self._groups.values())
            logger.info(
                f"SubsamplingEpochSampler (legacy): {total_base} base → "
                f"~{total_sampled} sampled/epoch ({total_sampled / max(total_base, 1) * 100:.1f}%), "
                f"repeat={self.repeat}"
            )
            for ct, (indices, rate) in sorted(self._groups.items()):
                n = self._group_count(len(indices), rate)
                logger.info(f"  {ct}: {len(indices)} × {rate:.0%} → {n}/epoch")

    def _group_count(self, n_available: int, rate: float) -> int:
        if rate <= 0:
            return 0
        if self.epoch_samples is not None:
            return max(1, round(self.epoch_samples * rate))
        else:
            if rate >= 1.0:
                return n_available
            return max(1, round(n_available * rate))

    def _count_sampled(self) -> int:
        total = sum(
            self._group_count(len(idx), r) for idx, r in self._groups.values()
        )
        return total if total > 0 else self.n_base

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.RandomState(
            (self.seed + self.epoch * 31397) % (2 ** 32)
            if self.seed is not None else None
        )

        active: List[np.ndarray] = []
        for ct, (indices, rate) in self._groups.items():
            n = self._group_count(len(indices), rate)
            if n == 0:
                continue
            replace = n > len(indices)
            active.append(rng.choice(indices, size=n, replace=replace))

        if not active:
            logger.warning(
                "SubsamplingEpochSampler: 所有 cell_type 采样率为 0，回退到全量采样"
            )
            base_indices = np.arange(self.n_base)
        else:
            base_indices = np.concatenate(active)

        if self.repeat > 1:
            all_indices = np.concatenate([
                base_indices + r * self.n_base for r in range(self.repeat)
            ])
        else:
            all_indices = base_indices

        rng.shuffle(all_indices)
        return iter(all_indices.tolist())

    def __len__(self) -> int:
        return self._count_sampled() * self.repeat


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
        raise ValueError(f"CSV {csv_path} is missing required 'split' column (train/val/test)")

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
        epoch_samples: Optional[int] = None,
        **kwargs
) -> DataLoader:
    """创建高性能 DataLoader

    采样参数：
        epoch_samples: 每epoch采样总基数N（仅训练时生效）
                      - 设定后，每个cell_type采样 round(N × sample_weight) 个样本
                      - 若cell_type实际样本数不足，则有放回地重复采样
                      - 重复样本通过数据增强产生不同变换，保证训练多样性
                      - 设为 None 则回退到旧逻辑（sample_weight × 该cell_type样本数）
    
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
        use_subsampling = (
            is_training
            and ds_primary._sample_weights is not None
            and 'cell_type' in ds_primary.df.columns
        )
        if use_subsampling:
            sampler = SubsamplingEpochSampler(ds_primary, epoch_samples=epoch_samples, seed=seed)
            return DataLoader(
                ds_primary,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=True,
                worker_init_fn=worker_init_fn,
                prefetch_factor=prefetch_factor if num_workers > 0 else None,
                persistent_workers=persistent_workers and num_workers > 0
            )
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
