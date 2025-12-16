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

from ..utils.transforms import random_rotate_and_resize, normalize_img

logger = logging.getLogger(__name__)


class CSVDataset(Dataset):
    """
    通用 CSV 数据集类 - 与 ImageDataset 接口对其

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
    ):
        """
        初始化 CSV 数据集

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
        self.is_training = is_training
        self.seed = seed

        self.current_epoch = 0

        if image_key not in self.df.columns:
            raise ValueError(f"Required column '{image_key}' not found in DataFrame")
        if target_key not in self.df.columns:
            raise ValueError(f"Required column '{target_key}' not found in DataFrame")

        logger.info(
            f"CSVDataset initialized: {len(self.df)} samples, "
            f"label_type={self.label_type}, image_key={image_key}, target_key={target_key}, "
            f"is_training={is_training}"
        )

    def _load_image(self, rel_path: Union[str, Path, float]) -> np.ndarray:
        """
        加载图像并统一返回 RGB 格式的 numpy array
        
        - TIF/TIFF 格式：使用 tifffile 库读取
        - 其他格式：使用 cv2 读取
        - 统一返回形状为 (H, W, 3) 的 RGB 格式 numpy array
        """
        if pd.isna(rel_path):
            raise ValueError(f"Image path is NaN")

        rel_path = str(rel_path)

        if self.data_root:
            full_path = self.data_root / rel_path
        else:
            full_path = Path(rel_path)

        if not full_path.exists():
            raise FileNotFoundError(f"Image not found: {full_path}")

        suffix = full_path.suffix.lower()
        
        if suffix in [".tif", ".tiff"]:
            try:
                image = tifffile.imread(str(full_path))
            except Exception as e:
                raise IOError(f"tifffile 无法加载图像: {full_path}, 错误: {e}")
        else:
            image = cv2.imread(str(full_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise IOError(f"cv2.imread 无法加载图像: {full_path}")
            
            if len(image.shape) == 3:
                if image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                elif image.shape[2] == 4:
                    image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

        if len(image.shape) == 2:
            # 单通道图像：先扩展为3D，然后补零
            image = np.stack([image, np.zeros_like(image), np.zeros_like(image)], axis=-1)
        elif len(image.shape) == 3:
            num_channels = image.shape[2]
            if num_channels < 3:
                # 补零到3通道
                zeros = np.zeros((image.shape[0], image.shape[1], 3 - num_channels), dtype=image.dtype)
                image = np.concatenate([image, zeros], axis=-1)
            elif num_channels > 3:
                # 截断到3通道
                image = image[:, :, :3]
        else:
            raise ValueError(f"不支持的图像维度: {image.shape}")

        return image

    def _load_target(self, rel_path: Union[str, Path, float]) -> np.ndarray:
        if pd.isna(rel_path):
            raise ValueError(f"Target path is NaN")

        rel_path = str(rel_path)

        if self.data_root:
            full_path = self.data_root / rel_path
        else:
            full_path = Path(rel_path)

        if not full_path.exists():
            raise FileNotFoundError(f"Target file not found: {full_path}")

        try:
            if self.label_type == 'mask':
                if full_path.suffix.lower() in [".tif", ".tiff"]:
                    try:
                        mask = tifffile.imread(str(full_path))
                    except Exception as e:
                        raise IOError(f"tifffile 无法加载mask: {full_path}, 错误: {e}")
                else:
                    mask = cv2.imread(str(full_path), cv2.IMREAD_UNCHANGED)
                    if mask is None:
                        raise IOError(f"cv2.imread 无法加载mask: {full_path}")

                if len(mask.shape) == 3:
                    mask = mask[:, :, 0]

                return mask.astype(np.uint16)

            else:  # flow_labels / flow
                # 加载流场标签 [cell_prob, flow_y, flow_x]
                labels = np.load(str(full_path))

                if len(labels.shape) == 3 and labels.shape[0] == 3:
                    # 格式: [cell_prob, flow_y, flow_x]
                    return labels.astype(np.float32)
                else:
                    raise ValueError(f"不支持的流场标签格式: {labels.shape}")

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
        target_size = self.transform_config.get("target_size", (256, 256))
        if isinstance(target_size, int):
            target_size = (target_size, target_size)
        
        # 如果 target_size 为 None，跳过 resize/crop（用于大图推理）
        if target_size is None:
            return image, label

        enable_augmentation = self.transform_config.get("enable_augmentation", True)

        if enable_augmentation:
            if self.is_training:
                # 训练模式：应用数据增强
                scale_range = self.transform_config.get("scale_range", 1.0)
                do_flip = self.transform_config.get("do_flip", True)
                rotate = self.transform_config.get("rotate", True)
            else:
                # 验证/测试模式：不做数据增强，只 resize/crop
                scale_range = 0.0  
                do_flip = False    
                rotate = False     
        else:
            # 如果完全禁用增强，也不做 resize/crop
            return image, label

        if len(image.shape) == 3:
            image_transposed = np.transpose(image, (2, 0, 1))
        else:
            image_transposed = image[np.newaxis, :, :]

        if len(label.shape) == 2:
            # 掩码：[H, W] -> [1, H, W]
            label_transposed = label[np.newaxis, :, :]
        else:
            # 流场标签：[C, H, W] -> [C, H, W]
            label_transposed = label

        # 生成基于基础种子、epoch和样本索引的组合种子
        if self.seed is not None:
            # 简化的种子生成：base_seed + epoch * 大质数 + idx
            combined_seed = (self.seed + epoch * 50000 + idx) % (2 ** 32)
        else:
            combined_seed = None

        imgi, lbl, scale = random_rotate_and_resize(
            X=[image_transposed],
            Y=[label_transposed],
            scale_range=scale_range,
            xy=target_size,
            do_flip=do_flip,
            rotate=rotate,
            random_per_image=True,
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
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        获取数据项 - 与 ImageDataset 输出保持一致
        """
        row = self.df.iloc[idx]

        image_rel_path = str(row[self.image_key]) if not pd.isna(row[self.image_key]) else ""
        target_rel_path = str(row[self.target_key]) if not pd.isna(row[self.target_key]) else ""

        if self.data_root:
            image_path = str(self.data_root / image_rel_path) if image_rel_path else ""
            label_path = str(self.data_root / target_rel_path) if target_rel_path else ""
        else:
            image_path = image_rel_path
            label_path = target_rel_path

        # 硬编码的 mask_path：从 DataFrame 的 mask_path 列读取（如果存在）
        mask_path = ""
        if 'mask_path' in row and not pd.isna(row.get('mask_path')):
            mask_rel_path = str(row['mask_path'])
            if self.data_root:
                mask_path = str(self.data_root / mask_rel_path) if mask_rel_path else ""
            else:
                mask_path = mask_rel_path

        # 1. 加载和预处理
        image = self._load_image(row[self.image_key])
        image = image.astype(np.float32)
        image = normalize_img(image, axis=-1)

        # 2. 加载标签
        label = self._load_target(row[self.target_key])

        # 3. 应用数据变换 - 只使用epoch和idx生成种子
        epoch = self.current_epoch
        image, label = self._apply_transforms(image, label, epoch, idx)

        # 4. 转 Tensor
        image = torch.from_numpy(image.copy()).permute(2, 0, 1)

        # 统一处理标签tensor转换
        if len(label.shape) == 2:
            # 掩码：[H, W] -> [1, H, W]
            label = torch.from_numpy(label.astype(np.int32)).unsqueeze(0)
        else:
            # 流场标签：[C, H, W] -> [C, H, W]
            label = torch.from_numpy(label)

        # 5. 元数据和权重
        metadata = {}
        for key in ['cell_type', 'condition', 'source', 'split']:
            if key in row:
                metadata[key] = row[key]

        sample_weight = float(row.get(self.weight_key, 1.0))
        if pd.isna(sample_weight):
            sample_weight = 1.0

        return {
            "image": image,
            "label": label,
            "image_path": str(image_path),
            "label_path": str(label_path),
            "mask_path": str(mask_path),  # 硬编码的 mask_path，仅记录地址，不加载图像
            "label_type": self.label_type,  # 关键：添加 label_type 以兼容 Pipeline
            "sample_weight": sample_weight,
            "metadata": metadata,
        }

    def get_weights(self) -> torch.Tensor:
        if self.weight_key in self.df.columns:
            weights = self.df[self.weight_key].fillna(1.0).values
            weights = torch.tensor(weights, dtype=torch.double)
        else:
            weights = torch.ones(len(self), dtype=torch.double)
        return weights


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
        **kwargs
) -> CSVDataset:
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
        **kwargs
) -> DataLoader:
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
        **kwargs
    )

    n_prim = len(ds_primary)
    # train集必须存在，val和test可以为空
    if n_prim == 0:
        if split == 'train':
            raise ValueError(f"主数据集为空: {primary_csv_path}, Split: {split} (train集必须存在)")
        else:
            # 对于val和test，返回空数据集
            logger.warning(f"Split '{split}'的数据集为空，将创建空DataLoader")
            # 创建一个最小的空数据集用于返回空DataLoader
            # 使用train split创建一个临时数据集来获取结构，但实际不会使用
            return DataLoader(
                ds_primary,  # 空数据集
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                worker_init_fn=worker_init_fn
            )

    if secondary_csv_path is None:
        return DataLoader(
            ds_primary,
            batch_size=batch_size,
            shuffle=True if is_training else False,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=worker_init_fn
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
        worker_init_fn=worker_init_fn
    )