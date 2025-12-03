import torch
import numpy as np
import pandas as pd
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Callable
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
import logging

logger = logging.getLogger(__name__)


def get_default_transforms() -> A.Compose:
    """
    返回默认的预处理流程：归一化 + 转Tensor
    
    Returns:
        albumentations.Compose: 默认变换管道
    """
    return A.Compose([
        A.Normalize(mean=(0.5,), std=(0.5,)),
        ToTensorV2()
    ])


class CSVDataset(Dataset):
    """
    通用 CSV 数据集类
    
    特性：
    - 单模态图像读取（支持灰度图）
    - 灵活的列名配置（image_key, target_key）
    - 支持 mask 和 flow 两种标签模式
    - 样本权重支持（用于 WeightedRandomSampler）
    - 数据预处理完全解耦（通过 transform 参数）
    """

    def __init__(
        self,
        df: pd.DataFrame,
        data_root: Optional[Union[str, Path]] = None,
        image_key: str = 'image_path',
        target_key: str = 'mask_path',
        transform: Optional[A.Compose] = None,
        mode: str = 'mask',
        weight_key: str = 'sample_weight',
        imread_flag: int = cv2.IMREAD_GRAYSCALE,
    ):
        """
        初始化 CSV 数据集

        Args:
            df: 已筛选的 DataFrame（包含所需的数据行）
            data_root: 数据根目录（如果 CSV 中路径是相对路径，需要指定此参数）
            image_key: CSV 中图像路径的列名，默认 'image_path'
            target_key: CSV 中标签路径的列名，默认 'mask_path'
            transform: Albumentations 变换管道。如果为 None，则使用 get_default_transforms()
            mode: 标签读取模式
                - 'mask': 读取图片格式掩码 (png/tif/bmp)，输出 [H, W] 或 [1, H, W]
                - 'flow': 读取 .npy 流场文件，输出 [C, H, W]
            weight_key: CSV 中样本权重的列名，默认 'sample_weight'
            imread_flag: cv2.imread 的读取标志，默认 cv2.IMREAD_GRAYSCALE
        """
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root) if data_root else None
        self.image_key = image_key
        self.target_key = target_key
        self.mode = mode
        self.weight_key = weight_key
        self.imread_flag = imread_flag

        # 验证必需的列是否存在
        if image_key not in self.df.columns:
            raise ValueError(f"Required column '{image_key}' not found in DataFrame")
        if target_key not in self.df.columns:
            raise ValueError(f"Required column '{target_key}' not found in DataFrame")

        # 设置变换：如果为 None，使用默认变换
        if transform is None:
            self.transform = get_default_transforms()
        else:
            self.transform = transform

        logger.info(
            f"CSVDataset initialized: {len(self.df)} samples, "
            f"mode={mode}, image_key={image_key}, target_key={target_key}"
        )

    def _load_image(self, rel_path: Union[str, Path, float]) -> np.ndarray:
        """
        加载图像文件
        
        Args:
            rel_path: 相对路径（可能是 NaN）
            
        Returns:
            numpy.ndarray: 图像数组 [H, W]
            
        Raises:
            FileNotFoundError: 文件不存在
            IOError: 读取失败
        """
        if pd.isna(rel_path):
            raise ValueError(f"Image path is NaN")

        rel_path = str(rel_path)
        
        # 构建完整路径
        if self.data_root:
            full_path = self.data_root / rel_path
        else:
            full_path = Path(rel_path)

        if not full_path.exists():
            raise FileNotFoundError(f"Image not found: {full_path}")

        # 读取图像
        img = cv2.imread(str(full_path), self.imread_flag)

        if img is None:
            raise IOError(f"Failed to load image: {full_path}")

        return img

    def _load_target(self, rel_path: Union[str, Path, float]) -> np.ndarray:
        """
        加载标签/掩码文件
        
        Args:
            rel_path: 相对路径
            
        Returns:
            numpy.ndarray: 标签数组
            
        Raises:
            FileNotFoundError: 文件不存在
            IOError: 读取失败
        """
        if pd.isna(rel_path):
            raise ValueError(f"Target path is NaN")

        rel_path = str(rel_path)
        
        # 构建完整路径
        if self.data_root:
            full_path = self.data_root / rel_path
        else:
            full_path = Path(rel_path)

        if not full_path.exists():
            raise FileNotFoundError(f"Target file not found: {full_path}")

        if self.mode == 'flow':
            # 流场模式：读取 .npy 文件
            target = np.load(str(full_path))
            
            # 检查维度并转换为 [C, H, W] 格式（PyTorch 标准）
            if target.ndim == 2:
                target = target[np.newaxis, :, :]
            elif target.ndim == 3:
                # 判断是 [C, H, W] 还是 [H, W, C]
                # 通常流场的通道数 C 较小（2 或 3），且 C < H 和 C < W
                # 如果第一个维度明显小于后两个维度，可能是 [C, H, W]
                # 如果最后一个维度明显小于前两个维度，可能是 [H, W, C]
                dim0, dim1, dim2 = target.shape
                if dim2 <= 10 and dim2 < dim0 and dim2 < dim1:
                    # 可能是 [H, W, C] 格式，需要转换
                    target = target.transpose(2, 0, 1)  # [H, W, C] -> [C, H, W]
                elif dim0 <= 10 and dim0 < dim1 and dim0 < dim2:
                    pass
                else:
                    # 无法确定，默认假设是 [H, W, C] 并转换
                    logger.warning(
                        f"Ambiguous target shape {target.shape}, "
                        f"assuming [H, W, C] and converting to [C, H, W]"
                    )
                    target = target.transpose(2, 0, 1)
            else:
                raise ValueError(f"Unsupported target shape: {target.shape}")
            
            return target.astype(np.float32)
        else:
            # mask 模式：读取图片格式
            target = cv2.imread(str(full_path), cv2.IMREAD_UNCHANGED)
            
            if target is None:
                raise IOError(f"Failed to load target: {full_path}")
            
            # 处理多通道掩码（取第一个通道）
            if len(target.shape) == 3:
                target = target[:, :, 0]
            
            return target.astype(np.uint8)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        获取数据项
        
        Args:
            idx: 样本索引
            
        Returns:
            包含以下键的字典:
            - image: torch.Tensor [1, H, W] 或 [H, W] 图像
            - label: torch.Tensor [H, W] 或 [C, H, W] 标签
            - image_path: str 图像文件路径
            - label_path: str 标签文件路径
            - sample_weight: float 样本权重
            - metadata: dict 其他元数据
        """
        row = self.df.iloc[idx]

        # 构建完整路径（用于返回）
        # 注意：如果路径是 NaN，_load_image 和 _load_target 会抛出异常
        image_rel_path = str(row[self.image_key]) if not pd.isna(row[self.image_key]) else ""
        target_rel_path = str(row[self.target_key]) if not pd.isna(row[self.target_key]) else ""
        
        if self.data_root:
            image_path = str(self.data_root / image_rel_path) if image_rel_path else ""
            label_path = str(self.data_root / target_rel_path) if target_rel_path else ""
        else:
            image_path = image_rel_path
            label_path = target_rel_path

        # 1. 加载图像（会检查 NaN 并抛出异常）
        image = self._load_image(row[self.image_key])

        # 2. 加载标签（会检查 NaN 并抛出异常）
        target = self._load_target(row[self.target_key])

        # 3. 应用 Albumentations 变换
        if self.transform:
            # 对于 flow 模式的多通道 target，需要特殊处理
            if self.mode == 'flow' and target.ndim == 3:
                # 将 [C, H, W] 转回 [H, W, C] 以适配 albumentations
                target_for_aug = target.transpose(1, 2, 0)
                augmented = self.transform(image=image, mask=target_for_aug)
                image = augmented['image']
                target_aug = augmented['mask']
                # 转回 [C, H, W]
                if target_aug.ndim == 3:
                    target = target_aug.transpose(2, 0, 1)
                else:
                    target = target_aug[np.newaxis, :, :]
            else:
                # mask 模式：单通道
                augmented = self.transform(image=image, mask=target)
                image = augmented['image']
                target = augmented['mask']

        # 4. 转换为 Tensor（如果 transform 没有转换）
        if not isinstance(image, torch.Tensor):
            if image.ndim == 2:
                # [H, W] -> [1, H, W]
                image = torch.from_numpy(image).unsqueeze(0).float()
            else:
                image = torch.from_numpy(image).float()

        if not isinstance(target, torch.Tensor):
            if self.mode == 'flow':
                # 流场：确保是 [C, H, W] 格式
                if target.ndim == 2:
                    target = torch.from_numpy(target).unsqueeze(0).float()
                else:
                    target = torch.from_numpy(target).float()
            else:
                # mask：确保是 [H, W] 或 [1, H, W] 格式
                if target.ndim == 2:
                    target = torch.from_numpy(target).long()
                else:
                    target = torch.from_numpy(target).long()

        # 5. 提取元数据
        metadata = {}
        for key in ['cell_type', 'condition', 'source', 'split']:
            if key in row:
                metadata[key] = row[key]

        # 6. 获取样本权重
        sample_weight = float(row.get(self.weight_key, 1.0))
        if pd.isna(sample_weight):
            sample_weight = 1.0

        return {
            "image": image,
            "label": target,
            "image_path": image_path,
            "label_path": label_path,
            "sample_weight": sample_weight,
            "metadata": metadata,
        }

    def get_weights(self) -> torch.Tensor:
        """
        提取权重供 WeightedRandomSampler 使用
        
        Returns:
            torch.Tensor: 样本权重张量，dtype=torch.double
        """
        if self.weight_key in self.df.columns:
            weights = self.df[self.weight_key].fillna(1.0).values
            weights = torch.tensor(weights, dtype=torch.double)
        else:
            weights = torch.ones(len(self), dtype=torch.double)
            logger.debug(
                f"Weight column '{self.weight_key}' not found in CSV, "
                f"using uniform weights"
            )
        
        return weights


def create_dataset(
    csv_path: Union[str, Path],
    split: str = 'train',
    data_root: Optional[Union[str, Path]] = None,
    image_key: str = 'image_path',
    target_key: str = 'mask_path',
    transform: Optional[A.Compose] = None,
    mode: str = 'mask',
    filter_config: Optional[Dict[str, Any]] = None,
    weight_key: str = 'sample_weight',
    imread_flag: int = cv2.IMREAD_GRAYSCALE,
    **kwargs
) -> CSVDataset:
    """
    工厂函数：读取 CSV 配置并返回 CSVDataset 实例
    
    Args:
        csv_path: CSV 索引文件路径
        split: 数据集分割（'train', 'val', 'test'）
        data_root: 数据根目录
        image_key: CSV 中图像路径的列名
        target_key: CSV 中标签路径的列名
        transform: Albumentations 变换管道（None 时使用默认变换）
        mode: 标签读取模式（'mask' 或 'flow'）
        filter_config: 筛选配置字典
            - 示例: {'cell_type': 'HeLa', 'source': 'finetune'}
            - 支持列表值: {'cell_type': ['HeLa', 'A549']}
        weight_key: CSV 中样本权重的列名
        imread_flag: cv2.imread 的读取标志
        **kwargs: 其他传递给 CSVDataset 的参数
        
    Returns:
        CSVDataset: 数据集实例
        
    Raises:
        FileNotFoundError: CSV 文件不存在
        ValueError: 必需的列缺失或筛选后无数据
    """
    csv_path = Path(csv_path)
    
    # 1. 读取 CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        raise ValueError(f"Failed to read CSV file: {e}")

    # 2. 按 split 筛选
    if 'split' in df.columns:
        df = df[df['split'] == split]
        if len(df) == 0:
            raise ValueError(f"No samples found for split '{split}'")
    else:
        logger.warning("CSV does not contain 'split' column, using all samples")

    # 3. 应用 filter_config 筛选
    if filter_config:
        for col, val in filter_config.items():
            if col not in df.columns:
                logger.warning(f"Filter column '{col}' not found in CSV, skipping")
                continue
            
            if isinstance(val, list):
                df = df[df[col].isin(val)]
            else:
                df = df[df[col] == val]
            
            logger.info(f"Applied filter: {col} = {val}, remaining samples: {len(df)}")

    # 4. 验证必需的列
    if image_key not in df.columns:
        raise ValueError(
            f"Required column '{image_key}' not found in CSV. "
            f"Available columns: {list(df.columns)}"
        )
    if target_key not in df.columns:
        raise ValueError(
            f"Required column '{target_key}' not found in CSV. "
            f"Available columns: {list(df.columns)}"
        )

    # 5. 检查筛选后是否有数据
    if len(df) == 0:
        raise ValueError(f"No samples remaining after filtering for split '{split}'")

    # 6. 创建并返回数据集实例
    dataset = CSVDataset(
        df=df,
        data_root=data_root,
        image_key=image_key,
        target_key=target_key,
        transform=transform,
        mode=mode,
        weight_key=weight_key,
        imread_flag=imread_flag,
        **kwargs
    )

    logger.info(
        f"Created CSVDataset: {len(dataset)} samples for split '{split}'"
    )

    return dataset


def create_dataloader(
    primary_csv_path: Union[str, Path],
    secondary_csv_path: Optional[Union[str, Path]] = None,
    mix_ratio: float = 1.0,
    batch_size: int = 16,
    num_workers: int = 4,
    transform: Optional[A.Compose] = None,
    image_key: str = 'image_path',
    target_key: str = 'mask_path',
    data_root: Optional[Union[str, Path]] = None,
    mode: str = 'mask',
    weight_key: str = 'sample_weight',
    imread_flag: int = cv2.IMREAD_GRAYSCALE,
    filter_config: Optional[Dict[str, Any]] = None,
    split: str = 'train',
    secondary_split: Optional[str] = None,
    worker_init_fn: Optional[Callable] = None,
    **kwargs
) -> DataLoader:
    """
    通用 Dataloader 工厂函数 (自动适配常规训练与混合微调)
    
    Args:
        primary_csv_path: 主数据 CSV (常规训练数据 或 微调数据)
        secondary_csv_path: 辅数据 CSV (Anchor 数据). 默认为 None.
        mix_ratio: 混合比例 (Primary : Secondary = 1 : mix_ratio). 
                   例如 0.5 代表辅数据采样量是主数据的 0.5 倍.
        batch_size: 批次大小
        num_workers: DataLoader 工作进程数
        transform: Albumentations 变换管道
        image_key: CSV 中图像路径的列名
        target_key: CSV 中标签路径的列名
        data_root: 数据根目录
        mode: 标签读取模式（'mask' 或 'flow'）
        weight_key: CSV 中样本权重的列名
        imread_flag: cv2.imread 的读取标志
        filter_config: 筛选配置字典
        split: 数据集分割（'train', 'val', 'test'），用于主数据集
        secondary_split: 辅数据集的分割（'train', 'val', 'test'）。如果为 None，则：
            - 如果 secondary_csv 有 split 列，使用与主数据集相同的 split
            - 如果 secondary_csv 没有 split 列，使用所有数据（适用于 anchor 数据）
        worker_init_fn: DataLoader worker 初始化函数（用于设置随机种子）
        **kwargs: 其他传递给 CSVDataset 的参数
        
    Returns:
        DataLoader: PyTorch DataLoader 实例
    """
    
    # 1. 加载主数据集 (Primary) -> 对应逻辑上的 "1"
    ds_primary = create_dataset(
        csv_path=primary_csv_path,
        split=split,
        data_root=data_root,
        image_key=image_key,
        target_key=target_key,
        transform=transform,
        mode=mode,
        filter_config=filter_config,
        weight_key=weight_key,
        imread_flag=imread_flag,
        **kwargs
    )
    
    # === 模式 A: 常规训练 (只有 CSV1) ===
    n_prim = len(ds_primary)
    if n_prim == 0:
        raise ValueError(
            f"主数据集为空！请检查 CSV 文件路径和 split 参数。"
            f"CSV路径: {primary_csv_path}, Split: {split}"
        )
    
    if secondary_csv_path is None:
        logger.info(f"Mode: Standard Training (Size: {n_prim})")
        return DataLoader(
            ds_primary,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=worker_init_fn
        )

    # === 模式 B: 混合微调 (CSV1 + CSV2) ===
    # 加载辅数据集 (Secondary/Anchor)
    # 确定辅数据集使用的 split：如果指定了 secondary_split 则使用它，否则使用主数据集的 split
    secondary_split_to_use = secondary_split if secondary_split is not None else split
    
    ds_secondary = create_dataset(
        csv_path=secondary_csv_path,
        split=secondary_split_to_use,
        data_root=data_root,
        image_key=image_key,
        target_key=target_key,
        transform=transform,  # 必须保持变换一致
        mode=mode,
        filter_config=filter_config,
        weight_key=weight_key,
        imread_flag=imread_flag,
        **kwargs
    )
    
    n_sec = len(ds_secondary)
    if n_sec == 0:
        raise ValueError(
            f"辅数据集为空！请检查 secondary_csv 路径和 split 参数。"
            f"CSV路径: {secondary_csv_path}, Split: {secondary_split_to_use}"
        )
    
    # 拼接数据集
    full_dataset = ConcatDataset([ds_primary, ds_secondary])
    
    # 计算采样权重
    # 目标：总概率质量比 = 1 : mix_ratio
    # w_sec = (n_prim * mix_ratio) / n_sec
    w_sec = (n_prim * mix_ratio) / n_sec
        
    weights = [1.0] * n_prim + [w_sec] * n_sec
    weights = torch.tensor(weights, dtype=torch.double)
    
    # 定义 Epoch 长度: 主数据量 * (1 + 比例)
    epoch_samples = int(n_prim * (1 + mix_ratio))
    
    logger.info(
        f"Mode: Mixed Training. "
        f"Primary: {n_prim}, Secondary: {n_sec}, Ratio: 1:{mix_ratio}. "
        f"Secondary Weight: {w_sec:.4f}. Epoch Length: {epoch_samples}"
    )
    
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
