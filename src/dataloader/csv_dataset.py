import torch
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Callable, Tuple
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
from PIL import Image
import logging

from ..utils.transforms import random_rotate_and_resize, normalize_img

logger = logging.getLogger(__name__)


class CSVDataset(Dataset):
    """
    通用 CSV 数据集类
    
    特性：
    - 完全参照 image_dataset.py 的处理流程
    - 支持 mask 和 flow 两种标签模式
    - 样本权重支持（用于 WeightedRandomSampler）
    - 数据预处理完全解耦（通过 transform_config 参数）
    """

    def __init__(
        self,
        df: pd.DataFrame,
        data_root: Optional[Union[str, Path]] = None,
        image_key: str = 'image_path',
        target_key: str = 'mask_path',
        mode: str = 'mask',
        weight_key: str = 'sample_weight',
        transform_config: Optional[Dict[str, Any]] = None,
        is_training: bool = True,
        seed: Optional[int] = None,
    ):
        """
        初始化 CSV 数据集

        Args:
            df: 已筛选的 DataFrame（包含所需的数据行）
            data_root: 数据根目录（如果 CSV 中路径是相对路径，需要指定此参数）
            image_key: CSV 中图像路径的列名，默认 'image_path'
            target_key: CSV 中标签路径的列名，默认 'mask_path'
            mode: 标签读取模式
                - 'mask': 读取图片格式掩码 (png/tif/bmp)，输出 [H, W] 或 [1, H, W]
                - 'flow': 读取 .npy 流场文件，输出 [C, H, W]
            weight_key: CSV 中样本权重的列名，默认 'sample_weight'
            transform_config: 数据变换配置字典
            is_training: 是否为训练模式，训练时应用数据增强，推理时不应用
            seed: 随机种子，用于可复现的数据增强
        """
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root) if data_root else None
        self.image_key = image_key
        self.target_key = target_key
        self.mode = mode
        self.weight_key = weight_key
        self.transform_config = transform_config or {}
        self.is_training = is_training
        self.seed = seed
        
        # 当前epoch，用于生成可复现种子
        self.current_epoch = 0

        # 验证必需的列是否存在
        if image_key not in self.df.columns:
            raise ValueError(f"Required column '{image_key}' not found in DataFrame")
        if target_key not in self.df.columns:
            raise ValueError(f"Required column '{target_key}' not found in DataFrame")

        logger.info(
            f"CSVDataset initialized: {len(self.df)} samples, "
            f"mode={mode}, image_key={image_key}, target_key={target_key}, "
            f"is_training={is_training}"
        )

    def _load_image(self, rel_path: Union[str, Path, float]) -> np.ndarray:
        """
        加载图像文件，完全参照 image_dataset.py 的处理流程
        
        Args:
            rel_path: 相对路径（可能是 NaN）
            
        Returns:
            numpy.ndarray: 图像数组 [H, W, 3] (RGB格式)
            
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

        # 加载图像，完全参照 image_dataset.py
        if full_path.suffix.lower() in [".tif", ".tiff"]:
            image = cv2.imread(str(full_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise IOError(f"cv2.imread 无法加载图像: {full_path}")

            # 统一颜色通道为 RGB
            if len(image.shape) == 3:
                if image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                elif image.shape[2] == 4:
                    image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        else:
            image = np.array(Image.open(full_path))

        # 如果图像是RGBA (4通道)，只取RGB部分
        if len(image.shape) == 3 and image.shape[2] == 4:
            image = image[:, :, :3]

        # 如果图像是单通道灰度图，扩展为3通道
        # 经过此处理后，所有 image 数组的 shape 都保证是 (H, W, 3)
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        return image

    def _load_target(self, rel_path: Union[str, Path, float]) -> np.ndarray:
        """
        加载标签/掩码文件，完全参照 image_dataset.py 的处理流程
        
        Args:
            rel_path: 相对路径
            
        Returns:
            numpy.ndarray: 标签数组
                - mask模式: [H, W] uint8
                - flow模式: [C, H, W] float32 (格式: [cell_prob, flow_y, flow_x])
            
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

        # 完全参照 image_dataset.py 的 _load_label 方法
        try:
            if self.mode == 'mask':
                # 加载传统掩码
                if full_path.suffix.lower() in [".tif", ".tiff"]:
                    mask = cv2.imread(str(full_path), cv2.IMREAD_UNCHANGED)
                else:
                    mask = np.array(Image.open(full_path))

                if len(mask.shape) == 3:
                    mask = mask[:, :, 0]  # 取第一个通道

                return mask.astype(np.uint8)

            else:  # flow
                # 加载流场标签 [cell_prob, flow_y, flow_x]
                labels = np.load(str(full_path), allow_pickle=True)

                # 检查维度并转换为 [C, H, W] 格式
                if labels.ndim == 2:
                    # [H, W] -> [1, H, W]
                    labels = labels[np.newaxis, :, :]
                elif labels.ndim == 3:
                    # 判断是 [C, H, W] 还是 [H, W, C]
                    dim0, dim1, dim2 = labels.shape
                    if dim2 <= 10 and dim2 < dim0 and dim2 < dim1:
                        # 可能是 [H, W, C] 格式，需要转换
                        labels = labels.transpose(2, 0, 1)  # [H, W, C] -> [C, H, W]
                    elif dim0 <= 10 and dim0 < dim1 and dim0 < dim2:
                        # 已经是 [C, H, W] 格式
                        pass
                    else:
                        # 无法确定，默认假设是 [H, W, C] 并转换
                        logger.warning(
                            f"Ambiguous target shape {labels.shape}, "
                            f"assuming [H, W, C] and converting to [C, H, W]"
                        )
                        labels = labels.transpose(2, 0, 1)
                
                # 确保格式为 [cell_prob, flow_y, flow_x]，共3个通道
                if labels.shape[0] == 3:
                    # 格式: [cell_prob, flow_y, flow_x]
                    return labels.astype(np.float32)
                else:
                    raise ValueError(f"不支持的流场标签格式: {labels.shape}, 期望 [3, H, W]")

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
        """
        应用数据变换，完全参照 image_dataset.py 的 _apply_transforms 方法
        
        Args:
            image: 图像数组 [H, W, 3]
            label: 标签数组 [H, W] 或 [C, H, W]
            epoch: 当前epoch
            idx: 样本索引
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: 变换后的图像和标签
        """
        target_size = self.transform_config.get("target_size", (256, 256))
        if isinstance(target_size, int):
            target_size = (target_size, target_size)

        enable_augmentation = self.transform_config.get("enable_augmentation", True)

        # 只有在训练模式下才应用数据增强
        if enable_augmentation and self.is_training:
            scale_range = self.transform_config.get("scale_range", 1.0)
            do_flip = self.transform_config.get("do_flip", True)
            rotate = self.transform_config.get("rotate", True)

            # 将图像转换为 [C, H, W] 格式
            if len(image.shape) == 3:
                image_transposed = np.transpose(image, (2, 0, 1))
            else:
                image_transposed = image[np.newaxis, :, :]

            # 统一处理标签：确保标签为 [C, H, W] 格式
            if len(label.shape) == 2:
                # 掩码：[H, W] -> [1, H, W]
                label_transposed = label[np.newaxis, :, :]
            else:
                # 流场标签：[C, H, W] -> [C, H, W]
                label_transposed = label

            # 生成基于基础种子、epoch和样本索引的组合种子
            if self.seed is not None:
                # 简化的种子生成：base_seed + epoch * 大质数 + idx
                combined_seed = (self.seed + epoch * 50000 + idx) % (2**32)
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

            # 将结果转回 [H, W, C] 格式
            if imgi[0].shape[0] == 3:
                image = np.transpose(imgi[0], (1, 2, 0))
            else:
                image = imgi[0][0]

            label = lbl[0]

        return image, label

    def set_training_mode(self, is_training: bool):
        """动态设置训练模式
        
        Args:
            is_training: 是否为训练模式
        """
        self.is_training = is_training
        logger.info(f"数据集训练模式已设置为: {'训练' if is_training else '推理'}")

    def set_epoch(self, epoch: int):
        """设置当前epoch，用于生成可复现的随机种子
        
        Args:
            epoch: 当前epoch
        """
        self.current_epoch = epoch

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        获取数据项，完全参照 image_dataset.py 的处理流程
        
        Args:
            idx: 样本索引
            
        Returns:
            包含以下键的字典:
            - image: torch.Tensor [C, H, W] 图像
            - label: torch.Tensor [H, W] 或 [C, H, W] 标签
            - image_path: str 图像文件路径
            - label_path: str 标签文件路径
            - sample_weight: float 样本权重
            - metadata: dict 其他元数据
        """
        row = self.df.iloc[idx]

        # 构建完整路径（用于返回）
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

        # 2. 图像预处理：转换为float32并归一化（完全参照 image_dataset.py）
        image = image.astype(np.float32)
        image = normalize_img(image, axis=-1)

        # 3. 加载标签（会检查 NaN 并抛出异常）
        label = self._load_target(row[self.target_key])

        # 4. 应用数据变换（完全参照 image_dataset.py）
        epoch = self.current_epoch
        image, label = self._apply_transforms(image, label, epoch, idx)

        # 5. 转换为tensor（完全参照 image_dataset.py）
        image = torch.from_numpy(image.copy()).permute(2, 0, 1)  # [H, W, C] -> [C, H, W]

        # 统一处理标签tensor转换
        if len(label.shape) == 2:
            # 掩码：[H, W] -> [1, H, W]
            label = torch.from_numpy(label).unsqueeze(0)
        else:
            # 流场标签：[C, H, W] -> [C, H, W]
            label = torch.from_numpy(label)

        # 6. 提取元数据
        metadata = {}
        for key in ['cell_type', 'condition', 'source', 'split']:
            if key in row:
                metadata[key] = row[key]

        # 7. 获取样本权重
        sample_weight = float(row.get(self.weight_key, 1.0))
        if pd.isna(sample_weight):
            sample_weight = 1.0

        return {
            "image": image,
            "label": label,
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
    mode: str = 'mask',
    filter_config: Optional[Dict[str, Any]] = None,
    weight_key: str = 'sample_weight',
    transform_config: Optional[Dict[str, Any]] = None,
    is_training: bool = True,
    seed: Optional[int] = None,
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
        mode: 标签读取模式（'mask' 或 'flow'）
        filter_config: 筛选配置字典
            - 示例: {'cell_type': 'HeLa', 'source': 'finetune'}
            - 支持列表值: {'cell_type': ['HeLa', 'A549']}
        weight_key: CSV 中样本权重的列名
        transform_config: 数据变换配置字典
        is_training: 是否为训练模式
        seed: 随机种子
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
        mode=mode,
        weight_key=weight_key,
        transform_config=transform_config,
        is_training=is_training,
        seed=seed,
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
    image_key: str = 'image_path',
    target_key: str = 'mask_path',
    data_root: Optional[Union[str, Path]] = None,
    mode: str = 'mask',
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
    """
    通用 Dataloader 工厂函数 (自动适配常规训练与混合微调)
    
    Args:
        primary_csv_path: 主数据 CSV (常规训练数据 或 微调数据)
        secondary_csv_path: 辅数据 CSV (Anchor 数据). 默认为 None.
        mix_ratio: 混合比例 (Primary : Secondary = 1 : mix_ratio). 
                   例如 0.5 代表辅数据采样量是主数据的 0.5 倍.
        batch_size: 批次大小
        num_workers: DataLoader 工作进程数
        image_key: CSV 中图像路径的列名
        target_key: CSV 中标签路径的列名
        data_root: 数据根目录
        mode: 标签读取模式（'mask' 或 'flow'）
        weight_key: CSV 中样本权重的列名
        filter_config: 筛选配置字典
        split: 数据集分割（'train', 'val', 'test'），用于主数据集
        secondary_split: 辅数据集的分割（'train', 'val', 'test'）。如果为 None，则：
            - 如果 secondary_csv 有 split 列，使用与主数据集相同的 split
            - 如果 secondary_csv 没有 split 列，使用所有数据（适用于 anchor 数据）
        worker_init_fn: DataLoader worker 初始化函数（用于设置随机种子）
        transform_config: 数据变换配置字典
        is_training: 是否为训练模式
        seed: 随机种子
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
        mode=mode,
        filter_config=filter_config,
        weight_key=weight_key,
        transform_config=transform_config,
        is_training=is_training,
        seed=seed,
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
        mode=mode,
        filter_config=filter_config,
        weight_key=weight_key,
        transform_config=transform_config,  # 必须保持变换一致
        is_training=is_training,
        seed=seed,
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
