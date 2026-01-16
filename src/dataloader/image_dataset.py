"""
直接图片载入数据集
支持从各种格式的图片直接载入数据
"""

import os
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
from torch.utils.data import Dataset
import cv2
from ..utils.transforms import random_rotate_and_resize, normalize_img
from PIL import Image
import logging
import random

logger = logging.getLogger(__name__)


class ImageDataset(Dataset):
    """直接图片载入数据集"""

    def __init__(
        self,
        data_dir: Union[str, Path],
        image_extensions: List[str] = [".jpg", ".jpeg", ".png", ".tiff", ".tif"],
        label_dir: Optional[Union[str, Path]] = None,
        label_suffix: str = ".npy",
        label_type: str = "flow_labels",  # "mask" 或 "flow_labels"
        transform_config: Optional[Dict[str, Any]] = None,
        is_training: bool = True,  # 是否为训练模式，训练时应用数据增强，推理时不应用
        seed: Optional[int] = None,  # 随机种子，用于可复现的数据增强
    ):
        """初始化图片数据集

        Args:
            data_dir: 数据根目录
            image_extensions: 支持的图像扩展名
            label_dir: 标签目录，如果为None则从图像文件名推断
            label_suffix: 标签文件后缀
            label_type: 标签类型，"mask"表示传统掩码，"flow_labels"表示包含细胞概率和流场的组合标签
            transform_config: 数据变换配置
            is_training: 是否为训练模式，训练时应用数据增强，推理时不应用
            seed: 随机种子，用于可复现的数据增强。如果为None，则使用当前随机状态
        """
        self.data_dir = Path(data_dir)
        self.image_extensions = image_extensions
        self.label_dir = Path(label_dir) if label_dir else None
        self.label_suffix = label_suffix
        self.label_type = label_type
        self.transform_config = transform_config or {}
        # 从 transform_config 中读取 preprocessing 配置，如果没有则使用默认值
        self.preprocessing_config = self.transform_config.get("preprocessing", {})
        self.is_training = is_training
        self.seed = seed

        self.current_epoch = 0

        self.image_files = self._get_image_files()

        logger.info(
            f"初始化数据集: {len(self.image_files)} 个图像文件, 标签类型: {self.label_type}"
        )

    def _get_image_files(self) -> List[Path]:
        """获取所有图像文件"""
        image_files = []

        images_dir = self.data_dir / "images"
        if images_dir.exists():
            for ext in self.image_extensions:
                pattern = f"*{ext}"
                image_files.extend(images_dir.glob(pattern))
        else:
            for ext in self.image_extensions:
                pattern = f"*{ext}"
                image_files.extend(self.data_dir.glob(pattern))

        image_files = sorted(list(set(image_files)))

        logger.info(f"找到 {len(image_files)} 个图像文件")
        return image_files

    def _get_label_path(self, image_path: Path) -> Optional[Path]:
        """获取标签文件路径"""
        base_name = image_path.stem

        if self.label_type == "mask":
            # 传统掩码文件 - 尝试多种格式
            # 格式：原文件名 + 后缀 + 扩展名，如 image1_masks.tif
            label_base = base_name + self.label_suffix
            # 首先尝试与图像相同的扩展名
            label_paths = [label_base + image_path.suffix]
            # 然后尝试其他支持的格式
            for ext in self.image_extensions:
                if ext != image_path.suffix:
                    label_paths.append(label_base + ext)
        else:  # flow_labels
            # 流场标签文件（.npy格式）
            # 格式：原文件名 + 后缀，如 image1_masks.npy
            label_filename = base_name + self.label_suffix
            label_paths = [label_filename]

        # 尝试不同的标签文件路径
        for label_filename in label_paths:
            if self.label_dir:
                label_path = self.label_dir / label_filename
            else:
                if self.label_type == "mask":
                    # 传统掩码文件在 masks 目录中
                    label_path = image_path.parent.parent / "masks" / label_filename
                else:  # flow_labels
                    # 流场标签文件在 flows 目录中
                    label_path = image_path.parent.parent / "flows" / label_filename

            if label_path.exists():
                return label_path

        return None

    def _load_label(self, label_path: Path) -> np.ndarray:
        """加载标签数据

        支持两种格式：
        1. 传统掩码: 图像文件格式 (.tif, .png等)
        2. 流场标签: .npy文件，格式为 [cell_prob, flow_y, flow_x]
        """
        try:
            if self.label_type == "mask":
                # 加载传统掩码
                if label_path.suffix.lower() in [".tif", ".tiff"]:
                    mask = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
                else:
                    mask = np.array(Image.open(label_path))

                if len(mask.shape) == 3:
                    mask = mask[:, :, 0]  # 取第一个通道

                return mask.astype(np.int32)

            else:  # flow_labels
                # 加载流场标签 [cell_prob, flow_y, flow_x]
                labels = np.load(label_path)

                if len(labels.shape) == 3 and labels.shape[0] == 3:
                    # 格式: [cell_prob, flow_y, flow_x]
                    return labels.astype(np.float32)
                else:
                    raise ValueError(f"不支持的流场标签格式: {labels.shape}")

        except Exception as e:
            logger.error(f"标签加载失败: {label_path}, 错误: {e}")
            raise

    def _apply_transforms(
        self,
        image: np.ndarray,
        label: np.ndarray,
        epoch: int = 0,
        idx: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """应用数据变换"""
        target_size = self.transform_config.get("target_size", (256, 256))
        if isinstance(target_size, int):
            target_size = (target_size, target_size)
        
        # 如果 target_size 为 None，跳过 resize/crop（用于大图推理）
        if target_size is None:
            return image, label

        enable_augmentation = self.transform_config.get("enable_augmentation", True)

        # 无论是否训练，都需要 resize/crop 到 target_size
        # is_training 只控制是否做数据增强（旋转、翻转、随机缩放）
        if enable_augmentation:
            if self.is_training:
                # 训练模式：应用数据增强
                scale_range = self.transform_config.get("scale_range", 1.0)
                do_flip = self.transform_config.get("do_flip", True)
                rotate = self.transform_config.get("rotate", True)
            else:
                # 验证/测试模式：不做数据增强，只 resize/crop
                scale_range = 0.0  # 不随机缩放
                do_flip = False    # 不翻转
                rotate = False     # 不旋转
        else:
            # 如果完全禁用增强，也不做 resize/crop
            return image, label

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

        # 从 preprocessing_config 中读取 rescale 参数
        rescale = self.preprocessing_config.get("rescale", None)
        imgi, lbl, scale = random_rotate_and_resize(
            X=[image_transposed],
            Y=[label_transposed],
            scale_range=scale_range,
            xy=target_size,
            do_flip=do_flip,
            rotate=rotate,
            rescale=rescale,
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

    def set_generator(self, generator: torch.Generator):
        """设置PyTorch生成器，用于数据增强的随机性控制

        Args:
            generator: PyTorch生成器
        """
        self.generator = generator

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """获取数据项"""
        image_path = self.image_files[idx]

        # 加载图像
        if image_path.suffix.lower() in [".tif", ".tiff"]:
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise IOError(f"cv2.imread 无法加载图像: {image_path}")

            # 统一颜色通道为 RGB
            if len(image.shape) == 3:
                if image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                elif image.shape[2] == 4:
                    image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        else:
            image = np.array(Image.open(image_path))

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

        image = image.astype(np.float32)
        # 从 preprocessing_config 中读取参数，使用 .get() 提供默认值
        image = normalize_img(
            image,
            normalize=self.preprocessing_config.get("normalize", True),
            invert=self.preprocessing_config.get("invert", False),
            axis=-1,
        )
        # 加载标签
        label_path = self._get_label_path(image_path)
        if label_path is None:
            raise FileNotFoundError(f"标签文件不存在: {image_path}")

        label = self._load_label(label_path)

        # 应用数据变换 - 只使用epoch和idx生成种子
        epoch = self.current_epoch
        image, label = self._apply_transforms(image, label, epoch, idx)

        # 转换为tensor
        image = torch.from_numpy(image.copy()).permute(2, 0, 1)

        # 统一处理标签tensor转换
        if len(label.shape) == 2:
            label = torch.from_numpy(label).unsqueeze(0)
        else:
            # 流场标签：[C, H, W] -> [C, H, W]
            label = torch.from_numpy(label)

        result = {
            "image": image,
            "label": label,
            "image_path": str(image_path),
            "label_path": str(label_path),
            "label_type": self.label_type,
        }

        return result

    def get_image_info(self, idx: int) -> Dict[str, Any]:
        """获取图像信息"""
        image_path = self.image_files[idx]
        label_path = self._get_label_path(image_path)

        return {
            "image_path": str(image_path),
            "label_path": str(label_path) if label_path else None,
            "has_label": label_path is not None,
            "label_type": self.label_type,
        }
