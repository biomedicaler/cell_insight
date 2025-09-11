"""
COCO格式数据集
处理COCO格式的标注数据
"""

import json
import os
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union, Callable
from torch.utils.data import Dataset, DataLoader
import cv2
from PIL import Image
import logging

logger = logging.getLogger(__name__)


class COCOCellDataset(Dataset):
    """COCO格式细胞数据集，专门用于LiveCell等细胞分割任务"""

    def __init__(
        self,
        annotation_file: str,
        image_dir: str,
        transform: Optional[Callable] = None,
    ):
        """初始化COCO细胞数据集

        Args:
            annotation_file: COCO标注文件路径
            image_dir: 图像目录路径
            transform: 数据变换函数
        """
        self.annotation_file = Path(annotation_file)
        self.image_dir = Path(image_dir)
        self.transform = transform

        # 加载COCO标注数据
        self.coco_data = self._load_coco_annotations()

        # 获取图像列表
        self.image_ids = [img["id"] for img in self.coco_data["images"]]

        logger.info(f"COCO细胞数据集初始化完成: {len(self.image_ids)} 张图像")

    def _load_coco_annotations(self) -> Dict[str, Any]:
        """加载COCO标注数据"""
        if not self.annotation_file.exists():
            raise FileNotFoundError(f"标注文件不存在: {self.annotation_file}")

        with open(self.annotation_file, "r") as f:
            coco_data = json.load(f)

        return coco_data

    def _get_image_path(self, image_id: int) -> Path:
        """获取图像路径"""
        # 查找图像信息
        image_info = None
        for img in self.coco_data["images"]:
            if img["id"] == image_id:
                image_info = img
                break

        if image_info is None:
            raise ValueError(f"找不到图像ID {image_id}")

        image_path = self.image_dir / image_info["file_name"]
        return image_path

    def _get_mask_for_image(self, image_id: int) -> np.ndarray:
        """获取图像的掩码"""
        # 查找该图像的所有标注
        image_annotations = []
        for ann in self.coco_data["annotations"]:
            if ann["image_id"] == image_id:
                image_annotations.append(ann)

        if not image_annotations:
            # 如果没有标注，直接报错
            raise ValueError(f"图像ID {image_id} 没有找到任何标注信息")

        # 获取图像尺寸
        image_info = None
        for img in self.coco_data["images"]:
            if img["id"] == image_id:
                image_info = img
                break

        if image_info is None:
            raise ValueError(f"找不到图像ID {image_id}")

        height, width = image_info["height"], image_info["width"]

        # 创建掩码
        mask = np.zeros((height, width), dtype=np.uint16)

        for ann in image_annotations:
            if "segmentation" in ann and ann["segmentation"]:
                # 处理分割标注
                for seg in ann["segmentation"]:
                    if isinstance(seg, dict) and "counts" in seg:
                        # RLE格式分割
                        try:
                            from pycocotools import mask as coco_mask

                            rle = coco_mask.frPyObjects(seg, height, width)
                            seg_mask = coco_mask.decode(rle)
                            if len(seg_mask.shape) == 3:
                                seg_mask = seg_mask[:, :, 0]
                            mask = np.logical_or(mask, seg_mask > 0).astype(np.uint16)
                        except ImportError:
                            logger.warning(
                                "pycocotools not available, skipping RLE segmentation"
                            )
                    elif isinstance(seg, list) and len(seg) >= 6:
                        # 多边形格式分割
                        points = np.array(seg).reshape(-1, 2).astype(np.int32)
                        cv2.fillPoly(mask, [points], 1)
            elif "bbox" in ann:
                # 处理边界框标注
                bbox = ann["bbox"]
                x, y, w, h = bbox
                x, y, w, h = int(x), int(y), int(w), int(h)
                mask[y : y + h, x : x + w] = 1

        return mask

    def _get_flow_for_image(self, image_id: int) -> Optional[np.ndarray]:
        """获取图像的流场数据

        Args:
            image_id: 图像ID

        Returns:
            Optional[np.ndarray]: 流场数据 [2, H, W] 或 None
        """
        # 查找流场文件
        image_info = None
        for img in self.coco_data["images"]:
            if img["id"] == image_id:
                image_info = img
                break

        if image_info is None:
            return None

        # 构建流场文件路径（流场文件在与image_dir同级的flows子文件夹中）
        flow_dir = self.image_dir.parent / "flows"
        flow_path = flow_dir / image_info["file_name"]

        if flow_path.exists():
            try:
                flow = np.load(flow_path)
                return flow
            except Exception as e:
                logger.warning(f"加载流场数据失败: {flow_path}, 错误: {e}")
                return None

        return None

    def _load_image(self, image_path: Path) -> np.ndarray:
        """加载图像"""
        try:
            # 尝试使用PIL加载
            image = Image.open(image_path)
            image = np.array(image)

            # 处理不同通道数
            if len(image.shape) == 3:
                if image.shape[2] == 4:  # RGBA
                    image = image[:, :, :3]  # 转换为RGB
                elif image.shape[2] == 1:  # 灰度
                    image = np.stack([image[:, :, 0]] * 3, axis=2)  # 转换为RGB
            else:  # 灰度
                image = np.stack([image] * 3, axis=2)  # 转换为RGB

            return image.astype(np.float32)

        except Exception as e:
            logger.warning(f"PIL加载失败，尝试OpenCV: {e}")
            try:
                # 使用OpenCV加载
                image = cv2.imread(str(image_path))
                if image is None:
                    raise ValueError(f"无法加载图像: {image_path}")

                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                return image.astype(np.float32)

            except Exception as e2:
                logger.error(f"图像加载失败: {image_path}, 错误: {e2}")
                raise

    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """获取数据项"""
        image_id = self.image_ids[idx]

        # 获取图像路径
        image_path = self._get_image_path(image_id)

        # 加载图像
        image = self._load_image(image_path)

        # 获取掩码
        mask = self._get_mask_for_image(image_id)

        # 应用变换
        if self.transform:
            image, mask = self.transform(image, mask)

        # 尝试加载流场数据（如果存在）
        flow = self._get_flow_for_image(image_id)

        result = {
            "image": image,
            "mask": mask,
            "image_path": str(image_path),
            "image_id": image_id,
        }

        if flow is not None:
            result["flow"] = flow

        return result

    def get_class_info(self) -> Dict[str, Any]:
        """获取类别信息"""
        if "categories" in self.coco_data:
            return {
                "categories": self.coco_data["categories"],
                "num_classes": len(self.coco_data["categories"]),
            }
        return {"categories": [], "num_classes": 0}

    def get_image_info(self, image_id: int) -> Optional[Dict[str, Any]]:
        """获取图像信息"""
        for img in self.coco_data["images"]:
            if img["id"] == image_id:
                return img
        return None


def create_coco_collate_fn():
    """创建COCO数据集的批次整理函数"""

    def collate_fn(batch):
        """自定义批次整理函数"""
        # 现在batch是字典列表，需要分别提取image、mask、flow和image_path
        images = [item["image"] for item in batch]
        masks = [item["mask"] for item in batch]
        image_paths = [item["image_path"] for item in batch]

        # 检查是否有流场数据
        flows = [item.get("flow") for item in batch]
        has_flow = any(flow is not None for flow in flows)

        # 转换为numpy数组
        images = np.array(images)
        masks = np.array(masks)

        result = {
            "image": torch.from_numpy(images),
            "mask": torch.from_numpy(masks),
            "image_path": image_paths,  # 添加文件路径信息
        }

        # 如果有流场数据，添加到结果中
        if has_flow:
            # 过滤掉None值并转换为numpy数组
            valid_flows = [flow for flow in flows if flow is not None]
            if valid_flows:
                flows_array = np.array(valid_flows)
                result["flow"] = torch.from_numpy(flows_array)

        return result

    return collate_fn


def create_coco_transform(is_train: bool = False):
    """创建COCO数据变换函数"""
    try:
        from cellpose.transforms import normalize_img
    except ImportError:
        # 如果cellpose不可用，使用简单的标准化
        def normalize_img(img, normalize=True, axis=0):
            if normalize:
                img = (img - img.mean(axis=axis, keepdims=True)) / (
                    img.std(axis=axis, keepdims=True) + 1e-8
                )
            return img

    def transform(image, mask):
        # 转换为CHW格式（如果还不是的话）
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = np.transpose(image, (2, 0, 1))

        # 使用Cellpose的标准化函数，与TIF数据集保持一致
        image = normalize_img(image, normalize=True, axis=0)

        # 确保mask是uint16格式，与TIF数据集保持一致，兼容OpenCV
        # 二值化mask
        mask = (mask > 0).astype(np.uint16)
        return image, mask

    return transform


def create_coco_dataloaders(
    data_dir: Union[str, Path],
    batch_size: int = 8,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 0,
) -> Tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]:
    """创建COCO格式的数据加载器

    Args:
        data_dir: 数据根目录
        batch_size: 批次大小
        num_workers: 工作进程数
        pin_memory: 是否使用pin_memory
        seed: 随机种子

    Returns:
        Tuple[DataLoader, DataLoader, DataLoader]: 训练、验证、测试数据加载器
    """
    from torch.utils.data import DataLoader

    data_dir = Path(data_dir)

    # LiveCell数据集结构
    train_val_images_dir = data_dir / "images" / "livecell_train_val_images"
    test_images_dir = data_dir / "images" / "livecell_test_images"

    # 注释文件路径
    train_ann_file = data_dir / "livecell_coco_train.json"
    val_ann_file = data_dir / "livecell_coco_val.json"
    test_ann_file = data_dir / "livecell_coco_test.json"

    # 创建变换函数
    train_transform = create_coco_transform(is_train=True)
    val_transform = create_coco_transform(is_train=False)

    # 创建批次整理函数
    collate_fn = create_coco_collate_fn()

    # 创建数据集
    train_dataset = None
    val_dataset = None
    test_dataset = None

    if train_ann_file.exists():
        train_dataset = COCOCellDataset(
            str(train_ann_file),
            str(train_val_images_dir),
            transform=train_transform,
        )

    if val_ann_file.exists():
        val_dataset = COCOCellDataset(
            str(val_ann_file),
            str(train_val_images_dir),
            transform=val_transform,
        )

    if test_ann_file.exists():
        test_dataset = COCOCellDataset(
            str(test_ann_file),
            str(test_images_dir),
            transform=val_transform,
        )

    # 创建数据加载器
    train_loader = None
    if train_dataset:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
        )

    val_loader = None
    if val_dataset:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers // 2,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
        )

    test_loader = None
    if test_dataset:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers // 2,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
        )

    return train_loader, val_loader, test_loader
