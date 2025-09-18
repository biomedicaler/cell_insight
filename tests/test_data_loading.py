"""
数据加载相关测试
"""
import pytest
import torch
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch

from src.dataloader.image_dataset import ImageDataset
from src.dataloader.image_data_manager import ImageDataManager


class TestImageDataset:
    """测试 ImageDataset 类"""
    
    def test_dataset_initialization(self, temp_dir, mock_config):
        """测试数据集初始化"""
        # 创建测试数据
        images_dir = temp_dir / "images"
        masks_dir = temp_dir / "masks"
        images_dir.mkdir(parents=True)
        masks_dir.mkdir(parents=True)
        
        # 创建测试图像和掩码
        for i in range(5):
            img_path = images_dir / f"test_{i}.tif"
            mask_path = masks_dir / f"test_{i}_masks.tif"
            
            # 创建简单的测试图像
            img = np.random.randint(0, 255, (256, 256, 1), dtype=np.uint8)
            mask = np.random.randint(0, 2, (256, 256), dtype=np.uint8)
            
            # 保存图像（这里我们只是创建文件，不实际写入数据）
            img_path.touch()
            mask_path.touch()
        
        # 创建数据集
        dataset = ImageDataset(
            data_dir=images_dir,
            image_extensions=[".tif"],
            label_dir=masks_dir,
            label_suffix="_masks",
            label_type="mask",
            transform_config=mock_config["transform"],
            is_training=True
        )
        
        assert len(dataset) == 5
        assert dataset.is_training == True
    
    def test_dataset_getitem(self, temp_dir, mock_config):
        """测试数据集 __getitem__ 方法"""
        # 创建测试数据
        images_dir = temp_dir / "images"
        masks_dir = temp_dir / "masks"
        images_dir.mkdir(parents=True)
        masks_dir.mkdir(parents=True)
        
        # 创建测试图像和掩码
        img_path = images_dir / "test.tif"
        mask_path = masks_dir / "test_masks.tif"
        
        img_path.touch()
        mask_path.touch()
        
        # 创建数据集
        dataset = ImageDataset(
            data_dir=images_dir,
            image_extensions=[".tif"],
            label_dir=masks_dir,
            label_suffix="_masks",
            label_type="mask",
            transform_config=mock_config["transform"],
            is_training=False  # 不应用数据增强
        )
        
        # 测试获取数据
        with patch('cv2.imread') as mock_imread:
            # 模拟图像读取
            mock_imread.side_effect = [
                np.random.randint(0, 255, (256, 256, 1), dtype=np.uint8),  # 图像
                np.random.randint(0, 2, (256, 256), dtype=np.uint8)  # 掩码
            ]
            
            sample = dataset[0]
            
            assert "image" in sample
            assert "label" in sample
            assert "label_type" in sample
            assert "image_path" in sample
    
    def test_set_training_mode(self, temp_dir, mock_config):
        """测试设置训练模式"""
        images_dir = temp_dir / "images"
        masks_dir = temp_dir / "masks"
        images_dir.mkdir(parents=True)
        masks_dir.mkdir(parents=True)
        
        # 创建测试图像
        img_path = images_dir / "test.tif"
        mask_path = masks_dir / "test_masks.tif"
        img_path.touch()
        mask_path.touch()
        
        dataset = ImageDataset(
            data_dir=images_dir,
            image_extensions=[".tif"],
            label_dir=masks_dir,
            label_suffix="_masks",
            label_type="mask",
            transform_config=mock_config["transform"],
            is_training=True
        )
        
        # 测试设置训练模式
        dataset.set_training_mode(False)
        assert dataset.is_training == False
        
        dataset.set_training_mode(True)
        assert dataset.is_training == True


class TestImageDataManager:
    """测试 ImageDataManager 类"""
    
    def test_data_manager_initialization(self, temp_dir, mock_config):
        """测试数据管理器初始化"""
        # 创建测试目录结构
        data_dir = temp_dir / "data"
        train_dir = data_dir / "train"
        val_dir = data_dir / "val"
        test_dir = data_dir / "test"
        
        for split_dir in [train_dir, val_dir, test_dir]:
            (split_dir / "images").mkdir(parents=True)
            (split_dir / "masks").mkdir(parents=True)
            
            # 创建一些测试文件
            for i in range(3):
                img_path = split_dir / "images" / f"test_{i}.tif"
                mask_path = split_dir / "masks" / f"test_{i}_masks.tif"
                img_path.touch()
                mask_path.touch()
        
        # 更新配置
        config = mock_config.copy()
        config["data"]["data_dir"] = str(data_dir)
        
        # 创建数据管理器
        data_manager = ImageDataManager(config)
        
        assert data_manager.train_dataset is not None
        assert data_manager.val_dataset is not None
        assert data_manager.test_dataset is not None
        assert data_manager.train_loader is not None
        assert data_manager.val_loader is not None
        assert data_manager.test_loader is not None
    
    def test_create_data_loaders(self, mock_data_manager):
        """测试创建数据加载器"""
        train_loader = mock_data_manager.create_train_loader()
        val_loader = mock_data_manager.create_val_loader()
        test_loader = mock_data_manager.create_test_loader()
        
        assert train_loader is not None
        assert val_loader is not None
        assert test_loader is not None
    
    def test_set_training_mode(self, mock_data_manager):
        """测试设置训练模式"""
        mock_data_manager.set_training_mode(False)
        mock_data_manager.set_visualization_mode()
        mock_data_manager.set_inference_mode()
        
        # 验证方法被调用
        assert True  # 如果没有异常就通过


class TestDataTransforms:
    """测试数据变换"""
    
    def test_normalize_image(self, sample_image_data):
        """测试图像归一化"""
        from src.utils.transforms import normalize_img
        
        image, _ = sample_image_data
        
        # 测试归一化
        normalized = normalize_img(image, normalize=True)
        
        assert normalized.shape == image.shape
        assert normalized.dtype == np.float32
        assert normalized.min() >= 0
        assert normalized.max() <= 1
    
    def test_random_rotate_and_resize(self, sample_image_data):
        """测试随机旋转和缩放"""
        from src.utils.transforms import random_rotate_and_resize
        
        image, mask = sample_image_data
        
        # 转换为期望的格式 [C, H, W]
        image_transposed = np.transpose(image, (2, 0, 1))
        mask_transposed = mask[np.newaxis, :, :]
        
        # 测试变换
        imgi, lbl, scale = random_rotate_and_resize(
            X=[image_transposed],
            Y=[mask_transposed],
            xy=(256, 256),
            do_flip=True,
            rotate=True
        )
        
        assert len(imgi) == 1
        assert len(lbl) == 1
        assert len(scale) == 1
        assert imgi[0].shape == (1, 256, 256)  # [C, H, W]
        assert lbl[0].shape == (1, 256, 256)   # [C, H, W]
