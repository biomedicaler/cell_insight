"""
核心功能测试
验证各个功能模块是否正常工作
"""

import pytest
import torch
import numpy as np
import tempfile
import shutil
from pathlib import Path
import sys
import os

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.dataloader.image_data_manager import ImageDataManager
from src.dataloader.image_dataset import ImageDataset
from src.models.auto_factory import AutoModelFactory
from src.evaluation.segmentation_metrics import SegMetricsTorch
from src.pipeline.base_pipeline import BasePipeline


class TestCoreFunctionality:
    """核心功能测试类"""

    @pytest.fixture
    def test_data_dir(self):
        """测试数据目录"""
        return "/mnt/disk1/cell_space/test_dataset/Incucyte_data/cell_1"

    @pytest.fixture
    def temp_dir(self):
        """临时目录"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def sample_config(self, test_data_dir):
        """示例配置"""
        return {
            "data": {
                "data_dir": test_data_dir,
                "image_formats": [".tif", ".tiff", ".png", ".jpg", ".jpeg"],
                "label_type": "mask",
                "label_suffix": "",
            },
            "loader": {
                "batch_size": 2,
                "num_workers": 0,  # 避免多进程问题
                "shuffle": True,
            },
            "transform": {
                "target_size": [256, 256],
                "enable_augmentation": True,
                "scale_range": 1.0,
                "do_flip": True,
                "rotate": True,
            },
            "seed": 42,
        }

    def test_data_loading_functionality(self, sample_config):
        """测试数据加载功能"""
        # 测试数据管理器初始化
        data_manager = ImageDataManager(sample_config)
        assert data_manager is not None

        # 测试数据加载器创建
        train_loader = data_manager.create_train_loader()
        val_loader = data_manager.create_val_loader()
        test_loader = data_manager.create_test_loader()

        assert train_loader is not None
        assert val_loader is not None
        assert test_loader is not None

        # 测试数据加载
        batch = next(iter(train_loader))
        assert "image" in batch
        assert "label" in batch  # 数据加载器返回的是"label"而不是"mask"
        assert batch["image"].shape[0] == sample_config["loader"]["batch_size"]
        assert batch["image"].shape[1] == 1  # 单通道图像
        assert batch["image"].shape[2] == 256  # 目标尺寸
        assert batch["image"].shape[3] == 256

        print(f"✅ 数据加载功能正常")
        print(f"   批次大小: {batch['image'].shape[0]}")
        print(f"   图像尺寸: {batch['image'].shape[2:4]}")
        print(f"   数据类型: {batch['image'].dtype}")

    def test_data_preprocessing_functionality(self, sample_config):
        """测试数据预处理功能"""
        data_manager = ImageDataManager(sample_config)
        train_loader = data_manager.create_train_loader()

        # 获取一个批次的数据
        batch = next(iter(train_loader))
        image = batch["image"]
        mask = batch["label"]  # 数据加载器返回的是"label"而不是"mask"

        # 测试数据范围（数据加载器返回的是原始0-255范围）
        assert image.min() >= 0.0
        assert image.max() <= 255.0
        assert mask.min() >= 0.0
        assert mask.max() <= 255.0

        # 测试数据类型
        assert image.dtype == torch.float32
        assert mask.dtype == torch.float32

        # 测试数据形状
        assert image.shape[1] == 1  # 单通道图像
        assert mask.shape[1] == 1  # 单通道掩码

        print(f"✅ 数据预处理功能正常")
        print(f"   图像范围: [{image.min():.3f}, {image.max():.3f}]")
        print(f"   掩码范围: [{mask.min():.3f}, {mask.max():.3f}]")
        print(f"   图像形状: {image.shape}")
        print(f"   掩码形状: {mask.shape}")

    def test_randomness_control(self, sample_config):
        """测试随机性控制"""
        # 测试相同种子的可复现性
        config1 = sample_config.copy()
        config2 = sample_config.copy()

        data_manager1 = ImageDataManager(config1)
        data_manager2 = ImageDataManager(config2)

        train_loader1 = data_manager1.create_train_loader()
        train_loader2 = data_manager2.create_train_loader()

        # 获取相同批次的数据
        batch1 = next(iter(train_loader1))
        batch2 = next(iter(train_loader2))

        # 数据应该完全相同（相同种子）
        assert torch.allclose(batch1["image"], batch2["image"], atol=1e-6)
        assert torch.allclose(batch1["label"], batch2["label"], atol=1e-6)

        # 测试不同种子的差异性
        config3 = sample_config.copy()
        config3["seed"] = 123
        data_manager3 = ImageDataManager(config3)
        train_loader3 = data_manager3.create_train_loader()
        batch3 = next(iter(train_loader3))

        # 不同种子的数据应该不同
        assert not torch.allclose(batch1["image"], batch3["image"], atol=1e-6)

        print(f"✅ 随机性控制功能正常")
        print(
            f"   相同种子数据一致性: {torch.allclose(batch1['image'], batch2['image'])}"
        )
        print(
            f"   不同种子数据差异性: {not torch.allclose(batch1['image'], batch3['image'])}"
        )

    def test_configuration_management(self, sample_config):
        """测试配置管理功能"""
        # 测试配置加载
        data_manager = ImageDataManager(sample_config)
        assert data_manager.config == sample_config

        # 测试配置验证
        assert data_manager.batch_size == sample_config["loader"]["batch_size"]
        assert data_manager.num_workers == sample_config["loader"]["num_workers"]
        assert data_manager.shuffle == sample_config["loader"]["shuffle"]

        # 测试参数覆盖
        config_override = sample_config.copy()
        config_override["loader"]["batch_size"] = 4
        data_manager_override = ImageDataManager(config_override)
        assert data_manager_override.batch_size == 4

        print(f"✅ 配置管理功能正常")
        print(f"   批次大小: {data_manager.batch_size}")
        print(f"   工作进程数: {data_manager.num_workers}")
        print(f"   随机打乱: {data_manager.shuffle}")

    def test_evaluation_metrics(self):
        """测试评估指标功能"""
        # 创建测试数据（2D张量，不是4D）
        pred_mask = torch.rand(64, 64)
        gt_mask = torch.randint(0, 2, (64, 64)).float()

        # 测试SegMetricsTorch
        metrics_calculator = SegMetricsTorch(device="cpu")
        metrics = metrics_calculator(pred_mask, gt_mask)

        # 验证指标计算
        assert "dice" in metrics
        assert "iou" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "specificity" in metrics

        # 验证指标范围
        assert 0.0 <= metrics["dice"] <= 1.0
        assert 0.0 <= metrics["iou"] <= 1.0
        assert 0.0 <= metrics["precision"] <= 1.0
        assert 0.0 <= metrics["recall"] <= 1.0
        assert 0.0 <= metrics["specificity"] <= 1.0

        print(f"✅ 评估指标功能正常")
        print(f"   Dice: {metrics['dice']:.4f}")
        print(f"   IoU: {metrics['iou']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall: {metrics['recall']:.4f}")
        print(f"   Specificity: {metrics['specificity']:.4f}")

    def test_model_creation(self, sample_config):
        """测试模型创建功能"""
        # 测试模型工厂
        factory = AutoModelFactory()
        model_info = factory.get_model_info("cellprob")
        assert model_info is not None

        # 测试模型创建
        model = factory.create_model("cellprob", sample_config)
        assert model is not None

        # 测试模型基本信息
        model_info = model.get_model_info()
        assert "model_name" in model_info
        assert "num_parameters" in model_info
        assert "model_size_mb" in model_info

        print(f"✅ 模型创建功能正常")
        print(f"   模型名称: {model_info['model_name']}")
        print(f"   参数数量: {model_info['num_parameters']:,}")
        print(f"   模型大小: {model_info['model_size_mb']:.2f} MB")

    def test_model_forward_pass(self, sample_config):
        """测试模型前向传播"""
        # 创建模型
        factory = AutoModelFactory()
        model = factory.create_model("cellprob", sample_config)

        # 创建测试输入（3通道，模型期望的格式）
        batch_size = 2
        input_tensor = torch.randn(batch_size, 3, 256, 256)

        # 确保输入在CPU上
        input_tensor = input_tensor.cpu()
        model = model.cpu()

        # 测试前向传播
        model.eval()
        with torch.no_grad():
            output = model(input_tensor)

        # 验证输出
        assert output is not None
        assert output.shape[0] == batch_size
        assert output.shape[1] == 1  # 单通道输出
        assert output.shape[2] == 256
        assert output.shape[3] == 256

        print(f"✅ 模型前向传播功能正常")
        print(f"   输入形状: {input_tensor.shape}")
        print(f"   输出形状: {output.shape}")
        print(f"   输出范围: [{output.min():.3f}, {output.max():.3f}]")

    def test_pipeline_normalization(self, sample_config):
        """测试pipeline中的归一化处理"""
        from src.pipeline.cellprob.wandb_cellprob_pipeline import WandBCellprobPipeline

        # 创建pipeline
        pipeline = WandBCellprobPipeline(sample_config)

        # 创建测试数据（模拟数据加载器返回的格式）
        batch_size = 2
        test_data = {
            "image": torch.rand(batch_size, 1, 256, 256) * 255,  # 0-255范围
            "label": torch.randint(0, 2, (batch_size, 1, 256, 256)).float() * 255,
            "label_type": "mask",
        }

        # 测试prepare_data方法（包含归一化）
        processed_data = pipeline.prepare_data(test_data)

        # 验证归一化后的数据
        normalized_image = processed_data["input"]
        assert normalized_image.min() >= 0.0
        assert normalized_image.max() <= 1.0
        assert normalized_image.shape[1] == 3  # 单通道转换为3通道

        print(f"✅ Pipeline归一化功能正常")
        print(
            f"   原始图像范围: [{test_data['image'].min():.3f}, {test_data['image'].max():.3f}]"
        )
        print(
            f"   归一化后范围: [{normalized_image.min():.3f}, {normalized_image.max():.3f}]"
        )
        print(f"   归一化后形状: {normalized_image.shape}")


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v"])
