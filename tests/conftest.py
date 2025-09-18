"""
pytest 配置文件
提供测试用的 fixtures 和配置
"""
import pytest
import torch
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch

# 设置测试环境
torch.manual_seed(42)
np.random.seed(42)


@pytest.fixture
def temp_dir():
    """创建临时目录用于测试"""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_image_data():
    """创建示例图像数据"""
    # 创建示例图像 (H, W, C)
    image = np.random.randint(0, 255, (256, 256, 1), dtype=np.uint8)
    mask = np.random.randint(0, 2, (256, 256), dtype=np.uint8)
    return image, mask


@pytest.fixture
def sample_batch_data():
    """创建示例批次数据"""
    batch_size = 4
    height, width = 256, 256
    
    # 创建批次数据
    images = torch.randn(batch_size, 1, height, width)
    masks = torch.randint(0, 2, (batch_size, 1, height, width)).float()
    
    return {
        "image": images,
        "label": masks,
        "label_type": ["mask"] * batch_size,
        "image_path": [f"test_image_{i}.tif" for i in range(batch_size)]
    }


@pytest.fixture
def mock_config():
    """创建模拟配置"""
    return {
        "model": {
            "name": "TestModel",
            "pretrained_model": "none",
            "diam_mean": 30.0,
            "device": "cpu",
            "use_bfloat16": False,
            "backbone": "vit_b",
            "patch_size": 8,
            "bsize": 256,
            "rdrop": 0.4,
            "nout": 1
        },
        "data": {
            "data_dir": "/tmp/test_data",
            "label_suffix": "_masks",
            "label_type": "mask"
        },
        "transform": {
            "target_size": [256, 256],
            "enable_augmentation": True,
            "scale_range": 1.0,
            "do_flip": True,
            "rotate": True
        },
        "training": {
            "epochs": 10,
            "batch_size": 4,
            "learning_rate": 1e-4,
            "weight_decay": 1e-5
        },
        "optimizer": {
            "type": "adam",
            "config": {
                "lr": 1e-4,
                "weight_decay": 1e-5,
                "betas": [0.9, 0.999]
            }
        },
        "lr_scheduler": {
            "type": "cosine",
            "config": {
                "T_max": 10
            }
        },
        "checkpoint": {
            "save_dir": "/tmp/test_checkpoints",
            "save_frequency": 5,
            "save_best": True,
            "monitor_metric": "val_loss"
        },
        "inference": {
            "output_dir": "/tmp/test_inference",
            "datasets": {
                "train": True,
                "val": True,
                "test": True
            }
        }
    }


@pytest.fixture
def mock_model():
    """创建模拟模型"""
    model = Mock()
    model.parameters.return_value = [torch.randn(10, 10)]
    model.eval.return_value = None
    model.train.return_value = None
    model.to.return_value = model
    model.cuda.return_value = model
    model.cpu.return_value = model
    
    # 模拟前向传播
    def forward(x):
        batch_size = x.shape[0]
        return torch.randn(batch_size, 1, x.shape[2], x.shape[3])
    
    model.forward = forward
    model.__call__ = forward
    
    return model


@pytest.fixture
def mock_optimizer():
    """创建模拟优化器"""
    optimizer = Mock()
    optimizer.zero_grad.return_value = None
    optimizer.step.return_value = None
    optimizer.param_groups = [{"lr": 1e-4}]
    return optimizer


@pytest.fixture
def mock_lr_scheduler():
    """创建模拟学习率调度器"""
    scheduler = Mock()
    scheduler.step.return_value = None
    scheduler.get_lr.return_value = [1e-4]
    scheduler.scheduler = Mock()
    scheduler.scheduler.get_lr.return_value = [1e-4]
    return scheduler


@pytest.fixture
def mock_data_manager():
    """创建模拟数据管理器"""
    data_manager = Mock()
    
    # 创建模拟数据集
    mock_dataset = Mock()
    mock_dataset.__len__ = Mock(return_value=100)
    mock_dataset.__getitem__ = Mock(return_value={
        "image": torch.randn(1, 256, 256),
        "label": torch.randint(0, 2, (1, 256, 256)).float(),
        "label_type": "mask",
        "image_path": "test_image.tif"
    })
    
    data_manager.train_dataset = mock_dataset
    data_manager.val_dataset = mock_dataset
    data_manager.test_dataset = mock_dataset
    
    # 创建模拟数据加载器
    mock_loader = Mock()
    mock_loader.__iter__ = Mock(return_value=iter([
        {
            "image": torch.randn(4, 1, 256, 256),
            "label": torch.randint(0, 2, (4, 1, 256, 256)).float(),
            "label_type": ["mask"] * 4,
            "image_path": [f"test_image_{i}.tif" for i in range(4)]
        }
    ]))
    mock_loader.__len__ = Mock(return_value=25)
    mock_loader.batch_size = 4
    
    data_manager.create_train_loader.return_value = mock_loader
    data_manager.create_val_loader.return_value = mock_loader
    data_manager.create_test_loader.return_value = mock_loader
    
    return data_manager


@pytest.fixture
def mock_wandb():
    """模拟 WandB"""
    with patch('wandb.init') as mock_init, \
         patch('wandb.log') as mock_log, \
         patch('wandb.finish') as mock_finish:
        
        mock_run = Mock()
        mock_init.return_value = mock_run
        
        yield {
            'init': mock_init,
            'log': mock_log,
            'finish': mock_finish,
            'run': mock_run
        }
