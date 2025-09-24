"""
pytest 配置文件
提供测试用的通用 fixtures 和配置
"""

import pytest
import torch
import numpy as np
import tempfile
import shutil
import os
from pathlib import Path
import sys

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture(scope="session")
def test_data_dir():
    """测试数据目录"""
    return "/mnt/disk1/cell_space/test_dataset/Incucyte_data/cell_1"


@pytest.fixture
def temp_dir():
    """临时目录"""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def device():
    """测试设备"""
    return torch.device("cpu")


@pytest.fixture
def seed():
    """测试种子"""
    return 42


@pytest.fixture(autouse=True)
def set_random_seed(seed):
    """自动设置随机种子"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


@pytest.fixture
def sample_image_tensor():
    """示例图像张量"""
    return torch.randn(2, 3, 256, 256)


@pytest.fixture
def sample_mask_tensor():
    """示例掩码张量"""
    return torch.randint(0, 2, (2, 1, 256, 256)).float()


@pytest.fixture
def sample_batch(sample_image_tensor, sample_mask_tensor):
    """示例批次数据"""
    return {
        "image": sample_image_tensor,
        "label": sample_mask_tensor
    }


@pytest.fixture
def basic_config(test_data_dir, temp_dir):
    """基础测试配置"""
    return {
        "model": {
            "name": "CellprobModel",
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
            "data_dir": test_data_dir,
            "image_formats": [".tif", ".tiff", ".png", ".jpg", ".jpeg"],
            "label_type": "mask",
            "label_suffix": ""
        },
        "transform": {
            "target_size": [256, 256],
            "enable_augmentation": True,
            "scale_range": 1.0,
            "do_flip": True,
            "rotate": True
        },
        "training": {
            "learning_rate": 0.0001,
            "weight_decay": 0.0001,
            "batch_size": 2,
            "epochs": 1,
            "device": "cpu",
            "optimizer": {
                "type": "adam",
                "lr": 0.0001,
                "weight_decay": 0.0001,
                "betas": [0.9, 0.999]
            }
        },
        "checkpoint": {
            "enabled": True,
            "save_frequency": 1,
            "save_best": True,
            "monitor": "val_loss",
            "save_dir": os.path.join(temp_dir, "checkpoints")
        },
        "loss": {
            "type": "cellpose_prob",
            "cell_prob_weight": 1.0,
            "flow_weight": 0.5
        },
        "postprocessing": {
            "flow_threshold": 0.4,
            "cellprob_threshold": 0.0,
            "min_size": 15,
            "stitch_threshold": 0.0
        },
        "loader": {
            "batch_size": 2,
            "num_workers": 0,
            "shuffle": True
        },
        "seed": 42
    }


@pytest.fixture
def inference_config(test_data_dir, temp_dir):
    """推理测试配置"""
    config = basic_config(test_data_dir, temp_dir)
    config["transform"]["enable_augmentation"] = False
    config["transform"]["do_flip"] = False
    config["transform"]["rotate"] = False
    config["loader"]["shuffle"] = False
    config["inference"] = {
        "output_dir": os.path.join(temp_dir, "inference_results"),
        "datasets": {
            "train": False,
            "val": True,
            "test": False
        }
    }
    return config


# 测试标记
def pytest_configure(config):
    """配置测试标记"""
    config.addinivalue_line(
        "markers", "slow: 标记为慢速测试"
    )
    config.addinivalue_line(
        "markers", "integration: 标记为集成测试"
    )
    config.addinivalue_line(
        "markers", "e2e: 标记为端到端测试"
    )
    config.addinivalue_line(
        "markers", "gpu: 标记为需要GPU的测试"
    )


# 测试收集钩子
def pytest_collection_modifyitems(config, items):
    """修改测试收集"""
    for item in items:
        # 自动标记慢速测试
        if "workflow" in item.name or "e2e" in item.name:
            item.add_marker(pytest.mark.slow)
        
        # 自动标记集成测试
        if "integration" in item.name or "workflow" in item.name:
            item.add_marker(pytest.mark.integration)
        
        # 自动标记端到端测试
        if "end_to_end" in item.name or "complete_workflow" in item.name:
            item.add_marker(pytest.mark.e2e)


# 测试报告钩子
def pytest_runtest_logreport(report):
    """测试报告钩子"""
    if report.when == "call":
        if report.outcome == "passed":
            print(f"✅ {report.nodeid} 通过")
        elif report.outcome == "failed":
            print(f"❌ {report.nodeid} 失败")
        elif report.outcome == "skipped":
            print(f"⏭️ {report.nodeid} 跳过")


# 测试会话钩子
def pytest_sessionstart(session):
    """测试会话开始"""
    print("🚀 开始测试会话")
    print(f"   项目根目录: {project_root}")
    print(f"   测试数据目录: /mnt/disk1/cell_space/test_dataset/Incucyte_data/cell_1")


def pytest_sessionfinish(session, exitstatus):
    """测试会话结束"""
    if exitstatus == 0:
        print("🎉 所有测试通过")
    else:
        print(f"💥 测试失败，退出码: {exitstatus}")
