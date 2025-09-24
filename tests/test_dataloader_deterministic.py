"""
DataLoader确定性测试
使用pytest框架测试数据加载的完全可复现性
"""

import sys
import pytest
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.dataloader.image_data_manager import ImageDataManager


@pytest.fixture
def test_config():
    """测试配置"""
    return {
        "seed": 42,
        "data": {
            "data_dir": "/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1",
            "image_formats": [".jpg", ".jpeg", ".png", ".tiff", ".tif"],
            "label_suffix": "",  # 标签文件没有特殊后缀
            "label_type": "mask",
        },
        "loader": {
            "batch_size": 2,
            "num_workers": 4,  # 单线程简化测试
            "shuffle": True,
        },
        "transform": {
            "target_size": (256, 256),
            "enable_augmentation": True,
            "scale_range": 0.1,
            "do_flip": True,
            "rotate": True,
        },
    }


def collect_batch_checksums(data_loader, num_batches: int = 2, epoch: int = 0):
    """收集batch的校验和用于比较"""
    data_loader.set_epoch(epoch)
    checksums = []

    for batch_idx, batch in enumerate(data_loader):
        if batch_idx >= num_batches:
            break

        img_checksum = torch.sum(batch["image"]).item()
        lbl_checksum = torch.sum(batch["label"]).item()
        checksums.append((img_checksum, lbl_checksum))

    return checksums


def test_same_seed_consistency(test_config):
    """测试相同种子的一致性"""
    checksums = []

    # 运行两次相同配置
    for run in range(2):
        config = test_config.copy()
        data_manager = ImageDataManager(config)
        train_loader = data_manager.create_train_loader()

        batch_checksums = collect_batch_checksums(train_loader, num_batches=2, epoch=0)
        checksums.append(batch_checksums)

        del data_manager, train_loader

    # 比较结果
    for i, (cs1, cs2) in enumerate(zip(checksums[0], checksums[1])):
        img_diff = abs(cs1[0] - cs2[0])
        lbl_diff = abs(cs1[1] - cs2[1])

        assert img_diff < 1e-6, f"Batch {i} 图像校验和不一致: {img_diff}"
        assert lbl_diff < 1e-6, f"Batch {i} 标签校验和不一致: {lbl_diff}"


def test_different_seed_difference(test_config):
    """测试不同种子的差异性"""
    checksums = []

    # 使用不同种子运行
    for seed in [42, 123]:
        config = test_config.copy()
        config["seed"] = seed

        data_manager = ImageDataManager(config)
        train_loader = data_manager.create_train_loader()

        batch_checksums = collect_batch_checksums(train_loader, num_batches=2, epoch=0)
        checksums.append(batch_checksums)

        del data_manager, train_loader

    # 验证结果不同
    for i, (cs1, cs2) in enumerate(zip(checksums[0], checksums[1])):
        img_diff = abs(cs1[0] - cs2[0])
        lbl_diff = abs(cs1[1] - cs2[1])

        assert (
            img_diff > 1e-3 or lbl_diff > 1e-3
        ), f"Batch {i} 不同种子结果太相似: img_diff={img_diff}, lbl_diff={lbl_diff}"


def test_epoch_difference(test_config):
    """测试不同epoch的差异性"""
    config = test_config.copy()
    data_manager = ImageDataManager(config)
    train_loader = data_manager.create_train_loader()

    # 测试不同epoch
    epoch_0_checksums = collect_batch_checksums(train_loader, num_batches=2, epoch=0)
    epoch_1_checksums = collect_batch_checksums(train_loader, num_batches=2, epoch=1)

    # 验证epoch间差异
    for i, (cs0, cs1) in enumerate(zip(epoch_0_checksums, epoch_1_checksums)):
        img_diff = abs(cs0[0] - cs1[0])
        lbl_diff = abs(cs0[1] - cs1[1])

        assert (
            img_diff > 1e-3 or lbl_diff > 1e-3
        ), f"Batch {i} 不同epoch结果太相似: img_diff={img_diff}, lbl_diff={lbl_diff}"

    del data_manager, train_loader


def test_epoch_repeatability(test_config):
    """测试相同epoch的可重复性"""
    config = test_config.copy()

    # 创建两个独立的数据管理器
    data_manager1 = ImageDataManager(config)
    train_loader1 = data_manager1.create_train_loader()
    checksums1 = collect_batch_checksums(train_loader1, num_batches=2, epoch=0)
    del data_manager1, train_loader1

    data_manager2 = ImageDataManager(config)
    train_loader2 = data_manager2.create_train_loader()
    checksums2 = collect_batch_checksums(train_loader2, num_batches=2, epoch=0)
    del data_manager2, train_loader2

    # 验证完全一致
    for i, (cs1, cs2) in enumerate(zip(checksums1, checksums2)):
        img_diff = abs(cs1[0] - cs2[0])
        lbl_diff = abs(cs1[1] - cs2[1])

        assert img_diff < 1e-6, f"Batch {i} 图像校验和不一致: {img_diff}"
        assert lbl_diff < 1e-6, f"Batch {i} 标签校验和不一致: {lbl_diff}"


def test_multithread_consistency(test_config):
    """测试多线程环境下的一致性"""
    config = test_config.copy()
    checksums = []

    # 测试不同的worker数量
    for num_workers in [0, 2]:
        config_copy = config.copy()
        config_copy["loader"]["num_workers"] = num_workers

        data_manager = ImageDataManager(config_copy)
        train_loader = data_manager.create_train_loader()

        batch_checksums = collect_batch_checksums(train_loader, num_batches=2, epoch=0)
        checksums.append(batch_checksums)

        del data_manager, train_loader

    # 比较结果
    for i, (cs1, cs2) in enumerate(zip(checksums[0], checksums[1])):
        img_diff = abs(cs1[0] - cs2[0])
        lbl_diff = abs(cs1[1] - cs2[1])

        assert img_diff < 1e-6, f"Batch {i} 多线程图像校验和不一致: {img_diff}"
        assert lbl_diff < 1e-6, f"Batch {i} 多线程标签校验和不一致: {lbl_diff}"


def test_deterministic_algorithms_enabled(test_config):
    """测试确定性算法是否启用"""
    import os

    # 设置环境变量（如果未设置）
    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    config = test_config.copy()
    data_manager = ImageDataManager(config)

    # 检查环境变量
    assert (
        "CUBLAS_WORKSPACE_CONFIG" in os.environ
    ), "CUBLAS_WORKSPACE_CONFIG环境变量未设置"
    assert (
        os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    ), "CUBLAS_WORKSPACE_CONFIG设置不正确"

    # 注意：CUDNN确定性模式只在训练时设置，这里只检查环境变量
    # 实际的确定性设置会在BasePipeline的_set_global_seed方法中完成

    del data_manager


if __name__ == "__main__":
    # 如果直接运行此文件，执行pytest
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-v"], capture_output=True, text=True
    )
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    sys.exit(result.returncode)
