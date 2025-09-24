#!/usr/bin/env python3
"""
简化的随机种子控制测试
快速验证基本的可复现性功能
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.dataloader.image_data_manager import ImageDataManager


def test_basic_reproducibility():
    """基础可复现性测试"""
    print("🧪 基础随机种子控制测试")

    config = {
        "seed": 42,
        "data": {
            "data_dir": "/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1",
            "image_formats": [".jpg", ".jpeg", ".png", ".tiff", ".tif"],
            "label_suffix": "",  # 标签文件没有特殊后缀
            "label_type": "mask",
        },
        "loader": {
            "batch_size": 2,
            "num_workers": 0,  # 单线程简化测试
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

    print("\n=== 测试1: 相同种子两次运行 ===")

    checksums = []

    for run in range(2):
        print(f"\n--- 运行 {run + 1} ---")

        # 创建数据管理器
        data_manager = ImageDataManager(config)
        train_loader = data_manager.create_train_loader()

        # 设置epoch并获取第一个batch
        train_loader.set_epoch(0)

        first_batch = next(iter(train_loader))

        # 计算检验和
        img_checksum = torch.sum(first_batch["image"]).item()
        lbl_checksum = torch.sum(first_batch["label"]).item()

        checksums.append((img_checksum, lbl_checksum))

        print(f"图像检验和: {img_checksum:.6f}")
        print(f"标签检验和: {lbl_checksum:.6f}")

        del data_manager, train_loader, first_batch

    # 比较结果
    img_diff = abs(checksums[0][0] - checksums[1][0])
    lbl_diff = abs(checksums[0][1] - checksums[1][1])

    print(f"\n--- 结果比较 ---")
    print(f"图像差异: {img_diff:.8f}")
    print(f"标签差异: {lbl_diff:.8f}")

    if img_diff < 1e-6 and lbl_diff < 1e-6:
        print("✅ 测试1通过: 相同种子产生相同结果!")
        test1_pass = True
    else:
        print("❌ 测试1失败: 相同种子产生不同结果!")
        test1_pass = False

    print("\n=== 测试2: 不同种子对比 ===")

    # 测试不同种子
    different_checksums = []

    for seed in [42, 123]:
        print(f"\n--- 种子 {seed} ---")

        config_copy = config.copy()
        config_copy["seed"] = seed

        data_manager = ImageDataManager(config_copy)
        train_loader = data_manager.create_train_loader()
        train_loader.set_epoch(0)

        first_batch = next(iter(train_loader))

        img_checksum = torch.sum(first_batch["image"]).item()
        lbl_checksum = torch.sum(first_batch["label"]).item()

        different_checksums.append((img_checksum, lbl_checksum))

        print(f"图像检验和: {img_checksum:.6f}")
        print(f"标签检验和: {lbl_checksum:.6f}")

        del data_manager, train_loader, first_batch

    # 验证不同
    img_diff_seeds = abs(different_checksums[0][0] - different_checksums[1][0])
    lbl_diff_seeds = abs(different_checksums[0][1] - different_checksums[1][1])

    print(f"\n--- 不同种子比较 ---")
    print(f"图像差异: {img_diff_seeds:.6f}")
    print(f"标签差异: {lbl_diff_seeds:.6f}")

    if img_diff_seeds > 1e-3 or lbl_diff_seeds > 1e-3:
        print("✅ 测试2通过: 不同种子产生不同结果!")
        test2_pass = True
    else:
        print("❌ 测试2失败: 不同种子产生相同结果!")
        test2_pass = False

    print("\n=== 测试3: Epoch差异性 ===")

    config["seed"] = 42
    data_manager = ImageDataManager(config)
    train_loader = data_manager.create_train_loader()

    epoch_checksums = []

    for epoch in [0, 1]:
        print(f"\n--- Epoch {epoch} ---")

        train_loader.set_epoch(epoch)
        first_batch = next(iter(train_loader))

        img_checksum = torch.sum(first_batch["image"]).item()
        lbl_checksum = torch.sum(first_batch["label"]).item()

        epoch_checksums.append((img_checksum, lbl_checksum))

        print(f"图像检验和: {img_checksum:.6f}")
        print(f"标签检验和: {lbl_checksum:.6f}")

    # 验证epoch间差异
    img_diff_epochs = abs(epoch_checksums[0][0] - epoch_checksums[1][0])
    lbl_diff_epochs = abs(epoch_checksums[0][1] - epoch_checksums[1][1])

    print(f"\n--- Epoch间差异 ---")
    print(f"图像差异: {img_diff_epochs:.6f}")
    print(f"标签差异: {lbl_diff_epochs:.6f}")

    if img_diff_epochs > 1e-3 or lbl_diff_epochs > 1e-3:
        print("✅ 测试3通过: 不同epoch产生不同结果!")
        test3_pass = True
    else:
        print("❌ 测试3失败: 不同epoch产生相同结果!")
        test3_pass = False

    del data_manager, train_loader

    # 总结
    all_passed = test1_pass and test2_pass and test3_pass

    print(f"\n{'='*50}")
    print("🏁 测试总结:")
    print(f"  相同种子一致性: {'✅' if test1_pass else '❌'}")
    print(f"  不同种子差异性: {'✅' if test2_pass else '❌'}")
    print(f"  Epoch间差异性:  {'✅' if test3_pass else '❌'}")

    if all_passed:
        print(f"\n🎉 所有测试通过! 随机种子完全控制数据生成! 🎉")
    else:
        print(f"\n❌ 部分测试失败! 请检查实现!")

    return all_passed


if __name__ == "__main__":
    try:
        success = test_basic_reproducibility()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"❌ 测试执行失败: {e}")
        print("请检查数据目录路径和配置是否正确")
        sys.exit(1)
