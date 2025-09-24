#!/usr/bin/env python3
"""
测试DataLoader的完全可复现性
验证随机种子是否完全控制训练数据的生成

测试内容:
1. 相同种子下的多次运行结果一致性
2. 不同种子下的结果差异性
3. epoch间的一致性和差异性
4. 多线程环境下的可复现性
"""

import os
import sys
import torch
import numpy as np
import logging
from pathlib import Path
from typing import List, Dict, Any

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.dataloader.image_data_manager import ImageDataManager

# 设置日志
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class DataReproducibilityTester:
    """数据可复现性测试器"""

    def __init__(self, test_config: Dict[str, Any]):
        """
        Args:
            test_config: 测试配置
        """
        self.test_config = test_config
        self.results = {}

    def collect_batch_data(
        self, data_loader, num_batches: int = 3, epoch: int = 0
    ) -> List[Dict[str, Any]]:
        """
        收集数据加载器的batch数据用于比较

        Args:
            data_loader: 数据加载器
            num_batches: 收集的batch数量
            epoch: 当前epoch

        Returns:
            收集的batch数据列表
        """
        collected_data = []

        # 设置epoch
        data_loader.set_epoch(epoch)

        for batch_idx, batch in enumerate(data_loader):
            if batch_idx >= num_batches:
                break

            # 计算图像和标签的统计信息用于比较
            batch_info = {
                "epoch": epoch,
                "batch_idx": batch_idx,
                "batch_size": len(batch["image"]),
                "image_shape": tuple(batch["image"].shape),
                "label_shape": tuple(batch["label"].shape),
                "image_mean": torch.mean(batch["image"]).item(),
                "image_std": torch.std(batch["image"]).item(),
                "image_min": torch.min(batch["image"]).item(),
                "image_max": torch.max(batch["image"]).item(),
                "label_sum": torch.sum(batch["label"]).item(),
                "label_mean": torch.mean(batch["label"]).item(),
                # 取前几个像素值作为精确比较
                "image_pixels": batch["image"][0, 0, :3, :3].flatten().tolist(),
                "label_pixels": (
                    batch["label"][0, 0, :3, :3].flatten().tolist()
                    if batch["label"].dim() > 3
                    else batch["label"][0, :3, :3].flatten().tolist()
                ),
            }

            collected_data.append(batch_info)

            logger.info(
                f"收集 Epoch {epoch}, Batch {batch_idx}: "
                f"image_mean={batch_info['image_mean']:.6f}, "
                f"label_sum={batch_info['label_sum']:.6f}"
            )

        return collected_data

    def test_same_seed_consistency(self) -> bool:
        """测试相同种子的一致性"""
        logger.info("\n=== 测试1: 相同种子的一致性 ===")

        seed = 42
        results = []

        # 运行两次相同配置
        for run_idx in range(2):
            logger.info(f"\n--- 运行 {run_idx + 1} ---")

            # 创建数据管理器
            config = self.test_config.copy()
            config["seed"] = seed

            data_manager = ImageDataManager(config)
            train_loader = data_manager.create_train_loader()

            # 收集数据
            data = self.collect_batch_data(train_loader, num_batches=2, epoch=0)
            results.append(data)

            # 清理
            del data_manager, train_loader

        # 比较结果
        logger.info("\n--- 比较结果 ---")
        success = self._compare_batch_data(results[0], results[1], "相同种子")

        return success

    def test_different_seed_difference(self) -> bool:
        """测试不同种子的差异性"""
        logger.info("\n=== 测试2: 不同种子的差异性 ===")

        seeds = [42, 123]
        results = []

        # 使用不同种子运行
        for seed in seeds:
            logger.info(f"\n--- 种子 {seed} ---")

            config = self.test_config.copy()
            config["seed"] = seed

            data_manager = ImageDataManager(config)
            train_loader = data_manager.create_train_loader()

            # 收集数据
            data = self.collect_batch_data(train_loader, num_batches=2, epoch=0)
            results.append(data)

            del data_manager, train_loader

        # 验证结果不同
        logger.info("\n--- 验证差异性 ---")
        success = self._verify_data_difference(results[0], results[1], "不同种子")

        return success

    def test_epoch_consistency(self) -> bool:
        """测试epoch间的一致性"""
        logger.info("\n=== 测试3: Epoch间的一致性 ===")

        seed = 42
        config = self.test_config.copy()
        config["seed"] = seed

        # 测试epoch 0 两次 - 使用不同的DataLoader实例
        data_manager1 = ImageDataManager(config)
        train_loader1 = data_manager1.create_train_loader()
        epoch_0_data_1 = self.collect_batch_data(train_loader1, num_batches=2, epoch=0)
        del data_manager1, train_loader1

        data_manager2 = ImageDataManager(config)
        train_loader2 = data_manager2.create_train_loader()
        epoch_0_data_2 = self.collect_batch_data(train_loader2, num_batches=2, epoch=0)
        del data_manager2, train_loader2

        # 测试epoch 1
        data_manager3 = ImageDataManager(config)
        train_loader3 = data_manager3.create_train_loader()
        epoch_1_data = self.collect_batch_data(train_loader3, num_batches=2, epoch=1)
        del data_manager3, train_loader3

        # 再次测试epoch 0
        data_manager4 = ImageDataManager(config)
        train_loader4 = data_manager4.create_train_loader()
        epoch_0_data_3 = self.collect_batch_data(train_loader4, num_batches=2, epoch=0)
        del data_manager4, train_loader4

        logger.info("\n--- 验证Epoch内一致性 ---")
        epoch_consistency = self._compare_batch_data(
            epoch_0_data_1, epoch_0_data_2, "Epoch 0 重复"
        )

        logger.info("\n--- 验证Epoch重复一致性 ---")
        epoch_repeatability = self._compare_batch_data(
            epoch_0_data_1, epoch_0_data_3, "Epoch 0 再次运行"
        )

        logger.info("\n--- 验证不同Epoch的差异性 ---")
        epoch_difference = self._verify_data_difference(
            epoch_0_data_1, epoch_1_data, "不同Epoch"
        )

        return epoch_consistency and epoch_repeatability and epoch_difference

    def test_multithread_consistency(self) -> bool:
        """测试多线程环境下的一致性"""
        logger.info("\n=== 测试4: 多线程一致性 ===")

        seed = 42
        results = []

        # 测试不同的worker数量
        for num_workers in [0, 2]:
            logger.info(f"\n--- Workers: {num_workers} ---")

            config = self.test_config.copy()
            config["seed"] = seed
            config["loader"]["num_workers"] = num_workers

            data_manager = ImageDataManager(config)
            train_loader = data_manager.create_train_loader()

            # 收集数据
            data = self.collect_batch_data(train_loader, num_batches=2, epoch=0)
            results.append(data)

            del data_manager, train_loader

        # 比较结果
        logger.info("\n--- 比较多线程结果 ---")
        success = self._compare_batch_data(results[0], results[1], "多线程vs单线程")

        return success

    def _compare_batch_data(
        self, data1: List[Dict], data2: List[Dict], test_name: str
    ) -> bool:
        """比较两组batch数据是否一致"""
        if len(data1) != len(data2):
            logger.error(f"{test_name}: batch数量不匹配 ({len(data1)} vs {len(data2)})")
            return False

        all_match = True
        tolerance = 1e-6  # 浮点数比较容差

        for i, (batch1, batch2) in enumerate(zip(data1, data2)):
            logger.info(f"\n比较 Batch {i}:")

            # 比较关键统计信息
            for key in [
                "image_mean",
                "image_std",
                "image_min",
                "image_max",
                "label_sum",
                "label_mean",
            ]:
                diff = abs(batch1[key] - batch2[key])
                if diff > tolerance:
                    logger.error(f"  {key}: 不匹配 (差异={diff:.8f})")
                    all_match = False
                else:
                    logger.info(f"  {key}: 匹配 ✓")

            # 比较精确像素值
            pixel_diffs_img = [
                abs(a - b)
                for a, b in zip(batch1["image_pixels"], batch2["image_pixels"])
            ]
            pixel_diffs_lbl = [
                abs(a - b)
                for a, b in zip(batch1["label_pixels"], batch2["label_pixels"])
            ]

            max_img_diff = max(pixel_diffs_img)
            max_lbl_diff = max(pixel_diffs_lbl)

            if max_img_diff > tolerance:
                logger.error(f"  图像像素值: 不匹配 (最大差异={max_img_diff:.8f})")
                all_match = False
            else:
                logger.info(f"  图像像素值: 匹配 ✓")

            if max_lbl_diff > tolerance:
                logger.error(f"  标签像素值: 不匹配 (最大差异={max_lbl_diff:.8f})")
                all_match = False
            else:
                logger.info(f"  标签像素值: 匹配 ✓")

        if all_match:
            logger.info(f"\n🎉 {test_name}: 完全一致!")
        else:
            logger.error(f"\n❌ {test_name}: 存在不一致!")

        return all_match

    def _verify_data_difference(
        self, data1: List[Dict], data2: List[Dict], test_name: str
    ) -> bool:
        """验证两组数据确实不同"""
        if len(data1) != len(data2):
            logger.info(f"{test_name}: batch数量不同，验证通过")
            return True

        has_difference = False
        tolerance = 1e-6

        for i, (batch1, batch2) in enumerate(zip(data1, data2)):
            # 检查统计信息是否不同
            for key in ["image_mean", "label_sum"]:
                diff = abs(batch1[key] - batch2[key])
                if diff > tolerance:
                    logger.info(f"  Batch {i} {key}: 存在差异 (差异={diff:.6f})")
                    has_difference = True
                    break

        if has_difference:
            logger.info(f"🎉 {test_name}: 确实存在差异!")
            return True
        else:
            logger.error(f"❌ {test_name}: 意外的一致性 - 应该存在差异但没有!")
            return False

    def run_all_tests(self) -> bool:
        """运行所有测试"""
        logger.info("开始数据可复现性完整测试...")

        tests = [
            ("相同种子一致性", self.test_same_seed_consistency),
            ("不同种子差异性", self.test_different_seed_difference),
            ("Epoch一致性", self.test_epoch_consistency),
            ("多线程一致性", self.test_multithread_consistency),
        ]

        results = {}
        all_passed = True

        for test_name, test_func in tests:
            try:
                logger.info(f"\n{'='*60}")
                result = test_func()
                results[test_name] = result
                if not result:
                    all_passed = False
            except Exception as e:
                logger.error(f"{test_name} 执行失败: {e}")
                results[test_name] = False
                all_passed = False

        # 打印总结
        logger.info(f"\n{'='*60}")
        logger.info("测试总结:")
        for test_name, result in results.items():
            status = "✅ 通过" if result else "❌ 失败"
            logger.info(f"  {test_name}: {status}")

        if all_passed:
            logger.info(f"\n🎉🎉🎉 所有测试通过! 数据加载完全可复现! 🎉🎉🎉")
        else:
            logger.error(f"\n❌❌❌ 部分测试失败! 请检查实现! ❌❌❌")

        return all_passed


def create_test_config() -> Dict[str, Any]:
    """创建测试配置"""
    return {
        "seed": 42,  # 将被测试覆盖
        "data": {
            "data_dir": "/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1",
            "image_formats": [".jpg", ".jpeg", ".png", ".tiff", ".tif"],
            "label_suffix": "",  # 标签文件没有特殊后缀
            "label_type": "mask",
        },
        "loader": {
            "batch_size": 4,  # 小batch size便于测试
            "num_workers": 2,
            "shuffle": True,  # 启用打乱测试采样可复现性
        },
        "transform": {
            "target_size": (256, 256),
            "enable_augmentation": True,  # 启用数据增强测试
            "scale_range": 0.2,
            "do_flip": True,
            "rotate": True,
        },
    }


def main():
    """主测试函数"""
    logger.info("🧪 DataLoader可复现性测试开始")

    # 检查数据目录是否存在
    test_config = create_test_config()
    data_dir = Path(test_config["data"]["data_dir"])

    if not data_dir.exists():
        logger.error(f"数据目录不存在: {data_dir}")
        logger.info("请确保有可用的测试数据或修改配置中的data_dir路径")
        return False

    # 运行测试
    tester = DataReproducibilityTester(test_config)
    success = tester.run_all_tests()

    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
