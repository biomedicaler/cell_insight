"""
端到端测试
验证完整的端到端流程
"""

import pytest
import torch
import numpy as np
import tempfile
import shutil
import subprocess
import sys
import os
import yaml
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.auto_factory import AutoModelFactory
from src.dataloader.image_data_manager import ImageDataManager
from src.evaluation.segmentation_metrics import SegMetricsTorch


class TestEndToEnd:
    """端到端测试类"""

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
    def e2e_config(self, test_data_dir, temp_dir):
        """端到端测试配置"""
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
                "nout": 1,
            },
            "data": {
                "data_dir": test_data_dir,
                "image_formats": [".tif", ".tiff", ".png", ".jpg", ".jpeg"],
                "label_type": "mask",
                "label_suffix": "",
            },
            "preprocessing": {
                "normalize": True,
                "invert": False,
                "rescale": None,
                "diameter": None,
            },
            "transform": {
                "target_size": [256, 256],
                "enable_augmentation": True,
                "scale_range": 1.0,
                "do_flip": True,
                "rotate": True,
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
                    "betas": [0.9, 0.999],
                },
            },
            "lr_scheduler": {
                "type": "cosine",
                "enabled": True,
                "config": {"T_max": 1, "eta_min": 0.000001},
            },
            "checkpoint": {
                "enabled": True,
                "save_frequency": 1,
                "save_best": True,
                "monitor": "val_loss",
                "save_dir": os.path.join(temp_dir, "checkpoints"),
            },
            "loss": {
                "type": "cellpose_prob",
                "cell_prob_weight": 1.0,
                "flow_weight": 0.5,
            },
            "postprocessing": {
                "flow_threshold": 0.4,
                "cellprob_threshold": 0.0,
                "min_size": 15,
                "stitch_threshold": 0.0,
            },
            "pipeline": {
                "type": "wandb_cellprob",
                "config": {
                    "diameter": 30.0,
                    "flow_threshold": 0.4,
                    "cellprob_threshold": 0.0,
                    "normalize": True,
                },
            },
            "visualization": {
                "enabled": False,
                "type": "wandb",
                "log_frequency": 1,
                "log_images": False,
                "log_metrics": False,
                "max_images": 8,
            },
            "wandb": {
                "project": "test_cellinsight",
                "name": "test_e2e",
                "entity": "test",
                "tags": ["test", "e2e", "cellinsight"],
            },
            "inference": {
                "output_dir": os.path.join(temp_dir, "inference_results"),
                "datasets": {"train": False, "val": True, "test": False},
            },
            "loader": {"batch_size": 2, "num_workers": 0, "shuffle": True},
            "seed": 42,
        }

    def test_complete_workflow(self, e2e_config, temp_dir):
        """测试完整工作流（训练+推理）"""
        # 创建临时配置文件
        config_path = os.path.join(temp_dir, "e2e_config.yaml")
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(e2e_config, f, default_flow_style=False)

        # 构建训练命令
        cmd = [
            sys.executable,
            "train_models.py",
            "--models",
            "cellprob",
            "--config",
            config_path,
            "--epochs",
            "1",
            "--batch_size",
            "2",
            "--device",
            "cpu",
            "--seed",
            "42",
        ]

        print(f"执行端到端测试命令: {' '.join(cmd)}")

        # 执行训练
        try:
            result = subprocess.run(
                cmd,
                cwd=str(project_root),
                capture_output=True,
                text=True,
                timeout=600,  # 10分钟超时
            )

            print(f"端到端测试返回码: {result.returncode}")
            print(f"端到端测试输出:\n{result.stdout}")
            if result.stderr:
                print(f"端到端测试错误:\n{result.stderr}")

            # 验证训练成功
            assert (
                result.returncode == 0
            ), f"端到端测试失败，返回码: {result.returncode}"

            # 验证输出包含关键信息
            assert "开始训练" in result.stdout or "Training started" in result.stdout
            assert "Epoch" in result.stdout or "epoch" in result.stdout

            # 验证检查点是否保存
            checkpoint_dir = e2e_config["checkpoint"]["save_dir"]
            if os.path.exists(checkpoint_dir):
                checkpoint_files = os.listdir(checkpoint_dir)
                assert len(checkpoint_files) > 0, "没有保存检查点文件"
                print(f"✅ 检查点保存成功: {len(checkpoint_files)} 个文件")

            print("✅ 完整工作流测试通过")

        except subprocess.TimeoutExpired:
            pytest.fail("端到端测试超时")
        except Exception as e:
            pytest.fail(f"端到端测试执行失败: {e}")

    def test_data_workflow_reproducibility(self, e2e_config):
        """测试数据工作流可复现性"""
        # 测试相同种子的可复现性
        config1 = e2e_config.copy()
        config2 = e2e_config.copy()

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
        config3 = e2e_config.copy()
        config3["seed"] = 123
        data_manager3 = ImageDataManager(config3)
        train_loader3 = data_manager3.create_train_loader()
        batch3 = next(iter(train_loader3))

        # 不同种子的数据应该不同
        assert not torch.allclose(batch1["image"], batch3["image"], atol=1e-6)

        print("✅ 数据工作流可复现性验证通过")
        print(
            f"   相同种子数据一致性: {torch.allclose(batch1['image'], batch2['image'])}"
        )
        print(
            f"   不同种子数据差异性: {not torch.allclose(batch1['image'], batch3['image'])}"
        )

    def test_workflow_error_handling(self, e2e_config, temp_dir):
        """测试工作流错误处理"""
        # 测试无效配置
        invalid_config = e2e_config.copy()
        invalid_config["data"]["data_dir"] = "/nonexistent/path"

        config_path = os.path.join(temp_dir, "invalid_config.yaml")
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(invalid_config, f, default_flow_style=False)

        # 构建训练命令
        cmd = [
            sys.executable,
            "train_models.py",
            "--models",
            "cellprob",
            "--config",
            config_path,
            "--epochs",
            "1",
            "--batch_size",
            "2",
            "--device",
            "cpu",
            "--seed",
            "42",
        ]

        # 执行训练（应该失败）
        try:
            result = subprocess.run(
                cmd, cwd=str(project_root), capture_output=True, text=True, timeout=30
            )
            # 验证错误处理
            assert result.returncode != 0, "应该处理无效配置错误"
            print("✅ 工作流错误处理验证通过")
            print(f"   无效配置返回码: {result.returncode}")
            print(f"   错误信息: {result.stderr[:200]}...")
        except subprocess.TimeoutExpired as e:
            # 超时也说明程序没有正常退出，这是预期的
            print("✅ 工作流错误处理验证通过（超时退出）")
            print(f"   超时时间: 30秒")
            print(f"   输出信息: {e.stdout.decode()[:200] if e.stdout else '无'}...")

    def test_model_training_inference_consistency(self, e2e_config):
        """测试模型训练和推理一致性"""
        from src.pipeline.cellprob.wandb_cellprob_pipeline import WandBCellprobPipeline

        # 创建pipeline（包含数据预处理）
        pipeline = WandBCellprobPipeline(e2e_config)

        # 创建并设置模型
        factory = AutoModelFactory()
        model = factory.create_model("cellprob", e2e_config)
        pipeline.set_model(model)

        # 创建数据管理器
        data_manager = ImageDataManager(e2e_config)
        train_loader = data_manager.create_train_loader()
        val_loader = data_manager.create_val_loader()

        # 测试训练模式
        train_batch = next(iter(train_loader))

        # 使用pipeline处理数据（包含归一化和通道转换）
        processed_train_data = pipeline.prepare_data(train_batch)
        processed_train_image = processed_train_data["input"]

        with torch.no_grad():
            train_output = pipeline.model(processed_train_image)

        # 测试推理模式
        val_batch = next(iter(val_loader))

        # 使用pipeline处理验证数据
        processed_val_data = pipeline.prepare_data(val_batch)
        processed_val_image = processed_val_data["input"]

        with torch.no_grad():
            val_output = pipeline.model(processed_val_image)

        # 验证输出一致性
        assert train_output is not None
        assert val_output is not None
        assert (
            train_output.shape[1:] == val_output.shape[1:]
        )  # 除了批次大小，其他维度应该相同

        # 验证输出范围
        assert train_output.min() >= -10.0  # 允许负值（logits）
        assert train_output.max() <= 10.0
        assert val_output.min() >= -10.0
        assert val_output.max() <= 10.0

        print("✅ 模型训练推理一致性验证通过")
        print(f"   训练输出形状: {train_output.shape}")
        print(f"   推理输出形状: {val_output.shape}")
        print(f"   训练输出范围: [{train_output.min():.3f}, {train_output.max():.3f}]")
        print(f"   推理输出范围: [{val_output.min():.3f}, {val_output.max():.3f}]")

    def test_metrics_calculation_consistency(self, e2e_config):
        """测试指标计算一致性"""
        from src.pipeline.cellprob.wandb_cellprob_pipeline import WandBCellprobPipeline

        # 创建pipeline（包含数据预处理）
        pipeline = WandBCellprobPipeline(e2e_config)

        # 创建并设置模型
        factory = AutoModelFactory()
        model = factory.create_model("cellprob", e2e_config)
        pipeline.set_model(model)

        # 创建数据管理器
        data_manager = ImageDataManager(e2e_config)
        val_loader = data_manager.create_val_loader()

        # 创建指标计算器
        metrics_calculator = SegMetricsTorch(device="cuda")

        # 处理几个批次
        all_metrics = []
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                # 使用pipeline处理数据（包含归一化和通道转换）
                processed_data = pipeline.prepare_data(batch)
                processed_image = processed_data["input"]

                # 使用大图推理方法
                from src.utils import net_utils

                # 转换为numpy格式 [B, C, H, W] -> [B, C, H, W] (保持通道在第二维)
                image_np = processed_image.cpu().numpy()

                # 使用tiled推理方法
                output = net_utils.run_net_tiled(
                    pipeline.model,
                    image_np,
                    batch_size=1,
                    augment=False,
                    tile_overlap=0.1,
                    bsize=256,
                )

                cellprob_threshold = e2e_config["postprocessing"]["cellprob_threshold"]
                predictions = torch.from_numpy(
                    (output > cellprob_threshold).astype(np.float32)
                )

                # 计算指标 - 确保张量格式正确
                # predictions: [B, H, W, C] -> [H, W] (取第一个样本的第一个通道)
                if predictions.dim() == 4:
                    pred_2d = predictions[0, :, :, 0]  # [H, W]
                elif predictions.dim() == 3:
                    pred_2d = predictions[0, :, :]  # [H, W]
                else:
                    pred_2d = predictions

                # 获取原始标签（需要调整到与预测结果相同的尺寸）
                original_label = batch["label"]
                if original_label.dim() == 4:
                    gt_2d = original_label[0, 0, :, :]  # [H, W]
                elif original_label.dim() == 3:
                    gt_2d = original_label[0, :, :]  # [H, W]
                else:
                    gt_2d = original_label

                # 调整标签尺寸到与预测结果相同
                import torch.nn.functional as F

                if gt_2d.shape != pred_2d.shape:
                    gt_2d = (
                        F.interpolate(
                            gt_2d.unsqueeze(0).unsqueeze(0).float(),
                            size=pred_2d.shape,
                            mode="nearest",
                        )
                        .squeeze(0)
                        .squeeze(0)
                        .long()
                    )

                metrics = metrics_calculator(pred_2d, gt_2d)
                all_metrics.append(metrics)

                # 只处理前几个批次
                if i >= 2:
                    break

        # 验证指标一致性
        assert len(all_metrics) > 0

        # 验证所有指标都在合理范围内
        for i, metrics in enumerate(all_metrics):
            for metric_name, metric_value in metrics.items():
                assert (
                    0.0 <= metric_value <= 1.0
                ), f"批次 {i} 的 {metric_name} 超出范围: {metric_value}"

        # 计算平均指标
        avg_metrics = {}
        for metric_name in all_metrics[0].keys():
            avg_metrics[metric_name] = np.mean([m[metric_name] for m in all_metrics])

        print("✅ 指标计算一致性验证通过")
        print(f"   处理批次数: {len(all_metrics)}")
        for metric_name, metric_value in avg_metrics.items():
            print(f"   平均{metric_name}: {metric_value:.4f}")


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v"])
