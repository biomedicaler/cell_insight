"""
训练流程测试
验证调用 train_models.py 训练一个 epoch 流程正常
"""

import pytest
import subprocess
import sys
import os
import tempfile
import shutil
from pathlib import Path
import yaml
import torch

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class TestTrainingWorkflow:
    """训练流程测试类"""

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
    def test_config(self, test_data_dir, temp_dir):
        """测试配置"""
        return {
            "model": {
                "name": "CellprobModel",
                "pretrained_model": "none",
                "diam_mean": 30.0,
                "device": "cuda",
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
                "epochs": 1,  # 只训练1个epoch
                "device": "cuda",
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
                "enabled": False,  # 禁用可视化
                "type": "wandb",
                "log_frequency": 1,
                "log_images": False,
                "log_metrics": False,
                "max_images": 8,
            },
            "wandb": {
                "project": "test_cellinsight",
                "name": "test_training",
                "entity": "test",
                "tags": ["test", "cellinsight"],
            },
            "inference": {
                "output_dir": os.path.join(temp_dir, "inference_results"),
                "datasets": {"train": False, "val": False, "test": False},
            },
            "loader": {"batch_size": 2, "num_workers": 0, "shuffle": True},
            "seed": 42,
        }

    def test_train_models_single_epoch(self, test_config, temp_dir):
        """测试调用 train_models.py 训练一个 epoch"""
        # 创建临时配置文件
        config_path = os.path.join(temp_dir, "test_config.yaml")
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(test_config, f, default_flow_style=False)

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
            "cuda",
            "--seed",
            "42",
        ]

        print(f"执行训练命令: {' '.join(cmd)}")

        # 执行训练
        try:
            result = subprocess.run(
                cmd,
                cwd=str(project_root),
                capture_output=True,
                text=True,
                timeout=300,  # 5分钟超时
            )

            print(f"训练返回码: {result.returncode}")
            print(f"训练输出:\n{result.stdout}")
            if result.stderr:
                print(f"训练错误:\n{result.stderr}")

            # 验证训练成功
            assert result.returncode == 0, f"训练失败，返回码: {result.returncode}"

            # 验证输出包含关键信息
            assert "开始训练" in result.stdout or "Training started" in result.stdout
            assert "Epoch" in result.stdout or "epoch" in result.stdout

            print("✅ 训练流程执行成功")

        except subprocess.TimeoutExpired:
            pytest.fail("训练超时")
        except Exception as e:
            pytest.fail(f"训练执行失败: {e}")

    def test_training_workflow_completeness(self, test_config, temp_dir):
        """测试训练工作流完整性"""
        # 测试配置验证
        assert "model" in test_config
        assert "data" in test_config
        assert "training" in test_config
        assert "checkpoint" in test_config

        # 测试数据目录存在
        data_dir = test_config["data"]["data_dir"]
        assert os.path.exists(data_dir)
        assert os.path.exists(os.path.join(data_dir, "train"))
        assert os.path.exists(os.path.join(data_dir, "val"))
        assert os.path.exists(os.path.join(data_dir, "test"))

        # 测试训练参数
        training_config = test_config["training"]
        assert training_config["epochs"] == 1
        assert training_config["batch_size"] == 2
        assert training_config["device"] == "cuda"

        print("✅ 训练工作流配置完整性验证通过")
        print(f"   数据目录: {data_dir}")
        print(f"   训练轮数: {training_config['epochs']}")
        print(f"   批次大小: {training_config['batch_size']}")
        print(f"   设备: {training_config['device']}")

    def test_training_data_flow(self, test_config):
        """测试训练数据流"""
        from src.dataloader.image_data_manager import ImageDataManager

        # 创建数据管理器
        data_manager = ImageDataManager(test_config)

        # 测试训练数据流
        train_loader = data_manager.create_train_loader()
        val_loader = data_manager.create_val_loader()

        # 验证数据加载器
        assert train_loader is not None
        assert val_loader is not None

        # 测试数据流
        train_batch = next(iter(train_loader))
        val_batch = next(iter(val_loader))

        # 验证数据格式
        assert "image" in train_batch
        assert "label" in train_batch
        assert "image" in val_batch
        assert "label" in val_batch

        # 验证数据形状
        assert train_batch["image"].shape[0] == test_config["training"]["batch_size"]
        assert val_batch["image"].shape[0] == test_config["training"]["batch_size"]

        print("✅ 训练数据流验证通过")
        print(f"   训练批次大小: {train_batch['image'].shape[0]}")
        print(f"   验证批次大小: {val_batch['image'].shape[0]}")
        print(f"   图像尺寸: {train_batch['image'].shape[2:4]}")

    def test_training_validation_flow(self, test_config):
        """测试训练验证流程"""
        from src.models.auto_factory import AutoModelFactory
        from src.dataloader.image_data_manager import ImageDataManager
        from src.pipeline.cellprob.wandb_cellprob_pipeline import WandBCellprobPipeline

        # 创建pipeline（包含数据预处理）
        pipeline = WandBCellprobPipeline(test_config)

        # 创建并设置模型
        from src.models.auto_factory import AutoModelFactory

        factory = AutoModelFactory()
        model = factory.create_model("cellprob", test_config)
        pipeline.set_model(model)

        # 创建数据管理器
        data_manager = ImageDataManager(test_config)
        train_loader = data_manager.create_train_loader()
        val_loader = data_manager.create_val_loader()

        # 测试训练模式
        train_batch = next(iter(train_loader))

        # 使用pipeline处理数据（包含归一化和通道转换）
        processed_train_data = pipeline.prepare_data(train_batch)
        processed_train_image = processed_train_data["input"]

        # 测试前向传播
        with torch.no_grad():
            train_output = pipeline.model(processed_train_image)

        # 测试验证模式
        val_batch = next(iter(val_loader))

        # 使用pipeline处理验证数据
        processed_val_data = pipeline.prepare_data(val_batch)
        processed_val_image = processed_val_data["input"]

        with torch.no_grad():
            val_output = pipeline.model(processed_val_image)

        # 验证输出
        assert train_output is not None
        assert val_output is not None
        assert train_output.shape == val_output.shape

        print("✅ 训练验证流程验证通过")
        print(f"   原始训练输入形状: {train_batch['image'].shape}")
        print(f"   处理后训练输入形状: {processed_train_image.shape}")
        print(f"   训练输出形状: {train_output.shape}")
        print(f"   验证输出形状: {val_output.shape}")


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v"])
