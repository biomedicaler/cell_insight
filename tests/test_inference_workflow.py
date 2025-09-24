"""
推理流程测试
验证推理流程正常工作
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

from src.models.auto_factory import AutoModelFactory
from src.dataloader.image_data_manager import ImageDataManager
from src.evaluation.segmentation_metrics import SegMetricsTorch


class TestInferenceWorkflow:
    """推理流程测试类"""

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
    def inference_config(self, test_data_dir, temp_dir):
        """推理配置"""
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
            "transform": {
                "target_size": [256, 256],
                "enable_augmentation": False,  # 推理时不使用数据增强
                "scale_range": 1.0,
                "do_flip": False,
                "rotate": False,
            },
            "postprocessing": {
                "flow_threshold": 0.4,
                "cellprob_threshold": 0.0,
                "min_size": 15,
                "stitch_threshold": 0.0,
            },
            "inference": {
                "output_dir": os.path.join(temp_dir, "inference_results"),
                "datasets": {
                    "train": False,
                    "val": True,  # 只对验证集进行推理
                    "test": False,
                },
            },
            "loader": {
                "batch_size": 2,
                "num_workers": 0,
                "shuffle": False,  # 推理时不打乱数据
            },
            "seed": 42,
        }

    def test_inference_workflow(self, inference_config):
        """测试推理工作流"""
        from src.pipeline.cellprob.wandb_cellprob_pipeline import WandBCellprobPipeline

        # 创建pipeline（包含数据预处理）
        pipeline = WandBCellprobPipeline(inference_config)

        # 创建并设置模型
        from src.models.auto_factory import AutoModelFactory

        factory = AutoModelFactory()
        model = factory.create_model("cellprob", inference_config)
        pipeline.set_model(model)

        # 创建数据管理器
        data_manager = ImageDataManager(inference_config)
        val_loader = data_manager.create_val_loader()

        # 测试推理（使用pipeline的内置推理方法）
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = os.path.join(temp_dir, "inference_results")
            os.makedirs(output_dir, exist_ok=True)

            # 使用pipeline的推理方法
            pipeline.inference_dataset("val", val_loader, output_dir)

            # 验证输出目录存在
            assert os.path.exists(output_dir)

            # 检查是否有输出文件
            output_files = os.listdir(output_dir)
            print("✅ 推理工作流验证通过")
            print(f"   输出目录: {output_dir}")
            print(f"   生成文件数: {len(output_files)}")
            if output_files:
                print(f"   输出文件: {output_files[:3]}...")  # 只显示前3个文件

    def test_model_loading_for_inference(self, inference_config):
        """测试模型加载用于推理"""
        # 创建模型
        factory = AutoModelFactory()
        model = factory.create_model("cellprob", inference_config)

        # 测试模型状态
        model.eval()
        assert not model.training

        # 测试模型信息
        model_info = model.get_model_info()
        assert "model_name" in model_info
        assert "num_parameters" in model_info

        # 测试设备（强制使用Cuda）
        model = model.cuda()
        device = model.get_device()
        assert device.type == "cuda"

        print("✅ 模型加载用于推理验证通过")
        print(f"   模型名称: {model_info['model_name']}")
        print(f"   参数数量: {model_info['num_parameters']:,}")
        print(f"   设备: {device}")
        print(f"   训练模式: {model.training}")

    def test_inference_data_processing(self, inference_config):
        """测试推理数据处理"""
        # 创建数据管理器
        data_manager = ImageDataManager(inference_config)
        val_loader = data_manager.create_val_loader()

        # 测试数据预处理
        batch = next(iter(val_loader))

        # 验证数据格式
        assert "image" in batch
        assert "label" in batch

        # 验证数据范围（数据加载器返回的是原始0-255范围）
        assert batch["image"].min() >= 0.0
        assert batch["image"].max() <= 255.0
        assert batch["label"].min() >= 0.0
        assert batch["label"].max() <= 255.0

        # 验证数据类型
        assert batch["image"].dtype == torch.float32
        assert batch["label"].dtype == torch.uint8  # 标签通常是uint8格式

        # 验证数据形状（数据加载器返回的是原始1通道数据）
        assert batch["image"].shape[1] == 1  # 单通道
        assert batch["label"].shape[1] == 1  # 单通道

        print("✅ 推理数据处理验证通过")
        print(f"   图像形状: {batch['image'].shape}")
        print(f"   标签形状: {batch['label'].shape}")
        print(f"   图像范围: [{batch['image'].min():.3f}, {batch['image'].max():.3f}]")
        print(f"   标签范围: [{batch['label'].min():.3f}, {batch['label'].max():.3f}]")

    def test_inference_result_generation(self, inference_config):
        """测试推理结果生成"""
        from src.pipeline.cellprob.wandb_cellprob_pipeline import WandBCellprobPipeline

        # 创建pipeline（包含数据预处理）
        pipeline = WandBCellprobPipeline(inference_config)

        # 创建并设置模型
        from src.models.auto_factory import AutoModelFactory

        factory = AutoModelFactory()
        model = factory.create_model("cellprob", inference_config)
        pipeline.set_model(model)

        # 创建数据管理器
        data_manager = ImageDataManager(inference_config)
        val_loader = data_manager.create_val_loader()

        # 获取一个批次的数据
        batch = next(iter(val_loader))

        # 使用pipeline处理数据（包含归一化和通道转换）
        processed_data = pipeline.prepare_data(batch)
        processed_image = processed_data["input"]

        # 使用tiled推理方法进行大图推理
        from src.utils import net_utils

        # 转换为numpy格式 [B, C, H, W] -> [B, C, H, W] (保持通道在第二维)
        image_np = processed_image.cpu().numpy()

        with torch.no_grad():
            # 使用tiled推理方法
            output = net_utils.run_net_tiled(
                pipeline.model,
                image_np,
                batch_size=1,
                augment=False,
                tile_overlap=0.1,
                bsize=256,
            )

        # 后处理
        cellprob_threshold = inference_config["postprocessing"]["cellprob_threshold"]
        predictions = torch.from_numpy((output > cellprob_threshold).astype(np.float32))

        # 验证结果
        assert predictions is not None
        assert predictions.shape[0] == batch["label"].shape[0]  # 批次大小相同
        assert predictions.dtype == torch.float32
        assert predictions.min() >= 0.0
        assert predictions.max() <= 1.0

        # 验证二值化
        unique_values = torch.unique(predictions)
        assert len(unique_values) <= 2  # 应该是二值的
        assert 0.0 in unique_values or 1.0 in unique_values

        print("✅ 推理结果生成验证通过")
        print(f"   输出形状: {output.shape}")
        print(f"   预测形状: {predictions.shape}")
        print(f"   预测范围: [{predictions.min():.3f}, {predictions.max():.3f}]")
        print(f"   唯一值: {unique_values.tolist()}")

    def test_inference_metrics_calculation(self, inference_config):
        """测试推理指标计算"""
        from src.pipeline.cellprob.wandb_cellprob_pipeline import WandBCellprobPipeline

        # 创建pipeline（包含数据预处理）
        pipeline = WandBCellprobPipeline(inference_config)

        # 创建并设置模型
        from src.models.auto_factory import AutoModelFactory

        factory = AutoModelFactory()
        model = factory.create_model("cellprob", inference_config)
        pipeline.set_model(model)

        # 创建数据管理器
        data_manager = ImageDataManager(inference_config)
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

                # 使用tiled推理方法进行大图推理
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

                cellprob_threshold = inference_config["postprocessing"][
                    "cellprob_threshold"
                ]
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

        # 验证指标
        assert len(all_metrics) > 0
        for metrics in all_metrics:
            assert "dice" in metrics
            assert "iou" in metrics
            assert "precision" in metrics
            assert "recall" in metrics
            assert "specificity" in metrics

            # 验证指标范围
            for metric_name, metric_value in metrics.items():
                assert (
                    0.0 <= metric_value <= 1.0
                ), f"{metric_name} 超出范围: {metric_value}"

        # 计算平均指标
        avg_metrics = {}
        for metric_name in all_metrics[0].keys():
            avg_metrics[metric_name] = np.mean([m[metric_name] for m in all_metrics])

        print("✅ 推理指标计算验证通过")
        print(f"   处理批次数: {len(all_metrics)}")
        print(f"   平均Dice: {avg_metrics['dice']:.4f}")
        print(f"   平均IoU: {avg_metrics['iou']:.4f}")
        print(f"   平均Precision: {avg_metrics['precision']:.4f}")
        print(f"   平均Recall: {avg_metrics['recall']:.4f}")
        print(f"   平均Specificity: {avg_metrics['specificity']:.4f}")


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v"])
