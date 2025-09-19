"""
模型相关测试
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch

from src.models.cellprob.transformer_mp import TransformerMP
from src.models.cellpose.model import CellposeModel


class TestTransformerMP:
    """测试 TransformerMP 模型"""

    def test_model_initialization(self):
        """测试模型初始化"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)

        assert model is not None
        assert hasattr(model, "encoder")
        # TransformerMP模型没有decoder属性，只有encoder和out层
        assert hasattr(model, "out")

    def test_model_forward(self):
        """测试模型前向传播"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)
        model.eval()  # 设置为评估模式

        # 创建测试输入 [B, C, H, W] 并确保在CPU上
        batch_size = 2
        input_tensor = torch.randn(batch_size, 3, 256, 256)

        # 确保模型和输入在同一设备上
        device = next(model.parameters()).device
        input_tensor = input_tensor.to(device)

        # 测试前向传播
        with torch.no_grad():
            output = model(input_tensor)

        # 检查输出形状
        expected_shape = (batch_size, 1, 256, 256)  # [B, nout, H, W]
        assert output.shape == expected_shape
        assert isinstance(output, torch.Tensor)

    def test_model_with_different_input_sizes(self):
        """测试不同输入尺寸"""
        model = TransformerMP(
            backbone="vit_b", ps=8, bsize=224, rdrop=0.4  # 使用较小的bsize
        )
        model.eval()  # 设置为评估模式

        # 测试不同尺寸的输入
        test_sizes = [(1, 3, 224, 224), (2, 3, 256, 256), (1, 3, 512, 512)]

        for size in test_sizes:
            input_tensor = torch.randn(size)

            # 确保模型和输入在同一设备上
            device = next(model.parameters()).device
            input_tensor = input_tensor.to(device)

            with torch.no_grad():
                output = model(input_tensor)

            # 检查输出形状
            expected_shape = (size[0], 1, size[2], size[3])
            assert output.shape == expected_shape

    def test_model_device_placement(self):
        """测试模型设备放置"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)

        # 测试CPU
        model_cpu = model.cpu()
        assert next(model_cpu.parameters()).device.type == "cpu"

        # 测试CUDA（如果可用）
        if torch.cuda.is_available():
            model_cuda = model.cuda()
            assert next(model_cuda.parameters()).device.type == "cuda"

    def test_model_parameters(self):
        """测试模型参数"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)

        # 检查参数数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        assert total_params > 0
        assert trainable_params > 0


class TestCellposeModel:
    """测试 CellposeModel 类"""

    def test_model_initialization(self):
        """测试模型初始化"""
        config = {
            "pretrained_model": None,
            "diam_mean": 30.0,
            "device": "cpu",
            "backbone": "vit_b",
            "patch_size": 8,
            "bsize": 256,
            "rdrop": 0.4,
        }
        model = CellposeModel(config)

        assert model is not None
        assert hasattr(model, "net")
        assert hasattr(model, "diam_mean")
        assert model.diam_mean == 30.0

    def test_model_forward(self):
        """测试模型前向传播"""
        config = {
            "pretrained_model": None,
            "diam_mean": 30.0,
            "device": "cpu",
            "backbone": "vit_b",
            "patch_size": 8,
            "bsize": 256,
            "rdrop": 0.4,
        }
        model = CellposeModel(config)

        # 创建测试输入
        batch_size = 2
        input_tensor = torch.randn(batch_size, 3, 256, 256)

        # 测试前向传播
        with torch.no_grad():
            output = model(input_tensor)

        # 检查输出
        assert isinstance(output, torch.Tensor)
        assert output.shape[0] == batch_size  # 批次大小应该匹配

    def test_model_eval_mode(self):
        """测试模型评估模式"""
        config = {
            "pretrained_model": None,
            "diam_mean": 30.0,
            "device": "cpu",
            "backbone": "vit_b",
            "patch_size": 8,
            "bsize": 256,
            "rdrop": 0.4,
        }
        model = CellposeModel(config)

        # 测试设置为评估模式
        model.eval()
        assert not model.training

        # 测试设置为训练模式
        model.train()
        assert model.training


class TestModelUtils:
    """测试模型工具函数"""

    def test_create_model_function(self):
        """测试 create_model 函数"""
        from src.models.registry import create_model

        # 测试创建 cellprob 模型
        config = {
            "backbone": "vit_b",
            "ps": 8,
            "bsize": 256,
            "rdrop": 0.4,
        }

        model = create_model("cellprob", config)

        assert model is not None
        assert isinstance(model, TransformerMP)

    def test_model_config_validation(self):
        """测试模型配置验证"""
        from src.models.registry import create_model

        # 测试无效模型名称
        with pytest.raises(ValueError):
            create_model("InvalidModel", {})

    def test_model_device_handling(self):
        """测试模型设备处理"""
        from src.models.registry import create_model

        config = {
            "backbone": "vit_b",
            "ps": 8,
            "bsize": 256,
            "rdrop": 0.4,
            "device": "cpu",
        }

        model = create_model("cellprob", config)

        # 检查模型是否在正确的设备上
        assert next(model.parameters()).device.type == "cpu"


class TestModelTraining:
    """测试模型训练相关功能"""

    def test_gradient_computation(self):
        """测试梯度计算"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)

        # 创建测试数据
        input_tensor = torch.randn(2, 3, 256, 256, requires_grad=True)
        target = torch.randn(2, 1, 256, 256)

        # 前向传播
        output = model(input_tensor)

        # 计算损失
        loss = torch.nn.functional.mse_loss(output, target)

        # 反向传播
        loss.backward()

        # 检查梯度
        assert input_tensor.grad is not None
        assert not torch.isnan(input_tensor.grad).any()

    def test_parameter_updates(self):
        """测试参数更新"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)

        # 记录初始参数
        initial_params = [p.clone() for p in model.parameters()]

        # 创建优化器
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        # 模拟训练步骤
        for _ in range(5):
            input_tensor = torch.randn(2, 3, 256, 256)
            target = torch.randn(2, 1, 256, 256)

            optimizer.zero_grad()
            output = model(input_tensor)
            loss = torch.nn.functional.mse_loss(output, target)
            loss.backward()
            optimizer.step()

        # 检查参数是否已更新
        updated_params = list(model.parameters())
        for initial, updated in zip(initial_params, updated_params):
            assert not torch.equal(initial, updated)
