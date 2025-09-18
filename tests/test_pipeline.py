"""
管道相关测试
"""
import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from src.pipeline.base_pipeline import BasePipeline
from src.pipeline.cellprob_pipeline import CellprobPipeline
from src.pipeline.cellpose_pipeline import CellposePipeline
from src.pipeline.metric_pipeline import MetricPipeline


class TestBasePipeline:
    """测试 BasePipeline 基类"""
    
    def test_pipeline_initialization(self, mock_config):
        """测试管道初始化"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = BasePipeline(mock_config)
            
            assert pipeline.config == mock_config
            assert pipeline.device is not None
            assert pipeline.global_step == 0
    
    def test_global_step_management(self, mock_config):
        """测试全局步数管理"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = BasePipeline(mock_config)
            
            # 测试初始步数
            assert pipeline.get_global_step() == 0
            
            # 测试增加步数
            pipeline.global_step = 10
            assert pipeline.get_global_step() == 10
            
            # 测试重置步数
            pipeline.reset_global_step()
            assert pipeline.get_global_step() == 0
    
    def test_setup_model(self, mock_config, mock_model):
        """测试模型设置"""
        with patch('src.pipeline.base_pipeline.setup_logging'), \
             patch('src.pipeline.base_pipeline.create_model') as mock_create_model:
            
            mock_create_model.return_value = mock_model
            pipeline = BasePipeline(mock_config)
            
            # 测试模型创建
            pipeline.setup_model()
            assert pipeline.model is not None
    
    def test_setup_optimizer(self, mock_config, mock_model, mock_optimizer):
        """测试优化器设置"""
        with patch('src.pipeline.base_pipeline.setup_logging'), \
             patch('src.pipeline.base_pipeline.create_optimizer') as mock_create_optimizer, \
             patch('src.pipeline.base_pipeline.create_lr_scheduler') as mock_create_lr_scheduler:
            
            mock_create_optimizer.return_value = mock_optimizer
            mock_create_lr_scheduler.return_value = Mock()
            
            pipeline = BasePipeline(mock_config)
            pipeline.model = mock_model
            
            # 测试优化器创建
            pipeline.setup_optimizer()
            assert pipeline.optimizer is not None
    
    def test_prepare_data_abstract(self, mock_config):
        """测试 prepare_data 抽象方法"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = BasePipeline(mock_config)
            
            # 测试抽象方法会抛出异常
            with pytest.raises(NotImplementedError):
                pipeline.prepare_data({})
    
    def test_validate_epoch_abstract(self, mock_config):
        """测试 validate_epoch 抽象方法"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = BasePipeline(mock_config)
            
            # 测试抽象方法会抛出异常
            with pytest.raises(NotImplementedError):
                pipeline.validate_epoch(Mock())


class TestCellprobPipeline:
    """测试 CellprobPipeline 类"""
    
    def test_pipeline_initialization(self, mock_config):
        """测试 CellprobPipeline 初始化"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = CellprobPipeline(mock_config)
            
            assert pipeline.config == mock_config
            assert pipeline.cellprob_threshold == 0.5
            assert pipeline.normalize == True
    
    def test_prepare_data(self, mock_config, sample_batch_data):
        """测试数据准备"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = CellprobPipeline(mock_config)
            pipeline.device = torch.device("cpu")
            
            # 测试数据准备
            processed_data = pipeline.prepare_data(sample_batch_data)
            
            assert "input" in processed_data
            assert "targets" in processed_data
            assert isinstance(processed_data["input"], torch.Tensor)
            assert isinstance(processed_data["targets"], dict)
            assert "mask" in processed_data["targets"]
    
    def test_compute_loss(self, mock_config, mock_model):
        """测试损失计算"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = CellprobPipeline(mock_config)
            pipeline.model = mock_model
            pipeline.device = torch.device("cpu")
            
            # 创建测试数据
            predictions = torch.randn(4, 1, 256, 256)
            targets = {"mask": torch.randint(0, 2, (4, 1, 256, 256)).float()}
            
            # 测试损失计算
            loss = pipeline.compute_loss(predictions, targets)
            
            assert isinstance(loss, torch.Tensor)
            assert loss.item() >= 0
    
    def test_postprocess_predictions(self, mock_config):
        """测试预测后处理"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = CellprobPipeline(mock_config)
            
            # 创建测试预测
            predictions = torch.randn(4, 1, 256, 256)
            
            # 测试后处理
            postprocessed = pipeline.postprocess_predictions(predictions)
            
            assert "cell_probability" in postprocessed
            assert "binary_mask" in postprocessed
            assert "cellprob_threshold" in postprocessed
            assert postprocessed["cell_probability"].shape == predictions.shape
            assert postprocessed["binary_mask"].shape == predictions.shape


class TestCellposePipeline:
    """测试 CellposePipeline 类"""
    
    def test_pipeline_initialization(self, mock_config):
        """测试 CellposePipeline 初始化"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = CellposePipeline(mock_config)
            
            assert pipeline.config == mock_config
            assert pipeline.cellprob_threshold == 0.5
            assert pipeline.flow_threshold == 0.4
    
    def test_prepare_data(self, mock_config, sample_batch_data):
        """测试数据准备"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = CellposePipeline(mock_config)
            pipeline.device = torch.device("cpu")
            
            # 测试数据准备
            processed_data = pipeline.prepare_data(sample_batch_data)
            
            assert "input" in processed_data
            assert "targets" in processed_data
            assert isinstance(processed_data["input"], torch.Tensor)
            assert isinstance(processed_data["targets"], dict)
    
    def test_postprocess_predictions(self, mock_config):
        """测试预测后处理"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = CellposePipeline(mock_config)
            
            # 创建测试预测 [B, 3, H, W]
            predictions = torch.randn(4, 3, 256, 256)
            
            # 测试后处理
            postprocessed = pipeline.postprocess_predictions(predictions)
            
            assert "cell_probability" in postprocessed
            assert "binary_mask" in postprocessed
            assert "flow_y" in postprocessed
            assert "flow_x" in postprocessed
            assert postprocessed["cell_probability"].shape == (4, 1, 256, 256)
            assert postprocessed["binary_mask"].shape == (4, 1, 256, 256)


class TestMetricPipeline:
    """测试 MetricPipeline 类"""
    
    def test_pipeline_initialization(self, mock_config):
        """测试 MetricPipeline 初始化"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = MetricPipeline(mock_config)
            
            assert pipeline.config == mock_config
            assert pipeline.threshold == 0.5
    
    def test_evaluate_dataset(self, mock_config, mock_model, mock_data_manager):
        """测试数据集评估"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = MetricPipeline(mock_config)
            pipeline.model = mock_model
            pipeline.data_manager = mock_data_manager
            pipeline.device = torch.device("cpu")
            
            # 模拟 prepare_data 和 postprocess_predictions 方法
            def mock_prepare_data(batch):
                return {
                    "input": batch["image"],
                    "targets": {"mask": batch["label"]}
                }
            
            def mock_postprocess_predictions(predictions):
                return {
                    "cell_probability": predictions,
                    "binary_mask": (predictions > 0.5).float()
                }
            
            pipeline.prepare_data = mock_prepare_data
            pipeline.postprocess_predictions = mock_postprocess_predictions
            
            # 测试评估
            metrics = pipeline.evaluate_dataset(mock_data_manager.create_val_loader())
            
            assert isinstance(metrics, dict)
            assert "loss" in metrics
            assert "dice" in metrics
            assert "iou" in metrics
            assert "precision" in metrics
            assert "recall" in metrics
            assert "specificity" in metrics
    
    def test_validate_epoch(self, mock_config, mock_model, mock_data_manager):
        """测试验证epoch"""
        with patch('src.pipeline.base_pipeline.setup_logging'):
            pipeline = MetricPipeline(mock_config)
            pipeline.model = mock_model
            pipeline.data_manager = mock_data_manager
            pipeline.device = torch.device("cpu")
            
            # 模拟方法
            def mock_prepare_data(batch):
                return {
                    "input": batch["image"],
                    "targets": {"mask": batch["label"]}
                }
            
            def mock_postprocess_predictions(predictions):
                return {
                    "cell_probability": predictions,
                    "binary_mask": (predictions > 0.5).float()
                }
            
            pipeline.prepare_data = mock_prepare_data
            pipeline.postprocess_predictions = mock_postprocess_predictions
            
            # 测试验证
            metrics = pipeline.validate_epoch(mock_data_manager.create_val_loader())
            
            assert isinstance(metrics, dict)
            assert "loss" in metrics
