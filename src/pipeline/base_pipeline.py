"""
Pipeline基类
用于处理不同模型的数据预处理、训练和推理流程
"""

import torch
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, Union, Tuple, List, Optional
import logging
from ..training.lr_scheduler import create_lr_scheduler
from ..training.checkpoint_manager import CheckpointManager
from ..dataloader.data_manager_factory import DataManagerFactory

# 在类中动态创建logger，使用具体的子类名
# 配置代理（如果需要）
import os

os.environ["http_proxy"] = "http://172.168.10.111:1080"
os.environ["https_proxy"] = "http://172.168.10.111:1080"


class BasePipeline(ABC):
    """基础Pipeline类"""

    def __init__(self, config: Dict[str, Any]):
        """初始化Pipeline

        Args:
            config: 配置字典
        """
        self.config = config
        self.model = None
        self.optimizer = None
        self.lr_scheduler = None
        self.checkpoint_manager = None
        self.data_manager = None
        self.device = config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )

        # 创建logger，使用具体的子类名
        self.logger = logging.getLogger(
            self.__class__.__module__ + "." + self.__class__.__name__
        )

        # 回调配置（简化版）
        self.step_callback_frequency = 100  # 每100步调用一次
        self.epoch_callback_frequency = 1  # 每个epoch调用一次

        # 初始化数据管理器
        self._init_data_manager()

        # 初始化学习率调度器
        self._init_lr_scheduler()

        # 初始化检查点管理器
        self._init_checkpoint_manager()

    def _init_data_manager(self):
        """初始化数据管理器"""
        data_config = self.config.get("data", {})
        if not data_config:
            self.logger.warning("未配置数据管理器")
            return

        manager_type = data_config.get("type", "image")
        try:
            # 传递完整配置而不是只传递data部分
            self.data_manager = DataManagerFactory.create_manager(
                manager_type, self.config
            )
            self.logger.info(f"数据管理器初始化成功: {manager_type}")
        except Exception as e:
            self.logger.error(f"数据管理器初始化失败: {e}")
            raise

    def _init_lr_scheduler(self):
        """初始化学习率调度器"""
        lr_config = self.config.get("lr_scheduler", {})
        if not lr_config.get("enabled", False):
            self.logger.info("学习率调度器未启用")
            return

        scheduler_type = lr_config.get("type", "step")
        scheduler_config = lr_config.get("config", {})

        # 注意：这里需要先设置optimizer才能创建scheduler
        # 实际的scheduler创建会在set_optimizer方法中完成
        self.lr_scheduler_config = {"type": scheduler_type, "config": scheduler_config}

        self.logger.info(f"学习率调度器配置: {scheduler_type}")

    def _init_checkpoint_manager(self):
        """初始化检查点管理器"""
        checkpoint_config = self.config.get("checkpoint", {})
        if not checkpoint_config.get("enabled", False):
            self.logger.info("检查点保存未启用")
            return

        self.checkpoint_manager = CheckpointManager(checkpoint_config)
        self.logger.info("检查点管理器初始化完成")

    def set_optimizer(self, optimizer: torch.optim.Optimizer):
        """设置优化器并创建学习率调度器

        Args:
            optimizer: 优化器实例
        """
        self.optimizer = optimizer

        # 创建学习率调度器
        if hasattr(self, "lr_scheduler_config") and self.lr_scheduler_config:
            try:
                self.lr_scheduler = create_lr_scheduler(
                    self.lr_scheduler_config["type"],
                    self.optimizer,
                    self.lr_scheduler_config["config"],
                )
                self.logger.info(
                    f"学习率调度器创建成功: {self.lr_scheduler_config['type']}"
                )
            except Exception as e:
                self.logger.warning(f"学习率调度器创建失败: {e}")
                self.lr_scheduler = None

    def save_checkpoint(
        self,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """保存检查点

        Args:
            epoch: 当前epoch
            metrics: 当前指标
            is_best: 是否为最佳模型
            additional_info: 额外信息

        Returns:
            Optional[str]: 保存的文件路径，如果未启用检查点则返回None
        """
        if self.checkpoint_manager is None:
            return None

        if not self.checkpoint_manager.should_save(epoch, is_last_epoch=False):
            return None

        return self.checkpoint_manager.save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            epoch=epoch,
            metrics=metrics,
            is_best=is_best,
            additional_info=additional_info,
        )

    def load_checkpoint(
        self, filepath: str, load_optimizer: bool = True, load_lr_scheduler: bool = True
    ) -> Dict[str, Any]:
        """加载检查点

        Args:
            filepath: 检查点文件路径
            load_optimizer: 是否加载优化器状态
            load_lr_scheduler: 是否加载学习率调度器状态

        Returns:
            Dict[str, Any]: 检查点数据
        """
        if self.checkpoint_manager is None:
            raise ValueError("检查点管理器未初始化")

        return self.checkpoint_manager.load_checkpoint(
            filepath=filepath,
            model=self.model,
            optimizer=self.optimizer if load_optimizer else None,
            lr_scheduler=self.lr_scheduler if load_lr_scheduler else None,
        )

    def step_lr_scheduler(
        self, epoch: Optional[int] = None, metrics: Optional[Dict[str, float]] = None
    ):
        """更新学习率

        Args:
            epoch: 当前epoch
            metrics: 当前指标
        """
        if self.lr_scheduler is not None:
            self.lr_scheduler.step(epoch, metrics)

    def get_current_lr(self) -> float:
        """获取当前学习率

        Returns:
            float: 当前学习率
        """
        if self.lr_scheduler is not None:
            return self.lr_scheduler.get_lr()
        elif self.optimizer is not None:
            return self.optimizer.param_groups[0]["lr"]
        else:
            return 0.0

    def should_save_checkpoint(self, epoch: int, is_last_epoch: bool = False) -> bool:
        """判断是否应该保存检查点

        Args:
            epoch: 当前epoch
            is_last_epoch: 是否为最后一个epoch

        Returns:
            bool: 是否应该保存
        """
        if self.checkpoint_manager is None:
            return False

        return self.checkpoint_manager.should_save(epoch, is_last_epoch)

    def update_best_metric(self, metrics: Dict[str, float]) -> bool:
        """更新最佳指标

        Args:
            metrics: 当前指标

        Returns:
            bool: 是否为新的最佳指标
        """
        if self.checkpoint_manager is None:
            return False

        return self.checkpoint_manager.update_best_metric(metrics)

    @abstractmethod
    def prepare_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """准备数据，根据模型需求进行预处理

        Args:
            data: 原始数据字典

        Returns:
            Dict[str, Any]: 处理后的数据
        """
        pass

    @abstractmethod
    def compute_loss(
        self, predictions: torch.Tensor, targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """计算损失函数

        Args:
            predictions: 模型预测结果
            targets: 目标数据字典

        Returns:
            torch.Tensor: 损失值
        """
        pass

    @abstractmethod
    def postprocess_predictions(self, predictions: torch.Tensor) -> Dict[str, Any]:
        """后处理预测结果

        Args:
            predictions: 模型预测结果

        Returns:
            Dict[str, Any]: 后处理后的结果
        """
        pass

    # 回调方法（子类可以重写）
    def on_step_callback(
        self, step: int, batch_data: Dict[str, Any], results: Dict[str, float]
    ):
        """步数回调方法

        Args:
            step: 当前步数
            batch_data: 批次数据
            results: 训练结果
        """
        pass

    def on_epoch_callback(
        self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]
    ):
        """Epoch回调方法

        Args:
            epoch: 当前epoch
            train_metrics: 训练指标
            val_metrics: 验证指标
        """
        pass

    def on_training_completion(self, final_results: Dict[str, Any]):
        """训练完成回调方法

        Args:
            final_results: 最终训练结果
        """
        pass

    def on_training_start(self, config: Dict[str, Any]):
        """训练开始前回调方法

        Args:
            config: 训练配置
        """
        pass

    def set_model(self, model: torch.nn.Module) -> None:
        """设置模型

        Args:
            model: 模型实例
        """
        self.model = model.to(self.device)

    def get_data_loaders(
        self,
    ) -> Tuple[
        Optional[torch.utils.data.DataLoader],
        Optional[torch.utils.data.DataLoader],
        Optional[torch.utils.data.DataLoader],
    ]:
        """获取数据加载器

        Returns:
            Tuple[DataLoader, DataLoader, DataLoader]: 训练、验证、测试数据加载器
        """
        if self.data_manager is None:
            raise ValueError("数据管理器未初始化")

        return (
            self.data_manager.create_train_loader(),
            self.data_manager.create_val_loader(),
            self.data_manager.create_test_loader(),
        )

    def get_dataset_info(self) -> Dict[str, Any]:
        """获取数据集信息

        Returns:
            Dict[str, Any]: 数据集信息
        """
        if self.data_manager is None:
            return {}

        return self.data_manager.get_dataset_info()

    def get_data_stats(self) -> Dict[str, Any]:
        """获取数据统计信息

        Returns:
            Dict[str, Any]: 数据统计信息
        """
        if self.data_manager is None:
            return {}

        return self.data_manager.get_data_stats()

    def train_step(self, batch_data: Dict[str, Any]) -> Dict[str, float]:
        """训练步骤

        Args:
            batch_data: 批次数据

        Returns:
            Dict[str, float]: 训练指标
        """
        # 准备数据
        processed_data = self.prepare_data(batch_data)

        # 前向传播
        predictions = self.model(processed_data["input"])

        # 计算损失
        loss = self.compute_loss(predictions, processed_data["targets"])

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 后处理（用于计算指标）
        results = self.postprocess_predictions(predictions)

        return {"loss": loss.item(), "predictions": results}

    def train(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """完整的训练流程

        Args:
            config: 训练配置

        Returns:
            Dict[str, Any]: 训练结果
        """
        if self.model is None:
            raise ValueError("模型未初始化，请先调用setup_model方法")

        if self.data_manager is None:
            raise ValueError("数据管理器未初始化")

        # 获取数据加载器
        train_loader, val_loader, test_loader = self.get_data_loaders()

        # 训练配置
        training_config = config.get("training", {})
        epochs = training_config.get("epochs", 100)
        validation_frequency = config.get("validation", {}).get("frequency", 1)

        # 早停配置
        early_stopping_config = config.get("early_stopping", {})
        use_early_stopping = early_stopping_config.get("enabled", False)
        patience = early_stopping_config.get("patience", 20)
        min_delta = early_stopping_config.get("min_delta", 0.001)
        monitor_metric = early_stopping_config.get("monitor", "val_loss")
        monitor_mode = early_stopping_config.get("mode", "min")

        # 早停状态
        best_metric = float("inf") if monitor_mode == "min" else float("-inf")
        patience_counter = 0

        # 训练历史记录
        loss_history = []
        val_loss_history = []

        # 训练开始前回调
        self.on_training_start(config)

        # 打印训练信息
        batch_size = (
            train_loader.batch_size
            if hasattr(train_loader, "batch_size")
            else "Unknown"
        )
        total_batches = len(train_loader)
        self.logger.info(f"开始训练，共 {epochs} 个epoch")
        self.logger.info(f"批次大小: {batch_size}, 每个epoch批次数: {total_batches}")
        self.logger.info(f"总训练步数: {epochs * total_batches}")

        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0

            for batch_idx, batch in enumerate(train_loader):
                # 训练步骤
                step_results = self.train_step(batch)
                epoch_loss += step_results["loss"]
                num_batches += 1

                # 步数回调
                current_step = epoch * len(train_loader) + batch_idx
                if current_step % self.step_callback_frequency == 0:
                    self.on_step_callback(current_step, batch, step_results)

            avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
            loss_history.append(avg_loss)

            # 验证阶段
            val_metrics = {}
            if (epoch + 1) % validation_frequency == 0:
                val_metrics = self._validate_epoch(val_loader)
                if "val_loss" in val_metrics:
                    val_loss_history.append(val_metrics["val_loss"])

            # 更新学习率
            if self.lr_scheduler is not None:
                self.lr_scheduler.step(epoch, val_metrics)

            # Epoch回调
            if (epoch + 1) % self.epoch_callback_frequency == 0:
                self.on_epoch_callback(epoch, {"loss": avg_loss}, val_metrics)

            # 记录日志
            self.logger.info(
                f"Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {avg_loss:.4f} - "
                f"Val Loss: {val_metrics.get('val_loss', 0):.4f} - "
                f"Batches: {num_batches}"
            )

            # 检查点保存
            if self.checkpoint_manager is not None:
                checkpoint_data = {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": (
                        self.optimizer.state_dict() if self.optimizer else None
                    ),
                    "metrics": {**{"loss": avg_loss}, **val_metrics},
                    "config": config,
                }

                if self.lr_scheduler is not None:
                    checkpoint_data["lr_scheduler_state_dict"] = (
                        self.lr_scheduler.scheduler.state_dict()
                    )

                if self.checkpoint_manager.should_save(epoch, epoch == epochs - 1):
                    # 检查是否为最佳模型
                    is_best = self.update_best_metric(
                        {**{"loss": avg_loss}, **val_metrics}
                    )

                    checkpoint_path = self.checkpoint_manager.save_checkpoint(
                        self.model,
                        self.optimizer,
                        self.lr_scheduler,
                        epoch,
                        {**{"loss": avg_loss}, **val_metrics},
                        is_best=is_best,
                    )
                    self.logger.info(f"检查点已保存: {checkpoint_path}")

            # 早停检查
            if use_early_stopping and monitor_metric in val_metrics:
                current_metric = val_metrics[monitor_metric]

                if monitor_mode == "min":
                    if current_metric < best_metric - min_delta:
                        best_metric = current_metric
                        patience_counter = 0
                    else:
                        patience_counter += 1
                else:
                    if current_metric > best_metric + min_delta:
                        best_metric = current_metric
                        patience_counter = 0
                    else:
                        patience_counter += 1

                if patience_counter >= patience:
                    self.logger.info(f"早停触发，在epoch {epoch+1}停止训练")
                    break

        # 训练完成回调
        final_results = {
            "loss_history": loss_history,
            "val_metrics": val_loss_history,
            "final_metrics": {
                "final_loss": loss_history[-1] if loss_history else 0.0,
                "best_val_loss": min(val_loss_history) if val_loss_history else 0.0,
            },
            "epochs_trained": len(loss_history),
        }
        self.on_training_completion(final_results)

        # 返回训练结果
        return final_results

    def _validate_epoch(self, val_loader) -> Dict[str, float]:
        """验证一个epoch"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                try:
                    # 准备数据
                    processed_data = self.prepare_data(batch)
                    inputs = processed_data["input"].to(self.device)
                    targets = {
                        k: v.to(self.device)
                        for k, v in processed_data["targets"].items()
                    }

                    # 前向传播
                    predictions = self.model(inputs)

                    # 计算损失
                    loss = self.compute_loss(predictions, targets)

                    # 记录损失
                    total_loss += loss.item()
                    num_batches += 1

                except Exception as e:
                    self.logger.error(f"验证批次 {batch_idx} 出错: {e}")
                    continue
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return {"val_loss": avg_loss}

    def setup_model(self, model):
        """设置模型

        Args:
            model: 模型实例
        """
        self.model = model.to(self.device)

        # 创建优化器
        training_config = self.config.get("training", {})
        opt_config = training_config.get("optimizer", {})
        opt_type = opt_config.get("type", "adam")
        lr = opt_config.get("lr", 0.001)
        weight_decay = opt_config.get("weight_decay", 0.0001)

        if opt_type.lower() == "adam":
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=opt_config.get("betas", [0.9, 0.999]),
            )
        elif opt_type.lower() == "adamw":
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=opt_config.get("betas", [0.9, 0.999]),
            )
        elif opt_type.lower() == "sgd":
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                momentum=opt_config.get("momentum", 0.9),
            )
        else:
            raise ValueError(f"不支持的优化器类型: {opt_type}")

        self.logger.info(f"优化器创建完成: {opt_type}, 学习率: {lr}")


def create_pipeline(pipeline_type: str, config: Dict[str, Any]) -> BasePipeline:
    """创建Pipeline实例

    Args:
        pipeline_type: Pipeline类型
        config: 配置字典

    Returns:
        BasePipeline: Pipeline实例
    """
    # 延迟导入避免循环导入
    from ..models.registry import ModelRegistry

    pipeline_class = ModelRegistry.get_pipeline(pipeline_type)
    if not pipeline_class:
        raise ValueError(f"不支持的Pipeline类型: {pipeline_type}")

    return pipeline_class(config)
