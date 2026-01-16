"""
Pipeline基类
用于处理不同模型的数据预处理、训练和推理流程
"""

import torch
import numpy as np
import random
import copy
from abc import ABC, abstractmethod
from typing import Dict, Any, Union, Tuple, List, Optional, Callable
import logging
from pathlib import Path
from ..training.lr_scheduler import create_lr_scheduler
from ..training.checkpoint_manager import CheckpointManager
from ..training.lora_utils import get_lora_config, apply_lora_to_model, is_peft_model
from ..dataloader.data_manager_factory import DataManagerFactory
from optuna.exceptions import TrialPruned

# 在类中动态创建logger，使用具体的子类名
# 配置代理（如果需要）
import os

os.environ["http_proxy"] = "http://192.168.1.59:1080"
os.environ["https_proxy"] = "http://192.168.1.59:1080"


def _default_hpo_callback(epoch: int, metric: float):
    """
    一个什么都不做的默认回调，
    确保 pipeline 在没有 HPO 的情况下也能正常运行。
    """
    pass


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
            "device", torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.training_config = config.get("training", {})
        self.use_bfloat16 = self.training_config.get("use_bfloat16", False)
        # bfloat16 不需要 GradScaler，因为其数值范围更大，不容易溢出
        self.accumulation_steps = self.training_config.get("accumulation_steps", 1)
        self.max_grad_norm = self.training_config.get("max_grad_norm", None)

        # 创建logger，使用具体的子类名
        self.logger = logging.getLogger(
            self.__class__.__module__ + "." + self.__class__.__name__
        )

        if self.use_bfloat16:
            self.logger.info("已启用 bfloat16 混合精度训练")
        if self.accumulation_steps > 1:
            self.logger.info(f"已启用梯度累积: 每 {self.accumulation_steps} 步更新一次参数")
        if self.max_grad_norm:
            self.logger.info(f"已启用梯度裁剪: max_norm={self.max_grad_norm}")

        # 设置全局随机种子（如果配置中指定了）
        self._set_global_seed()

        # 回调配置（简化版）
        self.step_callback_frequency = 10  
        self.epoch_callback_frequency = 1  

        # 全局步数计数器
        self.global_step = 0
        self.epoch = 0
        self.start_epoch = 0  

        # 推理配置
        self.inference_config = self.config.get("inference", {})
        self.inference_output_dir = self.inference_config.get(
            "output_dir", "inference_results"
        )
        self.inference_datasets = self.inference_config.get(
            "datasets", {"train": True, "val": True, "test": True}
        )
        # Ensemble配置
        ensemble_config = self.inference_config.get("ensemble", {})
        self.ensemble_enabled = ensemble_config.get("enabled", False)
        self.model_ensemble = None  # 用于存储复制的模型

        # 初始化数据管理器
        self._init_data_manager()

        # 初始化学习率调度器
        self._init_lr_scheduler()

        # 初始化检查点管理器
        self._init_checkpoint_manager()

        # 检查是否需要加载检查点
        self._load_checkpoint_from_config()

    def _set_global_seed(self):
        """设置全局随机种子以确保可复现性"""
        seed = self.config.get("seed")
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
                    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
                    self.logger.info("已自动设置CUBLAS_WORKSPACE_CONFIG=:4096:8")

            self.logger.info(f"全局随机种子已设置: {seed}")
            self.logger.info("已启用确定性模式以确保可复现性")
        else:
            self.logger.info("未设置随机种子，使用默认随机行为")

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

    def _load_checkpoint_from_config(self):
        """从配置中加载检查点"""
        checkpoint_config = self.config.get("checkpoint", {})

        # 检查是否配置了检查点加载
        load_checkpoint = checkpoint_config.get("load_checkpoint", {})
        if not load_checkpoint.get("enabled", False):
            return

        checkpoint_path = load_checkpoint.get("path")
        if not checkpoint_path:
            self.logger.warning("检查点加载已启用但未指定路径")
            return

        # 检查文件是否存在
        if not Path(checkpoint_path).exists():
            self.logger.warning(f"检查点文件不存在: {checkpoint_path}")
            return

        # 等待模型设置完成后再加载
        self._pending_checkpoint_load = load_checkpoint
        self.logger.info(f"将在模型设置后加载检查点: {checkpoint_path}")

    def _load_pending_checkpoint(self):
        """加载待处理的检查点
        
        根据配置中的 load_model 参数决定是否加载模型权重：
        - load_model=True: 加载checkpoint中的模型权重（恢复训练场景）
        - load_model=False: 跳过模型权重加载，只加载优化器和lr_scheduler（微调场景，保留预训练权重）
        """
        if (
            not hasattr(self, "_pending_checkpoint_load")
            or not self._pending_checkpoint_load
        ):
            return

        load_config = self._pending_checkpoint_load
        checkpoint_path = load_config.get("path")
        load_model_weights = load_config.get("load_model", True)

        try:
            # 加载检查点
            checkpoint_data = self.load_checkpoint(
                filepath=checkpoint_path,
                load_optimizer=load_config.get("load_optimizer", True),
                load_lr_scheduler=load_config.get("load_lr_scheduler", True),
                load_model=load_model_weights,
            )

            # 记录加载信息
            epoch = checkpoint_data.get("epoch", 0)
            metrics = checkpoint_data.get("metrics", {})
            self.logger.info(f"检查点加载成功: {checkpoint_path}")
            if load_model_weights:
                self.logger.info(f"模型权重: 已加载")
            else:
                self.logger.info(f"模型权重: 已跳过（保留预训练权重）")
            self.logger.info(f"训练轮数: {epoch}")
            if metrics:
                self.logger.info(f"训练指标: {metrics}")
            
            # 保存起始epoch，用于恢复训练
            if isinstance(epoch, int):
                self.start_epoch = epoch + 1  # 从下一个epoch开始训练
                self.logger.info(f"将从epoch {self.start_epoch}继续训练")
            else:
                self.logger.warning(f"检查点中的epoch不是整数类型: {epoch}，将从epoch 0开始训练")
                self.start_epoch = 0

            # 清理待处理状态
            delattr(self, "_pending_checkpoint_load")

        except Exception as e:
            self.logger.error(f"❌ 检查点加载失败: {e}")
            # 清理待处理状态，避免重复尝试
            delattr(self, "_pending_checkpoint_load")

    def set_optimizer(self, optimizer: torch.optim.Optimizer):
        """设置优化器并创建学习率调度器

        Args:
            optimizer: 优化器实例
        """
        self.optimizer = optimizer

        # 创建学习率调度器
        if hasattr(self, "lr_scheduler_config") and self.lr_scheduler_config:
            try:
                self.logger.info(
                    f"正在创建学习率调度器: {self.lr_scheduler_config['type']}"
                )
                self.logger.info(f"调度器配置: {self.lr_scheduler_config['config']}")
                self.logger.info(
                    f"优化器当前学习率: {self.optimizer.param_groups[0]['lr']}"
                )

                self.lr_scheduler = create_lr_scheduler(
                    self.lr_scheduler_config["type"],
                    self.optimizer,
                    self.lr_scheduler_config["config"],
                )
                self.logger.info(
                    f"学习率调度器创建成功: {self.lr_scheduler_config['type']}"
                )
                self.logger.info(
                    f"调度器内部类型: {type(self.lr_scheduler.scheduler).__name__}"
                )
            except Exception as e:
                self.logger.warning(f"学习率调度器创建失败: {e}")
                import traceback

                self.logger.warning(f"详细错误信息: {traceback.format_exc()}")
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
        self, 
        filepath: str, 
        load_optimizer: bool = True, 
        load_lr_scheduler: bool = True,
        load_model: bool = True
    ) -> Dict[str, Any]:
        """加载检查点

        Args:
            filepath: 检查点文件路径
            load_optimizer: 是否加载优化器状态
            load_lr_scheduler: 是否加载学习率调度器状态
            load_model: 是否加载模型权重（默认 True）。如果为 False，只加载优化器和lr_scheduler状态

        Returns:
            Dict[str, Any]: 检查点数据，包含以下字段：
                - epoch: int - 检查点对应的epoch
                - model_state_dict: Dict[str, torch.Tensor] - 模型状态字典
                - optimizer_state_dict: Dict[str, Any] - 优化器状态字典（如果加载）
                - lr_scheduler_state_dict: Dict[str, Any] - 学习率调度器状态字典（如果加载）
                - metrics: Dict[str, float] - 检查点保存时的指标
                - config: Dict[str, Any] - 训练配置
                - 其他检查点特定信息
        """
        if self.checkpoint_manager is None:
            raise ValueError("检查点管理器未初始化")

        return self.checkpoint_manager.load_checkpoint(
            filepath=filepath,
            model=self.model,
            optimizer=self.optimizer if load_optimizer else None,
            lr_scheduler=self.lr_scheduler if load_lr_scheduler else None,
            load_model=load_model,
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

    def get_global_step(self) -> int:
        """获取当前全局步数

        Returns:
            int: 当前全局步数
        """
        return self.global_step

    def reset_global_step(self):
        """重置全局步数计数器"""
        self.global_step = 0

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
            Dict[str, Any]: 处理后的数据，包含以下字段：
                - input: torch.Tensor - 模型输入数据
                - targets: Dict[str, torch.Tensor] - 目标数据字典，键为任务名称，值为对应的标签
                - 其他模型特定的字段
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
            Dict[str, Any]: 后处理后的结果，包含以下字段：
                - predictions: torch.Tensor - 处理后的预测结果
                - probabilities: torch.Tensor - 预测概率（如果是分类任务）
                - confidence: float - 预测置信度
                - 其他任务特定的指标
        """
        pass

    def validate_epoch(self, val_loader) -> Dict[str, float]:
        """验证一个epoch
        Args:
            val_loader: 验证数据加载器

        Returns:
            Dict[str, float]:loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches_val = 0
    
        with torch.no_grad():
            for batch in val_loader:
                processed = self.prepare_data(batch)
                inputs = processed["input"].to(self.device)
                targets = processed["targets"]
                
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_bfloat16, dtype=torch.bfloat16):
                    predictions = self.model(inputs)
                    loss = self.compute_loss(predictions, targets)
                
                total_loss += loss.item()
                num_batches_val += 1
        avg_loss = total_loss / num_batches_val if num_batches_val > 0 else 0.0
        return {"loss": avg_loss}

    # 回调方法（子类可以重写）
    def on_step_callback(
        self, step: int, batch_data: Dict[str, Any], results: Dict[str, float]
    ):
        """步数回调方法

        Args:
            step: 当前步数
            batch_data: 批次数据
            results: 训练结果，包含以下字段：
                - loss: float - 当前步的损失值
                - predictions: Dict[str, Any] - 预测结果字典
        """
        pass

    def on_epoch_callback(
        self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]
    ):
        """Epoch回调方法

        Args:
            epoch: 当前epoch
            train_metrics: 训练指标，包含以下字段：
                - loss: float - 平均训练损失
            val_metrics: 验证指标，包含以下字段：
                - val_loss: float - 验证损失
                - val_accuracy: float - 验证准确率（如果有）
                - 其他验证指标
        """
        pass

    def on_training_completion(self, final_results: Dict[str, Any]):
        """训练完成回调方法

        Args:
            final_results: 最终训练结果，包含以下字段：
                - loss_history: List[float] - 训练损失历史
                - val_metrics: List[float] - 验证指标历史
                - final_metrics: Dict[str, float] - 最终指标
                    - final_loss: float - 最终训练损失
                    - best_val_loss: float - 最佳验证损失
                - epochs_trained: int - 实际训练的epoch数
        """
        pass

    def on_training_start(self, config: Dict[str, Any]):
        """训练开始前回调方法

        Args:
            config: 训练配置，包含以下字段：
                - training: Dict[str, Any] - 训练相关配置
                    - epochs: int - 训练轮数
                    - optimizer: Dict[str, Any] - 优化器配置
                - validation: Dict[str, Any] - 验证相关配置
                    - frequency: int - 验证频率
                - early_stopping: Dict[str, Any] - 早停配置
                - 其他配置项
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
            Dict[str, Any]: 数据集信息，包含以下字段：
                - num_classes: int - 类别数量（如果是分类任务）
                - input_shape: Tuple[int, ...] - 输入数据形状
                - num_samples: Dict[str, int] - 各数据集样本数量
                    - train: int - 训练集样本数
                    - val: int - 验证集样本数
                    - test: int - 测试集样本数
                - class_names: List[str] - 类别名称（如果是分类任务）
                - 其他数据集特定信息
        """
        if self.data_manager is None:
            return {}

        return self.data_manager.get_dataset_info()

    def get_data_stats(self) -> Dict[str, Any]:
        """获取数据统计信息

        Returns:
            Dict[str, Any]: 数据统计信息，包含以下字段：
                - mean: float - 数据均值
                - std: float - 数据标准差
                - min: float - 数据最小值
                - max: float - 数据最大值
                - distribution: Dict[str, int] - 数据分布（如果是分类任务）
                - 其他统计信息
        """
        if self.data_manager is None:
            return {}

        return self.data_manager.get_data_stats()

    def train_step(self, batch_data: Dict[str, Any]) -> Dict[str, float]:
        """训练步骤

        Args:
            batch_data: 批次数据

        Returns:
            Dict[str, float]: 训练指标，包含以下字段：
                - loss: float - 当前步的损失值
                - predictions: Dict[str, Any] 
        """
        # 准备数据
        processed_data = self.prepare_data(batch_data)

        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_bfloat16, dtype=torch.bfloat16):
            # 前向传播
            predictions = self.model(processed_data["input"])
            # 计算损失
            loss = self.compute_loss(predictions, processed_data["targets"])

        # results = self.postprocess_predictions(predictions)

        return {"loss_tensor": loss, "predictions": predictions}


    def train(self, config: Dict[str, Any], hpo_callback: Optional[Callable] = None,) -> Dict[str, Any]:
        """完整的训练流程

        Args:
            config: 训练配置
            hpo_callback: (HPO 使用) 实时上报指标的回调函数

        Returns:
            Dict[str, Any]: 训练结果，包含以下字段：
                - loss_history: List[float] - 训练损失历史
                - val_metrics: List[float] - 验证指标历史
                - final_metrics: Dict[str, float] - 最终指标
                    - final_loss: float - 最终训练损失
                    - best_val_loss: float - 最佳验证损失
                - epochs_trained: int - 实际训练的epoch数
        """
        if hpo_callback is None:
            hpo_callback = _default_hpo_callback

        if self.model is None:
            raise ValueError("模型未初始化，请先调用setup_model方法")

        if self.data_manager is None:
            raise ValueError("数据管理器未初始化")

        # 获取数据加载器
        train_loader, val_loader, test_loader = self.get_data_loaders()
        self.data_manager.set_training_mode(True)
        # 训练配置
        epochs = self.training_config.get("epochs", 100)
        validation_config = config.get("validation", {})
        validation_frequency = validation_config.get("frequency", 1)
        # 验证配置
        validate_train = validation_config.get("validate_train", False) # 默认关闭训练集验证！
        validate_val = validation_config.get("validate_val", True)

        # 早停配置
        early_stopping_config = config.get("early_stopping", {})
        use_early_stopping = early_stopping_config.get("enabled", True)  # 默认关闭早停
        patience = early_stopping_config.get("patience", 20)
        min_delta = early_stopping_config.get("min_delta", 0.001)
        monitor_metric = early_stopping_config.get("monitor", "loss")
        monitor_mode = early_stopping_config.get("mode", "min")

        # 早停状态
        best_metric = float("inf") if monitor_mode == "min" else float("-inf")
        patience_counter = 0

        # 训练历史记录
        train_loss_history = []
        val_loss_history = []

        # 重置全局步数计数器
        self.reset_global_step()

        # 训练开始前回调(未定义)
        self.on_training_start(config)

        # 重新设置随机种子以确保训练过程的可复现性
        self._set_global_seed()
        # 打印训练信息
        batch_size = (
            train_loader.batch_size
            if hasattr(train_loader, "batch_size")
            else "Unknown"
        )
        total_batches = len(train_loader)
        start_epoch = getattr(self, 'start_epoch', 0)
        if start_epoch > 0:
            self.logger.info(f"从检查点恢复训练，从epoch {start_epoch}开始")
        self.logger.info(f"开始训练，共 {epochs} 个epoch (从epoch {start_epoch}到{epochs-1})")
        self.logger.info(f"批次大小: {batch_size}, 每个epoch批次数: {total_batches}")
        remaining_epochs = max(0, epochs - start_epoch)
        self.logger.info(f"剩余训练步数: {remaining_epochs * total_batches}")

        # 打印早停配置信息
        if use_early_stopping:
            self.logger.info(
                f"早停机制已启用: 监控指标={monitor_metric}, 耐心值={patience}, 最小改善={min_delta}, 模式={monitor_mode}"
            )
        else:
            self.logger.info("早停机制已禁用")
        # 清空优化器梯度
        if self.optimizer is not None:
            self.optimizer.zero_grad()

        epoch = start_epoch - 1
        
        for epoch in range(start_epoch, epochs):
            self.epoch = epoch
            self.on_epoch_start(epoch)

            # 设置数据管理器的当前epoch，用于生成可复现的随机种子
            if self.data_manager is not None and hasattr(
                self.data_manager, "set_epoch"
            ):
                self.data_manager.set_epoch(epoch)

            # 训练阶段
            self.model.train()
            num_batches = 0
            epoch_loss_accumulator = 0.0
            for batch_idx, batch in enumerate(train_loader):
                # 1.训练
                step_output = self.train_step(batch)
                loss = step_output["loss_tensor"]
                current_loss_val = loss.item()
                epoch_loss_accumulator += current_loss_val

                # 2. 梯度累积：Loss 归一化
                loss = loss / self.accumulation_steps

                # 3. 反向传播 (bfloat16 不需要 Scaler)
                loss.backward()

                # 4. 参数更新判断 
                if (batch_idx + 1) % self.accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                    
                    # 4.1 梯度裁剪
                    if self.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.max_grad_norm
                        )
                    
                    # 4.2 优化器步进
                    self.optimizer.step()
                    
                    # 4.3 清空梯度
                    self.optimizer.zero_grad()
                    
                    # 更新全局步数
                    self.global_step += 1

                    # 步数回调
                    if self.global_step % self.step_callback_frequency == 0:
                        step_metrics = {
                            "loss": current_loss_val, 
                            "predictions": step_output["predictions"]
                        }
                        self.on_step_callback(self.global_step, batch, step_metrics)
                
                num_batches += 1

            # 验证阶段
            val_metrics = {}
            train_metrics = {}
            if (epoch + 1) % validation_frequency == 0:
                self.model.eval()
                if validate_train:
                    train_metrics = self.validate_epoch(train_loader) 
                else:
                    train_metrics = {"loss": epoch_loss_accumulator / num_batches}
                if validate_val:
                    val_metrics = self.validate_epoch(val_loader)
                if "loss" in val_metrics:
                    val_loss_history.append(val_metrics["loss"])
                if "loss" in train_metrics:
                    train_loss_history.append(train_metrics["loss"])

            # 更新学习率
            if self.lr_scheduler is not None:
                val_metrics_for_lr = val_metrics if val_metrics else {"loss": 0.0}
                self.lr_scheduler.step(epoch, val_metrics_for_lr)

            # Epoch回调
            if (epoch + 1) % self.epoch_callback_frequency == 0:
                self.on_epoch_callback(epoch, train_metrics, val_metrics)

            # 记录日志
            self.logger.info(
                f"Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {train_metrics.get('loss', 0):.4f} - "
                f"Val Loss: {val_metrics.get('loss', 0):.4f} - "
                f"Batches: {num_batches}"
            )

            if monitor_metric in val_metrics:
                current_monitor_metric_val = val_metrics[monitor_metric]
                try:
                    hpo_callback(epoch, current_monitor_metric_val)

                except TrialPruned:
                    # HPO 大脑决定提前终止！
                    self.logger.info(
                        f"HPO 触发早停 (TrialPruned) 在 Epoch {epoch + 1} (指标: {current_monitor_metric_val:.6f})."
                    )

                    # 构建 HPO 需要的最终结果
                    final_results = {
                        "train_loss_history": train_loss_history,
                        "val_metrics": val_loss_history,
                        "final_metrics": {
                            "best_val_loss": min(val_loss_history) if val_loss_history else (
                                float('inf') if monitor_mode == 'min' else float('-inf')),
                            monitor_metric: best_metric
                        },
                        "epochs_trained": epoch+1,
                        "early_stopping": {"triggered": True, "hpo_pruned": True}
                    }
                    # 立即返回，终止训练
                    return final_results

                except Exception as e:
                    self.logger.error(f"HPO 回调函数执行失败: {e}")
                    raise e  # 抛出其他异常

            # 检查点保存
            if self.checkpoint_manager is not None:
                current_metrics = {**val_metrics}
                # 1. 首先检查并保存最佳模型
                is_best = self.checkpoint_manager.update_best_metric(current_metrics)
                if is_best:
                    best_checkpoint_path = self.checkpoint_manager.save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        lr_scheduler=self.lr_scheduler,
                        epoch=epoch,
                        metrics=current_metrics,
                        is_best=True,
                        additional_info={"config": config},
                    )
                    self.logger.info(f"最佳模型已保存: {best_checkpoint_path}")

                # 2. 然后检查是否按频率保存
                if self.checkpoint_manager.should_save(epoch, epoch == epochs - 1):
                    regular_checkpoint_path = self.checkpoint_manager.save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        lr_scheduler=self.lr_scheduler,
                        epoch=epoch,
                        metrics=current_metrics,
                        is_best=False,
                        additional_info={"config": config},
                    )
                    self.logger.info(f"定期检查点已保存: {regular_checkpoint_path}")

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
                    self.logger.info(
                        f"早停触发，在epoch {epoch+1}停止训练 (监控指标: {monitor_metric}={current_metric:.6f}, 最佳值: {best_metric:.6f}, 耐心值: {patience_counter}/{patience})"
                    )
                    break

        # 训练完成回调
        final_results = {
            "train_loss_history": train_loss_history,
            "val_metrics": val_loss_history,
            "final_metrics": {
                "best_val_loss": min(val_loss_history) if val_loss_history else 0.0,
            },
            "epochs_trained": epoch+1,
            "early_stopping": {
                "enabled": use_early_stopping,
                "monitor_metric": monitor_metric,
                "best_metric": best_metric,
                "patience": patience,
                "min_delta": min_delta,
                "mode": monitor_mode,
                "triggered": (
                    patience_counter >= patience if use_early_stopping else False
                ),
            },
        }
        # 训练完成回调(未定义)
        self.on_training_completion(final_results)
        # 训练完成后运行推理
        self.data_manager.set_training_mode(False)
        self.run_inference()
        # 推理完成回调
        self.on_inference_completion()
        # 返回训练结果
        return final_results

    def setup_model(self, model):
        """设置模型

        Args:
            model: 模型实例
        """
        self.model = model.to(self.device)

        # 如果启用ensemble，在应用LoRA之前复制预训练模型（保留纯预训练权重）
        if self.ensemble_enabled:
            self.logger.info("启用ensemble模式，正在复制预训练模型...")
            self.model_ensemble = copy.deepcopy(self.model)
            self.model_ensemble.eval()
            self.logger.info("预训练模型复制完成（将在ensemble推理时使用）")

        # LoRA初始化：在优化器创建前注入LoRA
        lora_config = get_lora_config(self.training_config)
        if lora_config is not None:
            self.logger.info("检测到LoRA配置，开始应用LoRA...")
            try:
                self.model = apply_lora_to_model(self.model, lora_config)
                self.logger.info("LoRA应用成功")
            except Exception as e:
                self.logger.error(f"LoRA应用失败: {e}")
                raise
        else:
            self.logger.info("未启用LoRA，使用全量微调模式")

        # 创建优化器
        opt_config = self.training_config.get("optimizer", {})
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

        # 设置优化器并创建学习率调度器
        self.set_optimizer(self.optimizer)

        # 加载检查点（如果配置了）
        self._load_pending_checkpoint()

    def run_inference(self, checkpoint_path: Optional[str] = None):
        """运行统一推理

        Args:
            checkpoint_path: 检查点路径，如果为None则使用当前模型或从配置中加载
        """
        # 如果没有指定checkpoint_path，尝试从配置中获取
        if checkpoint_path is None:
            checkpoint_config = self.config.get("checkpoint", {})
            load_checkpoint = checkpoint_config.get("load_checkpoint", {})
            if load_checkpoint.get("enabled", False):
                checkpoint_path = load_checkpoint.get("path")
                if checkpoint_path:
                    self.logger.info(f"从配置中获取检查点路径: {checkpoint_path}")
        
        # 在加载checkpoint之前复制模型（保留当前权重）
        if self.ensemble_enabled and self.model is not None and self.model_ensemble is None:
            self.logger.warning(
                "检测到ensemble已启用但model_ensemble未创建。"
                "这通常发生在直接调用run_inference而未经过setup_model的情况。"
                "正在复制当前模型（可能不是纯预训练模型）..."
            )
            self.model_ensemble = copy.deepcopy(self.model)
            self.model_ensemble.eval()
            self.logger.info("模型复制完成（注意：如果模型已应用LoRA，ensemble可能无法正常工作）")
        
        # 如果指定了checkpoint_path，加载checkpoint
        if checkpoint_path:
            # 检查checkpoint是否是LoRA类型，如果是但模型不是PeftModel，先应用LoRA
            try:
                # 只加载metadata来检查checkpoint类型
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                use_lora = checkpoint.get("use_lora", False)
                
                if use_lora:
                    # 检查模型是否是PeftModel
                    from peft import PeftModel
                    is_peft = isinstance(self.model, PeftModel) or hasattr(self.model, "load_adapter")
                    
                    if not is_peft:
                        # 模型不是PeftModel，需要先应用LoRA
                        self.logger.warning(
                            "检查点标记为使用LoRA，但当前模型不是PeftModel。"
                            "正在应用LoRA配置..."
                        )
                        lora_config = get_lora_config(self.training_config)
                        if lora_config is not None:
                            self.model = apply_lora_to_model(self.model, lora_config)
                            self.logger.info("LoRA已成功应用到模型")
                        else:
                            self.logger.error(
                                "无法应用LoRA：配置中未启用LoRA。"
                                "请确保 training.lora.enabled=true"
                            )
                            raise ValueError("LoRA未启用但checkpoint需要LoRA")
            except Exception as e:
                self.logger.warning(f"检查checkpoint信息时出错: {e}，继续加载...")
            
            # 加载checkpoint（如果上面已经加载了metadata，这里会重新加载，但为了保持代码清晰，仍然调用load_checkpoint）
            self.load_checkpoint(
                checkpoint_path,
                load_model=True,
                load_optimizer=False,  # inference时不需要优化器
                load_lr_scheduler=False  # inference时不需要lr_scheduler
            )

        # 设置为推理模式（不应用数据增强）
        if self.data_manager:
            self.data_manager.set_inference_mode()

        # 如果启用了wandb日志记录，初始化wandb（推理时也需要）
        if hasattr(self, 'enable_wandb_logging') and self.enable_wandb_logging:
            if hasattr(self, '_init_wandb') and (not hasattr(self, 'wandb_run') or self.wandb_run is None):
                self._init_wandb(mode="inference")

        self.logger.info("开始统一推理...")

        # 创建输出目录
        output_dir = Path(self.inference_output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 对配置的数据集进行推理
        if self.inference_datasets.get("train", False):
            self.on_inference_start("train")
            inference_metrics = self._inference_dataset("train", output_dir)
            self.on_inference_end("train", inference_metrics)

        if self.inference_datasets.get("val", False):
            self.on_inference_start("val")
            inference_metrics = self._inference_dataset("val", output_dir)
            self.on_inference_end("val", inference_metrics)

        if self.inference_datasets.get("test", False):
            self.on_inference_start("test")
            inference_metrics = self._inference_dataset("test", output_dir)
            self.on_inference_end("test", inference_metrics)

        self.logger.info(f"统一推理完成，结果保存在: {output_dir}")

    def _inference_dataset(self, dataset_name: str, output_dir: Path) -> Optional[Dict[str, float]]:
        """对指定数据集进行推理（由子类实现具体逻辑）

        Args:
            dataset_name: 数据集名称 ("train", "val", "test")
            output_dir: 输出目录

        Returns:
            Optional[Dict[str, float]]: 推理过程中计算的metrics字典，如果没有计算则返回None
        """
        if not self.data_manager:
            self.logger.warning("数据管理器未初始化")
            return None

        # 获取对应的数据加载器
        if dataset_name == "train":
            data_loader = self.data_manager.create_train_loader()
        elif dataset_name == "val":
            data_loader = self.data_manager.create_val_loader()
        elif dataset_name == "test":
            data_loader = self.data_manager.create_test_loader()
        else:
            self.logger.error(f"未知的数据集名称: {dataset_name}")
            return None

        if not data_loader:
            self.logger.warning(f"{dataset_name} 数据加载器未创建")
            return None

        # 创建数据集输出目录
        dataset_output_dir = output_dir / dataset_name
        dataset_output_dir.mkdir(parents=True, exist_ok=True)

        # 调用子类实现的推理方法，接收返回的results
        inference_results = self.inference_dataset(dataset_name, data_loader, dataset_output_dir)
        
        # 计算metrics（如果子类返回了results）
        if inference_results is not None:
            try:
                inference_metrics = self.compute_inference_metrics(inference_results)
                return inference_metrics
            except Exception as e:
                self.logger.warning(f"计算推理metrics失败: {e}")
                return None
        
        # 如果没有返回results，返回None
        return None

    @abstractmethod
    def inference_dataset(self, dataset_name: str, data_loader, output_dir: Path) -> Optional[Dict[str, Any]]:
        """对指定数据集进行推理（由子类实现）

        Args:
            dataset_name: 数据集名称 ("train", "val", "test")
            data_loader: 数据加载器
            output_dir: 输出目录

        Returns:
            Optional[Dict[str, Any]]: 推理结果字典，包含：
                - results: List[Dict[str, Any]] - 每个批次的预测结果
                - targets: List[Dict[str, Any]] - 每个批次的ground truth
                如果子类在推理过程中直接计算了metrics，可以返回metrics字典
                如果返回results，BasePipeline会尝试调用compute_inference_metrics()计算metrics
                如果返回None，会在on_inference_end()中通过validate_epoch()计算metrics
        """
        pass

    def set_visualization_mode(self):
        """设置为可视化模式（训练时使用，带数据增强）"""
        if self.data_manager:
            self.data_manager.set_visualization_mode()

    def set_inference_mode(self):
        """设置为推理模式（最终推理时使用，不带数据增强）"""
        if self.data_manager:
            self.data_manager.set_inference_mode()

    def compute_inference_metrics(self, inference_results: Dict[str, Any]) -> Optional[Dict[str, float]]:
        """计算推理metrics（由子类重写实现具体逻辑）

        Args:
            inference_results: 推理结果字典，格式由子类定义
                例如，对于 InstanceMetricPipeline:
                    - pred_mask: List[np.ndarray] - 预测masks列表
                    - cell_probability: List[np.ndarray] - 细胞概率列表
                    - gt_mask: List[Union[str, Path]] - GT mask路径列表
                其他Pipeline子类可以定义不同的格式

        Returns:
            Optional[Dict[str, float]]: 计算得到的metrics字典，如果没有计算则返回None
        """
        return None

    def on_inference_start(self, dataset_name: str):
        """推理开始回调（子类可重写）

        Args:
            dataset_name: 数据集名称
        """
        pass

    def on_inference_end(self, dataset_name: str, inference_metrics: Optional[Dict[str, float]] = None):
        """推理结束回调（子类可重写）

        Args:
            dataset_name: 数据集名称
            inference_metrics: 推理过程中计算的metrics（如果inference_dataset返回了metrics）
        """
        pass

    def on_inference_completion(self):
        """所有推理完成回调（子类可重写）"""
        pass

    def on_epoch_start(self, epoch: int):
        """Epoch开始回调（子类可重写）

        Args:
            epoch: 当前epoch数
        """
        pass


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
