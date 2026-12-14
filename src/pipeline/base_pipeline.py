"""
Pipeline基类
用于处理不同模型的数据预处理、训练和推理流程
"""

import torch
import numpy as np
import random
import copy
from abc import ABC, abstractmethod
from typing import Dict, Any, Union, Tuple, List, Optional
import logging
from pathlib import Path
from ..training.lr_scheduler import create_lr_scheduler
from ..training.checkpoint_manager import CheckpointManager
from ..training.lora_utils import get_lora_config, apply_lora_to_model, is_peft_model
from ..dataloader.csv_data_manager import CSVDataManager
from ..training.experiment_logger import ExperimentLogger
from ..utils.local_paths import io_path

# 在类中动态创建logger，使用具体的子类名
# 配置代理（如果需要）
import os

# os.environ["http_proxy"] = "http://192.168.1.59:1080"
# os.environ["https_proxy"] = "http://192.168.1.59:1080"



class BasePipeline(ABC):
    """基础Pipeline类"""

    def __init__(self, config: Dict[str, Any]):
        """初始化Pipeline

        Args:
            config: 配置字典
        """
        from ..utils.config import resolve_config
        name = config.get("model", {}).get("name") or config.get("pipeline", {}).get("type") or "unet"
        config = resolve_config(name, config)
        self.config = config
        self.tracker = ExperimentLogger(config)
        self.enable_wandb_logging = self.tracker.enabled
        self.model = None
        self.optimizer = None
        self.lr_scheduler = None
        self.checkpoint_manager = None
        self.data_manager = None
        self.device = torch.device(
            config.get("device") or config.get("training", {}).get("device")
            or config.get("model", {}).get("device")
            or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.training_config = config.get("training", {})

        self.use_bfloat16 = self.training_config.get("use_bfloat16", False)
        self.use_amp = self.training_config.get("use_amp", False)  # fp16 with GradScaler

        if self.use_bfloat16 and self.use_amp:
            self.use_amp = False

        if self.use_amp and self.device.type == "cuda":
            self.grad_scaler = torch.amp.GradScaler('cuda')
        else:
            self.grad_scaler = None

        self.accumulation_steps = self.training_config.get("accumulation_steps", 1)
        self.max_grad_norm = self.training_config.get("max_grad_norm", None)

        self.use_compile = self.training_config.get("use_compile", False)
        self.compile_mode = self.training_config.get("compile_mode", "reduce-overhead")  # "default", "reduce-overhead", "max-autotune"

        self.logger = logging.getLogger(
            self.__class__.__module__ + "." + self.__class__.__name__
        )

        if self.use_bfloat16:
            self.logger.info("已启用 bfloat16 混合精度训练")
        elif self.use_amp:
            self.logger.info("已启用 fp16 AMP 混合精度训练（带GradScaler）")
        if self.accumulation_steps > 1:
            self.logger.info(f"已启用梯度累积: 每 {self.accumulation_steps} 步更新一次参数")
        if self.max_grad_norm:
            self.logger.info(f"已启用梯度裁剪: max_norm={self.max_grad_norm}")
        if self.use_compile:
            self.logger.info(f"已启用 torch.compile 加速: mode={self.compile_mode}")

        # 设置全局随机种子（如果配置中指定了）
        self._set_global_seed()

        # 回调配置（简化版）
        self.step_callback_frequency = config["logging"]["step_frequency"]
        self.epoch_callback_frequency = config["logging"]["epoch_frequency"]

        self.global_step = 0
        self.epoch = 0
        self.start_epoch = 0
        self._best_checkpoint_path = None
        self._resume_state = None
        self._resume_checkpoint_path = None

        self.inference_config = self.config.get("inference", {})
        self.inference_output_dir = self.inference_config.get(
            "output_dir", "inference_results"
        )
        self.inference_datasets = self.inference_config.get(
            "datasets", {"train": True, "val": True, "test": True}
        )

        ensemble_config = self.inference_config.get("ensemble", {})
        self.ensemble_enabled = ensemble_config.get("enabled", False)
        self.ensemble_config = ensemble_config
        self.model1 = None
        self.model1_weight = ensemble_config.get("model1_weight", 0.3)
        self.model2_weight = ensemble_config.get("model2_weight", 0.7)

        self._init_data_manager()
        self._init_lr_scheduler()
        self._init_checkpoint_manager()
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
            # 未设置种子时，启用cudnn.benchmark加速（输入尺寸固定时效果最好）
            if torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True
                self.logger.info("已启用cudnn.benchmark加速模式")
            self.logger.info("未设置随机种子，使用默认随机行为")

    def _init_data_manager(self):
        """初始化数据管理器"""
        data_config = self.config.get("data", {})
        if not self.config["csv"]["csv_path"]:
            self.logger.warning("未配置数据管理器")
            return

        manager_type = data_config.get("type", "csv")
        if manager_type != "csv":
            raise ValueError("Only CSV dataset manifests are supported; set data.type=csv")
        try:
            self.data_manager = CSVDataManager(self.config)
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

        if checkpoint_config["save_dir"] is None:
            return  # Direct Python API allocates its run directory in train().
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
            raise ValueError("检查点加载已启用但未指定路径")

        # 检查文件是否存在
        if not io_path(checkpoint_path).exists():
            raise FileNotFoundError(f"检查点文件不存在: {checkpoint_path}")

        # 等待模型设置完成后再加载
        self._pending_checkpoint_load = load_checkpoint
        self.logger.info(f"将在模型设置后加载检查点: {checkpoint_path}")

    def _load_pending_checkpoint(self):
        """加载待处理的检查点

        load_checkpoint 下各项相互独立：
        - load_weight（兼容旧键 load_model）：是否加载模型权重
        - load_optimizer：是否加载优化器状态（默认 false，需恢复训练时显式打开）
        - load_lr_scheduler：是否加载调度器状态（默认 false）
        - resume_epoch：是否用 checkpoint 的 epoch 续训（默认 None=自动：仅当 load_optimizer 或 load_lr_scheduler 为 true 时续 epoch；仅加载权重时从 0 开始，避免 LR 调度错位）
        """
        if (
            not hasattr(self, "_pending_checkpoint_load")
            or not self._pending_checkpoint_load
        ):
            return

        load_config = self._pending_checkpoint_load
        checkpoint_path = load_config.get("path")
        load_weights = load_config.get(
            "load_weight", load_config.get("load_model", True)
        )
        load_opt = load_config.get("load_optimizer", False)
        load_sched = load_config.get("load_lr_scheduler", False)
        resume_epoch_cfg = load_config.get("resume_epoch", None)
        if resume_epoch_cfg is None:
            resume_epoch = bool(load_opt or load_sched)
        else:
            resume_epoch = bool(resume_epoch_cfg)

        try:
            checkpoint_data = self.load_checkpoint(
                filepath=checkpoint_path,
                load_optimizer=load_opt,
                load_lr_scheduler=load_sched,
                load_weight=load_weights,
            )

            epoch = checkpoint_data.get("epoch", 0)
            metrics = checkpoint_data.get("metrics", {})
            self.logger.info(f"检查点加载成功: {checkpoint_path}")
            if load_weights:
                self.logger.info(f"模型权重: 已加载")
            else:
                self.logger.info(f"模型权重: 已跳过（保留预训练权重）")
            self.logger.info(
                f"优化器状态: {'已加载' if load_opt else '已跳过'}"
            )
            self.logger.info(
                f"学习率调度器: {'已加载' if load_sched else '已跳过'}"
            )
            self.logger.info(f"训练轮数: {epoch}")
            if metrics:
                self.logger.info(f"训练指标: {metrics}")

            if resume_epoch:
                if isinstance(epoch, int):
                    self.start_epoch = epoch + 1
                    self._resume_state = checkpoint_data.get("additional_info", {}).get("training_state")
                    self._resume_checkpoint_path = Path(checkpoint_path).resolve()
                    if self._resume_state is None:
                        self.logger.warning("Legacy checkpoint has no full training state; RNG/step/patience cannot be restored")
                    self.logger.info(f"将从 epoch {self.start_epoch} 继续训练（与 checkpoint 对齐）")
                else:
                    self.logger.warning(
                        f"检查点中的 epoch 不是整数类型: {epoch}，将从 epoch 0 开始训练"
                    )
                    self.start_epoch = 0
            else:
                self.start_epoch = 0
                self.logger.info(
                    "未续接 checkpoint 的 epoch 计数，从 epoch 0 开始（仅权重微调或已显式关闭 resume_epoch）"
                )

            delattr(self, "_pending_checkpoint_load")

        except Exception as e:
            self.logger.error(f"❌ 检查点加载失败: {e}")
            delattr(self, "_pending_checkpoint_load")
            raise

    def set_optimizer(self, optimizer: torch.optim.Optimizer):
        """设置优化器并创建学习率调度器

        Args:
            optimizer: 优化器实例
        """
        self.optimizer = optimizer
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
                raise ValueError("Configured LR scheduler could not be initialized") from e

    def _capture_training_state(self, best_metric, patience_counter, train_history, val_history):
        generator = getattr(self.data_manager, "generator", None)
        numpy_rng = np.random.get_state()
        return {
            "global_step": self.global_step,
            "best_metric": best_metric,
            "patience_counter": patience_counter,
            "checkpoint_best_metric": (self.checkpoint_manager.best_metric
                                       if self.checkpoint_manager is not None else None),
            "best_checkpoint_path": (str(Path(self._best_checkpoint_path).resolve())
                                     if self._best_checkpoint_path else None),
            "train_loss_history": list(train_history),
            "val_loss_history": list(val_history),
            "scaler": self.grad_scaler.state_dict() if self.grad_scaler is not None else None,
            "python_rng": random.getstate(),
            # Primitive values keep checkpoints compatible with weights_only=True.
            "numpy_rng": {"bit_generator": numpy_rng[0], "keys": numpy_rng[1].tolist(),
                          "pos": numpy_rng[2], "has_gauss": numpy_rng[3],
                          "cached_gaussian": numpy_rng[4]},
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
            "loader_rng": generator.get_state() if generator is not None else None,
        }

    def _restore_training_state(self, state):
        self.global_step = state["global_step"]
        if self.checkpoint_manager is not None and state.get("checkpoint_best_metric") is not None:
            self.checkpoint_manager.best_metric = state["checkpoint_best_metric"]
        best_path = state.get("best_checkpoint_path")
        self._best_checkpoint_path = None
        if best_path:
            best_path = Path(best_path)
            if not best_path.is_absolute():
                if self._resume_checkpoint_path is not None:
                    best_path = self._resume_checkpoint_path.parent / best_path
                elif self.checkpoint_manager is not None:
                    best_path = self.checkpoint_manager.save_dir / best_path
                else:
                    raise ValueError("Cannot resolve best checkpoint without its source directory")
            self._best_checkpoint_path = str(best_path.resolve())
            if not io_path(best_path).is_file():
                self.logger.warning("Restored best checkpoint is missing: %s", best_path)
        elif "best_checkpoint_path" not in state:
            self.logger.warning("Legacy training state has no best checkpoint reference; use an explicit inference.checkpoint_path")
        if self.grad_scaler is not None and state.get("scaler") is not None:
            self.grad_scaler.load_state_dict(state["scaler"])
        random.setstate(state["python_rng"])
        numpy_rng = state["numpy_rng"]
        if isinstance(numpy_rng, dict):
            numpy_rng = (numpy_rng["bit_generator"], np.asarray(numpy_rng["keys"], dtype=np.uint32),
                         numpy_rng["pos"], numpy_rng["has_gauss"], numpy_rng["cached_gaussian"])
        # Legacy trusted checkpoints stored NumPy's original tuple/ndarray.
        np.random.set_state(numpy_rng)
        torch.set_rng_state(state["torch_rng"])
        if self.device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        generator = getattr(self.data_manager, "generator", None)
        if generator is not None and state.get("loader_rng") is not None:
            generator.set_state(state["loader_rng"])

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
        if additional_info is None:
            additional_info = {}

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
        load_optimizer: bool = False,
        load_lr_scheduler: bool = False,
        load_weight: bool = True,
    ) -> Dict[str, Any]:
        """加载检查点

        Args:
            filepath: 检查点文件路径
            load_optimizer: 是否加载优化器状态（默认 False，与权重加载无关）
            load_lr_scheduler: 是否加载学习率调度器状态（默认 False）
            load_weight: 是否加载模型权重（默认 True）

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
        manager = self.checkpoint_manager or CheckpointManager(
            self.config.get("checkpoint", {}), create_directory=False
        )
        return manager.load_checkpoint(
            filepath=filepath,
            model=self.model,
            optimizer=self.optimizer if load_optimizer else None,
            lr_scheduler=self.lr_scheduler if load_lr_scheduler else None,
            load_weight=load_weight,
            expected_config=self.config if (load_optimizer or load_lr_scheduler) else None,
            restore_scheduler=load_lr_scheduler,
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

    def validate_epoch(
        self, val_loader, split: str = "val"
    ) -> Dict[str, float]:
        """验证一个 epoch。

        Args:
            val_loader: DataLoader（验证集或训练集，由上层语义决定）
            split: ``train`` 或 ``val``，供子类区分行为（例如仅在验证集上写 wandb）

        Returns:
            Dict[str, float]: 非空验证集包含 ``loss``；空验证集返回空字典
        """

        if val_loader is None or len(val_loader) == 0:
            return {}
        self.model.eval()
        total_loss = 0.0
        num_batches_val = 0

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.no_grad():
            for batch in val_loader:
                processed = self.prepare_data(batch)
                inputs = processed["input"]
                targets = processed["targets"]

                with torch.amp.autocast(device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype):
                    predictions = self.model(inputs)
                    loss = self.compute_loss(predictions, targets)

                total_loss += loss.item()
                num_batches_val += 1


        if num_batches_val == 0:
            return {}
        return {"loss": total_loss / num_batches_val}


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

    def on_training_completion(self, final_results):
        self.tracker.finish()

    def on_training_start(self, config):
        self.tracker.start()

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
        processed_data = self.prepare_data(batch_data)

        amp_enabled = self.use_bfloat16 or self.use_amp
        amp_dtype = torch.bfloat16 if self.use_bfloat16 else torch.float16

        with torch.amp.autocast(device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype):
            predictions = self.model(processed_data["input"])
            loss = self.compute_loss(predictions, processed_data["targets"])

        return {"loss_tensor": loss, "predictions": predictions}


    def set_execution_sink(self, sink=None):
        """Attach an optional local ``sink(type, scalar_payload)`` before train.

        No transport or Workbench dependency is introduced into the Pipeline.
        None (the CLI default) leaves observation hooks disabled.
        """
        if sink is not None and not callable(sink):
            raise TypeError("Execution sink must be callable or None")
        if getattr(self, "_execution_active", False):
            raise RuntimeError("Cannot replace the execution sink during training")
        self._execution_sink = sink

    def set_execution_control(self, control=None):
        """Optional local cooperative control; no CLI/config rule is added."""
        from ..training.execution_hooks import ExecutionControl
        if control is not None and (not isinstance(control, ExecutionControl) or control.sealed):
            raise TypeError("Use a fresh ExecutionControl or None")
        if getattr(self, "_execution_active", False):
            raise RuntimeError("Cannot replace execution control during training")
        self._execution_control = control

    def _poll_stop(self, boundary):
        control = getattr(self, "_execution_control", None)
        return control.poll(boundary) if control is not None else None

    def _save_boundary_checkpoint(self):
        state = self._safe_epoch_context
        self.checkpoint_manager.save_checkpoint(
            self.model, self.optimizer, self.lr_scheduler, state["epoch"], state["metrics"],
            additional_info={"config": dict(self.config), "training_state": self._capture_training_state(
                state["best_metric"], state["patience_counter"], state["train_history"], state["val_history"])})
        commit = self.checkpoint_manager.last_commit
        observer = getattr(self, "_execution_observer", None)
        if observer is not None:
            observer.checkpoint_committed(commit)
        return commit

    def _stop_at_boundary(self, boundary, *, inference=False):
        request = self._poll_stop(boundary)
        if request is None:
            return False
        control = self._execution_control
        if control.applied is not None:
            return True
        commit = None
        if not request.save_checkpoint:
            status = "not_requested"
        elif self._safe_epoch_context is None:
            status = "not_started"
        elif not self.config["checkpoint"]["enabled"] or self.checkpoint_manager is None:
            status = "checkpoint_disabled"
        else:
            commit = self._inference_anchor if inference else self._save_boundary_checkpoint()
            if commit is None:
                raise RuntimeError("No consistent training checkpoint available during inference")
            status = "saved"
        from uuid import UUID
        from ..utils.run_record import write_record
        receipt = control.receipt(boundary, status,
            checkpoint_path=str(Path(commit["manifest_path"]).parent / commit["manifest"]["entrypoint"]) if commit else None,
            checkpoint_artifact_id=str(UUID(hex=commit["manifest"]["version"])) if commit else None)
        # Persist the local safe-point evidence before exposing it to an adapter.
        write_record(self.run_dir, "stop_receipt.json", receipt.to_dict())
        control.apply(receipt)
        return True

    def _cancelled_result(self, result=None):
        result = dict(result or {"epochs_trained": 0, "train_loss_history": [], "val_metrics": []})
        result.update(outcome="cancelled", completion_reason="boundary_stop",
                      stop=self._execution_control.applied.to_dict())
        if self._inference_reports:
            result["partial_inference"] = dict(self._inference_reports)
        return result

    def _cleanup_execution(self):
        from ..training.execution_hooks import close_loaders
        errors = []
        operations = [lambda: close_loaders(self._execution_loaders, self._execution_iterators.values())]
        if self._training_mode_active and self.data_manager is not None:
            operations.append(lambda: self.data_manager.set_training_mode(False))
        if self.tracker.run is not None:
            operations.append(self.tracker.finish)
        observer = getattr(self, "_execution_observer", None)
        if observer is not None:
            operations.append(observer.close)
        for operation in operations:
            try:
                operation()
            except BaseException as error:
                errors.append(error)
        self._training_mode_active = False
        self._execution_observer = None
        self._execution_iterators.clear()
        if errors:
            raise RuntimeError("Pipeline cleanup failed") from errors[0]

    def train(self, config=None):
        """Execute with the constructor's resolved config and an immutable input snapshot."""
        from ..utils.run_record import create_run, finish_run
        control = getattr(self, "_execution_control", None)
        if getattr(self, "_execution_active", False) or (control is not None and control.sealed):
            raise RuntimeError("Execution is active or this control has already finished")
        self._execution_active = True
        self._execution_observer = None
        self._execution_iterators = {}
        self._execution_loaders = [getattr(self.data_manager, name, None) for name in ("train_loader", "val_loader", "test_loader")]
        self._training_mode_active = False
        self._safe_epoch_context = self._inference_anchor = None
        self._inference_reports = {}
        observer = None
        try:
            try:
                if not hasattr(self, "run_dir"):
                    self.run_dir = create_run(self.config, "train")
                if self._stop_at_boundary("before_initialization"):
                    result = self._cancelled_result()
                else:
                    if self.checkpoint_manager is None:
                        self._init_checkpoint_manager()
                    sink = getattr(self, "_execution_sink", None)
                    if sink is not None:
                        from ..training.execution_hooks import ExecutionObserver
                        observer = ExecutionObserver(sink, self.optimizer, self.step_callback_frequency)
                        observer.attach()
                    self._execution_observer = observer
                    result = self._train_impl(self.config)
                    if observer is not None:
                        observer.progress("finalizing", stage="pipeline_returned", pipeline_global_step=self.global_step)
            finally:
                import sys
                original_error = sys.exc_info()[1]
                try:
                    self._cleanup_execution()
                except BaseException as cleanup_error:
                    if original_error is None:
                        raise
                    original_error.add_note(f"Additional cleanup failure: {cleanup_error}")
            finish_run(self.run_dir, outcome="cancelled" if result.get("outcome") == "cancelled" else None,
                       stop=result.get("stop"))
            return result
        except BaseException as error:
            if hasattr(self, "run_dir"):
                finish_run(self.run_dir, error)
            raise
        finally:
            self._execution_active = False

    def _train_impl(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """完整的训练流程

        Args:
            config: 训练配置

        Returns:
            Dict[str, Any]: 训练结果，包含以下字段：
                - loss_history: List[float] - 训练损失历史
                - val_metrics: List[float] - 验证指标历史
                - final_metrics: Dict[str, float] - 最终指标
                    - final_loss: float - 最终训练损失
                    - best_val_loss: float - 最佳验证损失
                - epochs_trained: int - 实际训练的epoch数
        """

        config = self.config
        observer = getattr(self, "_execution_observer", None)
        if self.model is None:
            raise ValueError("模型未初始化，请先调用setup_model方法")

        if self.data_manager is None:
            raise ValueError("数据管理器未初始化")

        train_loader, val_loader, test_loader = self.get_data_loaders()
        self._execution_loaders.extend((train_loader, val_loader, test_loader))
        from ..training.execution_hooks import TrackedLoader
        train_loader = TrackedLoader(train_loader, self._execution_iterators)
        if val_loader is not None:
            val_loader = TrackedLoader(val_loader, self._execution_iterators)
        self._training_mode_active = True
        self.data_manager.set_training_mode(True)
        epochs = self.training_config.get("epochs", 100)
        validation_config = config.get("validation", {})
        validation_frequency = validation_config.get("frequency", 1)
        validate_train = validation_config.get("validate_train", False)
        validate_val = validation_config.get("validate_val", True)
        if validate_val and (val_loader is None or len(val_loader) == 0):
            self.logger.warning("Validation is empty; skip validation-based model selection and early stopping")
            validate_val = False

        early_stopping_config = config.get("early_stopping", {})
        use_early_stopping = early_stopping_config["enabled"]
        patience = early_stopping_config.get("patience", 20)
        min_delta = early_stopping_config.get("min_delta", 0.001)
        monitor_metric = early_stopping_config.get("monitor", "loss")
        if monitor_metric.startswith("val_"):
            monitor_metric = monitor_metric[4:]
        monitor_mode = early_stopping_config.get("mode", "min")

        best_metric = float("inf") if monitor_mode == "min" else float("-inf")
        patience_counter = 0

        train_loss_history = []
        val_loss_history = []

        self.reset_global_step()
        self._best_checkpoint_path = None

        self.on_training_start(config)

        if self._resume_state is not None:
            self._restore_training_state(self._resume_state)
            best_metric = self._resume_state["best_metric"]
            patience_counter = self._resume_state["patience_counter"]
            train_loss_history = list(self._resume_state.get("train_loss_history", []))
            val_loss_history = list(self._resume_state.get("val_loss_history", []))
        else:
            self._set_global_seed()
        if self._stop_at_boundary("after_initialization"):
            return self._cancelled_result()
        if hasattr(self, "run_dir"):
            from ..utils.run_record import write_record
            write_record(self.run_dir, "training_start_state.json", {
                "start_epoch": self.start_epoch, "global_step": self.global_step,
                "optimizer_groups": [{k:v for k,v in g.items() if k != "params"}
                                     for g in self.optimizer.param_groups],
                "resume_checkpoint": str(self._resume_checkpoint_path) if self._resume_checkpoint_path else None,
                "scheduler_type": type(self.lr_scheduler).__name__ if self.lr_scheduler else None,
            })
        batch_size = (
            train_loader.batch_size
            if hasattr(train_loader, "batch_size")
            else "Unknown"
        )
        total_batches = len(train_loader)
        start_epoch = getattr(self, 'start_epoch', 0)
        if observer is not None:
            observer.progress("training", stage="start", start_epoch=start_epoch, epochs=epochs,
                              pipeline_global_step=self.global_step,
                              metric_step_frequency=self.step_callback_frequency)
        if start_epoch > 0:
            self.logger.info(f"从检查点恢复训练，从epoch {start_epoch}开始")
        self.logger.info(f"开始训练，共 {epochs} 个epoch (从epoch {start_epoch}到{epochs-1})")
        self.logger.info(f"批次大小: {batch_size}, 每个epoch批次数: {total_batches}")
        remaining_epochs = max(0, epochs - start_epoch)
        self.logger.info(f"剩余训练步数: {remaining_epochs * total_batches}")

        if hasattr(self.data_manager, 'num_workers'):
            self.logger.info(f"DataLoader性能配置: workers={self.data_manager.num_workers}, "
                           f"prefetch={getattr(self.data_manager, 'prefetch_factor', 'N/A')}, "
                           f"persistent={getattr(self.data_manager, 'persistent_workers', 'N/A')}")

        if use_early_stopping:
            self.logger.info(
                f"早停机制已启用: 监控指标={monitor_metric}, 耐心值={patience}, 最小改善={min_delta}, 模式={monitor_mode}"
            )
        else:
            self.logger.info("早停机制已禁用")
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)

        epoch = start_epoch - 1

        import time
        training_start_time = time.time()

        for epoch in range(start_epoch, epochs):
            if self._stop_at_boundary("before_epoch"):
                epoch -= 1
                break
            self.epoch = epoch
            epoch_start_time = time.time()
            self.on_epoch_start(epoch)
            if self.data_manager is not None and hasattr(
                self.data_manager, "set_epoch"
            ):
                self.data_manager.set_epoch(epoch)

            self.model.train()
            num_batches = 0
            epoch_loss_accumulator = 0.0
            if observer is not None:
                observer.begin_epoch(epoch, self.global_step)
            for batch_idx, batch in enumerate(train_loader):
                step_output = self.train_step(batch)
                loss = step_output["loss_tensor"]
                current_loss_val = loss.item()
                epoch_loss_accumulator += current_loss_val
                self._poll_stop("training_batch")  # Observe only; finish this epoch's consistency boundary.
                if observer is not None:
                    observer.batch(batch, current_loss_val)
                loss = loss / self.accumulation_steps

                if self.grad_scaler is not None:
                    self.grad_scaler.scale(loss).backward()
                else:
                    loss.backward()

                if (batch_idx + 1) % self.accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                    if observer is not None:
                        observer.before_update()
                    if self.grad_scaler is not None:
                        if self.max_grad_norm is not None:
                            self.grad_scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.max_grad_norm
                            )
                        self.grad_scaler.step(self.optimizer)
                        self.grad_scaler.update()
                    else:
                        if self.max_grad_norm is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.max_grad_norm
                            )
                        self.optimizer.step()

                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1


                    if self.global_step % self.step_callback_frequency == 0:
                        step_metrics = {
                            "loss": current_loss_val,
                            "predictions": step_output["predictions"]
                        }
                        if self.step_callback_frequency > 0:
                            if self.step_callback_frequency >= 100:
                                step_metrics["predictions"] = step_output["predictions"].detach()
                        self.on_step_callback(self.global_step, batch, step_metrics)
                    if observer is not None:
                        observer.after_update(self.global_step)

                num_batches += 1

            epoch_time = time.time() - epoch_start_time
            samples_per_sec = (num_batches * batch_size) / epoch_time if epoch_time > 0 else 0

            val_metrics = {}
            train_metrics = {}
            if (epoch + 1) % validation_frequency == 0:
                self.model.eval()
                if validate_train:
                    train_metrics = (observer.validate(self.validate_epoch, train_loader, "train")
                                     if observer is not None else self.validate_epoch(train_loader, split="train"))
                else:
                    train_metrics = {"loss": epoch_loss_accumulator / num_batches}
                if validate_val:
                    val_metrics = (observer.validate(self.validate_epoch, val_loader, "val")
                                   if observer is not None else self.validate_epoch(val_loader, split="val"))
                if "loss" in val_metrics:
                    val_loss_history.append(val_metrics["loss"])
                if "loss" in train_metrics:
                    train_loss_history.append(train_metrics["loss"])

            if self.lr_scheduler is not None:
                val_metrics_for_lr = val_metrics
                self.lr_scheduler.step(epoch, val_metrics_for_lr)

            if (epoch + 1) % self.epoch_callback_frequency == 0:
                self.on_epoch_callback(epoch, train_metrics, val_metrics)

            self.logger.info(
                f"Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {train_metrics.get('loss', 0):.4f} - "
                f"Val Loss: {val_metrics.get('loss', 'N/A')} - "
                f"Time: {epoch_time:.1f}s - "
                f"Throughput: {samples_per_sec:.1f} samples/s"
            )

            if monitor_metric in val_metrics:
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

            if self.checkpoint_manager is not None:
                current_metrics = {**val_metrics}
                is_best = self.checkpoint_manager.update_best_metric(current_metrics)
                if is_best and self.checkpoint_manager.save_best:
                    best_checkpoint_path = self.checkpoint_manager.save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        lr_scheduler=self.lr_scheduler,
                        epoch=epoch,
                        metrics=current_metrics,
                        is_best=True,
                        additional_info={"config": dict(config), "training_state": self._capture_training_state(
                            best_metric, patience_counter, train_loss_history, val_loss_history)},
                    )
                    self._best_checkpoint_path = best_checkpoint_path
                    if observer is not None:
                        observer.checkpoint_committed(self.checkpoint_manager.last_commit)
                    self.logger.info(f"最佳模型已保存: {best_checkpoint_path}")

                if self.checkpoint_manager.should_save(epoch, epoch == epochs - 1):
                    regular_checkpoint_path = self.checkpoint_manager.save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        lr_scheduler=self.lr_scheduler,
                        epoch=epoch,
                        metrics=current_metrics,
                        is_best=False,
                        additional_info={"config": dict(config), "training_state": self._capture_training_state(
                            best_metric, patience_counter, train_loss_history, val_loss_history)},
                    )
                    self.logger.info(f"定期检查点已保存: {regular_checkpoint_path}")
                    if observer is not None:
                        observer.checkpoint_committed(self.checkpoint_manager.last_commit)

            if observer is not None:
                observer.end_epoch(epoch_loss_accumulator, epoch_time, self.global_step)

            self._safe_epoch_context = {"epoch": epoch, "metrics": dict(val_metrics), "best_metric": best_metric,
                "patience_counter": patience_counter, "train_history": list(train_loss_history), "val_history": list(val_loss_history)}
            if self._stop_at_boundary("epoch_complete"):
                break

            if use_early_stopping and monitor_metric in val_metrics and patience_counter >= patience:
                self.logger.info(
                    f"早停触发，在epoch {epoch+1}停止训练 (监控指标: {monitor_metric}={current_metric:.6f}, 最佳值: {best_metric:.6f}, 耐心值: {patience_counter}/{patience})"
                )
                break

        final_results = {
            "train_loss_history": train_loss_history,
            "val_metrics": val_loss_history,
            "final_metrics": {
                "best_val_loss": min(val_loss_history) if val_loss_history else None,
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

        if observer is not None:
            observer.training_finished(self.global_step, cancelled=getattr(self, "_execution_control", None) is not None
                                       and self._execution_control.applied is not None)

        control = getattr(self, "_execution_control", None)
        if control is not None and control.applied is not None:
            return self._cancelled_result(final_results)
        run_after_train = bool(self.inference_config.get("run_after_train", False))
        if control is not None and run_after_train and self._safe_epoch_context is not None:
            if self.config["checkpoint"]["enabled"] and self.checkpoint_manager is not None:
                # Inference can replace model weights and consume RNG. Preserve
                # the complete training boundary before any inference callback.
                self._inference_anchor = self._save_boundary_checkpoint()
        if self._stop_at_boundary("before_training_completion"):
            return self._cancelled_result(final_results)
        if control is not None and not run_after_train:
            control.seal()

        if hasattr(self.data_manager, 'log_cache_stats'):
            self.logger.info("训练完成，打印缓存统计:")
            self.data_manager.log_cache_stats()

        self.on_training_completion(final_results)
        self.data_manager.set_training_mode(False)
        self._training_mode_active = False
        if run_after_train:
            if self._stop_at_boundary("before_inference", inference=True):
                return self._cancelled_result(final_results)
            if observer is not None:
                observer.progress("predicting", stage="start", pipeline_global_step=self.global_step)
            if self.inference_config.get("empty_cache_before_run_after_train", True):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self.run_inference()
            if self._stop_at_boundary("after_inference", inference=True):
                return self._cancelled_result(final_results)
            if control is not None:
                control.seal()
            self.on_inference_completion()
        else:
            self.logger.info(
                "训练完成后自动推理已关闭；如需启用，请设置 inference.run_after_train=true"
            )
        return final_results

    def setup_model(self, model):
        """设置模型

        Args:
            model: 模型实例
        """
        if self._poll_stop("before_model_setup"):
            return  # train() records a not_started cancellation; no exception through callbacks.
        self.model = model.to(self.device)

        if self.ensemble_enabled:
            self._init_ensemble_model()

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

        if self.use_compile:
            try:
                self.logger.info(f"正在编译模型 (mode={self.compile_mode})...")
                self.model = torch.compile(self.model, mode=self.compile_mode)
                self.logger.info("模型编译成功，首次前向传播可能较慢")
            except Exception as e:
                self.logger.warning(f"torch.compile 失败，将使用普通模式: {e}")

        opt_config = self.training_config.get("optimizer", {})
        opt_type = opt_config.get("type", "adam")
        lr = opt_config.get("lr", 0.001)
        weight_decay = opt_config.get("weight_decay", 0.0001)

        diff_lr_config = opt_config.get("differential_lr", None)
        diff_lr_enabled = diff_lr_config is not None and diff_lr_config.get("enabled", False)

        if not diff_lr_enabled:
            trainable_params = self.model.parameters()
        else:
            lr_encoder = diff_lr_config.get("encoder", lr * 0.1)
            lr_decoder = diff_lr_config.get("decoder", lr)

            encoder_params = []
            decoder_params = []

            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                if name.startswith(("net.encoder.", "model.encoder.")):
                    encoder_params.append(param)
                else:
                    decoder_params.append(param)
            if not encoder_params:
                self.logger.warning(
                    "differential_lr 已启用但未匹配到 encoder 参数（前缀 net.encoder. / model.encoder.），"
                    "全部参数将使用 decoder 学习率"
                )
            trainable_params = [{"params": decoder_params, "lr": lr_decoder}]
            if encoder_params:
                trainable_params.append({"params": encoder_params, "lr": lr_encoder})
            self.logger.info(
                "启用差分学习率 -> Decoder LR: %s (%d 组参数), Encoder LR: %s (%d 组参数)",
                lr_decoder,
                len(decoder_params),
                lr_encoder,
                len(encoder_params),
            )

        if opt_type.lower() == "adam":
            self.optimizer = torch.optim.Adam(
                trainable_params,
                lr=lr,
                weight_decay=weight_decay,
                betas=opt_config.get("betas", [0.9, 0.999]),
            )
        elif opt_type.lower() == "adamw":
            self.optimizer = torch.optim.AdamW(
                trainable_params,
                lr=lr,
                weight_decay=weight_decay,
                betas=opt_config.get("betas", [0.9, 0.999]),
            )
        elif opt_type.lower() == "sgd":
            self.optimizer = torch.optim.SGD(
                trainable_params,
                lr=lr,
                weight_decay=weight_decay,
                momentum=opt_config.get("momentum", 0.9),
            )
        else:
            raise ValueError(f"不支持的优化器类型: {opt_type}")

        self.logger.info(f"优化器创建完成: {opt_type}, 学习率: {lr}")

        self.set_optimizer(self.optimizer)
        self._load_pending_checkpoint()
        self._poll_stop("after_model_setup")

    def _init_ensemble_model(self):
        """Optional frozen auxiliary model used by the existing task-specific loss."""
        from ..models.registry import ModelRegistry
        from ..training.weight_loading import load_model_weights
        kind = self.ensemble_config.get("model1_type")
        path = self.ensemble_config.get("model1_path")
        if not kind or not path:
            raise ValueError("Auxiliary model requires model1_type and model1_path")
        config = dict(self.ensemble_config.get("model1_config", {}))
        config.update(device=str(self.device), pretrained_model=None)
        self.model1 = ModelRegistry.create_model(kind, config).to(self.device)
        load_model_weights(self.model1, torch.load(path, map_location="cpu", weights_only=False), strict=True)
        self.model1.eval().requires_grad_(False)

    def _resolve_inference_checkpoint(self, checkpoint_path=None):
        """Inference selection never falls back to the training initialization file."""
        if checkpoint_path is not None:
            return checkpoint_path
        explicit_path = self.inference_config.get("checkpoint_path")
        if explicit_path:
            return explicit_path
        weights = self.inference_config.get("weights", "current")
        if weights == "current":
            return None
        if weights == "best":
            if not self._best_checkpoint_path:
                raise ValueError("No best checkpoint saved by this training run; use current or an explicit inference.checkpoint_path")
            if not Path(self._best_checkpoint_path).is_file():
                raise FileNotFoundError(f"Best checkpoint is missing: {self._best_checkpoint_path}")
            return self._best_checkpoint_path
        raise ValueError(f"Unsupported inference.weights: {weights!r}; expected current or best")

    def run_inference(self, checkpoint_path: Optional[str] = None):
        """运行统一推理

        Args:
            checkpoint_path: 显式检查点路径；默认使用当前模型，或 inference 中明确选择的权重
        """
        if getattr(self, "_execution_active", False) and self._stop_at_boundary("before_inference_initialization", inference=True):
            return
        checkpoint_path = self._resolve_inference_checkpoint(checkpoint_path)

        if self.ensemble_enabled and self.model is not None and self.model1 is None:
            self.logger.warning(
                "检测到ensemble已启用但model1未创建。"
                "这通常发生在直接调用run_inference而未经过setup_model的情况。"
                "正在尝试初始化ensemble..."
            )
            self._init_ensemble_model()

        if checkpoint_path:
            try:
                checkpoint = torch.load(io_path(checkpoint_path), map_location="cpu", weights_only=False)
                use_lora = checkpoint.get("use_lora", False)

                if use_lora:
                    from peft import PeftModel
                    is_peft = isinstance(self.model, PeftModel) or hasattr(self.model, "load_adapter")

                    if not is_peft:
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

            self.load_checkpoint(
                checkpoint_path,
                load_weight=True,
                load_optimizer=False,
                load_lr_scheduler=False,
            )

        if getattr(self, "_execution_active", False) and self._stop_at_boundary("after_inference_initialization", inference=True):
            return
        if self.data_manager:
            self.data_manager.set_inference_mode()
            if getattr(self, "_execution_active", False):
                self._execution_loaders.extend(getattr(self.data_manager, name, None)
                                               for name in ("train_loader", "val_loader", "test_loader"))

        self.tracker.start(mode="inference")

        self.logger.info("开始统一推理...")

        output_dir = Path(self.inference_output_dir)
        io_path(output_dir).mkdir(parents=True, exist_ok=True)

        for split in ("train", "val", "test"):
            if not self.inference_datasets.get(split, False):
                continue
            if getattr(self, "_execution_active", False) and self._stop_at_boundary("between_inference_datasets", inference=True):
                return
            self.on_inference_start(split)
            inference_metrics = self._inference_dataset(split, output_dir)
            if getattr(self, "_execution_active", False):
                self._inference_reports[split] = inference_metrics
                if self._stop_at_boundary("inference_sample", inference=True):
                    return
            self.on_inference_end(split, inference_metrics)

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
        if getattr(self, "_execution_active", False):
            self._execution_loaders.append(data_loader)

        dataset_output_dir = output_dir / dataset_name
        io_path(dataset_output_dir).mkdir(parents=True, exist_ok=True)

        inference_results = self.inference_dataset(dataset_name, data_loader, dataset_output_dir)

        if inference_results is not None:
            try:
                inference_metrics = self.compute_inference_metrics(inference_results)
                return inference_metrics
            except Exception as e:
                self.logger.warning(f"计算推理metrics失败: {e}")
                return None

        return None

    def inference_dataset(self, dataset_name, data_loader, output_dir):
        from ..inference.predictor import Predictor
        predictor = Predictor(self.model, self.config, auxiliary_model=self.model1)
        if getattr(self, "_execution_control", None) is not None and getattr(self, "_execution_active", False):
            return predictor.predict_loader(data_loader, output_dir,
                                            stop_requested=lambda: self._poll_stop("inference_sample") is not None)
        return predictor.predict_loader(data_loader, output_dir)


    def set_visualization_mode(self):
        """设置为可视化模式（训练时使用，带数据增强）"""
        if self.data_manager:
            self.data_manager.set_visualization_mode()

    def set_inference_mode(self):
        """设置为推理模式（最终推理时使用，不带数据增强）"""
        if self.data_manager:
            self.data_manager.set_inference_mode()

    def compute_inference_metrics(self, inference_results):
        return inference_results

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
        self.tracker.finish()

    def on_epoch_start(self, epoch: int):
        """Epoch开始回调（子类可重写）

        Args:
            epoch: 当前epoch数
        """
        pass
