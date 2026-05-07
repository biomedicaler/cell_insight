"""
学习率调度器模块
提供各种学习率调度策略
"""

import torch
import torch.optim as optim
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union
import logging
import numpy as np

logger = logging.getLogger(__name__)


class BaseLRScheduler(ABC):
    """学习率调度器基类"""

    def __init__(self, optimizer: torch.optim.Optimizer, config: Dict[str, Any]):
        """初始化学习率调度器

        Args:
            optimizer: 优化器
            config: 调度器配置
        """
        self.optimizer = optimizer
        self.config = config
        self.scheduler = None
        self._create_scheduler()

    @abstractmethod
    def _create_scheduler(self):
        """创建具体的调度器"""
        pass

    def step(
        self, epoch: Optional[int] = None, metrics: Optional[Dict[str, float]] = None
    ):
        """更新学习率

        Args:
            epoch: 当前epoch
            metrics: 当前指标
        """
        if self.scheduler is not None:
            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                if metrics is not None and "loss" in metrics:
                    logger.info(f"ReduceLROnPlateau更新学习率: {metrics['loss']}")
                    self.scheduler.step(metrics["loss"])
                else:
                    logger.warning("ReduceLROnPlateau需要loss指标，但未提供")
            else:
                # 对于大多数调度器，直接调用step()，不传递参数
                # 因为PyTorch的调度器通常期望在每次调用时自动递增内部计数器
                self.scheduler.step()

    def get_lr(self) -> float:
        """获取当前学习率"""
        if self.scheduler is not None:
            if hasattr(self.scheduler, "get_last_lr"):
                return self.scheduler.get_last_lr()[0]
            elif hasattr(self.scheduler, "get_lr"):
                return self.scheduler.get_lr()[0]
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self) -> Dict[str, Any]:
        """获取调度器状态"""
        if self.scheduler is not None:
            return self.scheduler.state_dict()
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """加载调度器状态"""
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state_dict)


class StepLRScheduler(BaseLRScheduler):
    """步长学习率调度器"""

    def _create_scheduler(self):
        """创建步长调度器"""
        step_size = int(self.config.get("step_size", 30))
        gamma = float(self.config.get("gamma", 0.1))

        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=step_size, gamma=gamma
        )
        logger.info(f"创建StepLR调度器: step_size={step_size}, gamma={gamma}")


class MultiStepLRScheduler(BaseLRScheduler):
    """多步长学习率调度器"""

    def _create_scheduler(self):
        """创建多步长调度器"""
        milestones = [int(x) for x in self.config.get("milestones", [30, 60, 90])]
        gamma = float(self.config.get("gamma", 0.1))

        self.scheduler = optim.lr_scheduler.MultiStepLR(
            self.optimizer, milestones=milestones, gamma=gamma
        )
        logger.info(f"创建MultiStepLR调度器: milestones={milestones}, gamma={gamma}")


class ExponentialLRScheduler(BaseLRScheduler):
    """指数学习率调度器"""

    def _create_scheduler(self):
        """创建指数调度器"""
        gamma = float(self.config.get("gamma", 0.95))

        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=gamma)
        logger.info(f"创建ExponentialLR调度器: gamma={gamma}")


class CosineAnnealingLRScheduler(BaseLRScheduler):
    """余弦退火学习率调度器"""

    def _create_scheduler(self):
        """创建余弦退火调度器"""
        T_max = int(self.config.get("T_max", 100))
        eta_min = float(self.config.get("eta_min", 0))

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=T_max, eta_min=eta_min
        )
        logger.info(f"创建CosineAnnealingLR调度器: T_max={T_max}, eta_min={eta_min}")


class ReduceLROnPlateauScheduler(BaseLRScheduler):
    """基于指标的学习率调度器"""

    def _create_scheduler(self):
        """创建ReduceLROnPlateau调度器"""
        mode = self.config.get("mode", "min")
        factor = float(self.config.get("factor", 0.1))
        patience = int(self.config.get("patience", 10))
        threshold = float(self.config.get("threshold", 1e-4))
        min_lr = float(self.config.get("min_lr", 0))

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            threshold=threshold,
            min_lr=min_lr,
        )
        logger.info(
            f"创建ReduceLROnPlateau调度器: mode={mode}, factor={factor}, patience={patience}"
        )


class CosineAnnealingWarmRestartsScheduler(BaseLRScheduler):
    """余弦退火重启学习率调度器"""

    def _create_scheduler(self):
        """创建余弦退火重启调度器"""
        T_0 = int(self.config.get("T_0", 10))
        T_mult = int(self.config.get("T_mult", 1))
        eta_min = float(self.config.get("eta_min", 0))

        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min
        )
        logger.info(
            f"创建CosineAnnealingWarmRestarts调度器: T_0={T_0}, T_mult={T_mult}"
        )


class LinearWithWarmupScheduler(BaseLRScheduler):

    def __init__(self, optimizer: torch.optim.Optimizer, config: Dict[str, Any]):
        self.optimizer = optimizer
        self.config = config
        self.scheduler = None 
        
        self.warmup_epochs = int(self.config.get("warmup_epochs", 10))
        self.max_epochs = int(self.config.get("max_epochs", 100))
        self.target_lr = float(self.config.get("target_lr", 0.001))
        self.min_lr = float(self.config.get("min_lr", 0.0))
        
        self.warmup_start_lr = self.min_lr
        
        self.optimizer_initial_lr = self.optimizer.param_groups[0]["lr"]
        
        self.current_epoch = -1  
        
        self.decay_epochs = max(1, self.max_epochs - self.warmup_epochs)
        
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.warmup_start_lr

    def _create_scheduler(self):
        pass

    def step(
        self, epoch: Optional[int] = None, metrics: Optional[Dict[str, float]] = None
    ):
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1
        
        next_epoch = self.current_epoch + 1
        
        if self.warmup_epochs > 0 and next_epoch <= self.warmup_epochs:
            lr = self.warmup_start_lr + (self.target_lr - self.warmup_start_lr) * (
                next_epoch / self.warmup_epochs
            )
        elif next_epoch <= self.max_epochs:
            if self.decay_epochs > 0:
                decay_progress = (next_epoch - self.warmup_epochs) / self.decay_epochs
                lr = self.target_lr - (self.target_lr - self.min_lr) * decay_progress
            else:
                lr = self.target_lr
        else:
            lr = self.min_lr
        
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "current_epoch": self.current_epoch,
            "warmup_epochs": self.warmup_epochs,
            "max_epochs": self.max_epochs,
            "target_lr": self.target_lr,
            "min_lr": self.min_lr,
            "warmup_start_lr": self.warmup_start_lr,
            "optimizer_initial_lr": self.optimizer_initial_lr,
            "decay_epochs": self.decay_epochs,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.current_epoch = state_dict.get("current_epoch", -1)
        self.warmup_epochs = state_dict.get("warmup_epochs", self.warmup_epochs)
        self.max_epochs = state_dict.get("max_epochs", self.max_epochs)
        self.target_lr = state_dict.get("target_lr", self.target_lr)
        self.min_lr = state_dict.get("min_lr", self.min_lr)
        self.warmup_start_lr = state_dict.get("warmup_start_lr", self.min_lr)
        self.optimizer_initial_lr = state_dict.get("optimizer_initial_lr", self.optimizer_initial_lr)
        self.decay_epochs = state_dict.get("decay_epochs", max(1, self.max_epochs - self.warmup_epochs))


class LinearWarmupCosineDecayScheduler(BaseLRScheduler):
    """线性Warmup + 余弦衰减学习率调度器
    
    策略说明：
    1. Warmup阶段：前warmup_epochs个epoch，学习率从warmup_start_lr线性增长到target_lr
    2. Cosine Decay阶段：后续epoch，学习率从target_lr按余弦函数衰减到min_lr
    
    配置参数：
        warmup_epochs: Warmup阶段的epoch数（默认10）
        max_epochs: 总训练epoch数（默认100）
        target_lr: Warmup后的目标学习率，如果未指定则使用optimizer的初始学习率
        min_lr: 余弦衰减的最小学习率（默认0.0）
        warmup_start_lr: Warmup起始学习率（默认0.0）
    """

    def __init__(self, optimizer: torch.optim.Optimizer, config: Dict[str, Any]):
        self.optimizer = optimizer
        self.config = config
        self.scheduler = None
        
        # 获取配置参数
        self.warmup_epochs = int(self.config.get("warmup_epochs", 10))
        self.max_epochs = int(self.config.get("max_epochs", 100))
        self.min_lr = float(self.config.get("min_lr", 0.0))
        self.warmup_start_lr = float(self.config.get("warmup_start_lr", 0.0))
        
        # target_lr：如果配置中指定则使用，否则使用optimizer的初始学习率
        if "target_lr" in self.config:
            self.target_lr = float(self.config.get("target_lr"))
        else:
            self.target_lr = float(self.optimizer.param_groups[0]["lr"])
        
        self.current_epoch = -1
        self.decay_epochs = max(1, self.max_epochs - self.warmup_epochs)
        
        # 初始化学习率为warmup起始学习率
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.warmup_start_lr
        
        logger.info(
            f"创建LinearWarmupCosineDecay调度器: "
            f"warmup_epochs={self.warmup_epochs}, max_epochs={self.max_epochs}, "
            f"target_lr={self.target_lr}, min_lr={self.min_lr}, "
            f"warmup_start_lr={self.warmup_start_lr}"
        )
    
    def _create_scheduler(self):
        """LinearWarmupCosineDecay调度器不需要PyTorch内置调度器"""
        pass
    
    def step(
        self, epoch: Optional[int] = None, metrics: Optional[Dict[str, float]] = None
    ):
        """更新学习率"""
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1
        
        next_epoch = self.current_epoch + 1
        
        if self.warmup_epochs > 0 and next_epoch <= self.warmup_epochs:
            # Warmup阶段：线性增长
            lr = self.warmup_start_lr + (self.target_lr - self.warmup_start_lr) * (
                next_epoch / self.warmup_epochs
            )
        elif next_epoch <= self.max_epochs:
            # Cosine Decay阶段：余弦衰减
            if self.decay_epochs > 0:
                # 计算在decay阶段中的进度 [0, 1]
                decay_progress = (next_epoch - self.warmup_epochs) / self.decay_epochs
                # 余弦衰减公式：min_lr + (target_lr - min_lr) * (1 + cos(π * progress)) / 2
                lr = self.min_lr + (self.target_lr - self.min_lr) * (
                    0.5 * (1 + np.cos(np.pi * decay_progress))
                )
            else:
                lr = self.target_lr
        else:
            # 超过max_epochs，保持min_lr
            lr = self.min_lr
        
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = float(lr)
    
    def get_lr(self) -> float:
        """获取当前学习率"""
        return self.optimizer.param_groups[0]["lr"]
    
    def state_dict(self) -> Dict[str, Any]:
        """获取调度器状态"""
        return {
            "current_epoch": self.current_epoch,
            "warmup_epochs": self.warmup_epochs,
            "max_epochs": self.max_epochs,
            "target_lr": self.target_lr,
            "min_lr": self.min_lr,
            "warmup_start_lr": self.warmup_start_lr,
            "decay_epochs": self.decay_epochs,
        }
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        """加载调度器状态"""
        self.current_epoch = state_dict.get("current_epoch", -1)
        self.warmup_epochs = state_dict.get("warmup_epochs", self.warmup_epochs)
        self.max_epochs = state_dict.get("max_epochs", self.max_epochs)
        self.target_lr = state_dict.get("target_lr", self.target_lr)
        self.min_lr = state_dict.get("min_lr", self.min_lr)
        self.warmup_start_lr = state_dict.get("warmup_start_lr", self.warmup_start_lr)
        self.decay_epochs = state_dict.get("decay_epochs", max(1, self.max_epochs - self.warmup_epochs))


class CellposeLRScheduler(BaseLRScheduler):
    """Cellpose-SAM 风格学习率调度：Warmup + 平台期 + 按总 epoch 自适应的衰减阶段

    策略说明：
    1. 基础阶段（所有模式）：前 ``warmup_epochs`` 个 epoch，线性 warmup 从 0 增长到 ``learning_rate``。
       若 ``warmup_epochs == 1``，该 epoch 直接使用目标学习率（单步封顶，避免整段为 0）。
    2. 中间阶段：学习率保持为 ``learning_rate``（乘以衰减因子中的平台倍率 1）。
    3. 衰减阶段（由 ``max_epochs`` 决定模式）：
       - 全量预训练（``max_epochs > 500``，官方量级约 2000）：断崖阶梯衰减。
         倒数第 100 个 epoch 起 ×0.1；倒数第 50 个 epoch 起再 ×0.1（相对峰值为 1/100）。
       - 中等训练（``300 < max_epochs <= 500``，官方量级约 500）：最后 100 个 epoch 内，
         每连续 10 个 epoch 学习率减半（×0.5），共 10 档。
       - 短训 / 微调（``max_epochs <= 300``，官方量级约 100）：最后 50 个 epoch 内，
         每连续 10 个 epoch 学习率减半，共 5 档。
    当 ``N < 衰减段长度`` 时，衰减起点为 ``max(0, N - L)``，与 warmup 无交叠时段仍先走 warmup。
    """

    def __init__(self, optimizer: torch.optim.Optimizer, config: Dict[str, Any]):
        self.optimizer = optimizer
        self.config = config
        self.scheduler = None

        self.learning_rate = float(self.optimizer.param_groups[0]["lr"])
        self.warmup_epochs = int(self.config.get("warmup_epochs", 10))
        self.max_epochs = int(self.config.get("max_epochs", 150))

        self.current_epoch = -1
        self.lr_schedule = self._build_schedule()

        mode = self._schedule_mode_name()
        logger.info(
            f"创建CellposeLRScheduler: lr={self.learning_rate}, "
            f"warmup_epochs={self.warmup_epochs}, max_epochs={self.max_epochs}, 模式={mode}"
        )
        logger.info(f"学习率调度表长度: {len(self.lr_schedule)}")

    def _schedule_mode_name(self) -> str:
        n = self.max_epochs
        if n > 500:
            return "预训练(断崖 ×0.1 / ×0.1)"
        if n > 300:
            return "中等(末100epoch每10epoch减半)"
        return "短训/微调(末50epoch每10epoch减半)"

    def _decay_multiplier(self, epoch_idx: int, n_epochs: int) -> float:
        """Warmup 之后的乘性因子（相对 ``learning_rate``）。"""
        e = epoch_idx
        n = n_epochs
        if n > 500:
            if e < n - 500:
                return 1.0
            if e < n - 100:
                return 0.1
            return 0.01
        if n > 300:
            start = max(0, n - 100)
            if e < start:
                return 1.0
            off = e - start
            return float(0.5 ** (off // 10))
        start = max(0, n - 50)
        if e < start:
            return 1.0
        off = e - start
        return float(0.5 ** (off // 10))

    def _build_schedule(self):
        """逐 epoch 构建学习率序列（下标与训练循环中的 epoch 一致，从 0 开始）。"""
        lr0 = self.learning_rate
        n = max(1, self.max_epochs)
        w = max(0, self.warmup_epochs)
        sched: list = []

        if w <= 0:
            warmup_curve = None
        elif w == 1:
            warmup_curve = np.array([lr0], dtype=float)
        else:
            warmup_curve = np.linspace(0.0, lr0, w, dtype=float)

        for e in range(n):
            if warmup_curve is not None and e < w:
                lr = float(warmup_curve[e])
            else:
                lr = lr0 * self._decay_multiplier(e, n)
            sched.append(lr)

        return sched
    
    def _create_scheduler(self):
        """Cellpose调度器不需要PyTorch内置调度器"""
        pass
    
    def step(
        self, epoch: Optional[int] = None, metrics: Optional[Dict[str, float]] = None
    ):
        """更新学习率"""
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1
        
        if self.current_epoch < len(self.lr_schedule):
            lr = self.lr_schedule[self.current_epoch]
        else:
            # 如果超过预设epoch数，使用最后一个学习率
            lr = self.lr_schedule[-1]
        
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = float(lr)
    
    def get_lr(self) -> float:
        """获取当前学习率"""
        return self.optimizer.param_groups[0]["lr"]
    
    def state_dict(self) -> Dict[str, Any]:
        """获取调度器状态"""
        return {
            "current_epoch": self.current_epoch,
            "learning_rate": self.learning_rate,
            "warmup_epochs": self.warmup_epochs,
            "max_epochs": self.max_epochs,
            "lr_schedule": self.lr_schedule,
        }
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        """加载调度器状态"""
        self.current_epoch = state_dict.get("current_epoch", -1)
        self.learning_rate = state_dict.get("learning_rate", self.learning_rate)
        self.warmup_epochs = state_dict.get("warmup_epochs", self.warmup_epochs)
        self.max_epochs = state_dict.get("max_epochs", self.max_epochs)
        self.lr_schedule = state_dict.get("lr_schedule", self.lr_schedule)


class DifferentialWarmupCosineScheduler(BaseLRScheduler):
    """支持差分学习率的 Linear Warmup + Cosine Decay 调度器

    与其他调度器的区别：不会把所有 param_group 设成同一个绝对 lr，
    而是记录每个 param_group 的初始 lr 作为 base_lr，通过统一的
    multiplier 曲线缩放，从而始终保持 encoder/decoder 之间的 lr 比例。

    multiplier 曲线：
      - warmup 阶段 [0, warmup_epochs): 从 warmup_start_factor 线性增长到 1.0
      - cosine decay 阶段 [warmup_epochs, max_epochs):
            min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + cos(π * progress))

    配置参数：
        warmup_epochs:       warmup 轮数 (默认 10)
        max_epochs:          总训练轮数 (默认 500)
        min_lr_ratio:        衰减到 base_lr 的最低比例 (默认 0.05, 即 5%)
        warmup_start_factor: warmup 起始倍率 (默认 0.0, 即从 0 开始)
    """

    def __init__(self, optimizer: torch.optim.Optimizer, config: Dict[str, Any]):
        self.optimizer = optimizer
        self.config = config
        self.scheduler = None

        self.warmup_epochs = int(config.get("warmup_epochs", 10))
        self.max_epochs = int(config.get("max_epochs", 500))
        self.min_lr_ratio = float(config.get("min_lr_ratio", 0.05))
        self.warmup_start_factor = float(config.get("warmup_start_factor", 0.0))

        self.base_lrs = [pg["lr"] for pg in self.optimizer.param_groups]
        self.current_epoch = -1

        for i, pg in enumerate(self.optimizer.param_groups):
            pg["lr"] = self.base_lrs[i] * self.warmup_start_factor

        group_info = ", ".join(
            f"group{i}={lr:.2e}" for i, lr in enumerate(self.base_lrs)
        )
        logger.info(
            f"创建DifferentialWarmupCosineScheduler: "
            f"base_lrs=[{group_info}], warmup={self.warmup_epochs}, "
            f"max_epochs={self.max_epochs}, min_lr_ratio={self.min_lr_ratio}"
        )

    def _create_scheduler(self):
        pass

    def _get_multiplier(self, epoch: int) -> float:
        """计算当前 epoch 的学习率倍率 (相对 base_lr)"""
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            alpha = (epoch + 1) / self.warmup_epochs
            return self.warmup_start_factor + (1.0 - self.warmup_start_factor) * alpha

        decay_epochs = max(1, self.max_epochs - self.warmup_epochs)
        progress = min((epoch - self.warmup_epochs) / decay_epochs, 1.0)
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * 0.5 * (
            1.0 + np.cos(np.pi * progress)
        )

    def step(
        self, epoch: Optional[int] = None, metrics: Optional[Dict[str, float]] = None
    ):
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1

        mult = self._get_multiplier(self.current_epoch)
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = float(base_lr * mult)

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def get_all_lrs(self) -> list:
        """返回所有 param_group 的当前学习率"""
        return [pg["lr"] for pg in self.optimizer.param_groups]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "current_epoch": self.current_epoch,
            "base_lrs": self.base_lrs,
            "warmup_epochs": self.warmup_epochs,
            "max_epochs": self.max_epochs,
            "min_lr_ratio": self.min_lr_ratio,
            "warmup_start_factor": self.warmup_start_factor,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.current_epoch = state_dict.get("current_epoch", -1)
        self.base_lrs = state_dict.get("base_lrs", self.base_lrs)
        self.warmup_epochs = state_dict.get("warmup_epochs", self.warmup_epochs)
        self.max_epochs = state_dict.get("max_epochs", self.max_epochs)
        self.min_lr_ratio = state_dict.get("min_lr_ratio", self.min_lr_ratio)
        self.warmup_start_factor = state_dict.get(
            "warmup_start_factor", self.warmup_start_factor
        )


class LRSchedulerFactory:
    """学习率调度器工厂"""

    _schedulers = {
        "step": StepLRScheduler,
        "multistep": MultiStepLRScheduler,
        "exponential": ExponentialLRScheduler,
        "cosine": CosineAnnealingLRScheduler,
        "plateau": ReduceLROnPlateauScheduler,
        "cosine_warm_restarts": CosineAnnealingWarmRestartsScheduler,
        "linear_with_warmup": LinearWithWarmupScheduler,
        "linear_warmup_cosine_decay": LinearWarmupCosineDecayScheduler,
        "cellpose": CellposeLRScheduler,
        "diff_warmup_cosine": DifferentialWarmupCosineScheduler,
    }

    @classmethod
    def create_scheduler(
        cls,
        scheduler_type: str,
        optimizer: torch.optim.Optimizer,
        config: Dict[str, Any],
    ) -> BaseLRScheduler:
        """创建学习率调度器

        Args:
            scheduler_type: 调度器类型
            optimizer: 优化器
            config: 配置

        Returns:
            BaseLRScheduler: 学习率调度器实例
        """
        if scheduler_type not in cls._schedulers:
            available_types = ", ".join(cls._schedulers.keys())
            raise ValueError(
                f"不支持的学习率调度器类型: {scheduler_type}. 可用类型: {available_types}"
            )

        scheduler_class = cls._schedulers[scheduler_type]
        return scheduler_class(optimizer, config)

    @classmethod
    def list_schedulers(cls):
        """列出所有可用的调度器类型"""
        return list(cls._schedulers.keys())

    @classmethod
    def register_scheduler(cls, name: str, scheduler_class):
        """注册新的调度器类型"""
        cls._schedulers[name] = scheduler_class


def create_lr_scheduler(
    scheduler_type: str, optimizer: torch.optim.Optimizer, config: Dict[str, Any]
) -> BaseLRScheduler:
    """创建学习率调度器的便捷函数"""
    return LRSchedulerFactory.create_scheduler(scheduler_type, optimizer, config)
