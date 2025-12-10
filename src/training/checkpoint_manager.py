"""
检查点管理器
处理模型和训练状态的保存与加载
"""

import os
import torch
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, Union
import logging

logger = logging.getLogger(__name__)


class CheckpointManager:
    """检查点管理器"""

    def __init__(self, config: Dict[str, Any]):
        """初始化检查点管理器

        Args:
            config: 检查点配置
        """
        self.config = config
        self.save_dir = Path(config.get("save_dir", "./checkpoints"))
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # 保存配置
        self.save_every_n_epochs = config.get("save_every_n_epochs", 10)
        self.save_last_epoch = config.get("save_last_epoch", True)
        self.max_checkpoints = config.get("max_checkpoints", 5)  # 最多保存多少个检查点
        self.save_best = config.get("save_best", True)
        self.monitor_metric = config.get("monitor_metric") or config.get("monitor", "loss")
        self.monitor_mode = config.get("monitor_mode", "min")  # 'min' or 'max'

        # 内部状态
        self.best_metric = float("inf") if self.monitor_mode == "min" else float("-inf")
        self.checkpoint_history = []

        logger.info(f"检查点管理器初始化: 保存目录={self.save_dir}")
        logger.info(
            f"每{self.save_every_n_epochs}个epoch保存一次, 保存最后epoch={self.save_last_epoch}"
        )

    def should_save(self, epoch: int, is_last_epoch: bool = False) -> bool:
        """判断是否应该保存检查点

        Args:
            epoch: 当前epoch
            is_last_epoch: 是否为最后一个epoch

        Returns:
            bool: 是否应该保存
        """
        if is_last_epoch and self.save_last_epoch:
            return True

        if epoch % self.save_every_n_epochs == 0:
            return True

        return False

    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: Optional[Any],
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        """保存检查点

        Args:
            model: 模型
            optimizer: 优化器
            lr_scheduler: 学习率调度器
            epoch: 当前epoch
            metrics: 当前指标
            is_best: 是否为最佳模型
            additional_info: 额外信息

        Returns:
            str: 保存的文件路径
        """
        # 准备检查点数据
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }

        # 添加学习率调度器状态
        if lr_scheduler is not None:
            checkpoint["lr_scheduler_state_dict"] = lr_scheduler.state_dict()

        # 添加额外信息
        if additional_info is not None:
            checkpoint["additional_info"] = additional_info

        # 确定文件名
        if is_best:
            filename = "best_model.pth"
        else:
            filename = f"checkpoint_epoch_{epoch:04d}.pth"

        filepath = self.save_dir / filename

        # 保存检查点
        torch.save(checkpoint, filepath)
        logger.info(f"检查点已保存: {filepath}")

        # 更新历史记录
        self.checkpoint_history.append(
            {
                "epoch": epoch,
                "filepath": str(filepath),
                "metrics": metrics,
                "is_best": is_best,
            }
        )

        # 清理旧检查点
        self._cleanup_old_checkpoints()

        return str(filepath)

    def load_checkpoint(
        self,
        filepath: Union[str, Path],
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scheduler: Optional[Any] = None,
        load_model: bool = True,
    ) -> Dict[str, Any]:
        """加载检查点

        Args:
            filepath: 检查点文件路径
            model: 模型
            optimizer: 优化器（可选）
            lr_scheduler: 学习率调度器（可选）
            load_model: 是否加载模型权重（默认 True）。如果为 False，只加载优化器和lr_scheduler状态

        Returns:
            Dict[str, Any]: 检查点数据
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"检查点文件不存在: {filepath}")

        checkpoint = torch.load(filepath, map_location="cpu")

        # 加载模型状态
        if load_model:
            model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(f"模型权重已从检查点加载: {filepath}")
        else:
            logger.info(f"跳过模型权重加载（保留预训练权重）: {filepath}")

        # 加载优化器状态
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            logger.info("优化器状态已从检查点加载")

        # 加载学习率调度器状态
        if lr_scheduler is not None and "lr_scheduler_state_dict" in checkpoint:
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])
            logger.info("学习率调度器状态已从检查点加载")

        logger.info(f"检查点已加载: {filepath}, epoch={checkpoint.get('epoch', 'Unknown')}")

        return checkpoint

    def find_best_checkpoint(self) -> Optional[str]:
        """查找最佳检查点

        Returns:
            Optional[str]: 最佳检查点文件路径
        """
        best_file = self.save_dir / "best_model.pth"
        if best_file.exists():
            return str(best_file)
        return None

    def find_latest_checkpoint(self) -> Optional[str]:
        """查找最新的检查点

        Returns:
            Optional[str]: 最新检查点文件路径
        """
        checkpoint_files = list(self.save_dir.glob("checkpoint_epoch_*.pth"))
        if not checkpoint_files:
            return None

        # 按epoch排序
        checkpoint_files.sort(key=lambda x: int(x.stem.split("_")[-1]))
        return str(checkpoint_files[-1])

    def update_best_metric(self, metrics: Dict[str, float]) -> bool:
        """更新最佳指标

        Args:
            metrics: 当前指标

        Returns:
            bool: 是否为新的最佳指标
        """
        if self.monitor_metric not in metrics:
            logger.warning(f"监控指标 '{self.monitor_metric}' 不在当前指标中")
            return False

        current_metric = metrics[self.monitor_metric]

        if self.monitor_mode == "min":
            is_better = current_metric < self.best_metric
        else:  # max
            is_better = current_metric > self.best_metric

        if is_better:
            self.best_metric = current_metric
            logger.info(f"新的最佳{self.monitor_metric}: {current_metric:.6f}")
            return True

        return False

    def _cleanup_old_checkpoints(self):
        """清理旧检查点"""
        if self.max_checkpoints <= 0:
            return

        # 获取所有检查点文件（除了best_model.pth）
        checkpoint_files = list(self.save_dir.glob("checkpoint_epoch_*.pth"))
        if len(checkpoint_files) <= self.max_checkpoints:
            return

        # 按epoch排序
        checkpoint_files.sort(key=lambda x: int(x.stem.split("_")[-1]))

        # 删除多余的检查点
        files_to_delete = checkpoint_files[: -self.max_checkpoints]
        for file_path in files_to_delete:
            file_path.unlink()
            logger.info(f"删除旧检查点: {file_path}")

    def get_checkpoint_info(self) -> Dict[str, Any]:
        """获取检查点信息

        Returns:
            Dict[str, Any]: 检查点信息
        """
        return {
            "save_dir": str(self.save_dir),
            "save_every_n_epochs": self.save_every_n_epochs,
            "save_last_epoch": self.save_last_epoch,
            "max_checkpoints": self.max_checkpoints,
            "best_metric": self.best_metric,
            "monitor_metric": self.monitor_metric,
            "monitor_mode": self.monitor_mode,
            "checkpoint_count": len(self.checkpoint_history),
        }
