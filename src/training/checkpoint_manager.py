"""
检查点管理器
处理模型和训练状态的保存与加载
"""

import os
import torch
import pickle
import shutil
from uuid import uuid4
from .weight_loading import load_model_weights
from .checkpoint_bundle import commit_manifest, resolve_checkpoint, file_info, safe_path, verify_bundle, read_manifest
from ..utils.atomic_files import atomic_write, atomic_bytes
from ..utils.local_paths import io_path, plain_path
from pathlib import Path
from typing import Dict, Any, Optional, Union
import logging

logger = logging.getLogger(__name__)

from .lora_utils import is_peft_model


class CheckpointManager:
    """检查点管理器"""

    def __init__(self, config: Dict[str, Any], create_directory: bool = True):
        """初始化检查点管理器

        Args:
            config: 检查点配置
        """
        self.config = config
        self.save_dir = Path(config["save_dir"] if config.get("save_dir") is not None else "./checkpoints")
        if create_directory:
            io_path(self.save_dir).mkdir(parents=True, exist_ok=True)

        # 保存配置
        # 支持 save_frequency 和 save_every_n_epochs 两种参数名
        self.save_every_n_epochs = config.get("save_frequency", 10)
        self.save_last_epoch = config.get("save_last_epoch", True)
        self.max_checkpoints = config.get("max_checkpoints", 5)  # 最多保存多少个检查点
        self.save_best = config.get("save_best", True)
        self.monitor_metric = config.get("monitor", "loss")
        if self.monitor_metric.startswith("val_"):
            self.monitor_metric = self.monitor_metric[4:]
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
        # 检查是否为PeftModel
        is_peft = is_peft_model(model)
        
        # 确定文件名和LoRA目录名
        if is_best:
            filename = "best_model.pth"
        else:
            filename = f"checkpoint_epoch_{epoch:04d}.pth"

        filepath = self.save_dir / filename
        version = uuid4().hex
        versions = io_path(self.save_dir / "checkpoint_versions")
        versions.mkdir(exist_ok=True)
        pending = io_path(versions / (".pending-" + version))
        pending.mkdir()
        committed = io_path(versions / version)
        lora_dir = pending / "adapter"

        # 准备检查点数据
        checkpoint = {
            "epoch": epoch,
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "config": self.config,
            "use_lora": is_peft,  # 标记是否使用LoRA
            "commit_version": version,
        }

        # 如果使用LoRA，使用peft的保存方式
        if is_peft:
            # 保存LoRA权重
            model.save_pretrained(str(lora_dir))
            checkpoint["lora_dir"] = "adapter"
            # Preserve the actual base (including randomly initialized/fine-
            # tuned parameters), not a mutable external pretrained pathname.
            atomic_write(pending / "base_state.pth", lambda stream: torch.save(model.state_dict(), stream))
            checkpoint["base_state"] = "base_state.pth"
        else:
            # 标准保存方式
            checkpoint["model_state_dict"] = model.state_dict()

        # 添加学习率调度器状态
        if lr_scheduler is not None:
            checkpoint["lr_scheduler_state_dict"] = lr_scheduler.state_dict()

        # 添加额外信息
        if additional_info is not None:
            checkpoint["additional_info"] = dict(additional_info)
            training_state = additional_info.get("training_state")
            if training_state is not None:
                training_state = dict(training_state)
                best_path = training_state.get("best_checkpoint_path")
                if is_best:
                    # Set the first best snapshot's own reference before the
                    # pipeline receives the return value of this save.
                    training_state["best_checkpoint_path"] = filepath.name
                elif best_path:
                    source = io_path(Path(best_path).resolve())
                    best_data = torch.load(source, map_location="cpu", weights_only=False)
                    source = resolve_checkpoint(source, best_data)
                    if best_data.get("commit_version"):
                        # A best bundle points only to itself, not an ever-
                        # growing chain of earlier periodic checkpoints.
                        if best_data.get("additional_info", {}).get("training_state", {}).get("best_checkpoint_path") not in (None, source.name):
                            raise ValueError("Best reference must identify a best snapshot")
                        best_manifest, best_raw = read_manifest(source.parent / "manifest.json")
                        (pending / "best").mkdir()
                        for item in best_manifest["files"]:
                            destination = safe_path(pending / "best", item["path"])
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            def copy_member(stream, item=item):
                                info = file_info(safe_path(source.parent, item["path"]), copy_to=stream)
                                if info != {key: item[key] for key in ("size_bytes", "sha256")}:
                                    raise ValueError("Best snapshot changed during copy")
                            atomic_write(destination, copy_member)
                        atomic_bytes(pending / "best" / "manifest.json", best_raw)
                        verify_bundle(pending / "best" / "manifest.json")
                        verify_bundle(source.parent / "manifest.json")
                    else:
                        if best_data.get("use_lora"):
                            raise ValueError("Legacy LoRA best must be converted to a complete bundle")
                        (pending / "best").mkdir()
                        before_copy = file_info(source)
                        shutil.copyfile(source, pending / "best" / source.name)
                        if file_info(pending / "best" / source.name) != before_copy or file_info(source) != before_copy:
                            raise ValueError("Legacy best changed during copy")
                    training_state["best_checkpoint_path"] = "best/" + source.name
                checkpoint["additional_info"]["training_state"] = training_state

        # 保存检查点
        atomic_write(pending / filename, lambda stream: torch.save(checkpoint, stream))
        manifest = commit_manifest(pending, version=version, entrypoint=filename, use_lora=is_peft,
                                   runtime_compatibility="UNVERIFIED" if is_peft else "NOT_CHECKED")
        # Flush adapter/copy files too; directory rename is the visibility gate.
        for member in manifest["files"]:
            with safe_path(pending, member["path"]).open("r+b") as stream:
                os.fsync(stream.fileno())
        pending.rename(committed)
        atomic_write(filepath, lambda stream: file_info(committed / filename, copy_to=stream))
        self.last_commit = {"manifest_path": str(plain_path(committed / "manifest.json")),
                            "manifest": manifest, **file_info(committed / "manifest.json")}
        logger.info(f"检查点已保存: {filepath}")

        # 更新历史记录
        self.checkpoint_history.append(
            {
                "epoch": epoch,
                "filepath": str(filepath),
                "metrics": metrics,
                "is_best": is_best,
                "use_lora": is_peft,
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
        load_weight: bool = True,
        expected_config: Optional[Dict[str, Any]] = None,
        restore_scheduler: bool = False,
    ) -> Dict[str, Any]:
        """加载检查点

        Args:
            filepath: 检查点文件路径
            model: 模型
            optimizer: 优化器（可选，传入 None 则不加载优化器状态）
            lr_scheduler: 学习率调度器（可选，传入 None 则不加载调度器状态）
            load_weight: 是否加载模型权重（默认 True）。与 optimizer / lr_scheduler 相互独立

        Returns:
            Dict[str, Any]: 检查点数据
        """
        filepath = io_path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"检查点文件不存在: {filepath}")

        checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
        filepath = resolve_checkpoint(filepath, checkpoint)
        if expected_config is not None:
            from ..utils.config import validate_resume_config
            validate_resume_config(expected_config, checkpoint.get("additional_info", {}).get("config", {}),
                                   optimizer is not None, restore_scheduler)
            if restore_scheduler and checkpoint.get("lr_scheduler_state_dict") is not None and lr_scheduler is None:
                raise ValueError("Checkpoint has a scheduler; enable the matching scheduler for full resume")

        # 检查是否使用LoRA
        use_lora = checkpoint.get("use_lora", False)
        lora_dir = checkpoint.get("lora_dir", None)

        # 加载模型状态
        if load_weight:
            if use_lora and lora_dir:
                if checkpoint.get("base_state"):
                    load_model_weights(model, torch.load(safe_path(filepath.parent, checkpoint["base_state"]),
                                       map_location="cpu", weights_only=True), strict=True)
                # 使用peft方式加载LoRA权重
                try:
                    lora_path = safe_path(filepath.parent, lora_dir)
                    if lora_path.exists():
                        # 检查模型是否为PeftModel
                        if is_peft_model(model):
                            # 模型已经是PeftModel，直接加载adapter
                            model.load_adapter(str(lora_path), adapter_name="default")
                            logger.info(f"LoRA权重已从检查点加载: {lora_path}")
                        elif hasattr(model, "load_adapter"):
                            # 模型有load_adapter方法但不是PeftModel实例（可能是包装的模型）
                            model.load_adapter(str(lora_path), adapter_name="default")
                            logger.info(f"LoRA权重已从检查点加载: {lora_path}")
                        else:
                            # 模型不是PeftModel，这种情况不应该发生
                            # 因为如果启用了LoRA，模型应该在setup_model时就已经是PeftModel了
                            error_msg = (
                                f"检查点标记为使用LoRA，但当前模型不是PeftModel。"
                                f"请确保在配置中启用了LoRA（training.lora.enabled=true）。"
                            )
                            # LoRA checkpoint没有model_state_dict，无法回退
                            if "model_state_dict" not in checkpoint:
                                logger.error(error_msg)
                                raise RuntimeError(
                                    f"{error_msg}\n"
                                    f"LoRA checkpoint无法使用标准方式加载（缺少model_state_dict）。"
                                    f"请确保在setup_model时已应用LoRA配置。"
                                )
                            else:
                                logger.warning(f"{error_msg}尝试使用标准方式加载...")
                                load_model_weights(model, checkpoint, strict=False)
                                logger.info(f"模型权重已从检查点加载（标准方式）: {filepath}")
                    else:
                        error_msg = f"LoRA目录不存在: {lora_path}"
                        logger.error(error_msg)
                        # LoRA checkpoint没有model_state_dict，无法回退
                        if "model_state_dict" not in checkpoint:
                            raise FileNotFoundError(
                                f"{error_msg}\n"
                                f"LoRA checkpoint无法使用标准方式加载（缺少model_state_dict）。"
                                f"请检查LoRA目录是否存在，或checkpoint文件是否完整。"
                            )
                        else:
                            logger.warning(f"{error_msg}，尝试使用标准方式加载")
                            load_model_weights(model, checkpoint, strict=False)
                            logger.info(f"模型权重已从检查点加载（标准方式）: {filepath}")
                except Exception as e:
                    # 如果异常是RuntimeError或FileNotFoundError（我们刚抛出的），直接抛出
                    if isinstance(e, (RuntimeError, FileNotFoundError)):
                        raise
                    # 其他异常，尝试回退
                    error_msg = f"加载LoRA权重失败: {e}"
                    logger.error(error_msg)
                    if "model_state_dict" not in checkpoint:
                        raise RuntimeError(
                            f"{error_msg}\n"
                            f"LoRA checkpoint无法使用标准方式加载（缺少model_state_dict）。"
                            f"请检查LoRA配置是否正确，或checkpoint文件是否完整。"
                        ) from e
                    else:
                        logger.warning(f"{error_msg}，尝试使用标准方式加载")
                        load_model_weights(model, checkpoint, strict=False)
                        logger.info(f"模型权重已从检查点加载（标准方式）: {filepath}")
            else:
                # 标准加载方式
                if "model_state_dict" in checkpoint:
                    load_model_weights(model, checkpoint, strict=True)
                    logger.info(f"模型权重已从检查点加载: {filepath}")
                else:
                    load_model_weights(model, checkpoint, strict=True)
        else:
            logger.info(f"跳过模型权重加载（保留预训练权重）: {filepath}")

        if optimizer is not None and "optimizer_state_dict" not in checkpoint:
            raise ValueError("Resume requested optimizer state, but checkpoint does not contain it")
        if lr_scheduler is not None and "lr_scheduler_state_dict" not in checkpoint:
            raise ValueError("Resume requested scheduler state, but checkpoint does not contain it")

        # 加载优化器状态
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            logger.info("优化器状态已从检查点加载")

        # 加载学习率调度器状态
        if lr_scheduler is not None and "lr_scheduler_state_dict" in checkpoint:
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])
            logger.info("学习率调度器状态已从检查点加载")

        logger.info(f"检查点已加载: {filepath}, epoch={checkpoint.get('epoch', 'Unknown')}")

        if checkpoint.get("commit_version"):
            state = checkpoint.get("additional_info", {}).get("training_state", {})
            if state.get("best_checkpoint_path"):
                state["best_checkpoint_path"] = str(safe_path(filepath.parent, state["best_checkpoint_path"]))
        return checkpoint

    def find_best_checkpoint(self) -> Optional[str]:
        """查找最佳检查点

        Returns:
            Optional[str]: 最佳检查点文件路径
        """
        best_file = io_path(self.save_dir / "best_model.pth")
        if best_file.exists():
            return str(plain_path(best_file))
        return None

    def find_latest_checkpoint(self) -> Optional[str]:
        """查找最新的检查点

        Returns:
            Optional[str]: 最新检查点文件路径
        """
        checkpoint_files = list(io_path(self.save_dir).glob("checkpoint_epoch_*.pth"))
        if not checkpoint_files:
            return None

        # 按epoch排序
        checkpoint_files.sort(key=lambda x: int(x.stem.split("_")[-1]))
        return str(plain_path(checkpoint_files[-1]))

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
        import math
        if not math.isfinite(float(current_metric)):
            logger.warning("Ignoring non-finite checkpoint metric: %s", current_metric)
            return False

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
        checkpoint_files = list(io_path(self.save_dir).glob("checkpoint_epoch_*.pth"))
        if len(checkpoint_files) <= self.max_checkpoints:
            return

        # 按epoch排序
        checkpoint_files.sort(key=lambda x: int(x.stem.split("_")[-1]))

        # 删除多余的检查点
        files_to_delete = checkpoint_files[: -self.max_checkpoints]
        for file_path in files_to_delete:
            io_path(file_path).unlink()
            logger.info(f"删除旧检查点: {file_path}")
            
            # 同时删除对应的LoRA目录（如果存在）
            lora_dir = file_path.parent / f"{file_path.stem}_lora"
            if lora_dir.exists() and lora_dir.is_dir():
                import shutil
                safe_path(self.save_dir, lora_dir.name).resolve().relative_to(self.save_dir.resolve())
                shutil.rmtree(lora_dir)
                logger.info(f"删除旧LoRA目录: {lora_dir}")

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
