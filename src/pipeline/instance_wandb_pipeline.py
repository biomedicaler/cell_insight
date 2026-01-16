"""
WandB可视化Pipeline实现
继承自VisualizationPipeline，实现WandB可视化功能
"""

import torch
import numpy as np
import wandb
import time
from typing import Dict, Any, Optional, List, Union
import logging
import matplotlib.pyplot as plt

from src.visualization.visualization import _generate_sample_visualizations
from .instance_visualization_pipeline import InstanceVisualizationPipeline

logger = logging.getLogger(__name__)


class InstanceWandBPipeline(InstanceVisualizationPipeline):
    """带WandB可视化的Pipeline基类"""

    def __init__(self, config: Dict[str, Any]):
        """初始化WandB Pipeline

        Args:
            config: 配置字典，应包含wandb相关配置
        """
        super().__init__(config)

        # WandB配置（现在直接从配置文件加载，支持变量替换）
        self.wandb_config = config.get("wandb", {})
        self.enable_wandb_logging = self.wandb_config.get("enabled", True) 
        self.project_name = self.wandb_config.get("project", "cellinsight")
        self.experiment_name = self.wandb_config.get("name", None)
        self.tags = self.wandb_config.get("tags", [])
        self.max_images = self.visualization_config.get("max_images", 1)
        self.train_visual_images = self.visualization_config.get(
            "train_visual_images", 1
        )
        self.val_visual_images = self.visualization_config.get("val_visual_images", 1)
        self.test_visual_images = self.visualization_config.get("test_visual_images", 1)
        self.entity = self.wandb_config.get("entity", None)

        # 训练状态
        self.step_count = 0
        self.epoch_count = 0
        self.wandb_run = None

        # 时间统计
        self.training_start_time = None
        self.training_end_time = None
        self.epoch_start_time = None
        self.epoch_times = []  # 存储每个epoch的训练时间
        self.inference_start_time = None
        self.inference_end_time = None
        self.inference_times = {}  # 存储每个数据集的推理时间

    def _init_visualization(self):
        """初始化可视化工具"""
        pass

    def _init_wandb(self, mode: str = "train"):
        """初始化wandb（独立于可视化）
        
        Args:
            mode: 模式，"train" 或 "inference"，用于区分训练和推理的project name
        """
        if not self.enable_wandb_logging:
            return
        
        if self.wandb_run is not None:
            # 已经初始化过了，直接返回
            return
            
        try:
            # 根据模式调整project name
            if mode == "inference":
                project_name = f"{self.project_name}-inference"
            else:
                project_name = self.project_name
            
            self.wandb_run = wandb.init(
                project=project_name,
                name=self.experiment_name,
                tags=self.tags,
                config=self.config,
                entity=self.entity,
                reinit=True,
            )
            logger.info(f"✅ wandb初始化成功: {project_name} (mode: {mode})")
            self.log_model_info(self.model)
        except Exception as e:
            logger.warning(f"❌ wandb初始化失败: {e}")
            self.enable_wandb_logging = False

    def log_model_info(self, model: torch.nn.Module):
        """记录模型信息

        Args:
            model: 模型实例
        """
        if not self.enable_wandb_logging or self.wandb_run is None:
            return

        try:
            # 记录模型参数数量
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )

            wandb.summary.update(
                {
                    "model/total_parameters": total_params,
                    "model/trainable_parameters": trainable_params,
                    "model/model_size_mb": total_params
                    * 4
                    / (1024 * 1024),  # 假设float32
                }
            )

            # 记录模型结构（如果可能）
            try:
                wandb.watch(model, log="gradients", log_freq=100)
            except Exception as e:
                logger.warning(f"记录模型梯度信息失败: {e}")
                pass  # 某些模型可能不支持watch

        except Exception as e:
            logger.warning(f"记录模型信息失败: {e}")

    # 实现VisualizationPipeline的抽象方法
    def finish(self):
        """完成WandB会话，清理资源（独立于可视化）"""
        if self.wandb_run is not None:
            try:
                wandb.finish()
                logger.info("✅ wandb会话已关闭")
            except Exception as e:
                logger.warning(f"关闭wandb会话失败: {e}")
            finally:
                self.wandb_run = None

    def on_train_step_logging(
        self, batch_data: Dict[str, Any], metrics: Dict[str, float], step: int
    ):
        """训练步骤的Metrics上传（独立于可视化）"""
        if not self.enable_wandb_logging or self.wandb_run is None:
            return
        wandb.log({"train_step/loss": metrics["loss"]}, step=self.get_global_step())

    def on_train_step_visualization(
        self, batch_data: Dict[str, Any], metrics: Dict[str, float], step: int
    ):
        """训练步骤可视化（仅处理可视化，metrics上传在on_train_step_logging中）"""
        # 可视化逻辑由子类实现
        pass

    def on_epoch_end_logging(
        self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]
    ):
        """Epoch结束时的Metrics上传（独立于可视化）"""
        if not self.enable_wandb_logging or self.wandb_run is None:
            return

        # 计算epoch训练时间
        if self.epoch_start_time is not None:
            epoch_time = time.time() - self.epoch_start_time
            self.epoch_times.append(epoch_time)

            # 记录epoch时间到wandb
            wandb.log(
                {
                    "timing/epoch_time": epoch_time,
                    "timing/epoch_time_minutes": epoch_time / 60.0,
                },
                step=self.get_global_step(),
            )

        # 获取当前学习率
        current_lr = self.get_current_lr()

        # 准备日志数据
        log_data = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }

        # 记录到wandb
        wandb.log(log_data, step=self.get_global_step())

    def on_epoch_end_visualization(
        self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]
    ):
        """Epoch结束可视化（仅处理可视化，metrics上传在on_epoch_end_logging中）"""
        # 可视化逻辑由子类实现
        pass

    def on_val_visualization(self):
        """验证数据可视化 - 子类可重写此方法"""
        pass

    def on_test_visualization(self):
        """测试数据可视化 - 子类可重写此方法"""
        pass

    def on_training_start(self, config: Dict[str, Any]):
        """训练开始回调 - 重写父类方法以添加时间统计"""
        # 调用父类方法
        super().on_training_start(config)

        # 如果启用WandB日志记录，初始化WandB（不依赖可视化）
        if self.enable_wandb_logging:
            self._init_wandb()

        # 添加时间统计（如果启用WandB日志记录）
        if self.enable_wandb_logging and self.wandb_run is not None:
            self.training_start_time = time.time()
            self.epoch_times = []  # 重置epoch时间列表
            logger.info("训练开始时间统计已启动")

    def on_training_completion(self, final_results: Dict[str, Any]):
        """训练完成回调 - 重写父类方法以添加时间统计"""
        # 添加时间统计（如果启用WandB日志记录）
        if self.enable_wandb_logging and self.wandb_run is not None:
            self.training_end_time = time.time()

            if self.training_start_time is not None:
                total_training_time = self.training_end_time - self.training_start_time

                # 计算平均epoch时间
                avg_epoch_time = np.mean(self.epoch_times) if self.epoch_times else 0.0

                # 记录总训练时间到wandb summary
                wandb.summary.update(
                    {
                        "timing/total_training_time": total_training_time,
                        "timing/total_training_time_minutes": total_training_time
                        / 60.0,
                        "timing/total_training_time_hours": total_training_time
                        / 3600.0,
                        "timing/avg_epoch_time": avg_epoch_time,
                        "timing/avg_epoch_time_minutes": avg_epoch_time / 60.0,
                        "timing/total_epochs": len(self.epoch_times),
                    }
                )

                logger.info(
                    f"训练时间统计完成: 总时间 {total_training_time:.2f}s, 平均epoch时间 {avg_epoch_time:.2f}s"
                )

        # 调用父类方法
        super().on_training_completion(final_results)

    def on_epoch_start(self, epoch: int):
        """Epoch开始回调"""
        if not self.enable_wandb_logging or self.wandb_run is None:
            return

        self.epoch_start_time = time.time()

    def on_inference_start(self, dataset_name: str):
        """推理开始回调"""
        # 如果wandb未初始化，先初始化（推理时也需要wandb）
        if self.enable_wandb_logging and self.wandb_run is None:
            self._init_wandb(mode="inference")
        
        if not self.enable_wandb_logging or self.wandb_run is None:
            return

        self.inference_start_time = time.time()
        logger.info(f"推理开始时间统计已启动: {dataset_name}")

    def on_inference_end_logging(self, dataset_name: str, inference_metrics: Optional[Dict[str, float]] = None):
        """推理结束时的Metrics上传（独立于可视化）"""
        if not self.enable_wandb_logging or self.wandb_run is None:
            return

        log_data = {}

        # 记录推理时间
        if self.inference_start_time is not None:
            inference_time = time.time() - self.inference_start_time
            self.inference_times[dataset_name] = inference_time

            log_data.update({
                f"timing/inference_{dataset_name}_time": inference_time,
                f"timing/inference_{dataset_name}_time_minutes": inference_time / 60.0,
            })

        # 记录推理metrics（如果提供了）
        if inference_metrics:
            # 先上传所有metrics到wandb（包括向后兼容的格式）
            metrics_to_log = {}
            for metric_name, metric_value in inference_metrics.items():
                if not metric_name.endswith("_mean") and not metric_name.endswith("_std"):
                    # 向后兼容格式，直接上传
                    metrics_to_log[f"inference_{dataset_name}/{metric_name}"] = metric_value
                elif metric_name.endswith("_mean"):
                    # mean格式，上传
                    base_name = metric_name[:-5]
                    metrics_to_log[f"inference_{dataset_name}/{base_name}_mean"] = metric_value
                elif metric_name.endswith("_std"):
                    # std格式，上传
                    base_name = metric_name[:-4]
                    metrics_to_log[f"inference_{dataset_name}/{base_name}_std"] = metric_value
            
            if metrics_to_log:
                wandb.log(metrics_to_log)
                logger.info(f"已上传推理metrics到wandb: {dataset_name} - {list(metrics_to_log.keys())}")
            
            # 然后处理mean和std用于绘制柱状图
            metrics_with_std = {} 
            
            for metric_name, metric_value in inference_metrics.items():
                if metric_name.endswith("_mean"):
                    base_name = metric_name[:-5] 
                    if base_name not in metrics_with_std:
                        metrics_with_std[base_name] = {}
                    metrics_with_std[base_name]["mean"] = metric_value
                elif metric_name.endswith("_std"):
                    base_name = metric_name[:-4]
                    if base_name not in metrics_with_std:
                        metrics_with_std[base_name] = {}
                    metrics_with_std[base_name]["std"] = metric_value
    
            valid_metrics = {k: v for k, v in metrics_with_std.items() 
                           if "mean" in v and "std" in v}
            if valid_metrics:
                fig = self._plot_metrics_bar_chart(valid_metrics, dataset_name)
                wandb.log({f"plots/inference_metrics_{dataset_name}": fig})
                logger.info(f"已绘制metrics柱状图: {dataset_name} - {list(valid_metrics.keys())}")
            else:
                logger.warning(f"{dataset_name} 数据集没有完整的mean和std数据，无法绘制柱状图。metrics_with_std: {metrics_with_std}")

        # 上传到wandb
        if log_data:
            wandb.log(log_data)
            timing_key = f"timing/inference_{dataset_name}_time"
            inference_time = log_data.get(timing_key, 0)
            logger.info(f"推理统计完成: {dataset_name} - 时间: {inference_time:.2f}s")
    
    def _plot_metrics_bar_chart(self, metrics_with_std: Dict[str, Dict[str, float]], dataset_name: str):
        """绘制metrics柱状图（带误差棒）
        
        Args:
            metrics_with_std: 包含mean和std的metrics字典，格式为 {metric_name: {"mean": value, "std": value}}
            dataset_name: 数据集名称
            
        Returns:
            matplotlib figure对象
        """
        # 准备数据
        metric_names = list(metrics_with_std.keys())
        means = [metrics_with_std[name]["mean"] for name in metric_names]
        stds = [metrics_with_std[name]["std"] for name in metric_names]
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 绘制柱状图（带误差棒）
        bars = ax.bar(range(len(metric_names)), means, yerr=stds, 
                     capsize=5, alpha=0.7, color='steelblue', edgecolor='black', linewidth=1.2)
        
        # 设置标签和标题
        ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
        ax.set_ylabel('Value', fontsize=12, fontweight='bold')
        ax.set_title(f'Inference Metrics - {dataset_name.upper()}', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(metric_names)))
        ax.set_xticklabels(metric_names, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # 在柱状图上添加数值标签
        for i, (mean, std) in enumerate(zip(means, stds)):
            ax.text(i, mean + std + 0.01, f'{mean:.3f}±{std:.3f}', 
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # 设置y轴范围，留出空间显示标签
        y_max = max([m + s for m, s in zip(means, stds)]) * 1.15
        ax.set_ylim(bottom=0, top=max(y_max, 0.1))
        plt.tight_layout()
        wandb_img = wandb.Image(fig)
        plt.close(fig)
        return wandb_img

    def on_inference_end(self, dataset_name: str, inference_metrics: Optional[Dict[str, float]] = None):
        """推理结束回调"""
        # 如果inference_metrics为None，且启用了metrics计算，则通过validate_epoch计算
        if inference_metrics is None and hasattr(self, 'enable_metrics') and self.enable_metrics:
            try:
                # 获取对应的数据加载器
                if dataset_name == "train" and hasattr(self, 'data_manager'):
                    data_loader = self.data_manager.create_train_loader()
                elif dataset_name == "val" and hasattr(self, 'data_manager'):
                    data_loader = self.data_manager.create_val_loader()
                elif dataset_name == "test" and hasattr(self, 'data_manager'):
                    data_loader = self.data_manager.create_test_loader()
                else:
                    data_loader = None

                # 如果数据加载器存在且启用了metrics，计算metrics
                if data_loader and hasattr(self, 'validate_epoch'):
                    inference_metrics = self.validate_epoch(data_loader)
                    logger.info(f"推理metrics计算完成（通过validate_epoch）: {dataset_name}")
            except Exception as e:
                logger.warning(f"计算推理metrics失败: {e}")

        # 如果inference_dataset返回了metrics，记录日志
        if inference_metrics is not None:
            logger.info(f"推理metrics（来自inference_dataset）: {dataset_name}")
            # 打印metrics的具体值
            metrics_str = ", ".join([f"{k}={v:.4f}" for k, v in inference_metrics.items() if not k.endswith("_mean") and not k.endswith("_std")])
            if metrics_str:
                logger.info(f"推理metrics详情: {metrics_str}")
            else:
                logger.info(f"推理metrics详情: {inference_metrics}")

        # 调用logging方法记录metrics和时间
        self.on_inference_end_logging(dataset_name, inference_metrics)

        # 添加可视化调用（如果启用）
        if self.enable_visualization and self.wandb_run is not None:
            try:
                if dataset_name == "val" and hasattr(self, 'on_val_visualization'):
                    self.on_val_visualization()
                elif dataset_name == "test" and hasattr(self, 'on_test_visualization'):
                    self.on_test_visualization()
            except Exception as e:
                logger.warning(f"推理可视化失败 ({dataset_name}): {e}")

    def on_inference_completion_logging(self):
        """所有推理完成时的Metrics上传（独立于可视化）"""
        if not self.enable_wandb_logging or self.wandb_run is None:
            return

        # 计算总推理时间
        total_inference_time = sum(self.inference_times.values())

        # 记录总推理时间到wandb summary
        summary_data = {
            "timing/total_inference_time": total_inference_time,
            "timing/total_inference_time_minutes": total_inference_time / 60.0,
        }

        # 添加每个数据集的推理时间
        for dataset_name, inference_time in self.inference_times.items():
            summary_data[f"timing/inference_{dataset_name}_time"] = inference_time
            summary_data[f"timing/inference_{dataset_name}_time_minutes"] = (
                inference_time / 60.0
            )

        wandb.summary.update(summary_data)
        logger.info(f"所有推理时间统计完成: 总时间 {total_inference_time:.2f}s")

    def on_inference_completion(self):
        """所有推理完成回调"""
        # 调用logging方法记录总结信息
        self.on_inference_completion_logging()

    def __del__(self):
        """析构函数，确保wandb正确关闭"""
        self.finish()
