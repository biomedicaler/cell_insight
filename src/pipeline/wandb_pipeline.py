"""
WandB可视化Pipeline实现
继承自VisualizationPipeline，实现WandB可视化功能
"""

import torch
import numpy as np
import wandb
import time
from typing import Dict, Any, Optional, List, Union, Tuple
import logging
from torch.utils.data import ConcatDataset

from src.visualization.visualization import _generate_sample_visualizations
from .visualization_pipeline import VisualizationPipeline

logger = logging.getLogger(__name__)


class VisualizationSampleCache:
    """可视化样本缓存"""
    
    def __init__(self, max_samples_per_split: int = 8):
        self.max_samples = max_samples_per_split
        self._cache: Dict[str, Dict[str, Any]] = {}
    
    def get_or_create_indices(
        self, 
        split_name: str, 
        dataset_size: int, 
        num_samples: int,
        epoch: int,
        seed: Optional[int] = None
    ) -> List[int]:
        """获取或创建可视化样本索引"""
        cache_key = split_name
        
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            if cached.get("epoch") == epoch:
                return cached["indices"]
        
        if seed is not None:
            combined_seed = hash((seed, epoch, split_name)) % (2**32)
            rng = np.random.RandomState(combined_seed)
        else:
            rng = np.random.RandomState()
        
        num_samples = min(num_samples, dataset_size, self.max_samples)
        if dataset_size > 0:
            indices = rng.choice(dataset_size, size=num_samples, replace=False).tolist()
        else:
            indices = []
        
        self._cache[cache_key] = {"indices": indices, "epoch": epoch}
        return indices
    
    def clear(self):
        self._cache.clear()


class WandBPipeline(VisualizationPipeline):
    """带WandB可视化的Pipeline基类"""

    def __init__(self, config: Dict[str, Any]):
        """初始化WandB Pipeline

        Args:
            config: 配置字典，应包含wandb相关配置
        """
        super().__init__(config)

        # WandB配置（现在直接从配置文件加载，支持变量替换）
        self.wandb_config = config.get("wandb", {})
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
        
        # 可视化样本缓存
        max_vis_samples = max(self.train_visual_images, self.val_visual_images, self.test_visual_images)
        self._vis_cache = VisualizationSampleCache(max_samples_per_split=max_vis_samples)
        self._cached_loaders: Dict[str, Any] = {}

    def _get_cached_loader(self, split_name: str):
        """获取缓存的dataloader"""
        if split_name not in self._cached_loaders:
            if split_name == "train":
                self._cached_loaders[split_name] = self.data_manager.create_train_loader()
            elif split_name == "val":
                self._cached_loaders[split_name] = self.data_manager.create_val_loader()
            elif split_name == "test":
                self._cached_loaders[split_name] = self.data_manager.create_test_loader()
        return self._cached_loaders.get(split_name)
    
    def _extract_visualization_samples_fast(
        self, 
        split_name: str, 
        max_images: int
    ) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
        """高效抽取可视化样本"""
        images = []
        masks = []
        predictions = []
        
        dataloader = self._get_cached_loader(split_name)
        if dataloader is None:
            return images, masks, predictions
        
        dataset = dataloader.dataset if hasattr(dataloader, 'dataset') else None
        if dataset is None:
            return images, masks, predictions
        
        dataset_size = len(dataset)
        if dataset_size == 0:
            return images, masks, predictions
        
        seed = self.config.get("seed")
        indices = self._vis_cache.get_or_create_indices(
            split_name=split_name,
            dataset_size=dataset_size,
            num_samples=max_images,
            epoch=self.epoch,
            seed=seed
        )
        
        if not indices:
            return images, masks, predictions
        
        self.model.eval()
        
        with torch.no_grad():
            batch_samples = []
            for idx in indices:
                try:
                    sample = dataset[idx]
                    batch_samples.append(sample)
                except Exception as e:
                    logger.warning(f"获取样本{idx}失败: {e}")
                    continue
            
            if not batch_samples:
                return images, masks, predictions
            
            try:
                batch = self._collate_samples(batch_samples)
            except Exception as e:
                logger.warning(f"组装batch失败: {e}")
                return images, masks, predictions
            
            processed_data = self.prepare_data(batch)
            inputs = processed_data["input"].to(self.device)
            targets = processed_data["targets"]
            
            amp_enabled = getattr(self, 'use_bfloat16', False) or getattr(self, 'use_amp', False)
            amp_dtype = torch.bfloat16 if getattr(self, 'use_bfloat16', False) else torch.float16
            
            with torch.amp.autocast(device_type=self.device.type, enabled=amp_enabled, dtype=amp_dtype):
                predictions_raw = self.model(inputs)
            
            postprocessed = self.postprocess_predictions(predictions_raw)
            
            num_samples = min(max_images, inputs.shape[0])
            for j in range(num_samples):
                img = inputs[j].cpu().numpy()
                images.append(img)
                
                if isinstance(targets, dict) and "mask" in targets:
                    mask = targets["mask"][j].cpu().numpy()
                    if mask.ndim == 3 and mask.shape[0] == 1:
                        mask = mask[0]
                    masks.append(mask)
                else:
                    masks.append(None)
                
                if "logits" in postprocessed:
                    pred = postprocessed["logits"][j].cpu().numpy()
                    if pred.ndim == 3 and pred.shape[0] == 1:
                        pred = pred[0]
                    predictions.append(pred)
                else:
                    predictions.append(None)
        
        return images, masks, predictions
    
    def _collate_samples(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """将多个样本组装成batch"""
        if not samples:
            return {}
        
        batch = {}
        keys = samples[0].keys()
        
        for key in keys:
            values = [s[key] for s in samples]
            if isinstance(values[0], torch.Tensor):
                batch[key] = torch.stack(values)
            elif isinstance(values[0], np.ndarray):
                batch[key] = np.stack(values)
            else:
                batch[key] = values
        
        return batch

    def _init_visualization(self):
        """初始化可视化工具"""
        if self.enable_visualization:
            self._init_wandb()

    def _init_wandb(self, mode: str = "train"):
        """初始化wandb
        
        Args:
            mode: 模式，"train" 或 "inference"，用于区分训练和推理的project name
        """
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
            self.enable_visualization = False

    def log_model_info(self, model: torch.nn.Module):
        """记录模型信息

        Args:
            model: 模型实例
        """
        if not self.enable_visualization:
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
        """完成可视化，清理资源"""
        if self.wandb_run is not None:
            try:
                wandb.finish()
                logger.info("✅ wandb会话已关闭")
            except Exception as e:
                logger.warning(f"关闭wandb会话失败: {e}")
            finally:
                self.wandb_run = None

    def on_train_step_visualization(
        self, batch_data: Dict[str, Any], metrics: Dict[str, float], step: int
    ):
        """训练步骤可视化"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        # 使用全局步数进行记录
        wandb.log({"train_step/loss": metrics["loss"]}, step=self.get_global_step())

    def on_epoch_end_visualization(
        self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]
    ):
        """Epoch结束可视化"""
        if not self.enable_visualization or self.wandb_run is None:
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

        # 添加时间统计
        if self.enable_visualization and self.wandb_run is not None:
            self.training_start_time = time.time()
            self.epoch_times = []  # 重置epoch时间列表
            logger.info("训练开始时间统计已启动")

    def on_training_completion(self, final_results: Dict[str, Any]):
        """训练完成回调 - 重写父类方法以添加时间统计"""
        # 添加时间统计
        if self.enable_visualization and self.wandb_run is not None:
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
        if not self.enable_visualization or self.wandb_run is None:
            return

        self.epoch_start_time = time.time()

    def on_inference_start(self, dataset_name: str):
        """推理开始回调"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        self.inference_start_time = time.time()
        logger.info(f"推理开始时间统计已启动: {dataset_name}")

    def on_inference_end(self, dataset_name: str):
        """推理结束回调"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        if self.inference_start_time is not None:
            inference_time = time.time() - self.inference_start_time
            self.inference_times[dataset_name] = inference_time

            # 记录推理时间到wandb
            wandb.log(
                {
                    f"timing/inference_{dataset_name}_time": inference_time,
                    f"timing/inference_{dataset_name}_time_minutes": inference_time
                    / 60.0,
                }
            )

            logger.info(f"推理时间统计完成: {dataset_name} 耗时 {inference_time:.2f}s")

    def on_inference_completion(self):
        """所有推理完成回调"""
        if not self.enable_visualization or self.wandb_run is None:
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

    def __del__(self):
        """析构函数，确保wandb正确关闭"""
        self.finish()
