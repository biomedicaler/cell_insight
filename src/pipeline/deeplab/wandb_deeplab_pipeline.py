import torch
import numpy as np
import logging
from typing import Dict, Any, Optional

import wandb

from src.pipeline.wandb_pipeline import WandBPipeline
from src.visualization.visualization import _generate_sample_visualizations
from .deeplab_pipeline import DeeplabPipeline
from ...models.registry import register_pipeline

logger = logging.getLogger(__name__)


@register_pipeline("wandb_deeplab")
class WandBUnetPipeline(WandBPipeline, DeeplabPipeline):
    def __init__(self, config: Dict[str, Any]):
        # 先初始化VisualizationPipeline
        WandBPipeline.__init__(self, config)
        # 然后初始化CellposePipeline
        DeeplabPipeline.__init__(self, config)

    def on_train_step_visualization(
        self, batch_data: Dict[str, Any], metrics: Dict[str, float], step: int
    ):
        """训练步骤可视化"""
        if not self.enable_visualization or self.wandb_run is None:
            return
        self.model.eval()

        train_loader = self.data_manager.create_train_loader()

        train_visual_images = self.train_visual_images

        with torch.no_grad():
            total_batches = len(train_loader)

            # 获取配置中的随机种子
            seed = self.config.get("seed")
            if seed is not None:
                # 使用当前epoch和步数创建组合种子，确保每次可视化都不同但可复现
                combined_seed = hash((seed, self.epoch)) % (2**32)
                np.random.seed(combined_seed)

            random_batch_idx = np.random.randint(0, total_batches)

            for i, batch in enumerate(train_loader):
                if i == random_batch_idx:
                    processed_data = self.prepare_data(batch)
                    inputs = processed_data["input"].to(self.device)
                    targets = processed_data["targets"]

                    predictions = self.model(inputs)

                    postprocessed = self.postprocess_predictions(predictions)

                    # 转换为numpy数组用于可视化
                    train_images = []
                    train_masks = []
                    train_predictions = []

                    # 限制可视化图片数量
                    num_samples = min(train_visual_images, inputs.shape[0])

                    for j in range(num_samples):
                        # 输入图像
                        img = inputs[j].cpu().numpy()
                        if img.ndim == 3 and img.shape[0] in [1, 3]:
                            img = img[0]  # 取第一个通道
                        train_images.append(img)

                        # 真实标签
                        if isinstance(targets, dict) and "mask" in targets:
                            mask = targets["mask"][j].cpu().numpy()
                            if mask.ndim == 3 and mask.shape[0] == 1:
                                mask = mask[0]
                            train_masks.append(mask)
                        else:
                            train_masks.append(None)

                        if "probability_map" in postprocessed:
                            pred = postprocessed["probability_map"][j].cpu().numpy()
                            if pred.ndim == 3 and pred.shape[0] == 1:
                                pred = pred[0]
                            train_predictions.append(pred)
                        else:
                            train_predictions.append(None)

                    break

        # 生成可视化
        train_visualizations = _generate_sample_visualizations(
            train_images,
            train_masks,
            train_predictions,
            "Train",
            train_visual_images,
            self.epoch,
            self.get_global_step(),
        )

        # 记录到WandB
        if train_visualizations:
            wandb.log(
                {
                    "train_step/visualization": train_visualizations,
                    "train_step/loss": metrics["loss"],
                },
                step=self.get_global_step(),
            )
        self.model.train()
