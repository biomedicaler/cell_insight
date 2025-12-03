"""
WandB可视化的Cellpose Pipeline
直接继承自WandBPipeline和CellposePipeline，实现WandB+Cellpose功能
"""

import torch
import numpy as np
import logging
import cv2
from pathlib import Path
from typing import Dict, Any, Optional

import wandb

from src.pipeline.wandb_pipeline import WandBPipeline
from src.visualization.visualization import _generate_sample_visualizations, _generate_sample_visualizations_instance
from .cellpose_pipeline import CellposePipeline
from ...models.registry import register_pipeline

logger = logging.getLogger(__name__)


@register_pipeline("wandb_cellpose")
class WandBCellposePipeline(WandBPipeline, CellposePipeline):
    """带WandB可视化的Cellpose Pipeline"""

    def __init__(self, config: Dict[str, Any]):
        # 先初始化VisualizationPipeline
        WandBPipeline.__init__(self, config)
        # 然后初始化CellposePipeline
        CellposePipeline.__init__(self, config)

    def _extract_visualization_data_from_dataloader(
        self, dataloader, split_name: str, max_images: int
    ) -> tuple:
        """从数据加载器中抽取可视化数据

        Args:
            dataloader: 数据加载器
            split_name: 数据集分割名称 (Train/Val/Test)
            max_images: 最大可视化图片数量

        Returns:
            tuple: (images, masks, predictions) 用于可视化的数据
        """
        self.model.eval()

        images = []
        masks = []
        predictions = []

        with torch.no_grad():
            # 随机选择批次（使用配置的随机种子）
            total_batches = len(dataloader)
            if total_batches == 0:
                logger.warning(f"{split_name}数据加载器为空")
                return images, masks, predictions

            # 获取配置中的随机种子
            seed = self.config.get("seed")
            if seed is not None:
                # 使用当前epoch和步数创建组合种子，确保每次可视化都不同但可复现
                combined_seed = hash((seed, self.epoch)) % (2**32)
                np.random.seed(combined_seed)

            random_batch_idx = np.random.randint(0, total_batches)

            # 获取随机批次的数据
            for i, batch in enumerate(dataloader):
                if i == random_batch_idx:
                    # 准备数据（包含数据增强）
                    processed_data = self.prepare_data(batch)
                    inputs = processed_data["input"].to(self.device)
                    targets = processed_data["targets"]
                    # 模型推理
                    predictions_raw = self.model(inputs)

                    # 后处理预测结果
                    postprocessed = self.postprocess_predictions(predictions_raw)

                    # 限制可视化图片数量
                    num_samples = min(max_images, inputs.shape[0])
                    for j in range(num_samples):
                        # 输入图像
                        img = inputs[j].cpu().numpy()
                        if img.ndim == 3 and img.shape[0] in [1, 3]:
                            img = img[0]  # 取第一个通道
                        images.append(img)

                        # 真实标签
                        # if isinstance(targets, dict) and "mask" in targets:
                        #     mask = targets["mask"][j].cpu().numpy()
                        #     if mask.ndim == 3 and mask.shape[0] == 1:
                        #         mask = mask[0]
                        #     masks.append(mask)
                        # else:
                        #     masks.append(None)

                        try:
                            flow_path = Path(batch["label_path"][j])
                            gt_path = flow_path.parents[1] / 'masks' / flow_path.with_suffix('.tif').name
                            gt_mask = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
                            if gt_mask is None:
                                raise FileNotFoundError(f"无法读取: {gt_path}")

                            masks.append(gt_mask)

                        except Exception as e:
                            if isinstance(targets, dict) and "mask" in targets:
                                m = targets["mask"][j].cpu().numpy()
                                masks.append(m[0] if m.ndim == 3 else m)
                            else:
                                masks.append(np.zeros_like(img))  

                        # 预测结果
                        if "pred_masks" in postprocessed:
                            pred = postprocessed["pred_masks"][j]
                            if pred.ndim == 3 and pred.shape[0] == 1:
                                pred = pred[0]
                            predictions.append(pred)
                        else:
                            predictions.append(None)
                    break
        # images->[[HW], ...], masks->[[HW], ...], predictions->[[HW], ... ]
        return images, masks, predictions

    def on_train_step_visualization(
        self, batch_data: Dict[str, Any], metrics: Dict[str, float], step: int
    ):
        """训练步骤可视化"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        # 获取训练数据加载器
        train_loader = self.data_manager.create_train_loader()
        val_loader = self.data_manager.create_val_loader()
        test_loader = self.data_manager.create_test_loader()

        # 抽取可视化数据
        train_images, train_masks, train_predictions = (
            self._extract_visualization_data_from_dataloader(
                train_loader, "Train", self.train_visual_images
            )
        )
        val_images, val_masks, val_predictions = (
            self._extract_visualization_data_from_dataloader(
                val_loader, "Val", self.val_visual_images
            )
        )
        test_images, test_masks, test_predictions = (
            self._extract_visualization_data_from_dataloader(
                test_loader, "Test", self.test_visual_images
            )
        )

        # 生成可视化
        train_visualizations = _generate_sample_visualizations_instance(
            train_images,
            train_masks,
            train_predictions,
            "Train",
            self.train_visual_images,
            self.epoch,
            self.get_global_step(),
        )

        val_visualizations = _generate_sample_visualizations_instance(
            val_images,
            val_masks,
            val_predictions,
            "Val",
            self.val_visual_images,
            self.epoch,
            self.get_global_step(),
        )
        test_visualizations = _generate_sample_visualizations_instance(
            test_images,
            test_masks,
            test_predictions,
            "Test",
            self.test_visual_images,
            self.epoch,
            self.get_global_step(),
        )

        # 记录到WandB
        wandb.log(
            {
                "train_step/visualization": train_visualizations,
                "train_step/loss": metrics["loss"],
                "val_step/visualization": val_visualizations,
                "test_step/visualization": test_visualizations,
            },
            step=self.get_global_step(),
        )
        self.model.train()

    def on_val_visualization(self):
        """验证数据可视化"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        # 获取验证数据加载器
        val_loader = self.data_manager.create_val_loader()

        # 抽取可视化数据
        val_images, val_masks, val_predictions = (
            self._extract_visualization_data_from_dataloader(
                val_loader, "Val", self.val_visual_images
            )
        )

        # 生成可视化
        val_visualizations = _generate_sample_visualizations_instance(
            val_images,
            val_masks,
            val_predictions,
            "Val",
            self.val_visual_images,
            self.epoch,
            self.get_global_step(),
        )

        # 记录到WandB
        if val_visualizations:
            wandb.log(
                {"val/visualization": val_visualizations},
                step=self.get_global_step(),
            )

    def on_test_visualization(self):
        """测试数据可视化"""
        if not self.enable_visualization or self.wandb_run is None:
            return

        # 获取测试数据加载器
        test_loader = self.data_manager.create_test_loader()

        # 抽取可视化数据
        test_images, test_masks, test_predictions = (
            self._extract_visualization_data_from_dataloader(
                test_loader, "Test", self.test_visual_images
            )
        )

        # 生成可视化
        test_visualizations = _generate_sample_visualizations_instance(
            test_images,
            test_masks,
            test_predictions,
            "Test",
            self.test_visual_images,
            self.epoch,
            self.get_global_step(),
        )

        # 记录到WandB
        if test_visualizations:
            wandb.log(
                {"test/visualization": test_visualizations},
                step=self.get_global_step(),
            )
