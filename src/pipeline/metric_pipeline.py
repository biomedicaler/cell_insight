"""
指标计算Pipeline基类
提供训练和验证过程中的指标计算功能
"""

import torch
import numpy as np
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Union
from .base_pipeline import BasePipeline

from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as TF
from torchmetrics.classification import BinaryStatScores
from torchmetrics.segmentation import HausdorffDistance


logger = logging.getLogger(__name__)


class MetricPipeline(BasePipeline, ABC):
    """指标计算Pipeline基类"""

    def __init__(self, config: Dict[str, Any]):
        """初始化指标计算Pipeline

        Args:
            config: 配置字典
        """
        super().__init__(config)

        # 指标计算配置
        self.metric_config = config.get("metrics", {})
        self.enable_metrics = self.metric_config.get("enabled", True)

        self.threshold = float(self.metric_config.get("threshold", 0.5))
        self.zero_division = float(self.metric_config.get("zero_division", 1.0))
        self.compute_hausdorff = self.metric_config.get("compute_hausdorff", False)
        self._eps = 1e-12

        self.hausdorff_metric_computer = None
        if self.enable_metrics and self.compute_hausdorff:
            try:
                self.hausdorff_metric_computer = HausdorffDistance(
                    num_classes=2, include_background=True
                ).to(self.device)
            except ImportError:
                self.logger.warning("HausdorffDistance 不可用")
                self.compute_hausdorff = False

        self.reset()
        self.logger.info("MetricPipeline 已初始化")

    def reset(self):
        """重置所有累积的指标状态，在每次评估开始时调用。"""
        # 微平均 (Micro) 累加器
        self.total_tp = 0.0
        self.total_fp = 0.0
        self.total_tn = 0.0
        self.total_fn = 0.0

        # 宏平均 (Macro) 指标列表
        self.metric_lists: Dict[str, List[float]] = {
            "dice": [],
            "iou": [],
            "precision": [],
            "recall": [],
            "specificity": [],
            "hausdorff": [],
        }

    @torch.no_grad()
    def update(
        self,
        pred_mask: Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
        gt_mask: Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
    ):
        """
        用一对预测和真值掩码来更新累积的指标。

        Args:
            pred_mask: 预测掩码 (概率图)。
            gt_mask: 真值掩码 (0或1)。
        """
        pred_bin, gt_bin = self._prepare_pair(pred_mask, gt_mask)
        stat_scores_calculator = BinaryStatScores().to(self.device)
        tp, fp, tn, fn, _ = stat_scores_calculator(pred_bin, gt_bin)
        tp, fp, tn, fn = tp.item(), fp.item(), tn.item(), fn.item()

        # 更新微平均 (Micro) 的累加器
        self.total_tp += tp
        self.total_fp += fp
        self.total_tn += tn
        self.total_fn += fn

        # 计算并保存当前样本的指标，用于宏平均
        sample_metrics = self._calculate_metrics_from_stats(tp, fp, tn, fn)
        for key in sample_metrics:
            if key in self.metric_lists:
                self.metric_lists[key].append(sample_metrics[key])

        if self.compute_hausdorff and self.hausdorff_metric_computer:
            if torch.any(pred_bin > 0) and torch.any(gt_bin > 0):
                hd_val = self.hausdorff_metric_computer(pred_bin, gt_bin).item()
                self.metric_lists["hausdorff"].append(hd_val)

    @torch.no_grad()
    def compute(self, average: str = "micro") -> Dict[str, Union[float, List[float]]]:
        """
        根据累积的状态计算最终指标。

        Args:
            average (str): 'micro' 或 'macro'。

        Returns:
            一个包含各项指标的字典。
        """
        if average == "micro":
            metrics = self._calculate_metrics_from_stats(
                self.total_tp, self.total_fp, self.total_tn, self.total_fn
            )
            metrics.pop("hausdorff", None)  # 微平均不计算hausdorff
            return metrics

        elif average == "macro":
            macro_metrics = {}
            for key, values in self.metric_lists.items():
                if not values:
                    macro_metrics[key] = [self.zero_division, 0.0]
                else:
                    macro_metrics[key] = [np.mean(values).item(), np.std(values).item()]

            if not self.compute_hausdorff:
                macro_metrics.pop("hausdorff", None)
            return macro_metrics

        else:
            raise ValueError("`average` 必须是 'micro' 或 'macro' 之一")

    def _calculate_metrics_from_stats(self, tp, fp, tn, fn) -> Dict[str, float]:
        return {
            "dice": self._safe_div(2 * tp, 2 * tp + fp + fn),
            "iou": self._safe_div(tp, tp + fp + fn),
            "precision": self._safe_div(tp, tp + fp),
            "recall": self._safe_div(tp, tp + fn),
            "specificity": self._safe_div(tn, tn + fp),
        }

    def _prepare_pair(self, pred_mask, gt_mask) -> tuple[torch.Tensor, torch.Tensor]:
        """预处理一对预测和真值，转换为二进制张量。"""
        pred = self._to_float_tensor(pred_mask)
        gt = self._to_float_tensor(gt_mask)

        if pred is None or gt is None:
            return None, None

        pred_bin = (pred >= self.threshold).long()
        gt_bin = (gt > 0).long()

        return pred_bin.unsqueeze(0), gt_bin.unsqueeze(0)

    def _safe_div(self, num: float, den: float) -> float:
        """安全除法，避免除以零。"""
        if abs(float(den)) < self._eps:
            return self.zero_division
        return float(num) / float(den)

    def _to_float_tensor(
        self, x: Union[np.ndarray, torch.Tensor, Image.Image, str, Path]
    ) -> torch.Tensor:
        """将多种输入格式统一转换为 PyTorch 的浮点张量。"""
        if isinstance(x, (str, Path)):
            try:
                x = Image.open(x)
            except Exception as e:
                self.logger.error(f"无法打开或读取图像 {x}: {e}")
                return None
        if isinstance(x, torch.Tensor):
            t = x.detach().to(self.device)
            if t.ndim == 3 and t.shape[0] in (1, 3):
                t = (
                    t[0]
                    if t.shape[0] == 1
                    else TF.rgb_to_grayscale(t, num_output_channels=1).squeeze(0)
                )
            elif t.ndim != 2:
                raise ValueError(f"Unsupported tensor shape: {tuple(t.shape)}")
            return t.float() / 255.0 if t.dtype == torch.uint8 else t.float()
        elif isinstance(x, np.ndarray):
            if np.issubdtype(x.dtype, np.integer) and x.max() > 1:
                return torch.from_numpy(x.astype(np.float32) / 255.0).to(self.device)
            return torch.from_numpy(x.astype(np.float32)).to(self.device)
        elif isinstance(x, Image.Image):
            return TF.to_tensor(x.convert("L")).squeeze(0).to(self.device)
        else:
            raise TypeError(f"Unsupported input type: {type(x)}")

    def _apply_activation(self, predictions: torch.Tensor) -> torch.Tensor:
        """
        根据预测值的范围自动应用Sigmoid激活函数。
        如果值在[0, 1]范围外，则认为是logits并应用sigmoid。
        否则，认为是概率，直接返回。
        """
        if not predictions.is_floating_point():
            return predictions

        is_logit = (predictions.min() < 0.0) or (predictions.max() > 1.0)

        if is_logit:
            self.logger.debug("预测值超出[0, 1]范围，已应用Sigmoid。")
            return torch.sigmoid(predictions)
        else:
            self.logger.debug("预测值已在[0, 1]范围内，未应用Sigmoid。")
            return predictions

    @torch.no_grad()
    def calculate_batch_metrics(
        self, batch_data: Dict[str, Any], model_output: Dict[str, Any], loss: float
    ) -> Dict[str, float]:
        """计算单个批次的指标

        Args:
            batch_data: 批次数据
            model_output: 模型输出   Dict[str, Any] ? Tensor
            loss: 损失值

        Returns:
            批次指标字典
        """
        predictions = model_output
        processed_data = self.prepare_data(batch_data)
        targets = processed_data["targets"].to(self.device)

        if targets is None:
            return {"loss": loss}

        predictions = self._apply_activation(predictions)
        pred_bin = (predictions >= self.threshold).long()
        gt_bin = (targets > 0).long()

        tp = (pred_bin & gt_bin).sum().item()
        fp = (pred_bin & ~gt_bin).sum().item()
        tn = (~pred_bin & ~gt_bin).sum().item()
        fn = (~pred_bin & gt_bin).sum().item()

        batch_metrics = self._calculate_metrics_from_stats(tp, fp, tn, fn)

        final_metrics = {f"batch_{k}": v for k, v in batch_metrics.items()}
        final_metrics["loss"] = loss

        return final_metrics

    def evaluate_dataset(
        self,
        data_loader,
        max_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        """评估整个数据集或部分批次

        Args:
            data_loader: 数据加载器
            max_batches: 最大评估批次数, None表示评估全部

        Returns:
            Dict[str, float]: 评估指标字典，包含以下字段：
                - loss: float - 平均损失值
                - dice: float - Dice系数
                - iou: float - IoU (Intersection over Union)
                - precision: float - 精确率
                - recall: float - 召回率
                - specificity: float - 特异性
                - hausdorff: float - Hausdorff距离（如果启用）
        """
        if not self.enable_metrics:
            self.logger.warning("指标计算未启用，跳过评估。")
            return {}
        if self.model is None:
            raise RuntimeError("模型未设置，无法进行评估。")

        self.reset()
        self.model.eval()

        # 损失计算相关变量
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                if max_batches is not None and i >= max_batches:
                    break

                processed_data = self.prepare_data(batch)
                inputs = processed_data["input"].to(self.device)
                targets = processed_data["targets"]
                predictions = self.model(inputs)

                # 计算损失
                loss = self.compute_loss(predictions, targets)
                total_loss += loss.item()
                num_batches += 1

                predictions = self._apply_activation(predictions)
                for pred_mask, gt_mask in zip(predictions, targets["mask"]):
                    self.update(pred_mask, gt_mask)

        # 计算平均损失
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        average_mode = self.config.get("metrics", {}).get("average", "macro")
        final_metrics = self.compute(average=average_mode)

        # 添加损失到最终指标中
        if average_mode == "macro":
            result_metrics = {f"{k}": v[0] for k, v in final_metrics.items()}
        else:
            result_metrics = final_metrics

        result_metrics["loss"] = avg_loss
        return result_metrics

    def validate_epoch(self, val_loader) -> Dict[str, float]:
        """验证一个epoch，实现基类的抽象方法

        Args:
            val_loader: 验证数据加载器

        Returns:
            Dict[str, float]: 验证指标字典，包含以下字段：
                - loss: float - 平均验证损失
                - dice: float - Dice系数
                - iou: float - IoU (Intersection over Union)
                - precision: float - 精确率
                - recall: float - 召回率
                - specificity: float - 特异性
                - hausdorff: float - Hausdorff距离（如果启用）
        """
        return self.evaluate_dataset(val_loader)
