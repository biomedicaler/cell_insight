"""
分割评估指标实现
"""

import numpy as np
from typing import List, Dict, Any, Union, Optional
from .base_metrics import BaseMetrics

from pathlib import Path
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchmetrics.classification import BinaryStatScores, StatScores
from torchmetrics.segmentation import HausdorffDistance
import torch.nn.functional as F


class SegmentationMetrics(BaseMetrics):
    """分割评估指标"""

    def __init__(self):
        """初始化评估指标

        Args:
            metrics: 要计算的指标列表
        """

    def calculate(
        self, prediction: np.ndarray, ground_truth: np.ndarray
    ) -> Dict[str, float]:
        """计算所有指标

        Args:
            prediction: 预测结果
            ground_truth: 真实标签

        Returns:
            Dict[str, float]: 所有指标结果
        """
        return self.calculate_all(prediction, ground_truth)

    def calculate_all(
        self, prediction: np.ndarray, ground_truth: np.ndarray
    ) -> Dict[str, float]:
        """计算所有指标
        Args:
            prediction: 预测结果
            ground_truth: 真实标签

        Returns:
            Dict[str, float]: 所有指标结果
        """
        # todo 将指标计算的代码全部迁移至此

        return

    def calculate_part(
        self, prediction: np.ndarray, ground_truth: np.ndarray, metric: list
    ) -> float:
        """计算部分指标

        Args:
            prediction: 预测结果
            ground_truth: 真实标签
            metric: 要计算的指标列表

        Returns:
            Dict[str, float]: 部分指标结果
        """
        return


class SegMetricsTorch:
    """
    两分类的分割指标计算器，
    使用 torchmetrics 和其他库计算分割指标。
    函数已兼容 PIL.Image, np.ndarray, 和 torch.Tensor 类型的输入。

    Args:
        pred_mask (Union[np.ndarray, torch.Tensor, Image.Image, str, Path]): 预测掩码。
            - 如果是 Tensor 或 ndarray，应为概率形式 [0, 1]，形状为 (H, W)。
            - 如果是 PIL Image，应为灰度图，会被归一化到 [0, 1]。
        gt_mask (Union[np.ndarray, torch.Tensor, Image.Image, str, Path]): 真值掩码。
            - 应为整数类型 (0 或 1，或 0 和 255)。
            - 形状应与 pred_mask 匹配。
        device (str): 计算指标所在的设备 ('cpu' or 'cuda')。

    Returns:
        dict: 包含各项分割指标的字典。
    """

    def __init__(
            self,
            device: str = "cuda",
            threshold: float = 0.5,
            compute_hausdorff: bool = False,
            zero_division: float = 1.0,
    ):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.threshold = float(threshold)
        self.zero_division = float(zero_division)
        self._eps = 1e-12

        self.compute_hausdorff = compute_hausdorff
        self.hausdorff_metric_computer = None
        if self.compute_hausdorff:
            try:
                self.hausdorff_metric_computer = HausdorffDistance(
                    num_classes=2, include_background=True
                ).to(self.device)
            except ImportError:
                raise ImportError(
                    "HausdorffDistance not available. Please install torchmetrics with 'segmentation' extras or upgrade.")

        self.reset()

    @torch.no_grad()
    def __call__(
            self,
            pred_mask: Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
            gt_mask: Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
    ) -> Dict[str, float]:
        pred_bin, gt_bin = self._prepare_pair(pred_mask, gt_mask)
        stat_scores_calculator = BinaryStatScores().to(self.device)
        tp, fp, tn, fn, _ = stat_scores_calculator(pred_bin, gt_bin)

        metrics = self._calculate_metrics_from_stats(
            tp.item(), fp.item(), tn.item(), fn.item()
        )
        if self.compute_hausdorff and self.hausdorff_metric_computer:
            if torch.any(pred_bin > 0) and torch.any(gt_bin > 0):
                metrics["hausdorff"] = self.hausdorff_metric_computer(pred_bin, gt_bin).item()
        else:
            metrics.pop("hausdorff", None)

        return metrics

    def reset(self):
        # 微平均 (Micro)  ---
        self.total_tp = 0.0
        self.total_fp = 0.0
        self.total_tn = 0.0
        self.total_fn = 0.0

        # 宏平均 (Macro) 指标列表
        self.metric_lists: Dict[str, List[float]] = {
            "dice": [], "iou": [], "precision": [], "recall": [],
            "specificity": [], "hausdorff": []
        }

    @torch.no_grad()
    def update(
            self,
            pred_mask: Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
            gt_mask: Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
    ):

        pred_bin, gt_bin = self._prepare_pair(pred_mask, gt_mask)
        stat_scores_calculator = BinaryStatScores().to(self.device)
        tp, fp, tn, fn, _ = stat_scores_calculator(pred_bin, gt_bin)
        tp, fp, tn, fn = tp.item(), fp.item(), tn.item(), fn.item()

        # 更新微平均 (Micro) 的累加器
        self.total_tp += tp
        self.total_fp += fp
        self.total_tn += tn
        self.total_fn += fn

        sample_metrics = self._calculate_metrics_from_stats(tp, fp, tn, fn)
        for key in sample_metrics:
            if key in self.metric_lists:
                self.metric_lists[key].append(sample_metrics[key])

        if self.compute_hausdorff and self.hausdorff_metric_computer:
            if torch.any(pred_bin > 0) and torch.any(gt_bin > 0):
                hd_val = self.hausdorff_metric_computer(pred_bin, gt_bin).item()
                self.metric_lists["hausdorff"].append(hd_val)

    def get_metrics(self):
        return self.metric_lists

    @torch.no_grad()
    def compute(self, average: str = 'micro') -> Dict[str, float]:
        """
        根据累积的状态计算最终指标。

        Args:
            average (str): 'micro' 或 'macro'。
                         - 'micro': 从所有样本的TP/FP/TN/FN总和计算指标。
                         - 'macro': 计算每个样本指标的平均值。

        Returns:
            一个包含各项指标的字典。
        """
        if average == 'micro':
            metrics = self._calculate_metrics_from_stats(
                self.total_tp, self.total_fp, self.total_tn, self.total_fn
            )
            metrics.pop("hausdorff", None)
            return metrics

        elif average == 'macro':
            macro_metrics = {}
            for key, values in self.metric_lists.items():
                if not values:
                    macro_metrics[key] = self.zero_division
                else:
                    macro_metrics[key] = [np.mean(values).item(), np.std(values).item()]

            if not self.compute_hausdorff:
                macro_metrics.pop("hausdorff", None)
            return macro_metrics

        else:
            raise ValueError("`average` must be one of ['micro', 'macro']")

    def _calculate_metrics_from_stats(self, tp, fp, tn, fn) -> Dict[str, float]:
        out = {"dice": self._safe_div(2 * tp, 2 * tp + fp + fn),
               "iou": self._safe_div(tp, tp + fp + fn),
               "precision": self._safe_div(tp, tp + fp),
               "recall": self._safe_div(tp, tp + fn),
               "specificity": self._safe_div(tn, tn + fp),
               "hausdorff": 0.0}
        return out

    def _prepare_pair(self, pred_mask, gt_mask) -> tuple[torch.Tensor, torch.Tensor]:
        pred = self._to_float_tensor(pred_mask)
        gt = self._to_float_tensor(gt_mask)

        pred_bin = (pred >= self.threshold).long()
        gt_bin = (gt > 0).long()

        return pred_bin.unsqueeze(0), gt_bin.unsqueeze(0)  # 返回 (1, H, W) {0, 1} long tensor

    def _safe_div(self, num: float, den: float) -> float:
        if abs(float(den)) < self._eps:
            return self.zero_division
        return float(num) / float(den)
    
    def _to_float_tensor(self, x: Union[np.ndarray, torch.Tensor, Image.Image, str, Path]) -> torch.Tensor:
        """
        [修正] 将所有输入统一转换为 NumPy 数组，然后使用统一的逻辑进行处理。
        """
        array = None
        if isinstance(x, (str, Path)):
            try:
                with Image.open(x) as img:
                    array = np.array(img)
            except FileNotFoundError:
                raise FileNotFoundError(f"Image file not found at: {x}")
            except Exception as e:
                raise IOError(f"Error opening or converting image file {x}: {e}")
        elif isinstance(x, Image.Image):
            array = np.array(x)
        elif isinstance(x, torch.Tensor):
            array = x.cpu().detach().numpy()
        elif isinstance(x, np.ndarray):
            array = x
        else:
            raise TypeError(f"Unsupported input type: {type(x)}")

        if array.ndim == 3:
            if array.shape[0] in (1, 3, 4): # (C, H, W)
                 array = np.moveaxis(array, 0, -1) # -> (H, W, C)

            if array.shape[-1] in (1, 3, 4): # (H, W, C)
                if array.shape[-1] == 3 or array.shape[-1] == 4:
                     # RGB/RGBA -> Grayscale using standard formula
                     array = (0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2])
                else: 
                    array = array[..., 0]

        if array.ndim != 2:
            raise ValueError(f"Unsupported array shape after processing: {array.shape}")

        if np.issubdtype(array.dtype, np.integer) and array.max() > 1:
            tensor = torch.from_numpy(array.astype(np.float32) / 255.0)
        else:
            tensor = torch.from_numpy(array.astype(np.float32))

        return tensor.to(self.device)

    # def _to_float_tensor(self, x: Union[np.ndarray, torch.Tensor, Image.Image, str, Path]) -> torch.Tensor:
    #     if isinstance(x, (str, Path)):
    #         try:
    #             x = Image.open(x)
    #         except FileNotFoundError:
    #             raise FileNotFoundError(f"Image file not found at: {x}")
    #         except Exception as e:
    #             raise IOError(f"Error opening image file {x}: {e}")

    #     if isinstance(x, torch.Tensor):
    #         t = x.detach().to(self.device)
    #         if t.ndim == 3 and t.shape[0] in (1, 3):  # (C,H,W) -> 灰度
    #             t = t[0] if t.shape[0] == 1 else TF.rgb_to_grayscale(t, num_output_channels=1).squeeze(0)
    #         elif t.ndim == 3 and t.shape[-1] in (1, 3):  # (H,W,C)
    #             t = t.movedim(-1, 0)
    #             t = t[0] if t.shape[0] == 1 else TF.rgb_to_grayscale(t, num_output_channels=1).squeeze(0)
    #         elif t.ndim != 2:
    #             raise ValueError(f"Unsupported tensor shape: {tuple(t.shape)}")

    #         if t.dtype == torch.uint8:
    #             t = t.float() / 255.0
    #         else:
    #             t = t.float()

    #         return t

    #     elif isinstance(x, np.ndarray):
    #         arr = x
    #         if arr.ndim == 3 and arr.shape[-1] in (1, 3):  # (H,W,C)
    #             if arr.shape[-1] == 3:
    #                 arr = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(arr.dtype)
    #             else:
    #                 arr = arr[..., 0]
    #         elif arr.ndim != 2:
    #             raise ValueError(f"Unsupported ndarray shape: {arr.shape}")

    #         if np.issubdtype(arr.dtype, np.integer) and arr.max() > 1:
    #             t = torch.from_numpy(arr.astype(np.float32) / 255.0).to(self.device)
    #         else:
    #             t = torch.from_numpy(arr.astype(np.float32)).to(self.device)
    #         return t

    #     elif isinstance(x, Image.Image):
    #         img = x.convert("L")
    #         return TF.to_tensor(img).squeeze(0).to(self.device)
    #     else:
    #         raise TypeError(f"Unsupported input type: {type(x)}")

"""
metrcis = SegMetricsTorchWSY()
for pred, gt in datas:
    1、算单个样本的指标 
    mes = metrcis(pred, gt)
    2、算整体样本的指标，先updata在compute
    metrcis.updata(pred,gt)
mes = metrcis.compute('micro/macro')
"""

"""
{
'model_name1':{"dice": [dice_mean, dice_std]],
               "iou": [iou_mean, iou_std],
               "precision": [precision_mean, precision_std],
               "recall": [recall_mean, recall_std],
               "specificity": [specificity_mean, specificity_std],
               "hausdorff": [hausdorff_mean, hausdorff_std],
               ...
                },
'model_name2':{{"dice": [dice_mean, dice_std]],
               "iou": [iou_mean, iou_std],
               "precision": [precision_mean, precision_std],
               "recall": [recall_mean, recall_std],
               "specificity": [specificity_mean, specificity_std],
               "hausdorff": [hausdorff_mean, hausdorff_std],
               ...
                },
...
}
"""

"""
{
'model_name1':{"dice": [dice_1, dice_2, ... , dice_n],
               "iou": [iou_1, iou_2, ... , iou_n],
               "precision": [precision_1, precision_2, ... , precision_n],
               "recall": [recall_1, recall_2, ... , recall_n],
               "specificity": [specificity_1, specificity_2, ... , specificity_n],
               "hausdorff": [hausdorff_1, hausdorff_2, ... , hausdorff_n],
               ...
                },
'model_name2':{"dice": [dice_1, dice_2, ... , dice_n],
               "iou": [iou_1, iou_2, ... , iou_n],
               "precision": [precision_1, precision_2, ... , precision_n],
               "recall": [recall_1, recall_2, ... , recall_n],
               "specificity": [specificity_1, specificity_2, ... , specificity_n],
               "hausdorff": [hausdorff_1, hausdorff_2, ... , hausdorff_n],
               ...
                },
...
}
"""
