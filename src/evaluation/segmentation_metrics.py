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

import torch
from PIL import Image
from pathlib import Path
from typing import Union, Dict, List, Tuple

class InstanceSegMetricsTorch:
    """
    实例分割指标计算器 (Object-level Metrics)。
    计算基于 IoU 匹配的 Precision, Recall, F1-Score 和 Panoptic Quality (PQ)。

    Args:
        device (str): 计算设备。
        iou_threshold (float): 判定预测对象与真值对象匹配的 IoU 阈值 (默认 0.5)。
    """

    def __init__(
            self,
            device: str = "cuda",
            iou_threshold: float = 0.5,
            zero_division: float = 0.0,
    ):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.iou_threshold = iou_threshold
        self.zero_division = zero_division
        self._eps = 1e-12
        self.reset()

    def reset(self):
        # 累积所有图像的统计数据
        self.total_tp = 0  # 匹配成功的对象数
        self.total_fp = 0  # 误检对象数
        self.total_fn = 0  # 漏检对象数
        self.total_iou_sum = 0.0  # 匹配成功的对象之间的 IoU 总和 (用于计算 SQ)

        # 记录每个样本的独立指标 (用于计算 variance 等)
        self.metric_lists: Dict[str, List[float]] = {
            "pq": [], "f1": [], "precision": [], "recall": [], "sq": [], "rq": [], "ap_50": []
        }

    @torch.no_grad()
    def update(
            self,
            pred_mask: Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
            gt_mask: Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
    ):
        """
        更新当前 batch 或 样本的指标。
        pred_mask / gt_mask: 形状 (H, W)，值为整数 ID (0=背景, 1,2,3...=实例)
        """
        # 1. 预处理：转为 GPU 上的 Int Tensor
        pred, gt = self._prepare_pair(pred_mask, gt_mask)

        # 2. 获取实例 ID (排除背景 0)
        pred_ids = torch.unique(pred)
        pred_ids = pred_ids[pred_ids != 0]

        gt_ids = torch.unique(gt)
        gt_ids = gt_ids[gt_ids != 0]

        # 3. 计算匹配统计 (TP, FP, FN, IoU_Sum)
        tp, fp, fn, iou_sum = self._compute_matching_stats(pred, gt, pred_ids, gt_ids)

        # 4. 更新全局累积器
        self.total_tp += tp
        self.total_fp += fp
        self.total_fn += fn
        self.total_iou_sum += iou_sum

        # 5. 计算并记录当前单图指标
        sample_metrics = self._calculate_final_metrics(tp, fp, fn, iou_sum)
        for key in sample_metrics:
            if key in self.metric_lists:
                self.metric_lists[key].append(sample_metrics[key])

    @torch.no_grad()
    def compute(self, average: str = 'micro') -> Dict[str, float]:
        """
        Args:
            average: 
                - 'micro': 基于所有样本累积的 TP/FP/FN 计算 (推荐，更稳健)。
                - 'macro': 对所有样本的指标求平均值。
        """
        if average == 'micro':
            return self._calculate_final_metrics(
                self.total_tp, self.total_fp, self.total_fn, self.total_iou_sum
            )
        elif average == 'macro':
            return {
                k: ([np.mean(v).item(), np.std(v).item()] if v else [self.zero_division, 0.0])
                for k, v in self.metric_lists.items()
            }
        else:
            raise ValueError("average must be 'micro' or 'macro'")

    def get_metrics(self):
        return self.metric_lists

    def _compute_matching_stats(self, pred, gt, pred_ids, gt_ids) -> Tuple[int, int, int, float]:
        """
        核心匹配逻辑：计算当前图像的 TP, FP, FN。
        策略：Greedy Matching (最大 IoU 优先匹配)。
        """
        num_pred = len(pred_ids)
        num_gt = len(gt_ids)

        # 边界情况处理
        if num_pred == 0 and num_gt == 0:
            return 0, 0, 0, 0.0  # 完美预测（都是空）
        if num_pred == 0:
            return 0, 0, num_gt, 0.0  # 全漏检
        if num_gt == 0:
            return 0, num_pred, 0, 0.0  # 全误检

        # --- 构建 IoU 矩阵 ---
        # 为了加速，我们不使用双重循环。
        # 这里使用 One-hot 编码计算 IoU (显存消耗较大但速度快，适用于一般医学图像尺寸)
        # 如果图像非常大或实例极多(>1000)，需改用循环或 bounding box 预筛选。

        # 将 Mask 展开并广播比较
        # 形状: (Num_Instances, H*W)
        try:
            # 优化：仅在有值的区域计算
            # 这里为了显存安全，我们还是采用循环计算每个 pair 的 IoU，
            # 也可以使用 torchmetrics.detection.mean_ap 的底层逻辑，但这里手写一个直观的。

            # 初始化 IoU 矩阵: [Num_GT, Num_Pred]
            iou_matrix = torch.zeros((num_gt, num_pred), device=self.device)

            # 这是一个 O(N*M) 的操作，对于细胞通常 N,M < 200，是可以接受的
            # 创建 pred_id 到索引的映射，避免重复查找
            pred_id_to_idx = {p_id.item(): idx for idx, p_id in enumerate(pred_ids)}
            
            for i, g_id in enumerate(gt_ids):
                g_mask = (gt == g_id)
                g_area = g_mask.sum()

                # 优化：只与有交集的 Pred 计算
                # 找到与当前 GT 也就是 g_mask 有交集的所有 pred_id
                # 这一步可以跳过完全不相交的，加速计算
                intersect_mask = pred * g_mask
                potential_pred_ids = torch.unique(intersect_mask)
                potential_pred_ids = potential_pred_ids[potential_pred_ids != 0]

                for p_id in potential_pred_ids:
                    p_id_val = p_id.item()
                    # 使用映射查找索引，更安全
                    if p_id_val not in pred_id_to_idx:
                        continue  # 如果找不到匹配的索引，跳过
                    j = pred_id_to_idx[p_id_val]
                    
                    # 安全检查：确保索引在有效范围内
                    if j < 0 or j >= num_pred:
                        continue

                    p_mask = (pred == p_id)
                    p_area = p_mask.sum()

                    intersection = (g_mask & p_mask).sum()
                    union = g_area + p_area - intersection

                    iou = intersection.float() / (union.float() + self._eps)
                    iou_matrix[i, j] = iou

            # --- 贪婪匹配 (Greedy Matching) ---
            # 1. 过滤掉低于阈值的 IoU
            valid_matrix = iou_matrix.clone()
            valid_matrix[valid_matrix < self.iou_threshold] = 0

            tp = 0
            matched_iou_sum = 0.0

            # 循环直到没有匹配项
            while True:
                # 找到矩阵中的最大 IoU
                max_iou_val = valid_matrix.max()
                if max_iou_val == 0:
                    break

                # 获取最大值的索引 (GT_idx, Pred_idx)
                # distinct matches
                match_indices = (valid_matrix == max_iou_val).nonzero(as_tuple=False)
                gt_idx, pred_idx = match_indices[0]  # 取第一个最大值

                tp += 1
                matched_iou_sum += max_iou_val.item()

                # 移除这一行 (GT) 和这一列 (Pred)，防止重复匹配
                valid_matrix[gt_idx, :] = 0
                valid_matrix[:, pred_idx] = 0

            fp = num_pred - tp
            fn = num_gt - tp

            return tp, fp, fn, matched_iou_sum

        except RuntimeError as e:
            # 如果显存炸了（极其罕见），回退到简易模式或报错
            print(f"Warning in metric calculation: {e}")
            return 0, num_pred, num_gt, 0.0

    def _calculate_final_metrics(self, tp, fp, fn, iou_sum) -> Dict[str, float]:
        """计算导出指标"""
        # Detection Metrics
        precision = self._safe_div(tp, tp + fp)
        recall = self._safe_div(tp, tp + fn)
        f1 = self._safe_div(2 * precision * recall, precision + recall)

        # Segmentation Quality (SQ) = 平均匹配 IoU
        sq = self._safe_div(iou_sum, tp)

        # Recognition Quality (RQ) = F1 Score (实际上就是 Detection Quality)
        rq = f1

        # Panoptic Quality (PQ) = SQ * RQ
        pq = sq * rq

        # AP0.5: Average Precision at IoU threshold 0.5
        # 对于实例分割，AP0.5 就是在 IoU >= 0.5 匹配后的 precision
        # 如果当前 iou_threshold 是 0.5，则 AP0.5 = precision
        # 否则需要重新计算，但为了简化，我们使用当前阈值下的 precision 作为近似
        ap_50 = precision  # 当 iou_threshold=0.5 时，这就是标准的 AP0.5

        return {
            "pq": pq,
            "sq": sq,
            "rq": rq,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "ap_50": ap_50
        }

    def _prepare_pair(self, pred_mask, gt_mask):
        pred = self._to_int_tensor(pred_mask)
        gt = self._to_int_tensor(gt_mask)
        return pred, gt

    def _to_int_tensor(self, x) -> torch.Tensor:
        """读取并转换为整数 Tensor，保留 ID 值"""
        array = None
        if isinstance(x, (str, Path)):
            try:
                # 使用 'nearest' 模式 resize 可能会破坏 ID，所以这里不 resize
                # 假设输入已经是正确大小
                with Image.open(x) as img:
                    array = np.array(img)
            except Exception as e:
                raise IOError(f"Error reading {x}: {e}")
        elif isinstance(x, Image.Image):
            array = np.array(x)
        elif isinstance(x, torch.Tensor):
            array = x.cpu().detach().numpy()
        elif isinstance(x, np.ndarray):
            array = x
        else:
            raise TypeError(f"Unsupported type: {type(x)}")

        # 维度处理
        if array.ndim == 3:
            # 如果是 (H, W, 1)，降维
            if array.shape[-1] == 1:
                array = array[..., 0]
            # 警告：如果是 RGB (H,W,3)，Instance Mask 不应该是 RGB
            elif array.shape[-1] == 3:
                # 假设是 encoded mask，取第一通道或报错
                # 实际上很多 dataset 把 ID 存在 R 通道
                array = array[..., 0]

                # 转为 PyTorch LongTensor (int64)
        tensor = torch.from_numpy(array.astype(np.int64))
        return tensor.to(self.device)

    def _safe_div(self, num, den):
        if abs(den) < self._eps:
            return self.zero_division
        return float(num) / float(den)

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
