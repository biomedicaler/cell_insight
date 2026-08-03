"""
instance_metrics_pipeline.py

实例分割专用指标 Pipeline（针对 label-map 输出：0=背景, 1..N=实例 ID）。

指标采用标准定义：

- 检测：precision / recall / f1_score（IoU >= iou_threshold 贪心匹配）
- 全景：PQ / SQ / RQ（Kirillov et al. 2019）
      SQ = sum(IoU of matched) / TP
      RQ = TP / (TP + 0.5*FP + 0.5*FN)  == F1
      PQ = SQ * RQ
- AP@0.5：COCO 风格 AP，需要 per-instance 置信度（来自 cellprob 的均值）
- jaccard_50：TP/(TP+FP+FN) @ IoU=0.5（cellpose 原论文里叫 "AP"，保留做兼容/参考）
- paper_ap：TP/(TP+FP+FN) @ IoU=0.5，先逐图计算再求平均（论文风格）
- error_rate：(FP+FN)/(TP+FN) @ IoU=0.5，分母为 GT 实例总数，先逐图计算再求平均

默认输出为**整批数据微平均（global aggregation）**作为主指标，
另外给出逐图宏平均的 mean/std（键名带 _mean / _std）用于观察样本分布。
paper_ap 和 error_rate 的主指标直接使用逐图宏平均。
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np
import tifffile
import torch
from PIL import Image

from .base_pipeline import BasePipeline


class InstanceMetricPipeline(BasePipeline):
    """实例分割指标 Pipeline"""

    # ------------------------------------------------------------------ #
    #  Init
    # ------------------------------------------------------------------ #
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.metric_config = config.get("metrics", {})
        self.enable_metrics = self.metric_config.get("enabled", True)

        self.iou_threshold = float(self.metric_config.get("iou_threshold", 0.5))
        self.min_pixels = int(self.metric_config.get("min_pixels", 10))
        # AP@0.5 始终在 IoU=0.5 匹配；jaccard_50 也一样
        self.ap_iou = 0.5

        self.reset()
        self.logger.info(
            f"Instance Metric Pipeline Init "
            f"(iou_threshold={self.iou_threshold}, ap_iou={self.ap_iou}, "
            f"min_pixels={self.min_pixels})"
        )

    def reset(self):
        """重置状态（整批数据级聚合 + 逐图分布）"""
        # 逐图分布：用于 *_mean / *_std
        self.per_image_stats: Dict[str, list] = {
            "precision": [],
            "recall": [],
            "f1_score": [],
            "pq": [],
            "sq": [],
            "rq": [],
            "jaccard_50": [],
            "ap_50": [],
            "paper_ap": [],
            "error_rate": [],
        }

        # 整批数据级聚合（主指标口径）
        self.global_tp = 0          # @ iou_threshold
        self.global_fp = 0
        self.global_fn = 0
        self.global_iou_sum = 0.0   # matched IoU sum @ iou_threshold

        self.global_tp_50 = 0       # @ 0.5（用于 jaccard_50）
        self.global_fp_50 = 0
        self.global_fn_50 = 0

        # 全图 (score, is_tp) 列表 + 全图 GT 总数，用于全局 AP@0.5
        self.ap_scores: list = []   # list of (float score, int is_tp)
        self.total_gt_50 = 0

        self.num_images_used = 0

    # ================================================================== #
    #  核心：单张图更新
    # ================================================================== #
    def update(
        self,
        pred_map: np.ndarray,
        gt_map: np.ndarray,
        cellprob: Optional[np.ndarray] = None,
    ):
        """更新一张图的统计量

        Args:
            pred_map: (H, W) int, 0=背景, 1..N=预测实例 ID
            gt_map:   (H, W) int, 0=背景, 1..N=GT 实例 ID
            cellprob: (H, W) float, 可选；提供则计算标准 AP@0.5
        """
        p_ids = np.unique(pred_map)
        p_ids = p_ids[p_ids != 0]
        g_ids = np.unique(gt_map)
        g_ids = g_ids[g_ids != 0]

        p_ids = self._filter_small_instances(pred_map, p_ids)
        g_ids = self._filter_small_instances(gt_map, g_ids)

        n_p, n_g = len(p_ids), len(g_ids)

        # 空图：两边都空时没有信息，跳过（不再记 1.0 抬高整体分数）
        if n_p == 0 and n_g == 0:
            return

        # 构造 IoU 矩阵（允许其中一边为 0）
        if n_p > 0 and n_g > 0:
            iou_matrix = self._compute_iou_matrix(pred_map, gt_map, p_ids, g_ids)
        else:
            iou_matrix = np.zeros((n_p, n_g), dtype=np.float32)

        # ---- 主阈值下的贪心匹配（支持 P/R/F1/PQ/SQ/RQ）----
        tp, fp, fn, iou_sum, _ = self._greedy_match(iou_matrix, self.iou_threshold)

        # 逐图指标
        eps = 1e-12
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2.0 * tp / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
        )
        sq = iou_sum / tp if tp > 0 else 0.0
        rq = f1  # 在此统计口径下 RQ 与 F1 数值恒等
        pq = sq * rq

        # ---- IoU=0.5 下的独立匹配（支持 jaccard_50 / ap_50）----
        tp50, fp50, fn50, _, _ = self._greedy_match(iou_matrix, self.ap_iou)
        jaccard_50 = (
            tp50 / (tp50 + fp50 + fn50) if (tp50 + fp50 + fn50) > 0 else 0.0
        )

        # ---- AP@0.5（需要 cellprob）----
        if cellprob is not None and n_p > 0 and n_g > 0:
            per_image_ap, per_pred_scores, per_pred_is_tp = (
                self._compute_ap_at_iou(
                    pred_map, iou_matrix, p_ids, cellprob, n_g, iou_thr=self.ap_iou
                )
            )
            # 全局累计
            for s, t in zip(per_pred_scores, per_pred_is_tp):
                self.ap_scores.append((float(s), int(t)))
        elif n_p == 0 and n_g > 0:
            per_image_ap = 0.0  # 漏检全 GT
        elif n_p > 0 and n_g == 0:
            per_image_ap = 0.0  # 全是 FP
            # 仍然把这些 FP 贡献到全局 AP（score 未知时用 jaccard 式近似）
            if cellprob is not None:
                for p_id in p_ids:
                    m = pred_map == p_id
                    s = float(np.mean(cellprob[m])) if np.any(m) else 0.0
                    self.ap_scores.append((s, 0))
        else:
            # cellprob 缺失：回退为 jaccard_50
            per_image_ap = jaccard_50

        # ---- 记录逐图 ----
        self.per_image_stats["precision"].append(precision)
        self.per_image_stats["recall"].append(recall)
        self.per_image_stats["f1_score"].append(f1)
        self.per_image_stats["sq"].append(sq)
        self.per_image_stats["rq"].append(rq)
        self.per_image_stats["pq"].append(pq)
        self.per_image_stats["jaccard_50"].append(jaccard_50)
        self.per_image_stats["ap_50"].append(per_image_ap)
        self.per_image_stats["paper_ap"].append(jaccard_50)
        n_gt_50 = tp50 + fn50  # == n_g
        error_rate = (fp50 + fn50) / n_gt_50 if n_gt_50 > 0 else 0.0
        self.per_image_stats["error_rate"].append(error_rate)

        # ---- 记录全局 ----
        self.global_tp += tp
        self.global_fp += fp
        self.global_fn += fn
        self.global_iou_sum += iou_sum

        self.global_tp_50 += tp50
        self.global_fp_50 += fp50
        self.global_fn_50 += fn50

        self.total_gt_50 += n_g
        self.num_images_used += 1

    # ================================================================== #
    #  聚合
    # ================================================================== #
    def compute(self) -> Dict[str, float]:
        """整批数据聚合，返回主指标（micro）+ 逐图分布（macro mean/std）"""
        res: Dict[str, float] = {}

        # ---- micro（主指标）----
        gtp, gfp, gfn = self.global_tp, self.global_fp, self.global_fn
        precision = gtp / (gtp + gfp) if (gtp + gfp) > 0 else 0.0
        recall = gtp / (gtp + gfn) if (gtp + gfn) > 0 else 0.0
        f1 = (
            2.0 * gtp / (2.0 * gtp + gfp + gfn)
            if (2.0 * gtp + gfp + gfn) > 0
            else 0.0
        )
        sq = self.global_iou_sum / gtp if gtp > 0 else 0.0
        rq = f1
        pq = sq * rq

        tp50, fp50, fn50 = (
            self.global_tp_50,
            self.global_fp_50,
            self.global_fn_50,
        )
        jaccard_50 = (
            tp50 / (tp50 + fp50 + fn50) if (tp50 + fp50 + fn50) > 0 else 0.0
        )

        # 全局 AP@0.5
        if self.ap_scores and self.total_gt_50 > 0:
            ap_50 = self._compute_global_ap(self.ap_scores, self.total_gt_50)
        else:
            # 没有 cellprob 时，退化使用 jaccard_50 作为 ap_50
            if not self.ap_scores and self.num_images_used > 0:
                self.logger.warning(
                    "未提供 cellprob，ap_50 退化为 jaccard_50（非标准 COCO AP）"
                )
            ap_50 = jaccard_50

        res.update(
            {
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "sq": sq,
                "rq": rq,
                "pq": pq,
                "jaccard_50": jaccard_50,
                "ap_50": ap_50,
            }
        )

        # ---- paper_ap / error_rate（主指标即 per-image 宏平均）----
        pa_vals = self.per_image_stats.get("paper_ap", [])
        er_vals = self.per_image_stats.get("error_rate", [])
        res["paper_ap"] = float(np.mean(pa_vals)) if pa_vals else 0.0
        res["error_rate"] = float(np.mean(er_vals)) if er_vals else 0.0

        # ---- macro（逐图分布）----
        for k, values in self.per_image_stats.items():
            if values:
                res[f"{k}_mean"] = float(np.mean(values))
                res[f"{k}_std"] = float(np.std(values))
            else:
                res[f"{k}_mean"] = 0.0
                res[f"{k}_std"] = 0.0

        return res

    # ================================================================== #
    #  推理入口：消费 cellpose_pipeline_v2.inference_dataset 的返回
    # ================================================================== #
    def _prepare_inference_metric_sample(
        self,
        pred_mask: Any,
        gt_mask: Any,
        cellprob: Optional[Any] = None,
        sample_idx: Optional[int] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]:
        label = f"样本 {sample_idx}" if sample_idx is not None else "样本"
        gt_mask = self._load_mask_if_needed(gt_mask)
        pred_mask = self._to_numpy_label(pred_mask)
        gt_mask = self._to_numpy_label(gt_mask)
        if pred_mask.ndim > 2:
            pred_mask = pred_mask.squeeze()
        if gt_mask.ndim > 2:
            gt_mask = gt_mask.squeeze()

        if pred_mask.ndim != 2 or gt_mask.ndim != 2:
            self.logger.warning(
                f"{label}: 维度不正确 pred={pred_mask.ndim}, gt={gt_mask.ndim}"
            )
            return None

        cellprob_np = None
        if cellprob is not None:
            if isinstance(cellprob, torch.Tensor):
                cellprob = cellprob.detach().cpu().numpy()
            cellprob_np = np.asarray(cellprob)
            if cellprob_np.ndim > 2:
                cellprob_np = cellprob_np.squeeze()
            if cellprob_np.shape != pred_mask.shape:
                self.logger.warning(
                    f"{label}: cellprob shape 与 pred 不匹配，忽略 cellprob"
                )
                cellprob_np = None

        return pred_mask, gt_mask, cellprob_np

    def update_inference_metric_sample(
        self,
        pred_mask: Any,
        gt_mask: Any,
        cellprob: Optional[Any] = None,
        sample_idx: Optional[int] = None,
    ) -> str:
        """在线更新单张推理结果的实例分割指标。"""
        if not self.enable_metrics:
            return "skipped"
        try:
            prepared = self._prepare_inference_metric_sample(
                pred_mask, gt_mask, cellprob=cellprob, sample_idx=sample_idx
            )
            if prepared is None:
                return "skipped"
            pred_map, gt_map, cellprob_np = prepared
            self.update(pred_map, gt_map, cellprob=cellprob_np)
            return "success"
        except Exception as e:
            self.logger.warning(f"处理样本 {sample_idx} 时出错: {e}")
            return "failed"

    def update_inference_metric_batch(
        self,
        pred_masks: Any,
        gt_masks: Any,
        cellprob: Optional[Any] = None,
        batch_idx: Optional[int] = None,
    ) -> Dict[str, int]:
        """在线更新一个 batch 的实例分割指标，不保留预测数组。"""
        if not self.enable_metrics:
            return {"success": 0, "failed": 0, "skipped": 0}

        pred_list = self._split_metric_batch(pred_masks)
        batch_size = len(pred_list)
        gt_list = self._split_metric_batch(gt_masks, expected_len=batch_size)
        cellprob_list = (
            self._split_metric_batch(cellprob, expected_len=batch_size)
            if cellprob is not None
            else [None] * batch_size
        )

        counts = {"success": 0, "failed": 0, "skipped": 0}
        for i, pred_mask in enumerate(pred_list):
            sample_idx = None if batch_idx is None else batch_idx * batch_size + i
            status = self.update_inference_metric_sample(
                pred_mask,
                gt_list[i],
                cellprob=cellprob_list[i],
                sample_idx=sample_idx,
            )
            counts[status] += 1
        return counts

    def _split_metric_batch(self, value: Any, expected_len: Optional[int] = None) -> list:
        if isinstance(value, torch.Tensor):
            if value.ndim >= 3:
                return [value[i] for i in range(value.shape[0])]
            return [value]
        if isinstance(value, np.ndarray):
            if value.ndim >= 3:
                return [value[i] for i in range(value.shape[0])]
            return [value]
        if isinstance(value, (list, tuple)):
            items = list(value)
            if expected_len is not None:
                if len(items) == 0:
                    return [None] * expected_len
                if len(items) < expected_len:
                    return items + [items[-1]] * (expected_len - len(items))
            return items
        if expected_len is not None:
            return [value] * expected_len
        return [value]

    def finalize_inference_metrics(
        self,
        success: Optional[int] = None,
        failed: int = 0,
        skipped: int = 0,
    ) -> Optional[Dict[str, float]]:
        if not self.enable_metrics:
            return None
        success = self.num_images_used if success is None else success
        if failed or skipped:
            self.logger.info(
                f"样本处理统计: 成功={success}, 失败={failed}, 跳过={skipped}"
            )
        if success == 0:
            self.logger.warning("没有成功处理的样本，无法计算 metrics")
            return None
        return self.compute()

    def compute_inference_metrics(
        self, inference_results: Dict[str, Any]
    ) -> Optional[Dict[str, float]]:
        """计算推理 metrics

        Args:
            inference_results: 需包含
                - pred_mask: List[np.ndarray]           # 预测实例 label map
                - gt_mask:   List[Union[str, Path, np.ndarray]]
                - cell_probability: Optional[List[np.ndarray]]  # 可选，用于 AP
        """
        if not self.enable_metrics:
            return None

        if "metrics" in inference_results:
            return inference_results["metrics"]

        self.reset()

        pred_mask_list = inference_results.get("pred_mask")
        gt_mask_list = inference_results.get("gt_mask")
        cellprob_list = inference_results.get("cell_probability")

        if pred_mask_list is None:
            self.logger.warning("results 中缺少 pred_mask")
            return None
        if gt_mask_list is None:
            self.logger.warning("results 中缺少 gt_mask")
            return None

        if not isinstance(pred_mask_list, list):
            pred_mask_list = [pred_mask_list]
        if not isinstance(gt_mask_list, list):
            gt_mask_list = [gt_mask_list]
        if cellprob_list is not None and not isinstance(cellprob_list, list):
            cellprob_list = [cellprob_list]

        if len(pred_mask_list) == 0:
            self.logger.warning("没有可用的预测结果")
            return None
        if len(pred_mask_list) != len(gt_mask_list):
            self.logger.warning(
                f"pred_mask 和 gt_mask 长度不匹配: "
                f"pred={len(pred_mask_list)}, gt={len(gt_mask_list)}"
            )
            return None

        counts = {"success": 0, "failed": 0, "skipped": 0}
        for idx, (pred_mask, gt_mask) in enumerate(
            zip(pred_mask_list, gt_mask_list)
        ):
            cellprob = None
            if cellprob_list is not None and idx < len(cellprob_list):
                cellprob = cellprob_list[idx]
            status = self.update_inference_metric_sample(
                pred_mask, gt_mask, cellprob=cellprob, sample_idx=idx
            )
            counts[status] += 1

        return self.finalize_inference_metrics(
            success=counts["success"],
            failed=counts["failed"],
            skipped=counts["skipped"],
        )

    # ================================================================== #
    #  已废弃路径：通用 validate_epoch 假设模型直接输出 label map
    # ------------------------------------------------------------------
    #  对 Cellpose/UNet 等输出 flow/logits 的模型不适用，
    #  请在子类中重写（或直接走 compute_inference_metrics）。
    # ================================================================== #
    def validate_epoch(
        self, val_loader, use_ema: bool = True, split: str = "val"
    ) -> Dict[str, float]:
        if not self.enable_metrics:
            return {}
        self.logger.warning(
            "InstanceMetricPipeline.validate_epoch 默认假设 model(inputs) 直接输出 "
            "label map，对 Cellpose/UNet 等模型不适用。请在子类中重写。"
        )
        self.model.eval()
        self.reset()
        with torch.no_grad():
            for batch in val_loader:
                processed = self.prepare_data(batch)
                inputs = processed["input"].to(self.device)
                targets = processed["targets"]
                preds = self.model(inputs)
                preds_np = self._to_numpy_label(preds)
                gt_np = self._to_numpy_label(
                    targets["mask"] if isinstance(targets, dict) else targets
                )
                for b in range(len(preds_np)):
                    self.update(preds_np[b], gt_np[b])
        return self.compute()

    # ================================================================== #
    #  匹配 & AP 工具
    # ================================================================== #
    def _greedy_match(
        self, iou_matrix: np.ndarray, iou_threshold: float
    ) -> Tuple[int, int, int, float, set]:
        """按 IoU 从大到小贪心匹配（不依赖 confidence）

        Returns:
            tp, fp, fn, matched_iou_sum, matched_pred_indices
        """
        n_p, n_g = iou_matrix.shape
        if n_p == 0 or n_g == 0:
            return 0, n_p, n_g, 0.0, set()

        rows, cols = np.where(iou_matrix >= iou_threshold)
        if len(rows) == 0:
            return 0, n_p, n_g, 0.0, set()

        ious = iou_matrix[rows, cols]
        order = np.argsort(ious)[::-1]

        matched_p: set = set()
        matched_g: set = set()
        matched_iou_sum = 0.0
        tp = 0

        for k in order:
            r, c = int(rows[k]), int(cols[k])
            if r not in matched_p and c not in matched_g:
                matched_p.add(r)
                matched_g.add(c)
                matched_iou_sum += float(ious[k])
                tp += 1

        fp = n_p - tp
        fn = n_g - tp
        return tp, fp, fn, matched_iou_sum, matched_p

    def _compute_ap_at_iou(
        self,
        pred_map: np.ndarray,
        iou_matrix: np.ndarray,
        p_ids: np.ndarray,
        cellprob: np.ndarray,
        n_g: int,
        iou_thr: float = 0.5,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """单张图 COCO 风格 AP@iou_thr

        每个预测实例的置信度 = cellprob 在该实例像素上的均值；
        按置信度降序，每个预测匹配到 IoU >= iou_thr 的最佳未匹配 GT。

        Returns:
            ap: float, 该图 AP
            scores: (n_p,) 每个预测的 confidence
            is_tp:  (n_p,) 是否被匹配（1/0）
        """
        n_p = len(p_ids)
        if n_p == 0 or n_g == 0:
            return 0.0, np.zeros(0), np.zeros(0, dtype=np.int32)

        scores = np.zeros(n_p, dtype=np.float64)
        for i, p_id in enumerate(p_ids):
            m = pred_map == p_id
            if np.any(m):
                scores[i] = float(np.mean(cellprob[m]))

        order = np.argsort(scores)[::-1]

        is_tp = np.zeros(n_p, dtype=np.int32)
        matched_g: set = set()
        tp_cum = 0
        fp_cum = 0
        precisions, recalls = [], []

        for idx in order:
            # 为该预测挑 IoU>=阈值的未匹配 GT 里 IoU 最大的一个
            ious_row = iou_matrix[idx]
            cand = np.where(ious_row >= iou_thr)[0]
            best_gt = -1
            best_iou = 0.0
            for g in cand:
                if g in matched_g:
                    continue
                if ious_row[g] > best_iou:
                    best_iou = float(ious_row[g])
                    best_gt = int(g)
            if best_gt >= 0:
                tp_cum += 1
                matched_g.add(best_gt)
                is_tp[idx] = 1
            else:
                fp_cum += 1
            precisions.append(tp_cum / (tp_cum + fp_cum))
            recalls.append(tp_cum / n_g)

        ap = self._integrate_pr(precisions, recalls)
        return ap, scores, is_tp

    def _compute_global_ap(self, ap_scores: list, total_gt: int) -> float:
        """整批数据 COCO 风格 AP@iou_thr

        ap_scores: [(score, is_tp), ...]，每条来自单张图内部的 confidence 匹配
        total_gt: 整批数据 GT 实例总数
        """
        if total_gt == 0 or not ap_scores:
            return 0.0

        arr = sorted(ap_scores, key=lambda x: x[0], reverse=True)
        tp_cum, fp_cum = 0, 0
        precisions, recalls = [], []
        for _, t in arr:
            if t:
                tp_cum += 1
            else:
                fp_cum += 1
            precisions.append(tp_cum / (tp_cum + fp_cum))
            recalls.append(tp_cum / total_gt)
        return self._integrate_pr(precisions, recalls)

    @staticmethod
    def _integrate_pr(precisions: list, recalls: list) -> float:
        """All-points AP：monotone precision + step 积分（VOC/COCO 风格）"""
        if not precisions:
            return 0.0
        p = np.asarray(precisions, dtype=np.float64)
        r = np.asarray(recalls, dtype=np.float64)

        # monotone：从右到左取累计最大值
        for i in range(len(p) - 2, -1, -1):
            if p[i] < p[i + 1]:
                p[i] = p[i + 1]

        # step 积分：从 recall=0 起第一个台阶也算上
        ap = float(p[0] * r[0])
        for i in range(1, len(r)):
            dr = r[i] - r[i - 1]
            if dr > 0:
                ap += float(p[i] * dr)
        return ap

    # ================================================================== #
    #  IoU / 杂项
    # ================================================================== #
    def _compute_iou_matrix(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        p_ids: np.ndarray,
        g_ids: np.ndarray,
    ) -> np.ndarray:
        """用 hash+bincount 快速算 IoU 矩阵"""
        n_p, n_g = len(p_ids), len(g_ids)
        matrix = np.zeros((n_p, n_g), dtype=np.float32)

        overlap = (pred > 0) & (gt > 0)
        if not np.any(overlap):
            return matrix

        p_sub = pred[overlap]
        g_sub = gt[overlap]

        scale = int(g_ids.max()) + 1
        hashed = p_sub.astype(np.int64) * scale + g_sub.astype(np.int64)
        u_hashes, counts = np.unique(hashed, return_counts=True)

        p_map = {int(pid): i for i, pid in enumerate(p_ids)}
        g_map = {int(gid): j for j, gid in enumerate(g_ids)}

        p_areas = np.bincount(pred.ravel())
        g_areas = np.bincount(gt.ravel())

        for h, intersect in zip(u_hashes, counts):
            pid, gid = divmod(int(h), scale)
            if pid in p_map and gid in g_map:
                r, c = p_map[pid], g_map[gid]
                union = int(p_areas[pid]) + int(g_areas[gid]) - int(intersect)
                if union > 0:
                    matrix[r, c] = intersect / union
        return matrix

    def _filter_small_instances(
        self, mask: np.ndarray, instance_ids: np.ndarray
    ) -> np.ndarray:
        if len(instance_ids) == 0:
            return instance_ids
        areas = np.bincount(mask.ravel())
        valid = (instance_ids < len(areas)) & (areas[instance_ids] >= self.min_pixels)
        return instance_ids[valid]

    def _to_numpy_label(self, x) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(np.int32)
        return np.asarray(x).astype(np.int32)

    # ------------------------------------------------------------------ #
    #  GT mask 加载：支持 .tif/.tiff/.npy/.png/.jpg
    # ------------------------------------------------------------------ #
    def _load_mask_if_needed(
        self, mask: Union[np.ndarray, str, Path]
    ) -> np.ndarray:
        if isinstance(mask, np.ndarray):
            return mask
        mask_path = Path(mask) if isinstance(mask, str) else mask
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask 文件不存在: {mask_path}")

        try:
            suffix = mask_path.suffix.lower()
            if suffix in (".tif", ".tiff"):
                arr = tifffile.imread(str(mask_path))
            elif suffix == ".npy":
                arr = np.load(mask_path)
            elif suffix in (".png", ".jpg", ".jpeg"):
                arr = np.array(Image.open(mask_path))
            else:
                arr = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                if arr is None:
                    raise ValueError(f"不支持的文件格式: {suffix}")

            if arr.ndim > 2:
                arr = arr.squeeze()
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
            return arr.astype(np.int32)
        except Exception as e:
            raise RuntimeError(f"加载 mask 文件失败 {mask_path}: {e}")
