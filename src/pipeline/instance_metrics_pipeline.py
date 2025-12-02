"""
instance_pipeline.py
新逻辑：适用于实例分割 (Object-level)
针对 Cellpose 输出的 Label Maps (整数 ID)
"""
import torch
import numpy as np
import logging
from typing import Dict, Any
from .base_pipeline import BasePipeline


class InstanceMetricPipeline(BasePipeline):
    """
    实例分割专用 Pipeline
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.metric_config = config.get("metrics", {})
        self.enable_metrics = self.metric_config.get("enabled", True)

        # 匹配阈值
        self.iou_threshold = float(self.metric_config.get("iou_threshold", 0.5))

        self.reset()
        self.logger.info(f"Instance Pipeline Init (IoU Thr: {self.iou_threshold})")

    def reset(self):
        """重置状态"""
        self.stats = {
            "ap_50": [],  # AP at IoU 0.5
            "precision": [],
            "recall": [],
            "counting_error": [],  # 计数误差
            "split_rate": [],  # 过分割率
            "merge_rate": []  # 欠分割率
        }

    def validate_epoch(self, val_loader) -> Dict[str, float]:
        """
        执行验证循环 - 针对实例分割优化
        """
        if not self.enable_metrics:
            return {}

        self.model.eval()
        self.reset()

        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                # 1. 数据准备
                processed = self.prepare_data(batch)
                inputs = processed["input"].to(self.device)
                targets = processed["targets"]

                # 2. 推理
                # 注意: 这里的 model 输出应该是已经后处理好的 Mask，或者是 Flows
                # 如果是 Cellpose，这里通常需要调用 .eval() 并带上 post-processing
                preds = self.model(inputs)

                # *重要*: 如果 preds 是 tensor (B, C, H, W) 或 flows，你需要在这里转成 label map
                # 假设 preds 已经是 (B, H, W) 的 int tensor/numpy

                # 3. 数据格式转换 (转 Numpy CPU 进行匹配计算)
                preds_np = self._to_numpy_label(preds)
                targets_np = self._to_numpy_label(targets['mask'] if isinstance(targets, dict) else targets)

                # 4. 逐张图计算 (Instance Segmentation 不能 Batch 并行)
                batch_size = len(preds_np)
                for b in range(batch_size):
                    self.update(preds_np[b], targets_np[b])

        # 5. 汇总结果
        return self.compute()

    def update(self, pred_map: np.ndarray, gt_map: np.ndarray):
        """
        计算单张图的实例分割指标
        输入: (H, W) int32 数组, 0=背景, 1..N=细胞ID
        """
        # 1. 获取 ID (排除 0)
        p_ids = np.unique(pred_map);
        p_ids = p_ids[p_ids != 0]
        g_ids = np.unique(gt_map);
        g_ids = g_ids[g_ids != 0]

        n_p, n_g = len(p_ids), len(g_ids)

        # 2. 计数误差
        if n_g > 0:
            self.stats["counting_error"].append(abs(n_p - n_g) / n_g)
        else:
            self.stats["counting_error"].append(1.0 if n_p > 0 else 0.0)

        # 边界：全空
        if n_g == 0 and n_p == 0:
            self.stats["ap_50"].append(1.0)
            return
        if n_g == 0 or n_p == 0:
            self.stats["ap_50"].append(0.0)
            self.stats["precision"].append(0.0)
            self.stats["recall"].append(0.0)
            return

        # 3. 计算 IoU 矩阵 & 匹配
        # matrix[i, j] = IoU(pred_i, gt_j)
        iou_matrix = self._compute_iou_matrix(pred_map, gt_map, p_ids, g_ids)

        # 贪婪匹配 (Greedy Matching)
        tp = 0
        matched_p = set()

        # 对每个 GT，找最大的匹配 Pred
        for col_idx in range(n_g):
            row_idx = np.argmax(iou_matrix[:, col_idx])
            val = iou_matrix[row_idx, col_idx]

            if val >= self.iou_threshold:
                if row_idx not in matched_p:
                    tp += 1
                    matched_p.add(row_idx)

        fp = n_p - tp
        fn = n_g - tp

        eps = 1e-6
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)

        self.stats["ap_50"].append(precision)
        self.stats["precision"].append(precision)
        self.stats["recall"].append(recall)

        # 4. 计算 Split/Merge (工程指标)
        # Split: 一个 GT 对应多个 Pred (IoU > 0.1)
        split_cnt = sum(1 for c in range(n_g) if np.sum(iou_matrix[:, c] > 0.1) > 1)
        # Merge: 一个 Pred 对应多个 GT (IoU > 0.1)
        merge_cnt = sum(1 for r in range(n_p) if np.sum(iou_matrix[r, :] > 0.1) > 1)

        self.stats["split_rate"].append(split_cnt / n_g)
        self.stats["merge_rate"].append(merge_cnt / n_p)

    def compute(self) -> Dict[str, float]:
        """计算平均值"""
        res = {}
        for k, v_list in self.stats.items():
            if v_list:
                res[k] = float(np.mean(v_list))
            else:
                res[k] = 0.0
        return res

    def _compute_iou_matrix(self, pred, gt, p_ids, g_ids):
        """使用 bincount 加速计算 IoU 矩阵"""
        n_p, n_g = len(p_ids), len(g_ids)
        matrix = np.zeros((n_p, n_g), dtype=np.float32)

        # 优化：只看有值区域
        mask = (pred > 0) & (gt > 0)
        if not np.any(mask): return matrix

        p_sub = pred[mask]
        g_sub = gt[mask]

        # Hash Trick
        scale = g_ids.max() + 1
        hashed = p_sub.astype(np.int64) * scale + g_sub.astype(np.int64)

        u_hashes, counts = np.unique(hashed, return_counts=True)

        # ID 到 Index 的映射
        p_map = {id: i for i, id in enumerate(p_ids)}
        g_map = {id: i for i, id in enumerate(g_ids)}

        # 预计算面积
        p_areas = np.bincount(pred.ravel())
        g_areas = np.bincount(gt.ravel())

        for h, intersect in zip(u_hashes, counts):
            pid, gid = divmod(h, scale)
            if pid in p_map and gid in g_map:
                r, c = p_map[pid], g_map[gid]
                union = p_areas[pid] + g_areas[gid] - intersect
                matrix[r, c] = intersect / union

        return matrix

    def _to_numpy_label(self, x):
        """辅助：转为 numpy int32"""
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(np.int32)
        return np.array(x).astype(np.int32)