"""
instance_pipeline.py
新逻辑：适用于实例分割 (Object-level)
针对 Cellpose 输出的 Label Maps (整数 ID)
"""
import torch
import numpy as np
import logging
from typing import Dict, Any, Optional, Union, Tuple
from pathlib import Path
import tifffile
import cv2
from PIL import Image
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
        self.min_pixels = int(self.metric_config.get("min_pixels",10))

        self.reset()
        self.logger.info(f"Instance Pipeline Init (IoU Thr: {self.iou_threshold}, Min Pixels: {self.min_pixels})")

    def reset(self):
        """重置状态"""
        self.stats = {
            "ap_50": [],
            "precision": [],
            "recall": [],
            "f1_score": [],
            "pq": [],
            "sq": [],
            "rq": []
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
                processed = self.prepare_data(batch)
                inputs = processed["input"].to(self.device)
                targets = processed["targets"]
                preds = self.model(inputs)
                preds_np = self._to_numpy_label(preds)
                targets_np = self._to_numpy_label(targets['mask'] if isinstance(targets, dict) else targets)
                batch_size = len(preds_np)
                for b in range(batch_size):
                    self.update(preds_np[b], targets_np[b])

        return self.compute()

    def update(self, pred_map: np.ndarray, gt_map: np.ndarray, cellprob: Optional[np.ndarray] = None):
        """
        计算单张图的实例分割指标
        输入: 
            pred_map: (H, W) int32 数组, 0=背景, 1..N=细胞ID
            gt_map: (H, W) int32 数组, 0=背景, 1..N=细胞ID
            cellprob: (H, W) float32 数组, 可选的细胞概率图，用于计算 AP@0.5
        """
        p_ids = np.unique(pred_map);
        p_ids = p_ids[p_ids != 0]
        g_ids = np.unique(gt_map);
        g_ids = g_ids[g_ids != 0]

        p_ids = self._filter_small_instances(pred_map, p_ids)
        g_ids = self._filter_small_instances(gt_map, g_ids)

        n_p, n_g = len(p_ids), len(g_ids)

        # 边界情况处理
        if n_g == 0 and n_p == 0:
            self.stats["ap_50"].append(1.0)
            self.stats["precision"].append(1.0)
            self.stats["recall"].append(1.0)
            self.stats["f1_score"].append(1.0)
            self.stats["pq"].append(1.0)
            self.stats["sq"].append(1.0)
            self.stats["rq"].append(1.0)
            return
        
        if n_g == 0 or n_p == 0:
            self.stats["ap_50"].append(0.0)
            self.stats["precision"].append(0.0)
            self.stats["recall"].append(0.0)
            self.stats["f1_score"].append(0.0)
            self.stats["pq"].append(0.0)
            self.stats["sq"].append(0.0)
            self.stats["rq"].append(0.0)
            return

        iou_matrix = self._compute_iou_matrix(pred_map, gt_map, p_ids, g_ids)

        tp = 0
        matched_p = set()  
        matched_g = set()  

        row_indices, col_indices = np.where(iou_matrix >= self.iou_threshold)
        iou_values = iou_matrix[row_indices, col_indices]
        
        sort_indices = np.argsort(iou_values)[::-1]
        matches = [(iou_values[i], row_indices[i], col_indices[i]) for i in sort_indices]

        for iou_val, row_idx, col_idx in matches:
            if row_idx not in matched_p and col_idx not in matched_g:
                tp += 1
                matched_p.add(row_idx)
                matched_g.add(col_idx)

        fp = n_p - tp
        fn = n_g - tp

        eps = 1e-6
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1_score = 2 * precision * recall / (precision + recall + eps)

        pq_tp, pq_matched_iou_sum = self._compute_pq_with_greedy(
            iou_matrix, self.iou_threshold
        )
        
        sq = pq_matched_iou_sum / (pq_tp + eps)  # Segmentation Quality: 平均匹配 IoU
        rq = f1_score  # Recognition Quality: F1 Score (使用贪心策略的 F1)
        pq = sq * rq  # Panoptic Quality: SQ * RQ

        ap_50_tp = 0
        ap_50_matched_p = set()
        ap_50_matched_g = set()
        
        ap_50_row_indices, ap_50_col_indices = np.where(iou_matrix >= 0.5)
        ap_50_iou_values = iou_matrix[ap_50_row_indices, ap_50_col_indices]
        
        ap_50_sort_indices = np.argsort(ap_50_iou_values)[::-1]
        ap_50_matches = [(ap_50_iou_values[i], ap_50_row_indices[i], ap_50_col_indices[i]) 
                         for i in ap_50_sort_indices]

        for iou_val, row_idx, col_idx in ap_50_matches:
            if row_idx not in ap_50_matched_p and col_idx not in ap_50_matched_g:
                ap_50_tp += 1
                ap_50_matched_p.add(row_idx)
                ap_50_matched_g.add(col_idx)

        ap_50_fp = n_p - ap_50_tp
        ap_50 = ap_50_tp / (ap_50_tp + ap_50_fp + eps)

        if cellprob is not None and n_p > 0:
            ap_50 = self._compute_ap_with_cellprob(
                pred_map, gt_map, p_ids, g_ids, cellprob, iou_threshold=0.5
            )

        self.stats["ap_50"].append(ap_50)
        self.stats["precision"].append(precision)
        self.stats["recall"].append(recall)
        self.stats["f1_score"].append(f1_score)
        self.stats["pq"].append(pq)
        self.stats["sq"].append(sq)
        self.stats["rq"].append(rq)

    def compute_inference_metrics(self, inference_results: Dict[str, Any]) -> Optional[Dict[str, float]]:
        """计算推理metrics（重写BasePipeline方法）

        Args:
            inference_results: 推理结果字典，包含：
                - pred_mask: List[np.ndarray] - 预测的masks列表
                - cell_probability: List[np.ndarray] - 细胞概率列表
                - gt_mask: List[Union[str, Path]] - 真实mask路径列表

        Returns:
            Optional[Dict[str, float]]: 计算得到的metrics字典，如果没有计算则返回None
        """
        if not self.enable_metrics:
            return None

        self.reset()

        pred_mask_list = inference_results.get("pred_mask")
        gt_mask_list = inference_results.get("gt_mask")
        cellprob_list = inference_results.get("cell_probability")

        if pred_mask_list is None:
            self.logger.warning("results中缺少pred_mask")
            return None

        if gt_mask_list is None:
            self.logger.warning("results中缺少gt_mask")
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
            self.logger.warning(f"pred_mask和gt_mask列表长度不匹配: pred={len(pred_mask_list)}, gt={len(gt_mask_list)}")
            return None

        failed_samples = 0
        skipped_samples = 0
        
        for idx, (pred_mask, gt_mask) in enumerate(zip(pred_mask_list, gt_mask_list)):
            try:
                gt_mask = self._load_mask_if_needed(gt_mask)
                pred_mask = self._to_numpy_label(pred_mask)
                gt_mask = self._to_numpy_label(gt_mask)
                if pred_mask.ndim > 2:
                    pred_mask = pred_mask.squeeze()
                if gt_mask.ndim > 2:
                    gt_mask = gt_mask.squeeze()

                if pred_mask.ndim != 2 or gt_mask.ndim != 2:
                    self.logger.warning(f"样本 {idx}: pred_mask或gt_mask的维度不正确: pred={pred_mask.ndim}, gt={gt_mask.ndim}")
                    skipped_samples += 1
                    continue

                cellprob = None
                if cellprob_list is not None and idx < len(cellprob_list):
                    cellprob = cellprob_list[idx]
                    if isinstance(cellprob, torch.Tensor):
                        cellprob = cellprob.detach().cpu().numpy()
                    cellprob = np.array(cellprob)
                    if cellprob.ndim > 2:
                        cellprob = cellprob.squeeze()
                    if cellprob.shape != pred_mask.shape:
                        self.logger.warning(f"样本 {idx}: cellprob形状与pred_mask不匹配，跳过使用cellprob")
                        cellprob = None

                self.update(pred_mask, gt_mask, cellprob=cellprob)

            except Exception as e:
                failed_samples += 1
                self.logger.warning(f"处理样本 {idx} 时出错: {e}")
                continue

        # 记录处理统计信息
        total_samples = len(pred_mask_list)
        successful_samples = total_samples - failed_samples - skipped_samples
        
        if failed_samples > 0 or skipped_samples > 0:
            self.logger.info(
                f"样本处理统计: 总计={total_samples}, "
                f"成功={successful_samples}, "
                f"失败={failed_samples}, "
                f"跳过={skipped_samples}"
            )

        if successful_samples == 0:
            self.logger.warning("没有成功处理的样本，无法计算metrics")
            return None

        return self.compute()

    def _load_mask_if_needed(self, mask: Union[np.ndarray, str, Path]) -> np.ndarray:
        """如果需要，从文件路径加载mask

        Args:
            mask: mask数组、文件路径字符串或Path对象

        Returns:
            np.ndarray: mask数组
        """
        if isinstance(mask, np.ndarray):
            return mask

        mask_path = Path(mask) if isinstance(mask, str) else mask

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask文件不存在: {mask_path}")

        try:
            suffix = mask_path.suffix.lower()
            if suffix in [".tif", ".tiff"]:
                mask_array = tifffile.imread(str(mask_path))
            elif suffix == ".npy":
                mask_array = np.load(mask_path)
            elif suffix in [".png", ".jpg", ".jpeg"]:
                mask_array = np.array(Image.open(mask_path))
            else:
                mask_array = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                if mask_array is None:
                    raise ValueError(f"不支持的文件格式: {suffix}")

            if mask_array.ndim > 2:
                mask_array = mask_array.squeeze()
                if mask_array.ndim == 3:
                    mask_array = mask_array[:, :, 0]

            return mask_array.astype(np.int32)

        except Exception as e:
            raise RuntimeError(f"加载mask文件失败 {mask_path}: {e}")


    def compute(self) -> Dict[str, float]:
        """计算平均值和标准差
        
        Returns:
            Dict[str, float]: 包含以下格式的字典：
                - {metric_name}: mean值（向后兼容）
                - {metric_name}_mean: mean值
                - {metric_name}_std: std值
        """
        res = {}
        for k, v_list in self.stats.items():
            if v_list:
                mean_val = float(np.mean(v_list))
                std_val = float(np.std(v_list))
                res[k] = mean_val 
                res[f"{k}_mean"] = mean_val  
                res[f"{k}_std"] = std_val    
            else:
                res[k] = 0.0
                res[f"{k}_mean"] = 0.0
                res[f"{k}_std"] = 0.0
        return res

    def _compute_pq_with_greedy(
        self,
        iou_matrix: np.ndarray,
        iou_threshold: float
    ) -> Tuple[int, float]:
        """
        使用贪心策略计算匹配，用于 PQ 计算
        
        Args:
            iou_matrix: (n_p, n_g) IoU 矩阵
            iou_threshold: IoU 阈值
            
        Returns:
            tuple: (tp数量, 匹配的IoU总和)
        """
        n_p, n_g = iou_matrix.shape
        
        if n_p == 0 or n_g == 0:
            return 0, 0.0
        
        tp = 0
        matched_iou_sum = 0.0
        matched_p = set()
        matched_g = set()
        
        row_indices, col_indices = np.where(iou_matrix >= iou_threshold)
        iou_values = iou_matrix[row_indices, col_indices]
        
        sort_indices = np.argsort(iou_values)[::-1]
        
        for i in sort_indices:
            row_idx = row_indices[i]
            col_idx = col_indices[i]
            if row_idx not in matched_p and col_idx not in matched_g:
                tp += 1
                matched_p.add(row_idx)
                matched_g.add(col_idx)
                matched_iou_sum += iou_values[i]
        
        return tp, matched_iou_sum

    def _compute_ap_with_cellprob(
        self, 
        pred_map: np.ndarray, 
        gt_map: np.ndarray, 
        p_ids: np.ndarray, 
        g_ids: np.ndarray, 
        cellprob: np.ndarray,
        iou_threshold: float = 0.5
    ) -> float:
        """
        使用 cellprob 计算 AP@0.5
        
        Args:
            pred_map: 预测mask
            gt_map: 真实mask
            p_ids: 预测实例ID列表
            g_ids: 真实实例ID列表
            cellprob: 细胞概率图
            iou_threshold: IoU阈值（默认0.5）
            
        Returns:
            AP@0.5 值
        """
        n_p, n_g = len(p_ids), len(g_ids)
        
        if n_p == 0:
            return 0.0
        if n_g == 0:
            return 0.0
        
        pred_confidences = []
        for p_id in p_ids:
            mask = (pred_map == p_id)
            if np.any(mask):
                conf = np.mean(cellprob[mask])
                pred_confidences.append(conf)
            else:
                pred_confidences.append(0.0)
        
        pred_confidences = np.array(pred_confidences)
        
        iou_matrix = self._compute_iou_matrix(pred_map, gt_map, p_ids, g_ids)
        
        sorted_indices = np.argsort(pred_confidences)[::-1]
        
        tp = 0
        fp = 0
        matched_g = set()
        precisions = []
        recalls = []
        
        for pred_idx in sorted_indices:
            matched_gt_indices = np.where(iou_matrix[pred_idx, :] >= iou_threshold)[0]
            
            best_match = None
            best_iou = 0.0
            for gt_idx in matched_gt_indices:
                if gt_idx not in matched_g:
                    iou_val = iou_matrix[pred_idx, gt_idx]
                    if iou_val > best_iou:
                        best_iou = iou_val
                        best_match = gt_idx
            
            if best_match is not None:
                tp += 1
                matched_g.add(best_match)
            else:
                fp += 1
            precision = tp / (tp + fp + 1e-6)
            recall = tp / (n_g + 1e-6)
            precisions.append(precision)
            recalls.append(recall)
        
        if len(precisions) == 0:
            return 0.0
        
        max_precision = 0.0
        for i in range(len(precisions) - 1, -1, -1):
            max_precision = max(max_precision, precisions[i])
            precisions[i] = max_precision
        
        ap = 0.0
        for i in range(len(recalls) - 1):
            ap += (recalls[i + 1] - recalls[i]) * precisions[i + 1]
        
        return ap

    def _compute_iou_matrix(self, pred, gt, p_ids, g_ids):
        """使用 bincount 加速计算 IoU 矩阵"""
        n_p, n_g = len(p_ids), len(g_ids)
        matrix = np.zeros((n_p, n_g), dtype=np.float32)

        mask = (pred > 0) & (gt > 0)
        if not np.any(mask): return matrix

        p_sub = pred[mask]
        g_sub = gt[mask]

        scale = g_ids.max() + 1
        hashed = p_sub.astype(np.int64) * scale + g_sub.astype(np.int64)

        u_hashes, counts = np.unique(hashed, return_counts=True)

        p_map = {id: i for i, id in enumerate(p_ids)}
        g_map = {id: i for i, id in enumerate(g_ids)}

        p_areas = np.bincount(pred.ravel())
        g_areas = np.bincount(gt.ravel())

        for h, intersect in zip(u_hashes, counts):
            pid, gid = divmod(h, scale)
            if pid in p_map and gid in g_map:
                r, c = p_map[pid], g_map[gid]
                union = p_areas[pid] + g_areas[gid] - intersect
                matrix[r, c] = intersect / union

        return matrix

    def _filter_small_instances(self, mask: np.ndarray, instance_ids: np.ndarray) -> np.ndarray:
        if len(instance_ids) == 0:
            return instance_ids
        
        areas = np.bincount(mask.ravel())
        valid_mask = (instance_ids < len(areas)) & (areas[instance_ids] >= self.min_pixels)
        return instance_ids[valid_mask]

    def _to_numpy_label(self, x):
        """辅助：转为 numpy int32"""
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(np.int32)
        return np.array(x).astype(np.int32)