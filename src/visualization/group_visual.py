"""
用于绘制多个模型之间的对比图工具
"""

from pathlib import Path
import os
import torch
import numpy as np
from PIL import Image
from typing import Union, Dict, Any, Optional, Tuple, List
import wandb
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# 尝试导入必要的图像处理库
try:
    from skimage.segmentation import find_boundaries
    from skimage.color import label2rgb, hsv2rgb

    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False
    find_boundaries = None

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class SegmentationComparator:
    """
    Args:{
        'input': Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
        'mask': Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
        'predictions':
            {
                'net1': {'pred': Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
                            'metrics':{...}},
                'net2': {'pred': Union[np.ndarray, torch.Tensor, Image.Image, str, Path],
                            'metrics': {...}},
                ....
            }
        }

    Mode:
        - 'binary': 传统的二值分割，Mask会被阈值化为 0/1。
        - 'instance': 实例分割，Mask保留整数ID，可视化时使用彩色Mask。
    """

    def __init__(
            self,
            mode: str = 'binary',  # 新增: 'binary' or 'instance'
            threshold: float = 0.5,
            figsize_per_model: tuple = (24, 6),
            force_grayscale: bool = False,
            gt_color: tuple = (0, 1, 0),  # Green
            pred_color: tuple = (1, 0, 0),  # Red
            intersect_color: tuple = (1, 1, 0),  # Yellow
            color_fp: Tuple[float, float, float] = (1, 0, 0),  # Red
            color_fn: Tuple[float, float, float] = (0, 1, 1),  # Cyan
            color_tp: Tuple[float, float, float] = (0, 0.8, 0),  # Green
            color_split: Tuple[float, float, float] = (1, 0.5, 0),  # Orange
            color_merge: Tuple[float, float, float] = (0.8, 0, 0.8),  # Purple
            alpha: float = 0.6,
            iou_threshold: float = 0.5  # 用于实例匹配的IoU阈值
    ):
        self.mode = mode
        self.threshold = threshold
        self.figsize_per_model = figsize_per_model
        self.force_grayscale = force_grayscale
        self.gt_color, self.pred_color, self.intersect_color = gt_color, pred_color, intersect_color
        self.color_fp, self.color_fn, self.color_tp = color_fp, color_fn, color_tp
        self.color_split, self.color_merge = color_split, color_merge
        self.alpha = alpha
        self.iou_threshold = iou_threshold

        if not SKIMAGE_AVAILABLE:
            print("警告: scikit-image 未安装。边界对比图和彩色实例图将不可用。")

    def _compute_instance_matching(
        self, 
        pred_mask: np.ndarray, 
        gt_mask: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        计算实例级别的匹配和错误类型。
        
        Returns:
            Dict包含以下键值对：
            - 'tp': True Positive 区域 (正确匹配的实例)
            - 'fp': False Positive 区域 (误检的实例)
            - 'fn': False Negative 区域 (漏检的实例)
            - 'split': Split Error 区域 (一个GT被分割成多个Pred)
            - 'merge': Merge Error 区域 (多个GT被合并成一个Pred)
        """
        # 获取实例ID
        pred_ids = np.unique(pred_mask)
        pred_ids = pred_ids[pred_ids != 0]
        gt_ids = np.unique(gt_mask)
        gt_ids = gt_ids[gt_ids != 0]
        
        # 初始化错误区域
        h, w = gt_mask.shape
        tp_mask = np.zeros((h, w), dtype=bool)
        fp_mask = np.zeros((h, w), dtype=bool)
        fn_mask = np.zeros((h, w), dtype=bool)
        split_mask = np.zeros((h, w), dtype=bool)
        merge_mask = np.zeros((h, w), dtype=bool)
        
        if len(gt_ids) == 0 and len(pred_ids) == 0:
            return {'tp': tp_mask, 'fp': fp_mask, 'fn': fn_mask, 'split': split_mask, 'merge': merge_mask}
        
        if len(gt_ids) == 0:
            # 所有预测都是FP
            fp_mask = (pred_mask > 0)
            return {'tp': tp_mask, 'fp': fp_mask, 'fn': fn_mask, 'split': split_mask, 'merge': merge_mask}
        
        if len(pred_ids) == 0:
            # 所有GT都是FN
            fn_mask = (gt_mask > 0)
            return {'tp': tp_mask, 'fp': fp_mask, 'fn': fn_mask, 'split': split_mask, 'merge': merge_mask}
        
        # 计算IoU矩阵
        iou_matrix = np.zeros((len(gt_ids), len(pred_ids)))
        eps = 1e-12
        
        for i, gt_id in enumerate(gt_ids):
            gt_inst = (gt_mask == gt_id)
            gt_area = gt_inst.sum()
            
            for j, pred_id in enumerate(pred_ids):
                pred_inst = (pred_mask == pred_id)
                pred_area = pred_inst.sum()
                
                intersection = (gt_inst & pred_inst).sum()
                union = gt_area + pred_area - intersection
                
                iou = intersection / (union + eps)
                iou_matrix[i, j] = iou
        
        # 贪婪匹配
        valid_matrix = iou_matrix.copy()
        valid_matrix[valid_matrix < self.iou_threshold] = 0
        
        matched_gt_indices = set()
        matched_pred_indices = set()
        gt_to_preds = {}  # GT索引 -> 匹配的Pred索引列表（用于检测Split）
        pred_to_gts = {}  # Pred索引 -> 匹配的GT索引列表（用于检测Merge）
        
        while True:
            max_iou = valid_matrix.max()
            if max_iou == 0:
                break
            
            # 找到最大IoU的位置
            gt_idx, pred_idx = np.unravel_index(valid_matrix.argmax(), valid_matrix.shape)
            
            if valid_matrix[gt_idx, pred_idx] >= self.iou_threshold:
                matched_gt_indices.add(gt_idx)
                matched_pred_indices.add(pred_idx)
                
                # 记录匹配关系
                if gt_idx not in gt_to_preds:
                    gt_to_preds[gt_idx] = []
                gt_to_preds[gt_idx].append(pred_idx)
                
                if pred_idx not in pred_to_gts:
                    pred_to_gts[pred_idx] = []
                pred_to_gts[pred_idx].append(gt_idx)
                
                # 标记TP区域（匹配的实例重叠部分）
                gt_id = gt_ids[gt_idx]
                pred_id = pred_ids[pred_idx]
                tp_mask |= ((gt_mask == gt_id) & (pred_mask == pred_id))
            
            # 移除已匹配的行和列
            valid_matrix[gt_idx, :] = 0
            valid_matrix[:, pred_idx] = 0
        
        # 检测Split和Merge错误
        # 使用较低的阈值来检测Split/Merge（即使IoU不够高，只要有显著重叠就认为可能有问题）
        split_merge_threshold = 0.1  # 用于检测Split/Merge的较低阈值
        
        # 检测Split错误：一个GT被分割成多个Pred
        for gt_idx, gt_id in enumerate(gt_ids):
            # 检查有多少个Pred与这个GT有显著重叠
            overlaps = iou_matrix[gt_idx, :] > split_merge_threshold
            num_overlaps = overlaps.sum()
            
            if num_overlaps > 1:
                # Split错误：一个GT被分割成多个Pred
                # 标记整个GT实例（除了TP部分）
                gt_inst = (gt_mask == gt_id)
                split_mask |= (gt_inst & ~tp_mask)
            elif gt_idx not in matched_gt_indices:
                # 未匹配的GT是FN
                fn_mask |= (gt_mask == gt_id)
        
        # 检测Merge错误：多个GT被合并成一个Pred
        for pred_idx, pred_id in enumerate(pred_ids):
            # 检查有多少个GT与这个Pred有显著重叠
            overlaps = iou_matrix[:, pred_idx] > split_merge_threshold
            num_overlaps = overlaps.sum()
            
            if num_overlaps > 1:
                # Merge错误：多个GT被合并成一个Pred
                # 标记整个Pred实例（除了TP部分）
                pred_inst = (pred_mask == pred_id)
                merge_mask |= (pred_inst & ~tp_mask)
            elif pred_idx not in matched_pred_indices:
                # 未匹配的Pred是FP
                fp_mask |= (pred_mask == pred_id)
        
        # 从TP中排除Split和Merge区域（避免重复标记）
        tp_mask = tp_mask & ~split_mask & ~merge_mask
        
        return {
            'tp': tp_mask,
            'fp': fp_mask,
            'fn': fn_mask,
            'split': split_mask,
            'merge': merge_mask
        }

    def _format_metric(self, value: Any) -> str:
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return "N/A"
        return f"{value:.4f}"

    def _cellpose_style_overlay(self, image, mask):
        """生成类 Cellpose 的 HSV 风格叠加图 (保留原图纹理)"""
        if mask is None or mask.max() == 0:
            if image.ndim == 2: return np.stack([image] * 3, axis=-1)
            return image

        # 1. 准备 Intensity (Value)
        if image.ndim == 3:
            image_gray = np.mean(image, axis=2)
        else:
            image_gray = image

        # 归一化并稍微提亮
        image_gray = image_gray.astype(np.float32)
        if image_gray.max() > 1: image_gray /= 255.0
        image_gray = np.clip(image_gray * 1.5, 0, 1)

        # 2. 准备 HSV
        H_map, W_map = mask.shape
        hsv = np.zeros((H_map, W_map, 3), dtype=np.float32)
        hsv[..., 2] = image_gray  # V = Intensity
        hsv[..., 1] = 1.0  # S = Saturation (Max)

        # 3. 生成随机颜色 (Hue)
        max_id = int(mask.max())
        hue_lookup = np.zeros(max_id + 1, dtype=np.float32)
        hues = np.linspace(0, 1, max_id + 1)
        np.random.shuffle(hues)
        hue_lookup[1:] = hues[1:]  # 背景保持 0

        hsv[..., 0] = hue_lookup[mask]  # H = ID Color
        hsv[mask == 0, 1] = 0  # 背景 Saturation = 0 (黑白)

        return hsv2rgb(hsv)

    def _prepare_image_for_plotting(
            self,
            img_input: Any,
            is_mask: bool = False,
            target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        # --- 1. 加载数据 ---
        if isinstance(img_input, (str, Path)):
            try:
                with Image.open(img_input) as img_pil:
                    img_array = np.array(img_pil)
            except Exception as e:
                raise ValueError(f"无法打开图像文件: {img_input}. 错误: {e}")
        elif isinstance(img_input, Image.Image):
            img_array = np.array(img_input)
        elif isinstance(img_input, torch.Tensor):
            tensor = img_input.cpu().detach()
            if tensor.ndim == 3 and tensor.shape[0] in [1, 3, 4]:
                tensor = tensor.permute(1, 2, 0)
            img_array = tensor.numpy()
        elif isinstance(img_input, np.ndarray):
            img_array = img_input.copy()
        else:
            raise TypeError(f"不支持的输入类型: {type(img_input)}")

        img_array = np.squeeze(img_array)

        # 处理 Mask 通道
        if is_mask and img_array.ndim == 3:
            # 如果是 RGB mask，尝试转单通道 (通常不推荐，但为了兼容)
            if img_array.shape[-1] in [3, 4]:
                print("警告: 输入的 Mask 是多通道的，取第一个通道作为 Label。")
                img_array = img_array[..., 0]

        # 处理 RGB 图像转灰度 (仅针对 input image)
        is_rgb = img_array.ndim == 3 and img_array.shape[-1] == 3
        if not is_mask and is_rgb and self.force_grayscale:
            img_array = np.mean(img_array, axis=-1)

        # --- 2. Resize ---
        current_shape = (img_array.shape[0], img_array.shape[1])
        if target_size and current_shape != target_size:
            target_wh = (target_size[1], target_size[0])
            if CV2_AVAILABLE:
                # Mask 用最近邻，Image 用线性/Lanczos
                interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LANCZOS4
                img_array = cv2.resize(img_array, target_wh, interpolation=interp)
            else:
                img_pil = Image.fromarray(img_array)
                resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.LANCZOS
                img_pil = img_pil.resize(target_wh, resample=resample)
                img_array = np.array(img_pil)

        # --- 3. 格式化输出 ---
        if is_mask:
            if self.mode == 'instance':
                return img_array.astype(int)
            else:
                # Binary 模式下进行阈值处理
                if np.issubdtype(img_array.dtype, np.floating):
                    return img_array > self.threshold
                else:
                    return img_array > 0
        else:
            # 图像归一化 [0, 1]
            if img_array.dtype == bool:
                return img_array.astype(np.float32)
            if np.issubdtype(img_array.dtype, np.integer):
                max_val = 255 if img_array.max() > 1 else 1
                return img_array.astype(np.float32) / max_val
            return img_array.astype(np.float32)

    def plot_detailed_comparison(
            self,
            data: Dict[str, Any],
            output_mode: str = 'show',
            save_path: Optional[str] = None
    ) -> Optional[Any]:
        if output_mode == 'wandb' and wandb is None:
            print("错误: wandb 未安装。")
            return None
        if not SKIMAGE_AVAILABLE:
            print("错误: scikit-image 未安装，无法绘图。")
            return None

        try:
            # 准备数据
            input_img = self._prepare_image_for_plotting(data['input'], is_mask=False)
            target_size = input_img.shape[:2]  # H, W

            # 归一化用于显示的底图
            input_img_norm = input_img.copy()
            if input_img_norm.max() > 1: input_img_norm /= 255.0

            # 转RGB用于绘图
            if input_img_norm.ndim == 2:
                input_rgb = np.stack([input_img_norm] * 3, axis=-1)
            else:
                input_rgb = input_img_norm

            gt_mask = self._prepare_image_for_plotting(data['mask'], is_mask=True, target_size=target_size)

            predictions = data.get('predictions', {})
            num_models = len(predictions)
            if num_models == 0:
                print("警告: predictions 为空。")
                return None

            n_rows, n_cols = num_models + 1, 4
            fig, axes = plt.subplots(n_rows, n_cols,
                                     figsize=(self.figsize_per_model[0], self.figsize_per_model[1] * n_rows),
                                     constrained_layout=True)
            if n_rows == 1: axes = np.expand_dims(axes, axis=0)

            # --- 第一行：Ground Truth ---
            # Col 1: Input
            axes[0, 0].imshow(input_rgb)
            axes[0, 0].set_title('Input Image')

            # Col 2: GT Mask (Instance Color or Binary)
            if self.mode == 'instance':
                gt_display = self._cellpose_style_overlay(input_img_norm, gt_mask)
                axes[0, 1].imshow(gt_display)
                axes[0, 1].set_title('Ground Truth (Instance Overlay)')
            else:
                axes[0, 1].imshow(gt_mask, cmap='viridis')
                axes[0, 1].set_title('Ground Truth (Binary Mask)')

            # Col 3: GT Boundary
            # find_boundaries 对整数 Label 依然有效，能画出粘连边界
            gt_boundaries = find_boundaries(gt_mask, mode='thick')
            gt_boundary_overlay = input_rgb.copy()
            gt_boundary_overlay[gt_boundaries > 0] = self.gt_color
            axes[0, 2].imshow(gt_boundary_overlay)
            axes[0, 2].set_title('Ground Truth (Boundary)')

            axes[0, 3].axis('off')  # 第一行第四列留空

            wandb_caption = "Segmentation Comparison:"

            # --- 后续行：模型预测 ---
            for i, (model_name, results) in enumerate(predictions.items()):
                row_idx = i + 1
                ax_boundary, ax_mask, ax_pred_boundary, ax_err_map = axes[row_idx]
                metrics = results.get('metrics', {})

                # 获取预测 Mask (Instance 模式下为 Int, Binary 下为 Bool)
                pred_raw = self._prepare_image_for_plotting(results['pred'], is_mask=True, target_size=target_size)

                # --- 列1: Boundary Comparison (GT vs Pred) ---
                pred_boundaries = find_boundaries(pred_raw, mode='thick')
                intersection = np.logical_and(gt_boundaries, pred_boundaries)

                combined_boundary_img = input_rgb.copy() * 0.5  # 压暗背景
                combined_boundary_img[gt_boundaries > 0] = self.gt_color  # Green
                combined_boundary_img[pred_boundaries > 0] = self.pred_color  # Red
                combined_boundary_img[intersection > 0] = self.intersect_color  # Yellow (Overlap)

                dice_str = self._format_metric(metrics.get("dice") or metrics.get("map_50"))  # 尝试获取Dice或mAP
                iou_str = self._format_metric(metrics.get("iou") or metrics.get("map_75"))

                ax_boundary.imshow(combined_boundary_img)
                ax_boundary.set_title(f'{model_name}\nBoundaries (GT:G, Pred:R)', fontsize=10)

                # --- 列2: Prediction Mask (Overlay) ---
                if self.mode == 'instance':
                    pred_display = self._cellpose_style_overlay(input_img_norm, pred_raw)
                    ax_mask.imshow(pred_display)
                else:
                    ax_mask.imshow(pred_raw, cmap='viridis')
                ax_mask.set_title(f'Pred Mask\nMetric1: {dice_str} | Metric2: {iou_str}')

                # --- 列3: Prediction Boundary Only ---
                pred_boundary_overlay = input_rgb.copy()
                pred_boundary_overlay[pred_boundaries > 0] = self.pred_color
                ax_pred_boundary.imshow(pred_boundary_overlay)
                ax_pred_boundary.set_title(f'Pred Boundary Only')

                # --- 列4: Error Map ---
                if self.mode == 'instance':
                    # 实例分割模式：计算实例级别的错误
                    error_masks = self._compute_instance_matching(pred_raw, gt_mask)
                    
                    mixed_image = input_rgb.copy()
                    overlay = np.zeros_like(mixed_image)
                    
                    # 按优先级顺序绘制（后面的会覆盖前面的）
                    overlay[error_masks['tp']] = self.color_tp  # Green - 正确匹配
                    overlay[error_masks['fn']] = self.color_fn  # Cyan - 漏检
                    overlay[error_masks['fp']] = self.color_fp  # Red - 误检
                    overlay[error_masks['split']] = self.color_split  # Orange - Split错误
                    overlay[error_masks['merge']] = self.color_merge  # Purple - Merge错误
                    
                    # 混合
                    mix_mask = (error_masks['tp'] | error_masks['fp'] | error_masks['fn'] | 
                               error_masks['split'] | error_masks['merge'])
                    if mix_mask.any():
                        mixed_image[mix_mask] = (1 - self.alpha) * mixed_image[mix_mask] + self.alpha * overlay[mix_mask]
                    
                    ax_err_map.imshow(mixed_image)
                    
                    # 计算各错误类型的像素比例
                    total_pixels = np.sum(mix_mask) + 1e-6
                    tp_pct = np.sum(error_masks['tp']) / total_pixels
                    fp_pct = np.sum(error_masks['fp']) / total_pixels
                    fn_pct = np.sum(error_masks['fn']) / total_pixels
                    split_pct = np.sum(error_masks['split']) / total_pixels
                    merge_pct = np.sum(error_masks['merge']) / total_pixels
                    
                    legend_elements = [
                        Patch(facecolor=self.color_tp, label=f'TP ({tp_pct:.1%})'),
                        Patch(facecolor=self.color_fp, label=f'FP ({fp_pct:.1%})'),
                        Patch(facecolor=self.color_fn, label=f'FN ({fn_pct:.1%})'),
                        Patch(facecolor=self.color_split, label=f'Split ({split_pct:.1%})'),
                        Patch(facecolor=self.color_merge, label=f'Merge ({merge_pct:.1%})'),
                    ]
                    ax_err_map.legend(handles=legend_elements, loc='lower right', fontsize='x-small')
                    ax_err_map.set_title(f'Instance Error Map')
                else:
                    # 二值分割模式：使用原来的逻辑
                    gt_binary = (gt_mask > 0)
                    pred_binary = (pred_raw > 0)

                    false_positive = pred_binary & ~gt_binary  # 背景被预测为前景
                    false_negative = ~pred_binary & gt_binary  # 前景没被预测出来
                    true_positive = pred_binary & gt_binary  # 重叠部分

                    mixed_image = input_rgb.copy()
                    # 创建彩色遮罩层
                    overlay = np.zeros_like(mixed_image)
                    overlay[false_positive] = self.color_fp  # Red
                    overlay[false_negative] = self.color_fn  # Cyan/Blue
                    overlay[true_positive] = self.color_tp  # Green

                    # 混合
                    mix_mask = (false_positive | false_negative | true_positive)
                    if mix_mask.any():
                        mixed_image[mix_mask] = (1 - self.alpha) * mixed_image[mix_mask] + self.alpha * overlay[mix_mask]

                    ax_err_map.imshow(mixed_image)

                    # 计算前景像素比例
                    total_pixels = np.sum(mix_mask) + 1e-6
                    tp_pct = np.sum(true_positive) / total_pixels
                    fp_pct = np.sum(false_positive) / total_pixels
                    fn_pct = np.sum(false_negative) / total_pixels

                    legend_elements = [
                        Patch(facecolor=self.color_tp, label=f'FG Match ({tp_pct:.1%})'),
                        Patch(facecolor=self.color_fp, label=f'False Pos ({fp_pct:.1%})'),
                        Patch(facecolor=self.color_fn, label=f'False Neg ({fn_pct:.1%})'),
                    ]
                    ax_err_map.legend(handles=legend_elements, loc='lower right', fontsize='x-small')
                    ax_err_map.set_title(f'Foreground Error Map')

                wandb_caption += f" {model_name}: M1={dice_str}, M2={iou_str};"

            for ax in axes.flatten():
                ax.axis('off')

            if output_mode == 'show':
                plt.show()
            elif output_mode == 'save':
                if save_path:
                    fig.savefig(save_path, bbox_inches='tight', dpi=150)
                else:
                    print("错误: output_mode='save' 需要 save_path")
            elif output_mode == 'wandb':
                wandb_image = wandb.Image(fig, caption=wandb_caption)
                plt.close(fig)
                return wandb_image
            plt.close(fig)

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"生成图像时出错: {e}")
            if 'fig' in locals(): plt.close(fig)
            return None


def plot_model_summary(results_dict: Dict[str, Dict[str, Union[List[float], float]]],
                       title: str = "Model Performance Comparison",
                       special_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
                       axis_labels: Optional[List[str]] = None
                       ):
    """
    一体化函数：直接从模型结果字典创建并绘制分组柱状图。

    该函数集成了数据转换和绘图逻辑，为每个指标使用独立的Y轴，并允许为
    特定指标自定义Y轴范围。此版本优化了数据解析逻辑，使其更健壮和清晰。

    Args:
        results_dict (dict): 您的原始数据格式，例如：
            {
                'model1': {'dice': [0.9, 0.05], 'iou': [0.85]}, # 支持 [mean, std] 和 [mean]
                'model2': {'dice': 0.92, 'iou': [0.88, 0.04]}  # 也支持单个数字
            }

        title (str, optional): 图表的总标题. 默认为 "Model Performance Comparison".

        special_ranges (dict, optional): 为特定指标指定Y轴范围的字典。
            键为小写的指标名，值为一个 (min, max) 元组。例如：
            {'dice': (0.5, 1.0), 'iou': (0.5, 1.0)}

    Returns:
        wandb.Image or matplotlib.figure.Figure:
            如果 wandb 已安装并初始化，则返回可直接上传的 wandb.Image 对象。
            否则返回 Matplotlib 的 Figure 对象。
            如果没有数据可供绘图，则返回 None。
    """

    def _parse_metric_value(value: Optional[Union[list, tuple, float, int]]) -> Tuple[float, float]:
        """从输入值中解析出均值和标准差。"""
        if isinstance(value, (list, tuple)):
            if len(value) >= 2:
                return float(value[0]), float(value[1])
            elif len(value) == 1:
                return float(value[0]), 0.0
        elif isinstance(value, (int, float)):
            return float(value), 0.0
        # 如果 value 是 None 或空列表/元组，返回 (0.0, 0.0)
        return 0.0, 0.0

    if not results_dict:
        print("输入的 results_dict 为空，无法绘图。")
        return None

    model_names = list(results_dict.keys())
    if not model_names:
        print("未在 results_dict 中找到任何模型，无法绘图。")
        return None
    
    # 使用自定义标签或默认使用模型名
    display_labels = axis_labels if axis_labels is not None else model_names
    if len(display_labels) != len(model_names):
        print(f"警告: axis_labels 数量 ({len(display_labels)}) 与模型数量 ({len(model_names)}) 不匹配，使用默认模型名。")
        display_labels = model_names

    all_metrics = sorted(list(set(
        metric for model_data in results_dict.values() for metric in model_data.keys()
    )))

    if not all_metrics:
        print("未在 results_dict 中找到任何指标，无法绘图。")
        return None

    means_dict = {metric: [] for metric in all_metrics}
    stds_dict = {metric: [] for metric in all_metrics}

    for metric in all_metrics:
        for model in model_names:
            metric_val = results_dict.get(model, {}).get(metric)
            mean, std = _parse_metric_value(metric_val)
            means_dict[metric].append(mean)
            stds_dict[metric].append(std)

    num_models = len(model_names)
    num_metrics = len(all_metrics)

    cols = min(3, num_metrics)
    rows = (num_metrics + cols - 1) // cols

    fig_w = max(12, cols * 4.5)
    fig_h = max(7, rows * 4.5) # 稍微增加行高，避免标题重叠
    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h), squeeze=False)
    axes = axes.flatten()
    cmap = plt.colormaps.get('tab10')
    colors = [cmap(i) for i in range(num_models)]

    for idx, metric in enumerate(all_metrics):
        ax = axes[idx]
        means = np.array(means_dict[metric])
        stds = np.array(stds_dict[metric])

        x = np.arange(num_models)
        
        for j, model in enumerate(model_names):
            ax.bar(x[j], means[j], yerr=stds[j], width=0.4,
                   capsize=5, color=colors[j], edgecolor="black", linewidth=0.7,
                   label=model if idx == 0 else "")
        ax.set_title(metric.capitalize(), fontsize=14, weight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(display_labels, rotation=25, ha='right', fontsize=10)
        ax.set_ylabel("Score", fontsize=11)
        ax.grid(axis='y', linestyle='--', alpha=0.7)

        if special_ranges and metric.lower() in special_ranges:
            ax.set_ylim(special_ranges[metric.lower()])
        else:
            y_max = (means + stds).max() if len(means) > 0 else 1.0
            y_min = (means - stds).min() if len(means) > 0 else 0.0
            padding = (y_max - y_min) * 0.1 if (y_max - y_min) > 1e-6 else 0.1
            ax.set_ylim(max(0, y_min - padding), y_max + padding)
        
        # 在柱状图上添加 mean±std 数值标签（在设置 ylim 之后）
        y_lim = ax.get_ylim()
        y_range = y_lim[1] - y_lim[0]
        for j, model in enumerate(model_names):
            if stds[j] > 0:
                label_text = f'{means[j]:.3f}±{stds[j]:.3f}'
            else:
                label_text = f'{means[j]:.3f}'
            # 标签位置：柱状图顶部 + 误差条 + 一点间距
            label_y = means[j] + stds[j] + y_range * 0.02
            ax.text(x[j], label_y, label_text, ha='center', va='bottom', 
                   fontsize=9, rotation=0)

    for k in range(num_metrics, len(axes)):
        axes[k].axis("off")

    fig.suptitle(title, fontsize=20, weight='bold', y=0.97)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.subplots_adjust(right=0.85)
        fig.legend(handles, labels, title="Models", loc="center right",
                   bbox_to_anchor=(0.98, 0.5), borderaxespad=0.8, fontsize=12,
                   title_fontsize=14)

    plt.tight_layout(rect=[0, 0, 0.9, 0.95]) # 调整tight_layout避免与suptitle和legend冲突

    try:
        if wandb and wandb.run is not None:
            img = wandb.Image(fig)
            plt.close(fig) # 关闭图像，防止在notebook中重复显示
            return img
    except (ImportError, NameError):
        pass
    
    return fig


def plot_score_distribution(
    results_dict: Dict[str, Dict[str, List[float]]],
    bins: Union[Tuple[float, float], Dict[str, Tuple[float, float]]] = (0.6, 0.8),
    axis_labels: Optional[List[str]] = None
):
    """
    为多个模型在多个指标上的得分分布进行可视化。

    Args:
        results_dict (dict): 包含所有模型原始指标得分列表的字典。
            格式: {'model1': {'dice': [0.1, ...], 'iou': [0.2, ...]}, ...}
        
        bins (Union[tuple, dict]): 定义区间的边界。
            - tuple: e.g., (0.6, 0.8)。所有指标统一使用此设置。
            - dict: e.g., {'dice': (0.7, 0.9), 'hausdorff': (20, 50)}。
              为指定的指标设置专属区间，字典中未包含的指标将被跳过。
        
        axis_labels (list, optional): 自定义横坐标标签列表。如果提供，将使用这些标签
            替代模型名称作为横坐标显示。数量必须与 results_dict 中的模型数量一致。
            如果不提供，则使用模型名称作为横坐标标签。

    Returns:
        dict: 一个字典，键是指标名 (str)，值是对应的 wandb.Image对象。
    """
    if not results_dict:
        print("输入的 results_dict 为空。")
        return {}
    
    model_names = list(results_dict.keys())
    if not model_names:
        print("未在 results_dict 中找到任何模型。")
        return {}
    
    # 使用自定义标签或默认使用模型名
    display_labels = axis_labels if axis_labels is not None else model_names
    if len(display_labels) != len(model_names):
        print(f"警告: axis_labels 数量 ({len(display_labels)}) 与模型数量 ({len(model_names)}) 不匹配，使用默认模型名。")
        display_labels = model_names
    
    metric_names = list(results_dict[model_names[0]].keys())
    generated_objects = {}

    # 为每一个指标生成一张图
    for metric in metric_names:
        current_bins = None
        if isinstance(bins, dict):
            if metric in bins:
                current_bins = bins[metric]
            else:
                print(f"提示：在bins字典中未找到指标'{metric}'的设置，将跳过此图的生成。")
                continue # 跳过当前循环，处理下一个指标
        else: 
            current_bins = bins

        is_metric_data_present = any(
            metric in model_data and model_data[metric] 
            for model_data in results_dict.values()
        )
        if not is_metric_data_present:
            print(f"提示：所有模型在指标 '{metric}' 上都没有提供有效的得分数据，跳过绘图。")
            continue

        labels = [f'< {current_bins[0]}', f'{current_bins[0]} - {current_bins[1]}', f'> {current_bins[1]}']
        num_bins = len(labels)
        
        # 统计每个模型在各个区间的样本数
        binned_counts = {name: [0] * num_bins for name in model_names}
        for model_name, model_data in results_dict.items():
            if metric not in model_data:
                continue
            scores = model_data[metric]
            for score in scores:
                if score < current_bins[0]:
                    binned_counts[model_name][0] += 1
                elif current_bins[0] <= score < current_bins[1]:
                    binned_counts[model_name][1] += 1
                else:
                    binned_counts[model_name][2] += 1
        
        # 绘制分组柱状图
        x = np.arange(len(model_names))
        width = 0.25
        fig, ax = plt.subplots(figsize=(14, 8))
        colors = ['salmon', 'skyblue', 'lightgreen']
        
        for i in range(num_bins):
            offset = width * (i - (num_bins - 1) / 2)
            counts = [binned_counts[name][i] for name in model_names]
            rects = ax.bar(x + offset, counts, width, label=labels[i], color=colors[i])
            ax.bar_label(rects, padding=3)

        # 美化图表
        ax.set_ylabel('Number of Images', fontsize=14)
        ax.set_title(f'Model Score Distribution for the {metric.title()} Metric (Bin: {current_bins})', fontsize=16)
        ax.set_xticks(x)
        ax.set_xticklabels(display_labels, rotation=25, ha="right", fontsize=11)
        ax.legend(title="Score Range")
        fig.tight_layout()
        generated_objects[metric] = wandb.Image(fig)
        plt.close(fig)
            
    return generated_objects
