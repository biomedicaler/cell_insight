"""
用于绘制多个模型之间的对比图工具
"""

from pathlib import Path
import os
import torch
import numpy as np
from PIL import Image
from typing import Union, Dict, Any, Optional, Tuple, List
from skimage.segmentation import find_boundaries
import wandb
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import torchvision.transforms.functional as TF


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
        # 'input','mask','predictions','pred','metrics'均为必需键

    - 图像输入 (is_mask=False):
        * numpy.ndarray:
            - 灰度图: (H, W), dtype=float32 [0,1] 或 uint8 [0,255]
            - 彩色图: (H, W, 3) 或 (H, W, 4), dtype 同上
        * torch.Tensor:
            - (C, H, W), C=1 或 3, float32 [0,1]
        * PIL.Image:
            - 模式 "L" (灰度) 或 "RGB"
        * str / pathlib.Path:
            - 指向图片文件路径 (png/jpg/tif 等)

        输出: numpy.ndarray, float32, shape=(H,W) 或 (H,W,3)，范围 [0,1]

    - 掩码输入 (is_mask=True):
        * numpy.ndarray:
            - bool: (H, W)，布尔掩码
            - uint8/int: (H, W)，值为 0/1 或 0/255
            - float: (H, W)，概率图 [0,1]，会根据 threshold 转为 bool
        * torch.Tensor:
            - (H, W) 或 (1, H, W)，值范围同上
        * PIL.Image:
            - 模式 "L"，灰度，值 0 或 255
        * str / pathlib.Path:
            - 指向掩码文件路径

        输出: numpy.ndarray, bool, shape=(H,W)
    """

    def __init__(
            self,
            threshold: float = 0.5,
            figsize_per_model: tuple = (24, 6),
            force_grayscale: bool = False,
            gt_color: tuple = (0, 1, 0),
            pred_color: tuple = (1, 0, 0),
            intersect_color: tuple = (1, 1, 0),
            color_fp: Tuple[float, float, float] = (1, 0, 0),
            color_fn: Tuple[float, float, float] = (0, 1, 1),
            color_tp: Tuple[float, float, float] = (0, 0.8, 0),
            alpha: float = 0.6
    ):
        self.threshold = threshold
        self.figsize_per_model = figsize_per_model
        self.force_grayscale = force_grayscale
        # 边界图样式
        self.gt_color, self.pred_color, self.intersect_color = gt_color, pred_color, intersect_color
        # 误差图样式
        self.color_fp, self.color_fn, self.color_tp, self.alpha = color_fp, color_fn, color_tp, alpha

        if find_boundaries is None:
            print("警告: scikit-image 未安装 (pip install scikit-image)。边界对比图将不可用。")

    def _format_metric(self, value: Any) -> str:
        """安全地格式化指标，处理 None 和 nan。"""
        if value is None or not np.isfinite(value):
            return "N/A"
        return f"{value:.4f}"

    def _prepare_image_for_plotting(
        self,
        img_input: Any,
        is_mask: bool = False,
        target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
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
        if img_array.ndim < 2:
            raise ValueError("输入图像至少需要是二维的。")

        if is_mask and img_array.ndim == 3 and img_array.shape[-1] in [3, 4]:
            img_array = img_array[..., 0]

        is_rgb = img_array.ndim == 3 and img_array.shape[-1] == 3
        if is_rgb and self.force_grayscale:
            if np.issubdtype(img_array.dtype, np.floating):
                weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
                img_array = np.dot(img_array[..., :3], weights)
            else:
                img_array = ((img_array[..., 0].astype(np.uint32) * 299 +
                              img_array[..., 1].astype(np.uint32) * 587 +
                              img_array[..., 2].astype(np.uint32) * 114) // 1000).astype(np.uint8)

        current_shape = (img_array.shape[0], img_array.shape[1])
        if target_size and current_shape != target_size:
            target_wh = (target_size[1], target_size[0])
            if CV2_AVAILABLE:
                interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_LANCZOS4
                img_array = cv2.resize(img_array, target_wh, interpolation=interpolation)
            else:
                img_pil = Image.fromarray(img_array)
                resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.LANCZOS
                img_pil = img_pil.resize(target_wh, resample=resample)
                img_array = np.array(img_pil)
        if is_mask:
            if np.issubdtype(img_array.dtype, np.floating):
                return img_array > self.threshold
            else:
                if img_array.max() <= 1:
                    return img_array > 0
                else:
                    return img_array > 128
        else:
            if img_array.dtype == bool:
                return img_array.astype(np.float32)
            if np.issubdtype(img_array.dtype, np.integer):
                max_value = np.iinfo(img_array.dtype).max
                if max_value == 0: return img_array.astype(np.float32)
                return img_array.astype(np.float32) / max_value
            if np.issubdtype(img_array.dtype, np.floating):
                if img_array.max() > 1.0:
                    img_array = img_array / 255.0
                return img_array.astype(np.float32)
            raise TypeError(f"无法处理的图像数据类型: {img_array.dtype}")

    def plot_detailed_comparison(
            self,
            data: Dict[str, Any],
            output_mode: str = 'show',
            save_path: Optional[str] = None
    ) -> Optional[Any]:
        if output_mode == 'wandb' and wandb is None:
            print("错误: wandb 未安装。请运行 'pip install wandb'。")
            return None
        if find_boundaries is None:
            print("错误: scikit-image 未安装，无法绘制边界对比图。")
            return None
        try:
            input_img = self._prepare_image_for_plotting(data['input'], is_mask=False)
            target_size = input_img.shape[:2]  # (H, W)
            gt_mask = self._prepare_image_for_plotting(data['mask'], is_mask=True, target_size=target_size)
            predictions = data.get('predictions', {})
            num_models = len(predictions)

            if num_models == 0:
                print("警告: 'predictions' 字典为空，无法绘图。")
                return None

            n_rows, n_cols = num_models + 1, 4
            fig, axes = plt.subplots(n_rows, n_cols,
                                     figsize=(self.figsize_per_model[0], self.figsize_per_model[1] * n_rows))
            if n_rows == 1: axes = np.expand_dims(axes, axis=0)

            # 准备RGB背景图
            input_rgb = np.stack([input_img] * 3, axis=-1) if input_img.ndim == 2 else input_img

            # --- 第一行：基准信息 ---
            axes[0, 0].imshow(input_rgb);
            axes[0, 0].set_title('Input Image')
            axes[0, 1].imshow(gt_mask, cmap='viridis');
            axes[0, 1].set_title('Ground Truth (Mask)')
            gt_boundaries = find_boundaries(gt_mask, mode='thick')
            gt_boundary_overlay = input_rgb.copy();
            gt_boundary_overlay[gt_boundaries] = self.gt_color
            axes[0, 2].imshow(gt_boundary_overlay);
            axes[0, 2].set_title('Ground Truth (Boundary)')
            axes[0, 3].axis('off')

            wandb_caption = "Segmentation Comparison:"

            # --- 后续行：模型对比 ---
            for i, (model_name, results) in enumerate(predictions.items()):
                row_idx = i + 1
                ax_boundary, ax_mask, ax_pred_boundary, ax_err_map = axes[row_idx]

                pred_prob_map = self._prepare_image_for_plotting(results['pred'], is_mask=True, target_size=target_size)
                pred_mask = (pred_prob_map > self.threshold)
                metrics = results.get('metrics', {})

                # --- 列1-3：边界对比 ---
                pred_boundaries = find_boundaries(pred_mask, mode='thick')
                intersection = gt_boundaries & pred_boundaries
                combined_boundary_img = input_rgb.copy()
                combined_boundary_img[pred_boundaries] = self.pred_color
                combined_boundary_img[gt_boundaries] = self.gt_color
                combined_boundary_img[intersection] = self.intersect_color

                dice_str, iou_str = self._format_metric(metrics.get("dice")), self._format_metric(metrics.get("iou"))
                title = f'Boundaries (GT:G, Pred:R)\n{model_name}: Dice: {dice_str} | IoU: {iou_str}'
                ax_boundary.imshow(combined_boundary_img)
                ax_boundary.set_title(title, fontsize=10)

                ax_mask.imshow(pred_prob_map, cmap='viridis')
                ax_mask.set_title(f'Prediction Mask ({model_name})')
                
                pred_boundary_overlay = input_rgb.copy()
                pred_boundary_overlay[pred_boundaries] = self.pred_color
                ax_pred_boundary.imshow(pred_boundary_overlay)
                ax_pred_boundary.set_title(f'Prediction Boundary ({model_name})')

                # --- 列4：差异误差图 ---
                false_positive = pred_mask & ~gt_mask
                false_negative = ~pred_mask & gt_mask
                true_positive = pred_mask & gt_mask

                tp_pixels = np.sum(true_positive)
                fp_pixels = np.sum(false_positive)
                fn_pixels = np.sum(false_negative)

                mixed_image = input_rgb.copy()
                overlay = np.zeros_like(mixed_image)
                overlay[false_positive], overlay[false_negative], overlay[
                    true_positive] = self.color_fp, self.color_fn, self.color_tp
                mix_mask = (false_positive | false_negative | true_positive)
                mixed_image[mix_mask] = (1 - self.alpha) * mixed_image[mix_mask] + self.alpha * overlay[mix_mask]
                ax_err_map.imshow(mixed_image)

                # --- 6a. 自动计算与展示TP/FP/FN比例 ---
                total_pixels = tp_pixels + fp_pixels + fn_pixels
                tp_pct, fp_pct, fn_pct = np.sum(true_positive) / total_pixels, np.sum(
                    false_positive) / total_pixels, np.sum(false_negative) / total_pixels
                legend_elements = [
                    Patch(facecolor=self.color_tp, label=f'TP ({tp_pct:.2%})'),
                    Patch(facecolor=self.color_fp, label=f'FP ({fp_pct:.2%})'),
                    Patch(facecolor=self.color_fn, label=f'FN ({fn_pct:.2%})'),
                ]
                # --- 5. 图例与axis('off') ---
                ax_err_map.legend(handles=legend_elements, loc='lower right', fontsize='small')
                ax_err_map.set_title(f'Error Map ({model_name})')

                # --- 6b. W&B更友好 ---
                wandb_caption += f" {model_name}: Dice={dice_str}, IoU={iou_str}, FP={fp_pct:.2%}, FN={fn_pct:.2%};"

            for ax in axes.flatten():
                ax.axis('off')
            plt.tight_layout(pad=1.0, h_pad=2.0, w_pad=1.5)

            if output_mode == 'show':
                plt.show()
            elif output_mode == 'save':
                if save_path:
                    fig.savefig(save_path, bbox_inches='tight', dpi=150)
                    print(f"图像已保存至: {save_path}")
                else:
                    print("错误: output_mode='save' 需要提供 save_path 参数。")
            elif output_mode == 'wandb':
                # wandb_image = wandb.Image(fig, caption=wandb_caption)
                wandb_image = wandb.Image(fig)
                plt.close(fig)
                return wandb_image
            plt.close(fig)
        except Exception as e:
            print(f"生成图像时出错: {e}")
            if 'fig' in locals(): plt.close(fig)
            return None


def plot_model_summary(results_dict: Dict[str, Dict[str, Union[List[float], float]]],
                       title: str = "Model Performance Comparison",
                       special_ranges: Optional[Dict[str, Tuple[float, float]]] = None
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
        ax.set_xticklabels(model_names, rotation=25, ha='right', fontsize=10)
        ax.set_ylabel("Score", fontsize=11)
        ax.grid(axis='y', linestyle='--', alpha=0.7)

        if special_ranges and metric.lower() in special_ranges:
            ax.set_ylim(special_ranges[metric.lower()])
        else:
            y_max = (means + stds).max() if len(means) > 0 else 1.0
            y_min = (means - stds).min() if len(means) > 0 else 0.0
            padding = (y_max - y_min) * 0.1 if (y_max - y_min) > 1e-6 else 0.1
            ax.set_ylim(max(0, y_min - padding), y_max + padding)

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
    bins: Union[Tuple[float, float], Dict[str, Tuple[float, float]]] = (0.6, 0.8)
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
        ax.set_xticklabels(model_names, rotation=25, ha="right", fontsize=11)
        ax.legend(title="Score Range")
        fig.tight_layout()
        generated_objects[metric] = wandb.Image(fig)
        plt.close(fig)
            
    return generated_objects
