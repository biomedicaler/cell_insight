#!/usr/bin/env python3
"""
可视化与WandB日志记录模块 - 统一处理所有可视化和日志记录功能
包含训练可视化、样本数据日志记录和预测对比等功能
"""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from skimage.color import label2rgb, hsv2rgb
import wandb
from skimage.segmentation import find_boundaries
from skimage.morphology import binary_dilation, disk
from typing import Dict, Any

from src.utils import utils


# ========== 基础WandB日志记录功能 ==========


def log_sample_images(train_data, train_masks, test_data, test_masks, max_samples=5):
    """记录样本图像到 WandB"""
    sample_images = []

    # 训练集样本
    for i in range(min(max_samples, len(train_data))):
        img = train_data[i]
        mask = train_masks[i]

        # 处理不同格式的图像
        if isinstance(img, tuple):
            # TIF格式: (image, mask) 元组，取第一个通道
            img = img[0]
        elif len(img.shape) == 3 and img.shape[0] in [1, 3]:
            # COCO格式: (C, H, W) 格式，取第一个通道
            img = img[0]
        elif len(img.shape) == 3 and img.shape[2] in [1, 3]:
            # (H, W, C) 格式，取第一个通道
            img = img[:, :, 0]
        # 否则直接使用2D图像

        # 创建可视化
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(img, cmap="gray")
        axes[0].set_title(f"Train Image {i}")
        axes[0].axis("off")

        axes[1].imshow(mask, cmap="tab10")
        axes[1].set_title(f"Train Mask {i}")
        axes[1].axis("off")

        plt.tight_layout()

        # 转换为 wandb 图像
        wandb_img = wandb.Image(fig)
        sample_images.append(wandb_img)
        plt.close(fig)

    # 测试集样本
    if test_data is not None:
        for i in range(min(max_samples // 2, len(test_data))):
            img = test_data[i]
            mask = test_masks[i]

            # 处理不同格式的图像
            if isinstance(img, tuple):
                # TIF格式: (image, mask) 元组，取第一个通道
                img = img[0]
            elif len(img.shape) == 3 and img.shape[0] in [1, 3]:
                # COCO格式: (C, H, W) 格式，取第一个通道
                img = img[0]
            elif len(img.shape) == 3 and img.shape[2] in [1, 3]:
                # (H, W, C) 格式，取第一个通道
                img = img[:, :, 0]
            # 否则直接使用2D图像

            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            axes[0].imshow(img, cmap="gray")
            axes[0].set_title(f"Test Image {i}")
            axes[0].axis("off")

            axes[1].imshow(mask, cmap="tab10")
            axes[1].set_title(f"Test Mask {i}")
            axes[1].axis("off")

            plt.tight_layout()
            wandb_img = wandb.Image(fig)
            sample_images.append(wandb_img)
            plt.close(fig)

    wandb.log({"sample_images": sample_images})


def log_prediction_comparison(
    images, gt_masks, pred_masks, max_samples=3, title_prefix=""
):
    """记录预测结果对比

    Args:
        images: 原始图像列表，每个图像可以是numpy数组或tensor
        gt_masks: 真实标签列表，每个掩码可以是numpy数组或tensor
        pred_masks: 预测掩码列表，每个掩码可以是numpy数组或tensor
        max_samples: 最大样本数量
        title_prefix: 标题前缀
    """
    if images is None or len(images) == 0:
        return

    comparison_images = []

    # 选择几个样本进行对比
    sample_indices = np.random.choice(
        len(images), min(max_samples, len(images)), replace=False
    )

    for idx in sample_indices:
        img = images[idx]
        gt_mask = gt_masks[idx] if idx < len(gt_masks) else None
        pred_mask = pred_masks[idx] if idx < len(pred_masks) else None

        # 转换为numpy数组
        if isinstance(img, torch.Tensor):
            img = img.detach().cpu().numpy()
        if isinstance(gt_mask, torch.Tensor):
            gt_mask = gt_mask.detach().cpu().numpy()
        if isinstance(pred_mask, torch.Tensor):
            pred_mask = pred_mask.detach().cpu().numpy()

        # 处理图像维度
        if img.ndim == 3 and img.shape[0] in [1, 3]:
            img_display = img[0]  # (C, H, W) -> (H, W)
        elif img.ndim == 3 and img.shape[2] in [1, 3]:
            img_display = img[:, :, 0]  # (H, W, C) -> (H, W)
        else:
            img_display = img

        # 处理掩码维度
        if gt_mask is not None and gt_mask.ndim == 3:
            gt_mask = gt_mask[0] if gt_mask.shape[0] == 1 else gt_mask
        if pred_mask is not None and pred_mask.ndim == 3:
            pred_mask = pred_mask[0] if pred_mask.shape[0] == 1 else pred_mask

        # 创建对比图
        num_plots = (
            1 + (1 if gt_mask is not None else 0) + (1 if pred_mask is not None else 0)
        )
        fig, axes = plt.subplots(1, num_plots, figsize=(5 * num_plots, 5))
        if num_plots == 1:
            axes = [axes]

        plot_idx = 0
        axes[plot_idx].imshow(img_display, cmap="gray")
        axes[plot_idx].set_title(f"{title_prefix}Input Image")
        axes[plot_idx].axis("off")
        plot_idx += 1

        if gt_mask is not None:
            axes[plot_idx].imshow(gt_mask, cmap="tab10")
            axes[plot_idx].set_title(f"{title_prefix}Ground Truth")
            axes[plot_idx].axis("off")
            plot_idx += 1

        if pred_mask is not None:
            axes[plot_idx].imshow(pred_mask, cmap="tab10")
            axes[plot_idx].set_title(f"{title_prefix}Prediction")
            axes[plot_idx].axis("off")

        plt.tight_layout()
        wandb_img = wandb.Image(fig)
        comparison_images.append(wandb_img)
        plt.close(fig)

    wandb.log({"prediction_comparison": comparison_images})


# ========== 训练过程可视化功能 ==========


def log_training_visualization(
    train_images,
    train_masks,
    train_predictions,
    test_images=None,
    test_masks=None,
    test_predictions=None,
    epoch=0,
    global_step=0,
    max_samples=3,
):
    """
    记录训练过程中的可视化结果到WandB，包括训练集和测试集

    Args:
        train_images: 训练图像列表
        train_masks: 训练掩码列表
        train_predictions: 训练预测结果列表
        test_images: 测试图像列表（可选）
        test_masks: 测试掩码列表（可选）
        test_predictions: 测试预测结果列表（可选）
        epoch: 当前epoch
        global_step: 当前全局步数
        max_samples: 最大样本数量
    """
    visualization_images = []

    # 🚀 训练集可视化
    print(f"🎨 Generating training set visualizations...")
    train_visualizations = _generate_sample_visualizations(
        train_images,
        train_masks,
        train_predictions,
        "Train",
        max_samples,
        epoch,
        global_step,
    )
    visualization_images.extend(train_visualizations)

    # 🚀 测试集可视化（如果提供）
    if test_images is not None and len(test_images) > 0:
        print(f"🎨 Generating test set visualizations...")
        test_visualizations = _generate_sample_visualizations(
            test_images,
            test_masks,
            test_predictions,
            "Test",
            max_samples // 2,
            epoch,
            global_step,
        )
        visualization_images.extend(test_visualizations)

    # 记录到WandB
    wandb.log(
        {
            "training_visualization": visualization_images,
        },
        step=global_step,
    )

    print(f"🎨 Training visualization logged at step {global_step}, epoch {epoch}")
    print(f"📊 Total visualizations: {len(visualization_images)}")


def _generate_sample_visualizations(
    images, masks, predictions, data_type, max_samples, epoch, global_step
):
    """
    生成样本可视化，专注于细胞概率预测

    Args:
        images: 图像列表，每个图像可以是numpy数组或tensor
        masks: 掩码列表，每个掩码可以是numpy数组或tensor
        predictions: 预测结果列表，每个预测结果可以是numpy数组或tensor
        data_type: 数据类型（"Train" 或 "Test"）
        max_samples: 最大样本数量
        epoch: 当前epoch
        global_step: 当前全局步数

    Returns:
        visualization_images: 可视化图像列表
    """
    visualization_images = []

    # 限制样本数量
    num_samples = min(max_samples, len(images))

    for i in range(num_samples):
        img = images[i]
        gt_mask = masks[i] if i < len(masks) else None
        pred_result = predictions[i] if i < len(predictions) else None

        # 转换为numpy数组
        if isinstance(img, torch.Tensor):
            img = img.detach().cpu().numpy()
        if isinstance(gt_mask, torch.Tensor):
            gt_mask = gt_mask.detach().cpu().numpy()
        if isinstance(pred_result, torch.Tensor):
            pred_result = pred_result.detach().cpu().numpy()

        # 处理图像维度
        # if img.ndim == 3 and img.shape[0] in [1, 3]:
        #     img_display = img[0]  # (C, H, W) -> (H, W)
        # elif img.ndim == 3 and img.shape[2] in [1, 3]:
        #     img_display = img[:, :, 0]  # (H, W, C) -> (H, W)
        # else:
        #     img_display = img

        img_display = np.transpose(img, (1, 2, 0))

        # 处理掩码维度
        if gt_mask is not None and gt_mask.ndim == 3:
            gt_mask = gt_mask[0] if gt_mask.shape[0] == 1 else gt_mask

        # 处理预测结果
        if pred_result is not None:
            if pred_result.ndim == 4:  # [B, C, H, W]
                pred_result = pred_result[0]  # [C, H, W]
            if pred_result.ndim == 3 and pred_result.shape[0] >= 3:
                # 第三个通道是细胞概率
                cellprob = pred_result[2]  # [H, W]
            else:
                cellprob = pred_result[0] if pred_result.ndim == 3 else pred_result
        else:
            cellprob = None

        # 生成多个阈值的预测结果
        if cellprob is not None:
            cellprob_sigmoid = torch.sigmoid(torch.from_numpy(cellprob)).numpy()
            thresholds = [0.1, 0.25, 0.5, 0.75]
            pred_masks = {}
            for thresh in thresholds:
                pred_masks[thresh] = (cellprob_sigmoid > thresh).astype(np.float32)
        else:
            pred_masks = {}

        # 创建可视化 - 4行4列布局
        fig, axes = plt.subplots(4, 4, figsize=(20, 20))

        # 第一行：原图、GT、预测概率、GT描边图
        img_display = np.clip(img_display, 0, 1)

        # 列0: 原图
        axes[0, 0].imshow(img_display)
        axes[0, 0].set_title(f"{data_type} Image (Sample {i+1})")
        axes[0, 0].axis("off")

        # 列1: GT Mask - 显示为细胞概率图（0和1）
        if gt_mask is not None:
            gt_cellprob = (gt_mask > 0).astype(np.float32)
            axes[0, 1].imshow(gt_cellprob, cmap="gray", vmin=0, vmax=1)
            axes[0, 1].set_title(f"{data_type} GT Cell Probability")
        else:
            axes[0, 1].text(0.5, 0.5, "No GT Mask", ha="center", va="center")
            axes[0, 1].set_title(f"{data_type} GT Cell Probability")
        axes[0, 1].axis("off")

        # 列2: 预测描边图（基于预测概率生成）
        if cellprob is not None:
            pred_mask = (cellprob_sigmoid > 0.5).astype(np.float32)
            pred_outlines = utils.masks_to_outlines(pred_mask.astype(int))

            # 创建描边图：轮廓=红色，背景=原图
            if img_display.ndim == 2:
                outline_rgb = np.stack([img_display, img_display, img_display], axis=-1)
            else:
                outline_rgb = img_display.copy()

            # 轮廓部分设为红色 [R, G, B] = [1, 0, 0]
            outline_rgb[pred_outlines > 0] = [1.0, 0.0, 0.0]
            outline_rgb = np.clip(outline_rgb, 0, 1)
            axes[0, 2].imshow(outline_rgb)
            axes[0, 2].set_title(f"{data_type} Pred Outlines，Threshold = 0.5")
        else:
            axes[0, 2].text(0.5, 0.5, "No Prediction", ha="center", va="center")
            axes[0, 2].set_title(f"{data_type} Pred Outlines")
        axes[0, 2].axis("off")

        # 列3: GT描边图
        if gt_mask is not None:
            gt_outlines = utils.masks_to_outlines(gt_cellprob.astype(int))

            # 创建GT描边图：轮廓=红色，背景=原图
            if img_display.ndim == 2:
                gt_outline_rgb = np.stack(
                    [img_display, img_display, img_display], axis=-1
                )
            else:
                gt_outline_rgb = img_display.copy()

            # 轮廓部分设为红色 [R, G, B] = [1, 0, 0]
            gt_outline_rgb[gt_outlines > 0] = [1.0, 0.0, 0.0]
            gt_outline_rgb = np.clip(gt_outline_rgb, 0, 1)
            axes[0, 3].imshow(gt_outline_rgb)
            axes[0, 3].set_title(f"{data_type} GT Outlines")
        else:
            axes[0, 3].text(0.5, 0.5, "No GT Mask", ha="center", va="center")
            axes[0, 3].set_title(f"{data_type} GT Outlines")
        axes[0, 3].axis("off")

        # 第二行：不同阈值的预测结果
        for idx, thresh in enumerate(thresholds):
            if thresh in pred_masks:
                axes[1, idx].imshow(pred_masks[thresh], cmap="gray", vmin=0, vmax=1)
                axes[1, idx].set_title(f"Threshold = {thresh}")
            else:
                axes[1, idx].text(0.5, 0.5, "No Prediction", ha="center", va="center")
                axes[1, idx].set_title(f"Threshold = {thresh}")
            axes[1, idx].axis("off")

        # 第三行：预测mask与GT mask的差异 (红色=FP, 蓝色=FN, 白色=TP, 黑色=TN)
        for idx, thresh in enumerate(thresholds):
            if thresh in pred_masks and gt_mask is not None:
                pred_mask = pred_masks[thresh]
                # 计算差异: 1=TP, 2=FP, 3=FN, 0=TN
                diff_mask = np.zeros_like(gt_cellprob)
                diff_mask[np.logical_and(gt_cellprob == 1, pred_mask == 1)] = (
                    1  # TP (白色)
                )
                diff_mask[np.logical_and(gt_cellprob == 0, pred_mask == 1)] = (
                    2  # FP (红色)
                )
                diff_mask[np.logical_and(gt_cellprob == 1, pred_mask == 0)] = (
                    3  # FN (蓝色)
                )

                # 创建自定义颜色映射: 黑色(TN), 白色(TP), 红色(FP), 蓝色(FN)
                colors = ["black", "white", "red", "blue"]
                cmap = mcolors.ListedColormap(colors)

                axes[2, idx].imshow(diff_mask, cmap=cmap, vmin=0, vmax=3)
                axes[2, idx].set_title(f"Mask Diff (Thresh={thresh})")
            else:
                axes[2, idx].text(0.5, 0.5, "No Data", ha="center", va="center")
                axes[2, idx].set_title(f"Mask Diff (Thresh={thresh})")
            axes[2, idx].axis("off")

        # 第四行：预测概率与GT概率的差异
        for idx, thresh in enumerate(thresholds):
            if cellprob is not None and gt_mask is not None:
                # 计算概率差异：pred_sigmoid - gt_cellprob
                prob_diff = cellprob_sigmoid - gt_cellprob

                # 使用RdBu_r颜色映射：红色表示过高预测，蓝色表示过低预测
                max_diff = np.abs(prob_diff).max()
                if max_diff > 0:
                    axes[3, idx].imshow(
                        prob_diff, cmap="RdBu_r", vmin=-max_diff, vmax=max_diff
                    )
                else:
                    axes[3, idx].imshow(prob_diff, cmap="RdBu_r", vmin=-1, vmax=1)

                axes[3, idx].set_title(f"Prob Diff (Thresh={thresh})")
            else:
                axes[3, idx].text(0.5, 0.5, "No Data", ha="center", va="center")
                axes[3, idx].set_title(f"Prob Diff (Thresh={thresh})")
            axes[3, idx].axis("off")

        plt.tight_layout()

        # 转换为wandb图像
        wandb_img = wandb.Image(
            fig,
            caption=f"{data_type} Sample {i+1} - Epoch {epoch}, Step {global_step}",
        )
        visualization_images.append(wandb_img)
        plt.close(fig)

    return visualization_images


def robust_normalize(img):
    img = img.astype(np.float32)
    if img.ndim == 3:
        img_intensity = np.mean(img, axis=2)
    else:
        img_intensity = img
    low = np.percentile(img_intensity, 1)
    high = np.percentile(img_intensity, 99)
    if high - low > 1e-5:
        img = (img - low) / (high - low)
    img = np.clip(img, 0, 1)
    return img


def cellpose_style_overlay(image, mask):
    if mask is None or mask.max() == 0:
        if image.ndim == 2:
            return np.stack([image] * 3, axis=-1)
        return image

    if image.ndim == 3:
        image_gray = np.mean(image, axis=2)
    else:
        image_gray = image

    image_gray = np.clip(image_gray * 1.5, 0, 1)
    H, W = mask.shape
    hsv = np.zeros((H, W, 3), dtype=np.float32)
    hsv[..., 2] = image_gray
    hsv[..., 1] = 1.0
    max_id = int(mask.max())
    hues = np.linspace(0, 1, max_id + 1)
    np.random.shuffle(hues)
    hue_lookup = np.zeros(max_id + 1, dtype=np.float32)
    hue_lookup[1:] = hues[1:]
    hsv[..., 0] = hue_lookup[mask]
    hsv[mask == 0, 1] = 0
    rgb = hsv2rgb(hsv)
    return rgb


def get_outlines(mask):
    if mask is None:
        return None
    return find_boundaries(mask, mode='inner', background=0)


def thicken_outline(outline, radius=1):
    if outline is None:
        return None
    return binary_dilation(outline.astype(bool), disk(radius))


def _generate_sample_visualizations_instance(
        images, masks, predictions, data_type, max_samples, epoch, global_step
):
    visualization_images = []
    num_samples = min(max_samples, len(images))

    for i in range(num_samples):
        # --- 1. 数据准备 ---
        img = images[i]
        gt_mask = masks[i] if masks is not None and i < len(masks) else None
        pred_result = predictions[i] if predictions is not None and i < len(predictions) else None

        # Tensor -> Numpy
        if isinstance(img, torch.Tensor): img = img.detach().cpu().numpy()
        if isinstance(gt_mask, torch.Tensor): gt_mask = gt_mask.detach().cpu().numpy()
        if isinstance(pred_result, torch.Tensor): pred_result = pred_result.detach().cpu().numpy()

        # 维度调整 [C, H, W] -> [H, W, C]
        if img.ndim == 3 and img.shape[0] in [1, 3]:
            img = np.transpose(img, (1, 2, 0))
        if img.ndim == 3 and img.shape[2] == 1:
            img = img.squeeze(2)  # 变成 [H, W] 处理方便

        # Mask 类型转换
        if gt_mask is not None:
            gt_mask = gt_mask.squeeze().astype(int)
        if pred_result is not None:
            pred_result = pred_result.squeeze().astype(int)

        # --- 2. 核心图像处理 ---
        # 归一化 (Cellpose 风格: 1-99 percentile)
        img_norm = robust_normalize(img)

        # 确保显示用的底图是 RGB [H, W, 3]
        if img_norm.ndim == 2:
            img_display = np.stack([img_norm] * 3, axis=-1)
        else:
            img_display = img_norm

        # --- 3. 绘图 (2行3列) ---
        fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
        fig.patch.set_facecolor('black')  # 黑色背景更显荧光感

        # [0,0] Original (Raw)
        axes[0, 0].imshow(img_display)
        axes[0, 0].set_title(f"Sample {i + 1} Raw", color='white')

        # [0,1] GT Overlay (Cellpose Style)
        if gt_mask is not None:
            gt_overlay = cellpose_style_overlay(img_norm, gt_mask)
            axes[0, 1].imshow(gt_overlay)
            axes[0, 1].set_title("GT Overlay (Cellpose Style)", color='white')
        else:
            axes[0, 1].text(0.5, 0.5, "No GT", color='white', ha='center')

        # [0,2] GT Outlines (Red)
        if gt_mask is not None:
            gt_outlines = get_outlines(gt_mask)
            # 在原图上画红线
            gt_out_img = img_display.copy()
            gt_out_img[gt_outlines > 0] = [1.0, 0.0, 0.0]
            axes[0, 2].imshow(gt_out_img)
            axes[0, 2].set_title("GT Outlines", color='white')
        else:
            axes[0, 2].text(0.5, 0.5, "No GT", color='white', ha='center')

        # [1,0] Pred Overlay (Cellpose Style)
        if pred_result is not None:
            pred_overlay = cellpose_style_overlay(img_norm, pred_result)
            axes[1, 0].imshow(pred_overlay)
            axes[1, 0].set_title("Pred Overlay (Cellpose Style)", color='white')
        else:
            axes[1, 0].text(0.5, 0.5, "No Pred", color='white', ha='center')

        # [1,1] Pred Outlines (Green)
        if pred_result is not None:
            pred_outlines = thicken_outline(get_outlines(pred_result), radius=1)
            pred_out_img = img_display.copy() * 0.45
            pred_out_img[pred_outlines > 0] = [0.2, 1.0, 0.0]
            axes[1, 1].imshow(pred_out_img)
            axes[1, 1].set_title("Pred Outlines", color='white')
        else:
            axes[1, 1].text(0.5, 0.5, "No Pred", color='white', ha='center')

        # [1,2] Comparison (GT=Red, Pred=Green, Overlap=Yellow)
        if gt_mask is not None and pred_result is not None:
            comp_img = img_display.copy() * 0.6  # 压暗背景

            gt_bounds = get_outlines(gt_mask)
            pred_bounds = get_outlines(pred_result)

            # 绘制逻辑：先红，再绿，重叠部分改黄
            comp_img[gt_bounds > 0] = [1.0, 0.0, 0.0]

            # 处理重叠
            overlap = np.logical_and(gt_bounds, pred_bounds)
            comp_img[pred_bounds > 0] = [0.0, 1.0, 0.0]
            comp_img[overlap] = [1.0, 1.0, 0.0]

            axes[1, 2].imshow(comp_img)
            axes[1, 2].set_title("Comp: GT(R) vs Pred(G)", color='white')
        else:
            axes[1, 2].text(0.5, 0.5, "Missing Data", color='white', ha='center')

        # 统一去除坐标轴
        for ax in axes.flat:
            ax.axis('off')

        # 保存到 WandB
        wandb_img = wandb.Image(
            fig,
            caption=f"{data_type} Sample {i + 1} (E{epoch}_S{global_step})"
        )
        visualization_images.append(wandb_img)
        plt.close(fig)

    return visualization_images


# ========== 便捷可视化函数 ==========


def create_prediction_visualization(
    image,
    gt_mask=None,
    pred_mask=None,
    pred_prob=None,
    title="Prediction Visualization",
    figsize=(15, 5),
):
    """创建单个预测结果的可视化

    Args:
        image: 原始图像 (numpy array or tensor)
        gt_mask: 真实标签掩码 (numpy array or tensor, optional)
        pred_mask: 预测掩码 (numpy array or tensor, optional)
        pred_prob: 预测概率图 (numpy array or tensor, optional)
        title: 图像标题
        figsize: 图像大小

    Returns:
        matplotlib figure对象
    """
    # 转换为numpy数组
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.detach().cpu().numpy()
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.detach().cpu().numpy()
    if isinstance(pred_prob, torch.Tensor):
        pred_prob = pred_prob.detach().cpu().numpy()

    # 处理图像维度
    if image.ndim == 3 and image.shape[0] in [1, 3]:
        image_display = image[0]  # (C, H, W) -> (H, W)
    elif image.ndim == 3 and image.shape[2] in [1, 3]:
        image_display = image[:, :, 0]  # (H, W, C) -> (H, W)
    else:
        image_display = image

    # 处理掩码维度
    if gt_mask is not None and gt_mask.ndim == 3:
        gt_mask = gt_mask[0] if gt_mask.shape[0] == 1 else gt_mask
    if pred_mask is not None and pred_mask.ndim == 3:
        pred_mask = pred_mask[0] if pred_mask.shape[0] == 1 else pred_mask
    if pred_prob is not None and pred_prob.ndim == 3:
        pred_prob = pred_prob[0] if pred_prob.shape[0] == 1 else pred_prob

    # 计算子图数量
    num_plots = (
        1
        + (1 if gt_mask is not None else 0)
        + (1 if pred_mask is not None else 0)
        + (1 if pred_prob is not None else 0)
    )

    fig, axes = plt.subplots(1, num_plots, figsize=figsize)
    if num_plots == 1:
        axes = [axes]

    plot_idx = 0

    # 原始图像
    axes[plot_idx].imshow(image_display, cmap="gray")
    axes[plot_idx].set_title("Input Image")
    axes[plot_idx].axis("off")
    plot_idx += 1

    # 真实标签
    if gt_mask is not None:
        axes[plot_idx].imshow(gt_mask, cmap="tab10")
        axes[plot_idx].set_title("Ground Truth")
        axes[plot_idx].axis("off")
        plot_idx += 1

    # 预测掩码
    if pred_mask is not None:
        axes[plot_idx].imshow(pred_mask, cmap="tab10")
        axes[plot_idx].set_title("Prediction Mask")
        axes[plot_idx].axis("off")
        plot_idx += 1

    # 预测概率
    if pred_prob is not None:
        axes[plot_idx].imshow(pred_prob, cmap="viridis", vmin=0, vmax=1)
        axes[plot_idx].set_title("Prediction Probability")
        axes[plot_idx].axis("off")

    plt.suptitle(title)
    plt.tight_layout()

    return fig


def create_comparison_grid(
    images,
    gt_masks=None,
    pred_masks=None,
    pred_probs=None,
    max_samples=4,
    figsize=(20, 20),
    title="Comparison Grid",
):
    """创建对比网格可视化

    Args:
        images: 图像列表
        gt_masks: 真实标签列表 (optional)
        pred_masks: 预测掩码列表 (optional)
        pred_probs: 预测概率列表 (optional)
        max_samples: 最大样本数量
        figsize: 图像大小
        title: 图像标题

    Returns:
        matplotlib figure对象
    """
    num_samples = min(max_samples, len(images))
    num_cols = 4  # 原图、GT、预测掩码、预测概率
    num_rows = num_samples

    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    if num_rows == 1:
        axes = axes.reshape(1, -1)

    for i in range(num_samples):
        img = images[i]
        gt_mask = gt_masks[i] if gt_masks and i < len(gt_masks) else None
        pred_mask = pred_masks[i] if pred_masks and i < len(pred_masks) else None
        pred_prob = pred_probs[i] if pred_probs and i < len(pred_probs) else None

        # 转换为numpy数组
        if isinstance(img, torch.Tensor):
            img = img.detach().cpu().numpy()
        if isinstance(gt_mask, torch.Tensor):
            gt_mask = gt_mask.detach().cpu().numpy()
        if isinstance(pred_mask, torch.Tensor):
            pred_mask = pred_mask.detach().cpu().numpy()
        if isinstance(pred_prob, torch.Tensor):
            pred_prob = pred_prob.detach().cpu().numpy()

        # 处理图像维度
        if img.ndim == 3 and img.shape[0] in [1, 3]:
            img_display = img[0]
        elif img.ndim == 3 and img.shape[2] in [1, 3]:
            img_display = img[:, :, 0]
        else:
            img_display = img

        # 处理掩码维度
        if gt_mask is not None and gt_mask.ndim == 3:
            gt_mask = gt_mask[0] if gt_mask.shape[0] == 1 else gt_mask
        if pred_mask is not None and pred_mask.ndim == 3:
            pred_mask = pred_mask[0] if pred_mask.shape[0] == 1 else pred_mask
        if pred_prob is not None and pred_prob.ndim == 3:
            pred_prob = pred_prob[0] if pred_prob.shape[0] == 1 else pred_prob

        # 绘制图像
        axes[i, 0].imshow(img_display, cmap="gray")
        axes[i, 0].set_title(f"Sample {i+1} - Input")
        axes[i, 0].axis("off")

        if gt_mask is not None:
            axes[i, 1].imshow(gt_mask, cmap="tab10")
            axes[i, 1].set_title(f"Sample {i+1} - GT")
        else:
            axes[i, 1].text(0.5, 0.5, "No GT", ha="center", va="center")
            axes[i, 1].set_title(f"Sample {i+1} - GT")
        axes[i, 1].axis("off")

        if pred_mask is not None:
            axes[i, 2].imshow(pred_mask, cmap="tab10")
            axes[i, 2].set_title(f"Sample {i+1} - Pred Mask")
        else:
            axes[i, 2].text(0.5, 0.5, "No Pred", ha="center", va="center")
            axes[i, 2].set_title(f"Sample {i+1} - Pred Mask")
        axes[i, 2].axis("off")

        if pred_prob is not None:
            axes[i, 3].imshow(pred_prob, cmap="viridis", vmin=0, vmax=1)
            axes[i, 3].set_title(f"Sample {i+1} - Pred Prob")
        else:
            axes[i, 3].text(0.5, 0.5, "No Prob", ha="center", va="center")
            axes[i, 3].set_title(f"Sample {i+1} - Pred Prob")
        axes[i, 3].axis("off")

    plt.suptitle(title)
    plt.tight_layout()

    return fig


# ========== 样本数据日志记录功能 ==========


def log_sample_data_to_wandb(
    data_manager, data_info: Dict[str, Any], max_samples: int = 5
):
    """
    记录样本数据到WandB

    Args:
        data_manager: 数据管理器实例
        data_info: 数据信息字典
        max_samples: 最大样本数量
    """
    print("📸 Logging sample data to WandB...")

    # 从数据管理器获取样本数据
    sample_data = data_manager.get_sample_data(data_info, max_samples)

    if sample_data[0] is None:  # 检查是否成功获取样本
        print("⚠️ Failed to get sample data, skipping WandB logging")
        return

    (
        train_sample_images,
        train_sample_masks,
        test_sample_images,
        test_sample_masks,
    ) = sample_data

    # 记录到WandB
    log_sample_images(
        train_sample_images,
        train_sample_masks,
        test_sample_images,
        test_sample_masks,
    )

    print("✅ Sample data logged to WandB successfully")
