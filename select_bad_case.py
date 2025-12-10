"""
主要功能:
1.  批量指标计算: 遍历指定的多个模型，为每个模型的全部预测图像计算分割指标（如 Dice, IoU 等）。
2.  低性能样本分析: 自动筛选出表现不佳的样本，并使用多种策略进行分类。
3.  样本保存: 将筛选出的 bad case 样本的 Error Map 保存到指定目录（文件名与原图一致，便于后续检索）。

筛选策略:
- Strategy 1 (Hard Fail): 主指标低于阈值
- Strategy 2 (Severe Under-segmentation): recall < 0.5
- Strategy 3 (Severe Over-segmentation): precision < 0.5

如何使用:
1.  确保已安装所有必要的库 (torch, glob, os, etc.)。
2.  准备好文件目录结构，如下所示。
3.  在脚本的调用处，修改 `model_names` 列表，填入需要对比的模型名称。
4.  运行相应的评估器。

    命令行使用示例:
    
    # 二值分割评估
    python select_bad_case.py \
        --mode binary \
        --model-names unet deeplab \
        --data-root /path/to/data \
        --root-pred-dir /path/to/predictions \
        --dataset-name dataset-1 \
        --split test \
        --plot-threshold 0.7 \
        --threshold 0.5
    
    # 实例分割评估
    python select_bad_case.py \
        --mode instance \
        --model-names livecell_dataset \
        --data-root /mnt/disk2/Dataset/livecell_dataset \
        --root-pred-dir /mnt/disk2/Dataset/pred_dataset \
        --dataset-name livecell_dataset \
        --split train \
        --plot-threshold 0.5 \
        --iou-threshold 0.5
    
    Python API 使用示例:
    # 二值分割评估
    evaluator = BinarySegmentationEvaluator(...)
    evaluator.run()
    
    # 实例分割评估
    evaluator = InstanceSegmentationEvaluator(...)
    evaluator.run()

文件结构要求:
-   **原始图像目录 (img_dir)**: 存放用于测试的原始图像。
    - /path/to/your/images/
        - image_001.tif
        - image_002.tif
        - ...

-   **真实掩码目录 (mask_dir)**: 存放与原始图像对应的真实分割掩码，文件名必须与原始图像一致。
    - /path/to/your/masks/
        - image_001.tif
        - image_002.tif
        - ...

-   **模型预测根目录 (root_pred_dir)**: 存放所有模型预测结果的根目录。
    - /path/to/your/pred/
        - model_name_1 /
            - image_001.tif  <- 预测结果的文件名也必须与原始图像一致
            - image_002.tif
            - ...
        - model_name_2 /
            - image_001.tif
            - image_002.tif
            - ...
        - ...

"""

import torch
import glob
import argparse
import os
import shutil
import numpy as np
import cv2
from PIL import Image
from typing import Dict, Any, List, Tuple, Optional
from abc import ABC, abstractmethod
from tqdm import tqdm
from src.evaluation import SegMetricsTorch, InstanceSegMetricsTorch


class BaseSegmentationEvaluator(ABC):
    def __init__(
        self,
        model_names: List[str],
        img_dir: str,
        mask_dir: str,
        root_pred_dir: str,
        dataset_name: str,
        split_name: str,
        plot_threshold: float = 0.7,
        reference_model_name: Optional[str] = None,
    ):
        self.model_names = model_names
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.root_pred_dir = root_pred_dir
        self.dataset_name = dataset_name
        self.split_name = split_name
        self.plot_threshold = plot_threshold

        if not model_names:
            raise ValueError("model_names cannot be empty")
        
        if reference_model_name and reference_model_name in model_names:
            self.reference_model = reference_model_name
        else:
            if reference_model_name:
                print(
                    f"Warning: Reference model '{reference_model_name}' not in list. Defaulting to: '{model_names[0]}'."
                )
            self.reference_model = model_names[0]

    def _get_target_filenames(self) -> List[str]:
        ref_model_pred_dir = os.path.join(self.root_pred_dir, self.reference_model, self.split_name)

        supported_exts = ['*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg']
        ref_files = sorted([f for ext in supported_exts for f in glob.glob(os.path.join(ref_model_pred_dir, ext))])

        if not ref_files:
            print(f"Error: No prediction files found for '{self.reference_model}' in '{ref_model_pred_dir}'.")
            return []

        return [os.path.basename(p) for p in ref_files]

    @abstractmethod
    def _calculate_metrics(self) -> Tuple[Dict, Dict, List]:
        """为所有模型计算并收集指标。子类必须实现此方法。"""
        pass

    def _load_image_or_mask(self, path: str) -> np.ndarray:
        """加载图像或 mask 文件。"""
        if path.lower().endswith(('.tif', '.tiff')):
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise IOError(f"cv2.imread 无法加载图像: {path}")
            if len(img.shape) == 3:
                if img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                elif img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        else:
            img = np.array(Image.open(path))
        
        # 如果是 mask，转为单通道
        if len(img.shape) == 3:
            if img.shape[2] in [3, 4]:
                # 对于 mask，如果多通道，取第一个通道
                img = img[:, :, 0]
        
        return img

    def _generate_error_map(self, pred_path: str, mask_path: str) -> np.ndarray:
        """
        生成 pred 和 mask 的 error map。
        
        Error Map 颜色编码：
        - 红色 (255, 0, 0): False Positive (背景被预测为前景)
        - 青色 (0, 255, 255): False Negative (前景没被预测出来)
        - 绿色 (0, 255, 0): True Positive (重叠部分)
        - 黑色 (0, 0, 0): True Negative (背景)
        
        Args:
            pred_path: 预测结果路径
            mask_path: GT Mask 路径
            
        Returns:
            error_map: (H, W, 3) RGB 图像，uint8
        """
        # 加载 pred 和 mask
        pred_raw = self._load_image_or_mask(pred_path)
        gt_mask = self._load_image_or_mask(mask_path)
        
        # 确保尺寸一致
        if pred_raw.shape[:2] != gt_mask.shape[:2]:
            # 调整 pred 尺寸以匹配 mask
            h, w = gt_mask.shape[:2]
            pred_raw = cv2.resize(pred_raw, (w, h), interpolation=cv2.INTER_NEAREST)
        
        # 转为二值（前景/背景）
        gt_binary = (gt_mask > 0).astype(bool)
        pred_binary = (pred_raw > 0).astype(bool)
        
        # 计算错误区域
        false_positive = pred_binary & ~gt_binary  # 背景被预测为前景
        false_negative = ~pred_binary & gt_binary  # 前景没被预测出来
        true_positive = pred_binary & gt_binary  # 重叠部分
        
        # 创建彩色 error map
        error_map = np.zeros((gt_mask.shape[0], gt_mask.shape[1], 3), dtype=np.uint8)
        error_map[false_positive] = [255, 0, 0]  # 红色 - FP
        error_map[false_negative] = [0, 255, 255]  # 青色 - FN
        error_map[true_positive] = [0, 255, 0]  # 绿色 - TP
        # True Negative (背景) 保持黑色 [0, 0, 0]
        
        return error_map

    def _export_case_files(self, model_name: str, strategy_name: str, base_name: str, input_path: str, mask_path: str, pred_path: str):
        """
        生成并保存 Error Map 到 model_name/split/bad_case_analysis 目录下。
        
        Args:
            model_name: 模型名称，用于创建模型目录
            strategy_name: 策略名称，用于创建子目录
            base_name: 文件基础名称（不含扩展名），用于保存 error map（和原图命名一致）
            input_path: 原始图像路径（用于获取文件扩展名）
            mask_path: GT Mask 路径
            pred_path: 预测结果路径
        """
        target_dir = os.path.join(self.root_pred_dir, model_name, self.split_name, 'bad_case_analysis', strategy_name)
        os.makedirs(target_dir, exist_ok=True)
        
        # 获取原图扩展名，用于 error map 命名
        input_ext = os.path.splitext(input_path)[1]
        if not input_ext:
            input_ext = '.png'  # 默认使用 png
        
        # Error Map 文件名和原图一致
        error_map_path = os.path.join(target_dir, f"{base_name}{input_ext}")
        
        try:
            # 生成 error map
            error_map = self._generate_error_map(pred_path, mask_path)
            
            # 保存 error map
            if input_ext.lower() in ['.tif', '.tiff']:
                # 对于 tif 文件，使用 cv2 保存（需要 BGR 格式）
                cv2.imwrite(error_map_path, cv2.cvtColor(error_map, cv2.COLOR_RGB2BGR))
            else:
                # 对于其他格式，使用 PIL 保存
                Image.fromarray(error_map).save(error_map_path)
        except Exception as e:
            print(f"Warning: Failed to generate error map for {base_name} to {strategy_name}: {e}")

    def _build_file_path_mapping(self, all_filenames: List[str]) -> Dict[str, Tuple[str, str]]:
        """
        预先构建文件名到文件路径的映射，避免循环内重复的 glob 操作。
        
        Returns:
            Dict[str, Tuple[str, str]]: {base_name: (input_path, mask_path)}
        """
        file_mapping = {}
        supported_exts = ['tif', 'tiff', 'png', 'jpg', 'jpeg']
        
        # 预先扫描所有可能的文件
        img_files = {}
        mask_files = {}
        
        for ext in supported_exts:
            # 扫描输入图像目录
            pattern = os.path.join(self.img_dir, f'*.{ext}')
            for path in glob.glob(pattern):
                base = os.path.splitext(os.path.basename(path))[0]
                if base not in img_files:
                    img_files[base] = path
            
            # 扫描掩码目录
            pattern = os.path.join(self.mask_dir, f'*.{ext}')
            for path in glob.glob(pattern):
                base = os.path.splitext(os.path.basename(path))[0]
                if base not in mask_files:
                    mask_files[base] = path
        
        # 构建映射（仅包含同时存在输入和掩码的文件）
        for filename in all_filenames:
            base_name = os.path.splitext(filename)[0]
            if base_name in img_files and base_name in mask_files:
                file_mapping[base_name] = (img_files[base_name], mask_files[base_name])
        
        return file_mapping

    def _analyze_and_export_bad_cases(self, model_metrics_for_bins: Dict, all_filenames: List) -> None:
        """
        多维度 Bad Case 自动分流与分析。
        
        实现以下筛选策略：
        - Strategy 1 (Hard Fail): 主指标低于阈值
        - Strategy 2 (Severe Under-segmentation): recall < 0.5
        - Strategy 3 (Severe Over-segmentation): precision < 0.5
        
        将所有触发策略的样本保存到 bad_case_analysis 目录。
        """
        if not (all_filenames and self.model_names and self.model_names[0] in model_metrics_for_bins):
            return

        first_model_name = self.model_names[0]
        metric_key = self.primary_metric

        print(f"\n--- Analyzing Bad Cases (Multi-dimensional Triage) ---")

        # 安全检查：确保主指标存在
        if first_model_name not in model_metrics_for_bins:
            print(f"Warning: Model '{first_model_name}' not found in metrics. Skipping bad case analysis.")
            return
        
        if metric_key not in model_metrics_for_bins[first_model_name]:
            print(f"Warning: Primary metric '{metric_key}' not found. Skipping bad case analysis.")
            return

        # 性能优化：预先构建文件路径映射
        print("  Building file path mapping...")
        file_mapping = self._build_file_path_mapping(all_filenames)
        print(f"  Found {len(file_mapping)} valid file pairs.")

        # 统计各策略触发的样本数
        strategy_counts = {
            'Strategy1': 0,
            'Strategy2': 0,
            'Strategy3': 0
        }

        # 定义可用的指标键（用于安全检查）
        available_metrics = set(model_metrics_for_bins[first_model_name].keys())

        for i, pred_filename_full in enumerate(tqdm(all_filenames, desc="Analyzing bad cases")):
            # 边界检查
            if i >= len(model_metrics_for_bins[first_model_name][metric_key]):
                continue

            base_name = os.path.splitext(pred_filename_full)[0]

            # 性能优化：使用预构建的映射而非 glob
            if base_name not in file_mapping:
                continue
            input_path, mask_path = file_mapping[base_name]

            # 获取第一个模型的指标（用于判断）
            first_model_metrics = {}
            for key, value_list in model_metrics_for_bins[first_model_name].items():
                if i < len(value_list):
                    first_model_metrics[key] = value_list[i]
                else:
                    first_model_metrics[key] = None

            # 获取第一个模型的预测路径
            pred_path = os.path.join(self.root_pred_dir, first_model_name, self.split_name, pred_filename_full)
            if not os.path.exists(pred_path):
                continue

            # 判断是否触发各个策略（使用安全的键访问）
            triggered_strategies = []

            # Strategy 1: 主指标过低
            if metric_key in first_model_metrics and first_model_metrics[metric_key] is not None:
                primary_score = first_model_metrics[metric_key]
                if primary_score < self.plot_threshold:
                    strategy_name = f"Low_{metric_key.capitalize()}"
                    triggered_strategies.append(('Strategy1', strategy_name))

            # Strategy 2: Severe Under-segmentation (recall < 0.5)
            # 安全检查：确保 recall 键存在且值有效
            if 'recall' in first_model_metrics and first_model_metrics['recall'] is not None:
                recall = first_model_metrics['recall']
                if recall < 0.5:
                    strategy_name = "Severe_Under_Segmentation_LowRecall"
                    triggered_strategies.append(('Strategy2', strategy_name))

            # Strategy 3: Severe Over-segmentation (precision < 0.5)
            # 安全检查：确保 precision 键存在且值有效
            if 'precision' in first_model_metrics and first_model_metrics['precision'] is not None:
                precision = first_model_metrics['precision']
                if precision < 0.5:
                    strategy_name = "Severe_Over_Segmentation_LowPrec"
                    triggered_strategies.append(('Strategy3', strategy_name))

            # 如果触发了任意策略，导出文件
            if triggered_strategies:
                for strategy_id, strategy_name in triggered_strategies:
                    self._export_case_files(first_model_name, strategy_name, base_name, input_path, mask_path, pred_path)
                    strategy_counts[strategy_id] += 1

        # 打印统计信息
        print(f"\n--- Bad Case Analysis Summary ---")
        print(f"Strategy 1 (Low {metric_key.capitalize()}): {strategy_counts['Strategy1']} cases")
        print(f"Strategy 2 (Severe Under-segmentation): {strategy_counts['Strategy2']} cases")
        print(f"Strategy 3 (Severe Over-segmentation): {strategy_counts['Strategy3']} cases")
        print(f"Total bad cases exported to: {os.path.join(self.root_pred_dir, first_model_name, self.split_name, 'bad_case_analysis')}")

    def run(self):
        """运行评估流程并保存 bad cases。"""
        metrics_summary, metrics_by_image, filenames = self._calculate_metrics()

        if not metrics_summary:
            print("No metrics calculated.")
            return

        # Bad Case 分析与导出
        self._analyze_and_export_bad_cases(metrics_by_image, filenames)
        
        print(f"\nSuccessfully completed bad case analysis for '{self.split_name}'.")


class BinarySegmentationEvaluator(BaseSegmentationEvaluator):
    """
    二值分割评估器，专门用于评估二值分割模型性能。
    计算指标：Dice, IoU, Precision, Recall 等。
    """

    def __init__(
        self,
        model_names: List[str],
        img_dir: str,
        mask_dir: str,
        root_pred_dir: str,
        dataset_name: str,
        split_name: str,
        plot_threshold: float = 0.7,
        reference_model_name: Optional[str] = None,
        threshold: float = 0.5,
        compute_hausdorff: bool = False,
    ):
        super().__init__(
            model_names=model_names,
            img_dir=img_dir,
            mask_dir=mask_dir,
            root_pred_dir=root_pred_dir,
            dataset_name=dataset_name,
            split_name=split_name,
            plot_threshold=plot_threshold,
            reference_model_name=reference_model_name,
        )

        print(">>> Initializing Evaluation in [BINARY] mode (Dice, IoU)...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
        self.metrics_calculator = SegMetricsTorch(
            device=self.device,
            threshold=threshold,
            compute_hausdorff=compute_hausdorff
        )
        self.primary_metric = 'dice'

    def _calculate_metrics(self) -> Tuple[Dict, Dict, List]:
        """为所有模型计算并收集二值分割指标。"""
        model_metrics_for_summary = {}
        model_metrics_for_bins = {}

        target_filenames = self._get_target_filenames()
        if not target_filenames:
            return {}, {}, []

        for model_name in self.model_names:
            print(f"--- Collecting metrics for: {model_name} ---")
            self.metrics_calculator.reset()
            pred_dir_for_model = os.path.join(self.root_pred_dir, model_name, self.split_name)

            for pred_filename_full in tqdm(target_filenames, desc=f"Processing {model_name}", leave=False):
                pred_path = os.path.join(pred_dir_for_model, pred_filename_full)

                if not os.path.exists(pred_path):
                    continue

                base_name = os.path.splitext(pred_filename_full)[0]
                mask_search_pattern = os.path.join(self.mask_dir, base_name + '.*')
                mask_files_found = glob.glob(mask_search_pattern)

                if not mask_files_found:
                    continue

                mask_path = mask_files_found[0]

                try:
                    self.metrics_calculator.update(pred_path, mask_path)
                except Exception as e:
                    print(f"Error processing {pred_filename_full}: {e}. Skipping.")
                    continue

            current_metrics = self.metrics_calculator.get_metrics()
            if any(len(v) > 0 for v in current_metrics.values()):
                model_metrics_for_summary[model_name] = self.metrics_calculator.compute('macro')
                model_metrics_for_bins[model_name] = current_metrics
            else:
                print(f"Warning: No valid metrics for '{model_name}'.")

        return model_metrics_for_summary, model_metrics_for_bins, target_filenames


class InstanceSegmentationEvaluator(BaseSegmentationEvaluator):
    """
    实例分割评估器，专门用于评估实例分割模型性能。
    计算指标：PQ (Panoptic Quality), SQ, RQ, F1, Split Rate, Merge Rate 等。
    """

    def __init__(
        self,
        model_names: List[str],
        img_dir: str,
        mask_dir: str,
        root_pred_dir: str,
        dataset_name: str,
        split_name: str,
        plot_threshold: float = 0.7,
        reference_model_name: Optional[str] = None,
        iou_threshold: float = 0.5,
    ):
        super().__init__(
            model_names=model_names,
            img_dir=img_dir,
            mask_dir=mask_dir,
            root_pred_dir=root_pred_dir,
            dataset_name=dataset_name,
            split_name=split_name,
            plot_threshold=plot_threshold,
            reference_model_name=reference_model_name,
        )

        print(">>> Initializing Evaluation in [INSTANCE] mode (PQ, F1, Split/Merge)...")
        self.metrics_calculator = InstanceSegMetricsTorch(
            iou_threshold=iou_threshold
        )
        self.primary_metric = 'pq'

    def _calculate_metrics(self) -> Tuple[Dict, Dict, List]:
        """为所有模型计算并收集实例分割指标。"""
        model_metrics_for_summary = {}
        model_metrics_for_bins = {}

        target_filenames = self._get_target_filenames()
        if not target_filenames:
            return {}, {}, []

        for model_name in self.model_names:
            print(f"--- Collecting metrics for: {model_name} ---")
            self.metrics_calculator.reset()
            pred_dir_for_model = os.path.join(self.root_pred_dir, model_name, self.split_name)

            processed_count = 0
            skipped_pred_not_found = 0
            skipped_mask_not_found = 0
            skipped_error = 0

            for pred_filename_full in tqdm(target_filenames, desc=f"Processing {model_name}", leave=False):
                pred_path = os.path.join(pred_dir_for_model, pred_filename_full)

                if not os.path.exists(pred_path):
                    skipped_pred_not_found += 1
                    continue

                base_name = os.path.splitext(pred_filename_full)[0]
                mask_search_pattern = os.path.join(self.mask_dir, base_name + '.*')
                mask_files_found = glob.glob(mask_search_pattern)

                if not mask_files_found:
                    skipped_mask_not_found += 1
                    # 仅在调试模式下显示详细信息
                    if skipped_mask_not_found <= 3:
                        print(f"    Mask not found for: {pred_filename_full} (searched: {mask_search_pattern})")
                    continue

                mask_path = mask_files_found[0]

                try:
                    # InstanceSegMetricsTorch 内部会自动把 path 转 numpy 并保留 ID
                    self.metrics_calculator.update(pred_path, mask_path)
                    processed_count += 1
                except Exception as e:
                    skipped_error += 1
                    print(f"  Error processing {pred_filename_full}: {e}. Skipping.")
                    continue

            current_metrics = self.metrics_calculator.get_metrics()
            if any(len(v) > 0 for v in current_metrics.values()):
                model_metrics_for_summary[model_name] = self.metrics_calculator.compute('macro')
                model_metrics_for_bins[model_name] = current_metrics
                print(f"  Processed: {processed_count}, Skipped (pred not found): {skipped_pred_not_found}, "
                      f"Skipped (mask not found): {skipped_mask_not_found}, Errors: {skipped_error}")
            else:
                print(f"Warning: No valid metrics for '{model_name}'. "
                      f"Processed: {processed_count}, Skipped (pred not found): {skipped_pred_not_found}, "
                      f"Skipped (mask not found): {skipped_mask_not_found}, Errors: {skipped_error}")

        return model_metrics_for_summary, model_metrics_for_bins, target_filenames


# 为了向后兼容，保留旧的类名作为别名
SegmentationEvaluator = BinarySegmentationEvaluator


def main():
    parser = argparse.ArgumentParser(
        description="Select bad cases from segmentation model predictions.",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('--model-names', nargs='+', default=['unet', 'deeplab'], help='模型名称列表')
    parser.add_argument('--data-root', type=str, required=True, help='数据集根目录')
    parser.add_argument('--root-pred-dir', type=str, required=True, help='预测结果根目录')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--dataset-name', type=str, default='dataset-1')
    parser.add_argument('--reference-model', type=str, default=None)
    parser.add_argument('--plot-threshold', type=float, default=0.7)

    # 评估模式选择
    parser.add_argument('--mode', type=str, default='binary', choices=['binary', 'instance'],
                        help="评估模式:\n"
                             " - 'binary': 传统二值分割 (默认, 计算 Dice/IoU)\n"
                             " - 'instance': 实例分割 (计算 PQ/F1/SplitRate)")

    # 二值分割特定参数
    parser.add_argument('--threshold', type=float, default=0.5, help='二值分割阈值')
    parser.add_argument('--compute-hausdorff', action='store_true', help='是否计算Hausdorff距离')

    # 实例分割特定参数
    parser.add_argument('--iou-threshold', type=float, default=0.5, help='实例分割IoU匹配阈值')

    args = parser.parse_args()

    final_img_dir = os.path.join(args.data_root, args.split, 'images')
    final_mask_dir = os.path.join(args.data_root, args.split, 'masks')

    if not os.path.isdir(final_img_dir):
        print(f"Error: Image directory not found at '{final_img_dir}'")
        return

    # 根据模式选择相应的评估器
    if args.mode == 'instance':
        evaluator = InstanceSegmentationEvaluator(
            model_names=args.model_names,
            img_dir=final_img_dir,
            mask_dir=final_mask_dir,
            root_pred_dir=args.root_pred_dir,
            dataset_name=args.dataset_name,
            split_name=args.split,
            plot_threshold=args.plot_threshold,
            reference_model_name=args.reference_model,
            iou_threshold=args.iou_threshold,
        )
    else:  # binary
        evaluator = BinarySegmentationEvaluator(
            model_names=args.model_names,
            img_dir=final_img_dir,
            mask_dir=final_mask_dir,
            root_pred_dir=args.root_pred_dir,
            dataset_name=args.dataset_name,
            split_name=args.split,
            plot_threshold=args.plot_threshold,
            reference_model_name=args.reference_model,
            threshold=args.threshold,
            compute_hausdorff=args.compute_hausdorff,
        )

    evaluator.run()


if __name__ == "__main__":
    main()

