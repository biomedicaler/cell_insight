"""
主要功能:
1.  批量指标计算: 遍历指定的多个模型，为每个模型的全部预测图像计算分割指标（如 Dice, IoU 等）。
2.  宏观性能总结: 生成一个汇总图表，直观对比所有模型在各项指标上的平均表现。
3.  指标分布可视化: 为每个模型的关键指标（如 Dice, IoU）生成分布图（如箱形图或直方图），
    以展示模型性能的稳定性和离散情况。
4.  低性能样本分析: (可选) 当 `want_to_plot` 设置为 True 时，脚本会自动筛选出在第一个
    模型上表现不佳（低于 `plot_threshold` 阈值）的样本，并为这些样本生成详细的对比图。
    该图会并列展示原始图像、真实掩码以及所有模型对该样本的预测结果和对应的单图指标，便于进行
    定性分析，找出模型的短板。
5.  W&B集成: 所有生成的图表和数据都会被自动记录到 Weights & Biases 项目中，便于实验跟踪、
    分享和协作。

如何使用:
1.  确保已安装所有必要的库 (torch, wandb, glob, os, etc.)。
2.  准备好文件目录结构，如下所示。
3.  在脚本的调用处，修改 `model_names` 列表，填入需要对比的模型名称。
4.  运行相应的评估器。

    命令行使用示例:
    
    # 二值分割评估
    python prediction.py \
        --mode binary \
        --model-names unet deeplab \
        --data-root /path/to/data \
        --root-pred-dir /path/to/predictions \
        --dataset-name dataset-1 \
        --split test \
        --plot-bad-cases \
        --plot-threshold 0.7 \
        --threshold 0.5 \
        --wandb-project cell_segmentation \
        --wandb-mode online
    
    # 实例分割评估
    python prediction.py \
        --mode instance \
        --model-names livecell_dataset \
        --data-root /mnt/disk2/Dataset/livecell_dataset \
        --root-pred-dir /mnt/disk2/Dataset/pred_dataset \
        --dataset-name livecell_dataset \
        --split train \
        --plot-bad-cases \
        --plot-threshold 0.5 \
        --iou-threshold 0.5 \
        --wandb-project cell_instance_segmentation \
        --wandb-mode online
    
    Python API 使用示例:
    # 二值分割评估
    evaluator = BinarySegmentationEvaluator(...)
    evaluator.run(...)
    
    # 实例分割评估
    evaluator = InstanceSegmentationEvaluator(...)
    evaluator.run(...)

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
import wandb
import glob
import argparse
import os
import shutil
from typing import Dict, Any, List, Tuple, Optional
from abc import ABC, abstractmethod
from tqdm import tqdm
from src.evaluation import SegMetricsTorch, InstanceSegMetricsTorch
from src.visualization import SegmentationComparator, plot_model_summary, plot_score_distribution

# 配置代理（如果需要，优先使用环境变量）
if "http_proxy" not in os.environ:
    os.environ["http_proxy"] = "http://172.168.10.111:1080"
if "https_proxy" not in os.environ:
    os.environ["https_proxy"] = "http://172.168.10.111:1080"


class BaseSegmentationEvaluator(ABC):
    """
    分割评估器的基类，包含共同逻辑。
    """

    def __init__(
        self,
        model_names: List[str],
        img_dir: str,
        mask_dir: str,
        root_pred_dir: str,
        dataset_name: str,
        split_name: str,
        want_to_plot: bool = False,
        plot_threshold: float = 0.7,
        reference_model_name: Optional[str] = None,
        max_wandb_plots: int = 50,
    ):
        self.model_names = model_names
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.root_pred_dir = root_pred_dir
        self.dataset_name = dataset_name
        self.split_name = split_name
        self.want_to_plot = want_to_plot
        self.plot_threshold = plot_threshold
        self.max_wandb_plots = max_wandb_plots

        # 基准模型逻辑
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
        """获取基准模型的所有预测文件名。"""
        print(f"--- Using model '{self.reference_model}' as the reference for file matching. ---")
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

    def _export_case_files(self, strategy_name: str, base_name: str, input_path: str, mask_path: str, pred_path: str):
        """
        将原图、GT Mask、预测结果三个文件复制到 bad_case_analysis 目录下。
        
        Args:
            strategy_name: 策略名称，用于创建子目录
            base_name: 文件基础名称（不含扩展名）
            input_path: 原始图像路径
            mask_path: GT Mask 路径
            pred_path: 预测结果路径
        """
        # 构建目标目录路径
        target_dir = os.path.join(self.root_pred_dir, 'bad_case_analysis', strategy_name)
        os.makedirs(target_dir, exist_ok=True)
        
        # 获取文件扩展名
        input_ext = os.path.splitext(input_path)[1]
        mask_ext = os.path.splitext(mask_path)[1]
        pred_ext = os.path.splitext(pred_path)[1]
        
        # 构建目标文件路径（添加后缀以避免混淆）
        target_input_path = os.path.join(target_dir, f"{base_name}_img{input_ext}")
        target_mask_path = os.path.join(target_dir, f"{base_name}_mask{mask_ext}")
        target_pred_path = os.path.join(target_dir, f"{base_name}_pred{pred_ext}")
        
        # 复制文件
        try:
            shutil.copy2(input_path, target_input_path)
            shutil.copy2(mask_path, target_mask_path)
            shutil.copy2(pred_path, target_pred_path)
        except Exception as e:
            print(f"Warning: Failed to export case files for {base_name} to {strategy_name}: {e}")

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

    def _analyze_and_export_bad_cases(self, model_metrics_for_bins: Dict, all_filenames: List) -> List:
        """
        多维度 Bad Case 自动分流与分析。
        
        实现以下筛选策略：
        - Strategy 1 (Hard Fail): 主指标低于阈值
        - Strategy 2 (Severe Under-segmentation): recall < 0.5
        - Strategy 3 (Severe Over-segmentation): precision < 0.5
        - Strategy 4 (High Merge Rate): merge_rate > 0.1 (仅 Instance 模式)
        
        返回 W&B 图片列表（包含所有触发策略的样本，当 want_to_plot=True 时）。
        
        Code Review 修复：
        1. 安全的字典访问：使用显式的键存在性检查
        2. should_plot 逻辑：所有策略触发的样本都会在 W&B 显示
        3. IO 性能优化：预先构建文件路径映射，避免循环内 glob
        """
        plot_wandb_figs = []
        
        if not (all_filenames and self.model_names and self.model_names[0] in model_metrics_for_bins):
            return plot_wandb_figs

        first_model_name = self.model_names[0]
        metric_key = self.primary_metric

        print(f"\n--- Analyzing Bad Cases (Multi-dimensional Triage) ---")

        # 安全检查：确保主指标存在
        if first_model_name not in model_metrics_for_bins:
            print(f"Warning: Model '{first_model_name}' not found in metrics. Skipping bad case analysis.")
            return []
        
        if metric_key not in model_metrics_for_bins[first_model_name]:
            print(f"Warning: Primary metric '{metric_key}' not found. Skipping bad case analysis.")
            return []

        # 性能优化：预先构建文件路径映射
        print("  Building file path mapping...")
        file_mapping = self._build_file_path_mapping(all_filenames)
        print(f"  Found {len(file_mapping)} valid file pairs.")

        # 统计各策略触发的样本数
        strategy_counts = {
            'Strategy1': 0,
            'Strategy2': 0,
            'Strategy3': 0,
            'Strategy4': 0
        }

        # 定义可用的指标键（用于安全检查）
        available_metrics = set(model_metrics_for_bins[first_model_name].keys())

        # W&B 图片计数器
        wandb_plot_count = 0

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
            should_plot = False

            # Strategy 1: 主指标过低
            if metric_key in first_model_metrics and first_model_metrics[metric_key] is not None:
                primary_score = first_model_metrics[metric_key]
                if primary_score < self.plot_threshold:
                    strategy_name = f"Low_{metric_key.capitalize()}"
                    triggered_strategies.append(('Strategy1', strategy_name))
                    should_plot = True

            # Strategy 2: Severe Under-segmentation (recall < 0.5)
            # 安全检查：确保 recall 键存在且值有效
            if 'recall' in first_model_metrics and first_model_metrics['recall'] is not None:
                recall = first_model_metrics['recall']
                if recall < 0.5:
                    strategy_name = "Severe_Under_Segmentation_LowRecall"
                    triggered_strategies.append(('Strategy2', strategy_name))
                    should_plot = True  # 修复：所有策略触发时都应该绘图

            # Strategy 3: Severe Over-segmentation (precision < 0.5)
            # 安全检查：确保 precision 键存在且值有效
            if 'precision' in first_model_metrics and first_model_metrics['precision'] is not None:
                precision = first_model_metrics['precision']
                if precision < 0.5:
                    strategy_name = "Severe_Over_Segmentation_LowPrec"
                    triggered_strategies.append(('Strategy3', strategy_name))
                    should_plot = True  # 修复：所有策略触发时都应该绘图

            # Strategy 4: High Merge Rate (仅 Instance 模式)
            # 安全检查：确保 merge_rate 键存在且值有效
            if 'merge_rate' in first_model_metrics and first_model_metrics['merge_rate'] is not None:
                merge_rate = first_model_metrics['merge_rate']
                if merge_rate > 0.1:
                    strategy_name = "High_Merge_Rate"
                    triggered_strategies.append(('Strategy4', strategy_name))
                    should_plot = True  # 修复：所有策略触发时都应该绘图

            # 如果触发了任意策略，导出文件
            if triggered_strategies:
                for strategy_id, strategy_name in triggered_strategies:
                    self._export_case_files(strategy_name, base_name, input_path, mask_path, pred_path)
                    strategy_counts[strategy_id] += 1

            # 修复：所有策略触发的样本都会在 W&B 显示（当 want_to_plot=True 时）
            # 但受 max_wandb_plots 限制
            if should_plot and self.want_to_plot and wandb_plot_count < self.max_wandb_plots:
                plot_data = {
                    'input': input_path,
                    'mask': mask_path,
                    'predictions': {}
                }

                for model_name in self.model_names:
                    if model_name not in model_metrics_for_bins:
                        continue
                    
                    # 安全的边界检查
                    model_metrics = model_metrics_for_bins[model_name]
                    if metric_key not in model_metrics or i >= len(model_metrics[metric_key]):
                        continue

                    # 安全地构建图像特定指标
                    image_specific_metrics = {}
                    for key, value_list in model_metrics.items():
                        if i < len(value_list):
                            image_specific_metrics[key] = value_list[i]
                        else:
                            image_specific_metrics[key] = None

                    model_pred_path = os.path.join(self.root_pred_dir, model_name, self.split_name, pred_filename_full)
                    if not os.path.exists(model_pred_path):
                        continue

                    plot_data['predictions'][model_name] = {
                        'pred': model_pred_path,
                        'metrics': image_specific_metrics
                    }

                wandb_img = self.plotter.plot_detailed_comparison(plot_data, output_mode='wandb')
                if wandb_img:
                    plot_wandb_figs.append(wandb_img)
                    wandb_plot_count += 1

        # 打印统计信息
        print(f"\n--- Bad Case Analysis Summary ---")
        print(f"Strategy 1 (Low {metric_key.capitalize()}): {strategy_counts['Strategy1']} cases")
        print(f"Strategy 2 (Severe Under-segmentation): {strategy_counts['Strategy2']} cases")
        print(f"Strategy 3 (Severe Over-segmentation): {strategy_counts['Strategy3']} cases")
        print(f"Strategy 4 (High Merge Rate): {strategy_counts['Strategy4']} cases")
        print(f"W&B plots generated: {len(plot_wandb_figs)} cases (limit: {self.max_wandb_plots})")
        if wandb_plot_count >= self.max_wandb_plots:
            print(f"Note: W&B plot limit reached. File exports continued for all bad cases.")

        return plot_wandb_figs

    @abstractmethod
    def _get_plot_ranges(self) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]:
        """获取绘图时的Y轴范围和分布图bins。子类必须实现此方法。"""
        pass

    def run(self, wandb_project: str, wandb_entity: str, wandb_run_name: Optional[str] = None, wandb_mode: str = "online"):
        """运行评估流程并记录到W&B。"""
        if not wandb_run_name:
            wandb_run_name = f'{self.dataset_name}-{self.split_name}-compare'

        try:
            wandb.init(
                project=wandb_project,
                entity=wandb_entity,
                name=wandb_run_name,
                dir='experiment/metrics_logs',
                mode=wandb_mode
            )

            metrics_summary, metrics_by_image, filenames = self._calculate_metrics()

            if not metrics_summary:
                print("No metrics calculated.")
                return

            # 获取绘图范围配置
            special_ranges, dist_bins = self._get_plot_ranges()

            # 宏观指标
            summary_fig = plot_model_summary(metrics_summary, special_ranges=special_ranges)

            # 分布图
            distribution_figs = plot_score_distribution(metrics_by_image, dist_bins)

            # Bad Case 分析与导出
            detailed_figs = self._analyze_and_export_bad_cases(metrics_by_image, filenames)

            log_payload = {
                f"{self.split_name.capitalize()} Summary": summary_fig,
                **{f"{self.split_name.capitalize()} {k}": v for k, v in distribution_figs.items()}
            }
            if detailed_figs:
                log_payload[f"{self.split_name.capitalize()} Bad Cases"] = detailed_figs

            wandb.log(log_payload)
            print(f"\nSuccessfully logged artifacts for '{self.split_name}'.")

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error during evaluation: {e}")
            raise
        finally:
            if wandb.run:
                wandb.finish()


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
        want_to_plot: bool = False,
        plot_threshold: float = 0.7,
        reference_model_name: Optional[str] = None,
        threshold: float = 0.5,
        compute_hausdorff: bool = False,
        max_wandb_plots: int = 50,
    ):
        super().__init__(
            model_names=model_names,
            img_dir=img_dir,
            mask_dir=mask_dir,
            root_pred_dir=root_pred_dir,
            dataset_name=dataset_name,
            split_name=split_name,
            want_to_plot=want_to_plot,
            plot_threshold=plot_threshold,
            reference_model_name=reference_model_name,
            max_wandb_plots=max_wandb_plots,
        )

        print(">>> Initializing Evaluation in [BINARY] mode (Dice, IoU)...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
        self.metrics_calculator = SegMetricsTorch(
            device=self.device,
            threshold=threshold,
            compute_hausdorff=compute_hausdorff
        )
        self.primary_metric = 'dice'
        self.plotter = SegmentationComparator(mode='binary')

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


    def _get_plot_ranges(self) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]:
        """获取二值分割的绘图范围配置。"""
        special_ranges = {
            'dice': (0.5, 1.0),
            'iou': (0.5, 1.0),
            'precision': (0.5, 1.0),
            'recall': (0.5, 1.0)
        }
        dist_bins = {
            'dice': (0.7, 0.9),
            'iou': (0.6, 0.8)
        }
        return special_ranges, dist_bins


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
        want_to_plot: bool = False,
        plot_threshold: float = 0.7,
        reference_model_name: Optional[str] = None,
        iou_threshold: float = 0.5,
        max_wandb_plots: int = 50,
    ):
        super().__init__(
            model_names=model_names,
            img_dir=img_dir,
            mask_dir=mask_dir,
            root_pred_dir=root_pred_dir,
            dataset_name=dataset_name,
            split_name=split_name,
            want_to_plot=want_to_plot,
            plot_threshold=plot_threshold,
            reference_model_name=reference_model_name,
            max_wandb_plots=max_wandb_plots,
        )

        print(">>> Initializing Evaluation in [INSTANCE] mode (PQ, F1, Split/Merge)...")
        self.metrics_calculator = InstanceSegMetricsTorch(
            iou_threshold=iou_threshold
        )
        self.primary_metric = 'pq'
        self.plotter = SegmentationComparator(mode='instance')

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


    def _get_plot_ranges(self) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]]:
        """获取实例分割的绘图范围配置。"""
        special_ranges = {
            'pq': (0.5, 1.0),
            'sq': (0.5, 1.0),
            'rq': (0.5, 1.0),
            'f1': (0.5, 1.0),
            'precision': (0.5, 1.0),
            'recall': (0.5, 1.0),
            'ap_50': (0.5, 1.0),
            'split_rate': (0.0, 0.2),
            'merge_rate': (0.0, 0.2)
        }
        dist_bins = {
            'pq': (0.5, 0.7),
            'f1': (0.7, 0.9),
            'sq': (0.7, 0.9),
            'precision': (0.7, 0.9),
            'recall': (0.7, 0.9),
            'rq': (0.6, 0.8),
            'ap_50': (0.7, 0.9)
        }
        return special_ranges, dist_bins


# 为了向后兼容，保留旧的类名作为别名
SegmentationEvaluator = BinarySegmentationEvaluator


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate and compare segmentation models.",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument('--model-names', nargs='+', default=['unet', 'deeplab'], help='模型名称列表')
    parser.add_argument('--data-root', type=str, required=True, help='数据集根目录')
    parser.add_argument('--root-pred-dir', type=str, required=True, help='预测结果根目录')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--dataset-name', type=str, default='dataset-1')
    parser.add_argument('--reference-model', type=str, default=None)
    parser.add_argument('--plot-bad-cases', action='store_true', default=False, help='是否绘制表现不佳的样本对比图')
    parser.add_argument('--plot-threshold', type=float, default=0.7)
    parser.add_argument('--max-wandb-plots', type=int, default=50, help='W&B 上传图片的最大数量限制')
    parser.add_argument('--wandb-project', type=str, default="cellinsight")
    parser.add_argument('--wandb-entity', type=str, default="crxc")
    parser.add_argument('--wandb-mode', type=str, default="online")

    # 评估模式选择
    parser.add_argument('--mode', type=str, default='binary', choices=['binary', 'instance'],
                        help="评估模式:\n"
                             " - 'binary': 传统二值分割 (默认, 计算 Dice/IoU)\n"
                             " - 'instance': 实例分割 (计算 PQ/F1/SplitRate, 彩色可视化)")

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
            want_to_plot=args.plot_bad_cases,
            plot_threshold=args.plot_threshold,
            reference_model_name=args.reference_model,
            iou_threshold=args.iou_threshold,
            max_wandb_plots=args.max_wandb_plots,
        )
    else:  # binary
        evaluator = BinarySegmentationEvaluator(
            model_names=args.model_names,
            img_dir=final_img_dir,
            mask_dir=final_mask_dir,
            root_pred_dir=args.root_pred_dir,
            dataset_name=args.dataset_name,
            split_name=args.split,
            want_to_plot=args.plot_bad_cases,
            plot_threshold=args.plot_threshold,
            reference_model_name=args.reference_model,
            threshold=args.threshold,
            compute_hausdorff=args.compute_hausdorff,
            max_wandb_plots=args.max_wandb_plots,
        )

    evaluator.run(
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_mode=args.wandb_mode
    )


if __name__ == "__main__":
    main()
