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
4.  运行 `get_metrics_from_tif` 函数。

    示例:
    model_list = ['unet_model_v1', 'swin_transformer_v2', 'deeplab_v3_plus']
    get_metrics_from_tif(model_names=model_list, want_to_plot=True, plot_threshold=0.7)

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
from typing import Dict, Any, List, Tuple
from src.evaluation import SegMetricsTorch, InstanceSegMetricsTorch
from src.visualization import SegmentationComparator, plot_model_summary, plot_score_distribution
import os

os.environ["http_proxy"] = "http://172.168.10.111:1080"
os.environ["https_proxy"] = "http://172.168.10.111:1080"


class SegmentationEvaluator:
    """
    一个用于评估和比较图像分割模型性能的类 (支持 Binary 和 Instance 模式)。
    """

    def __init__(self, model_names: List[str], img_dir: str, mask_dir: str, root_pred_dir: str,
                 dataset_name: str, split_name: str,
                 mode: str = 'binary',  # <--- [改动] 新增模式参数
                 want_to_plot: bool = False, plot_threshold: float = 0.7,
                 reference_model_name: str = None):

        self.model_names = model_names
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.root_pred_dir = root_pred_dir
        self.dataset_name = dataset_name
        self.split_name = split_name
        self.mode = mode  # <--- [改动] 保存模式
        self.want_to_plot = want_to_plot
        self.plot_threshold = plot_threshold

        # 基准模型逻辑
        if reference_model_name and reference_model_name in model_names:
            self.reference_model = reference_model_name
        else:
            if reference_model_name:
                print(
                    f"Warning: Reference model '{reference_model_name}' not in list. Defaulting to: '{model_names[0]}'.")
            self.reference_model = model_names[0]

        # --- [改动] 初始化核心组件 ---
        self.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")

        if self.mode == 'instance':
            print(">>> Initializing Evaluation in [INSTANCE] mode (PQ, F1, Split/Merge)...")
            # 实例化刚才写好的实例分割计算器
            self.metrics_calculator = InstanceSegMetricsTorch(
                iou_threshold=0.5
            )
            # 定义该模式下的主指标 (用于筛选 Bad Cases)
            self.primary_metric = 'pq'
        else:
            print(">>> Initializing Evaluation in [BINARY] mode (Dice, IoU)...")
            # 实例化原有的二值分割计算器
            self.metrics_calculator = SegMetricsTorch(
                device=self.device,
                threshold=0.5
            )
            self.primary_metric = 'dice'

        # 初始化可视化器，传入 mode 确保画出正确的图 (Mask vs Instance Overlay)
        self.plotter = SegmentationComparator(mode=self.mode)

    def _get_target_filenames(self) -> List[str]:
        """获取基准模型的所有预测文件名。"""
        # (保持不变)
        print(f"--- Using model '{self.reference_model}' as the reference for file matching. ---")
        ref_model_pred_dir = os.path.join(self.root_pred_dir, self.reference_model, self.split_name)

        supported_exts = ['*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg']
        ref_files = sorted([f for ext in supported_exts for f in glob.glob(os.path.join(ref_model_pred_dir, ext))])

        if not ref_files:
            print(f"Error: No prediction files found for '{self.reference_model}' in '{ref_model_pred_dir}'.")
            return []

        return [os.path.basename(p) for p in ref_files]

    def _calculate_metrics(self) -> Tuple[Dict, Dict, List]:
        """为所有模型计算并收集指标。"""
        model_metrics_for_summary = {}
        model_metrics_for_bins = {}

        target_filenames = self._get_target_filenames()
        if not target_filenames:
            return {}, {}, []

        for model_name in self.model_names:
            print(f"--- Collecting metrics for: {model_name} ---")
            self.metrics_calculator.reset()
            pred_dir_for_model = os.path.join(self.root_pred_dir, model_name, self.split_name)

            for pred_filename_full in target_filenames:
                pred_path = os.path.join(pred_dir_for_model, pred_filename_full)

                if not os.path.exists(pred_path):
                    # print(f"Warning: Missing {pred_filename_full}")
                    continue

                base_name = os.path.splitext(pred_filename_full)[0]
                mask_search_pattern = os.path.join(self.mask_dir, base_name + '.*')
                mask_files_found = glob.glob(mask_search_pattern)

                if not mask_files_found:
                    continue

                mask_path = mask_files_found[0]

                try:
                    # [改动] 这里不仅兼容 Binary 也兼容 Instance
                    # InstanceSegMetricsTorch 内部会自动把 path 转 numpy 并保留 ID
                    self.metrics_calculator.update(pred_path, mask_path)
                except Exception as e:
                    print(f"Error processing {pred_filename_full}: {e}. Skipping.")
                    continue

            # [改动] 检查是否有数据，不再硬编码 'dice'
            current_metrics = self.metrics_calculator.get_metrics()
            # 只要任意一个指标列表非空即可
            if any(len(v) > 0 for v in current_metrics.values()):
                model_metrics_for_summary[model_name] = self.metrics_calculator.compute('macro')
                model_metrics_for_bins[model_name] = current_metrics
            else:
                print(f"Warning: No valid metrics for '{model_name}'.")

        return model_metrics_for_summary, model_metrics_for_bins, target_filenames

    def _generate_detailed_plots(self, model_metrics_for_bins: Dict, all_filenames: List) -> List:
        """生成详细图表 (根据模式自适应)。"""
        plot_wandb_figs = []
        if not (self.want_to_plot and all_filenames and self.model_names and self.model_names[
            0] in model_metrics_for_bins):
            return plot_wandb_figs

        first_model_name = self.model_names[0]
        # [改动] 动态获取用于筛选的指标键名
        metric_key = self.primary_metric  # binary='dice', instance='pq'

        print(f"\n--- Generating Bad Case Plots (Threshold: {metric_key} < {self.plot_threshold}) ---")

        # 检查该模型是否有这个指标 (防止 instance 模式下没有 dice 报错)
        if metric_key not in model_metrics_for_bins[first_model_name]:
            print(f"Warning: Primary metric '{metric_key}' not found. Skipping plots.")
            return []

        for i, pred_filename_full in enumerate(all_filenames):
            if i >= len(model_metrics_for_bins[first_model_name][metric_key]):
                continue

            # 获取主要分数
            score = model_metrics_for_bins[first_model_name][metric_key][i]

            # 筛选逻辑
            if score < self.plot_threshold:
                base_name = os.path.splitext(pred_filename_full)[0]

                input_search = glob.glob(os.path.join(self.img_dir, base_name + '.*'))
                if not input_search: continue
                input_path = input_search[0]

                mask_search = glob.glob(os.path.join(self.mask_dir, base_name + '.*'))
                if not mask_search: continue
                mask_path = mask_search[0]

                plot_data = {
                    'input': input_path,
                    'mask': mask_path,
                    'predictions': {}
                }

                for model_name in self.model_names:
                    if model_name not in model_metrics_for_bins or i >= len(
                            model_metrics_for_bins[model_name][metric_key]):
                        continue

                    # 提取该图片的所有指标
                    image_specific_metrics = {
                        key: value[i] for key, value in model_metrics_for_bins[model_name].items()
                    }

                    pred_path = os.path.join(self.root_pred_dir, model_name, self.split_name, pred_filename_full)
                    if not os.path.exists(pred_path): continue

                    plot_data['predictions'][model_name] = {
                        'pred': pred_path,
                        'metrics': image_specific_metrics
                    }

                # plot_detailed_comparison 已经适配了 mode 参数
                wandb_img = self.plotter.plot_detailed_comparison(plot_data, output_mode='wandb')
                if wandb_img:
                    plot_wandb_figs.append(wandb_img)

        return plot_wandb_figs

    def run(self, wandb_project: str, wandb_entity: str, wandb_run_name: str = None, wandb_mode: str = "online"):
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

            # [改动] 根据模式设置合理的 Y 轴范围和显示的指标
            if self.mode == 'instance':
                special_ranges = {
                    'pq': (0.5, 1.0), 'sq': (0.5, 1.0), 'rq': (0.5, 1.0),
                    'f1': (0.5, 1.0), 'precision': (0.5, 1.0), 'recall': (0.5, 1.0),
                    'split_rate': (0.0, 0.2), 'merge_rate': (0.0, 0.2)
                }
                dist_bins = {
                    'pq': (0.6, 0.8), 'f1': (0.7, 0.9), 'sq': (0.7, 0.9)
                }
            else:
                special_ranges = {
                    'dice': (0.5, 1.0), 'iou': (0.5, 1.0),
                    'precision': (0.5, 1.0), 'recall': (0.5, 1.0)
                }
                dist_bins = {
                    'dice': (0.7, 0.9), 'iou': (0.6, 0.8)
                }

            # 宏观指标
            summary_fig = plot_model_summary(metrics_summary, special_ranges=special_ranges)

            # 分布图
            distribution_figs = plot_score_distribution(metrics_by_image, dist_bins)

            # 详细对比图
            detailed_figs = self._generate_detailed_plots(metrics_by_image, filenames)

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
            print(f"Error: {e}")
        finally:
            if wandb.run:
                wandb.finish()


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate and compare segmentation models.",
        formatter_class=argparse.RawTextHelpFormatter
    )

    # ... (参数保持不变)
    parser.add_argument('--model-names', nargs='+', default=['unet', 'deeplab'], help='模型名称列表')
    parser.add_argument('--data-root', type=str, required=True, help='数据集根目录')
    parser.add_argument('--root-pred-dir', type=str, required=True, help='预测结果根目录')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--dataset-name', type=str, default='dataset-1')
    parser.add_argument('--reference-model', type=str, default=None)
    parser.add_argument('--plot-bad-cases', action='store_false', default=True)
    parser.add_argument('--plot-threshold', type=float, default=0.7)
    parser.add_argument('--wandb-project', type=str, default="cellinsight")
    parser.add_argument('--wandb-entity', type=str, default="crxc")
    parser.add_argument('--wandb-mode', type=str, default="online")

    # --- [关键新增] ---
    parser.add_argument('--mode', type=str, default='binary', choices=['binary', 'instance'],
                        help="评估模式:\n"
                             " - 'binary': 传统二值分割 (默认, 计算 Dice/IoU)\n"
                             " - 'instance': 实例分割 (计算 PQ/F1/SplitRate, 彩色可视化)")

    args = parser.parse_args()

    final_img_dir = os.path.join(args.data_root, args.split, 'images')
    final_mask_dir = os.path.join(args.data_root, args.split, 'masks')

    if not os.path.isdir(final_img_dir):
        print(f"Error: Image directory not found at '{final_img_dir}'")
        return

    evaluator = SegmentationEvaluator(
        model_names=args.model_names,
        img_dir=final_img_dir,
        mask_dir=final_mask_dir,
        root_pred_dir=args.root_pred_dir,
        dataset_name=args.dataset_name,
        split_name=args.split,
        mode=args.mode,  # <--- [改动] 传入模式
        want_to_plot=args.plot_bad_cases,
        plot_threshold=args.plot_threshold,
        reference_model_name=args.reference_model
    )

    evaluator.run(
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_mode=args.wandb_mode
    )


if __name__ == "__main__":
    main()
    """
    python prediction.py \
    --mode instance \
    --model-names cellpose unet \
    --data-root /mnt/disk1/cell_space/dataset/Incucyte_data \
    --root-pred-dir /mnt/disk1/inference_results \
    --dataset-name Incucyte_Exp1 \
    --split test \
    --plot-bad-cases \
    --plot-threshold 0.7 \
    --wandb-project cell_segmentation \
    --wandb-mode online
    """