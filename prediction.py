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
from src.evaluation import SegMetricsTorch
from src.visualization import SegmentationComparator, plot_model_summary, plot_score_distribution
import os

os.environ["http_proxy"] = "http://172.168.10.111:1080"
os.environ["https_proxy"] = "http://172.168.10.111:1080"


class SegmentationEvaluator:
    """
    一个用于评估和比较图像分割模型性能的类。
    """

    def __init__(self, model_names: List[str], img_dir: str, mask_dir: str, root_pred_dir: str,
                 dataset_name: str, split_name: str, want_to_plot: bool = False, plot_threshold: float = 0.7,
                 reference_model_name: str = None): # 新增参数
        self.model_names = model_names
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.root_pred_dir = root_pred_dir
        self.dataset_name = dataset_name
        self.split_name = split_name
        self.want_to_plot = want_to_plot
        self.plot_threshold = plot_threshold
        # 新增逻辑：决定基准模型
        if reference_model_name and reference_model_name in model_names:
            self.reference_model = reference_model_name
        else:
            if reference_model_name:
                print(f"Warning: Reference model '{reference_model_name}' not in model list. Defaulting to the first model: '{model_names[0]}'.")
            self.reference_model = model_names[0]

        self.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
        self.metrics_calculator = SegMetricsTorch(device=self.device)
        self.plotter = SegmentationComparator()

    def _get_target_filenames(self) -> List[str]:
        """获取基准模型的所有预测文件名，用于对齐评估样本。"""
        print(f"--- Using model '{self.reference_model}' as the reference for file matching. ---")
        ref_model_pred_dir = os.path.join(self.root_pred_dir, self.reference_model, self.split_name)
        
        supported_exts = ['*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg']
        ref_files = sorted([f for ext in supported_exts for f in glob.glob(os.path.join(ref_model_pred_dir, ext))])

        if not ref_files:
            print(f"Error: No prediction files found for the reference model '{self.reference_model}' in '{ref_model_pred_dir}'.")
            return []
            
        return [os.path.basename(p) for p in ref_files]

    def _calculate_metrics(self) -> Tuple[Dict, Dict, List]:
        """为所有模型计算并收集指标。"""
        model_metrics_for_summary = {}
        model_metrics_for_bins = {}
        
        # 1. 获取基准文件名列表
        target_filenames = self._get_target_filenames()
        if not target_filenames:
            return {}, {}, []

        # 2. 遍历所有模型，并使用基准文件列表进行评估
        for model_name in self.model_names:
            print(f"--- Collecting data for model: {model_name} on split: {self.split_name} ---")
            self.metrics_calculator.reset()
            pred_dir_for_model = os.path.join(self.root_pred_dir, model_name, self.split_name)
            
            # 遍历基准文件
            for pred_filename_full in target_filenames:
                pred_path = os.path.join(pred_dir_for_model, pred_filename_full)

                # 检查当前模型是否存在对应的预测文件
                if not os.path.exists(pred_path):
                    print(f"Warning: Prediction file '{pred_filename_full}' not found for model '{model_name}'. Skipping this file for this model.")
                    continue

                base_name = os.path.splitext(pred_filename_full)[0]
                mask_search_pattern = os.path.join(self.mask_dir, base_name + '.*')
                mask_files_found = glob.glob(mask_search_pattern)

                if not mask_files_found:
                    print(f"Warning: Mask not found for base name '{base_name}' in '{self.mask_dir}'. Skipping.")
                    continue
                
                mask_path = mask_files_found[0]
                if len(mask_files_found) > 1:
                    print(f"Warning: Found multiple masks for '{base_name}'. Using '{os.path.basename(mask_path)}'.")

                try:
                    self.metrics_calculator.update(pred_path, mask_path)
                except Exception as e:
                    print(f"Error processing {pred_filename_full}: {e}. Skipping.")
                    continue
            
            # 只有在处理了至少一个文件后才计算指标
            if self.metrics_calculator.get_metrics().get('dice'):
                model_metrics_for_summary[model_name] = self.metrics_calculator.compute('macro')
                model_metrics_for_bins[model_name] = self.metrics_calculator.get_metrics()
            else:
                print(f"Warning: No valid metrics were calculated for model '{model_name}'. It might be missing all target files.")

        return model_metrics_for_summary, model_metrics_for_bins, target_filenames


    def _generate_detailed_plots(self, model_metrics_for_bins: Dict, all_filenames: List) -> List:
        """为表现不佳的样本生成详细的可视化图表。"""
        plot_wandb_figs = []
        if not (self.want_to_plot and all_filenames and self.model_names and self.model_names[0] in model_metrics_for_bins):
            return plot_wandb_figs

        first_model_name = self.model_names[0]
        print(f"\n--- Generating detailed plots for scores below {self.plot_threshold} (based on model '{first_model_name}') ---")
        
        for i, pred_filename_full in enumerate(all_filenames):
            # 检查第一个模型是否有足够的指标数据
            if i >= len(model_metrics_for_bins[first_model_name]['dice']):
                continue

            dice_score = model_metrics_for_bins[first_model_name]['dice'][i]
            iou_score = model_metrics_for_bins[first_model_name]['iou'][i]

            if dice_score < self.plot_threshold or iou_score < self.plot_threshold:
                base_name = os.path.splitext(pred_filename_full)[0]

                input_search = glob.glob(os.path.join(self.img_dir, base_name + '.*'))
                if not input_search:
                    print(f"Plotting Warning: Input image not found for '{base_name}'. Skipping plot.")
                    continue
                input_path = input_search[0]

                mask_search = glob.glob(os.path.join(self.mask_dir, base_name + '.*'))
                if not mask_search:
                    print(f"Plotting Warning: Mask not found for '{base_name}'. Skipping plot.")
                    continue
                mask_path = mask_search[0]

                plot_data = {
                    'input': input_path,
                    'mask': mask_path,
                    'predictions': {}
                }

                for model_name in self.model_names:
                    if model_name not in model_metrics_for_bins or i >= len(model_metrics_for_bins[model_name]['dice']):
                        continue
                    
                    image_specific_metrics = {
                        key: value[i] for key, value in model_metrics_for_bins[model_name].items()
                    }
                    
                    pred_path = os.path.join(self.root_pred_dir, model_name, self.split_name, pred_filename_full)
                    if not os.path.exists(pred_path):
                        print(f"Plotting Warning: Prediction file not found at '{pred_path}'. Skipping for this model.")
                        continue
                        
                    plot_data['predictions'][model_name] = {
                        'pred': pred_path,
                        'metrics': image_specific_metrics
                    }
                
                wandb_img = self.plotter.plot_detailed_comparison(plot_data, output_mode='wandb')
                plot_wandb_figs.append(wandb_img)
        
        return plot_wandb_figs

    def run(self, wandb_project: str, wandb_entity: str, wandb_run_name: str = None, wandb_mode: str = "online"):
        """
        执行完整的评估流程：计算指标、生成图表并上传到 W&B。
        """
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
                print("No metrics were calculated. Exiting.")
                return

            # 宏观指标对比图
            summary_fig = plot_model_summary(metrics_summary, special_ranges={
                'dice': (0.5, 1.0), 'iou': (0.5, 1.0), 'precision': (0.5, 1.0),
                'recall': (0.5, 1.0), 'specificity': (0.8, 1.0)
            })
            
            # 指标分布图
            distribution_figs = plot_score_distribution(metrics_by_image, {
                'dice': (0.7, 0.9), 'iou': (0.6, 0.8), 'precision': (0.7, 0.9),
                'recall': (0.7, 0.9), 'specificity': (0.7, 0.9) 
            })

            # 低分样本详细对比图
            detailed_figs = self._generate_detailed_plots(metrics_by_image, filenames)

            log_payload = {
                f"{self.split_name.capitalize()} Summary": summary_fig,
                **{f"{self.split_name.capitalize()} {k}": v for k, v in distribution_figs.items()}
            }
            if detailed_figs:
                log_payload[f"{self.split_name.capitalize()} Bad Cases"] = detailed_figs

            wandb.log(log_payload)
            print(f"\nSuccessfully logged all artifacts for '{self.split_name}' split to Weights & Biases.")

        except Exception as e:
            print(f"An error occurred during the evaluation run: {e}")
        finally:
            if wandb.run:
                wandb.finish()


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate and compare segmentation models.",
        formatter_class=argparse.RawTextHelpFormatter # 保持帮助信息中的格式
    )

    parser.add_argument('--model-names', nargs='+', 
                        default=['unet', 'deeplab', 'cellprob'],
                        help='需要评估的一个或多个模型的名称, e.g., --model-names unet cellprob')

    # --- 主要修改点 ---
    parser.add_argument('--data-root', type=str, 
                        default='/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1',
                        help='数据集的根目录，其下应包含 train/val/test 子目录。\n'
                             '例如: /path/to/dataset/ \n'
                             '脚本会自动拼接为 /path/to/dataset/[split]/images')

    parser.add_argument('--root-pred-dir', type=str, 
                        default='/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/inference_results',
                        help='存放所有模型预测结果的根目录。\n'
                             '其目录结构应为: root_pred_dir/model_name/split_name/image.tif')
    
    parser.add_argument('--split', type=str, 
                        default='test',
                        choices=['train', 'val', 'test'],
                        help="要评估的数据集划分 ('train', 'val', 'test')")

    parser.add_argument('--dataset-name', type=str, 
                        default='incucyte-cell-1',
                        help='数据集的简称，主要用于W&B的运行命名。')
    
    parser.add_argument('--reference-model', type=str, default='cellprob',
                        help='(可选) 指定一个模型名作为文件列表的基准，以确保所有模型在相同的图像上进行评估。\n'
                             '如果不提供，则默认使用 --model-names 列表中的第一个模型作为基准。')

    parser.add_argument('--plot-bad-cases', action='store_true', default=True,
                        help='(默认开启) 为第一个模型表现差的样本生成详细对比图。')
    parser.add_argument('--no-plot-bad-cases', dest='plot_bad_cases', action='store_false',
                        help='关闭为表现差样本生成对比图的功能。')

    parser.add_argument('--plot-threshold', type=float, default=0.7,
                        help='用于界定"表现差"样本的分数阈值 (Dice 或 IoU)。')

    parser.add_argument('--wandb-project', type=str, default="cellinsight",
                        help='Weights & Biases 的项目名称。')

    parser.add_argument('--wandb-entity', type=str, default="crxc",
                        help='Weights & Biases 的实体/用户名。')
    
    parser.add_argument('--wandb-mode', type=str, default="online", choices=['online', 'offline', 'disabled'],
                        help='设置 W&B 的运行模式。')

    args = parser.parse_args()

    # --- 动态构建图像和掩码目录 ---
    final_img_dir = os.path.join(args.data_root, args.split, 'images')
    final_mask_dir = os.path.join(args.data_root, args.split, 'masks')

    if not os.path.isdir(final_img_dir):
        print(f"Error: Image directory not found at '{final_img_dir}'")
        return
    if not os.path.isdir(final_mask_dir):
        print(f"Error: Mask directory not found at '{final_mask_dir}'")
        return

    evaluator = SegmentationEvaluator(
        model_names=args.model_names,
        img_dir=final_img_dir,
        mask_dir=final_mask_dir,
        root_pred_dir=args.root_pred_dir,
        dataset_name=args.dataset_name,
        split_name=args.split,
        want_to_plot=args.plot_bad_cases,
        plot_threshold=args.plot_threshold,
        reference_model_name=args.reference_model # 传递新参数
    )
    
    evaluator.run(
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=f'{args.dataset_name}-{args.split}-compare',
        wandb_mode=args.wandb_mode
    )

if __name__ == "__main__":
    main()


"""
python prediction.py \
    --model-names 'cellprob' 'unet' 'deeplab' \
    --data-root '/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1' \
    --root-pred-dir '/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/inference_results' \
    --dataset-name 'incucyte-cell-1' \
    --split 'test'
"""