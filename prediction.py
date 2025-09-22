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


class SegmentationEvaluator:
    """
    一个用于评估和比较图像分割模型性能的类。

    该类负责计算指标、生成可视化图表，并将结果记录到 Weights & Biases。
    """

    def __init__(self, model_names: List[str], img_dir: str, mask_dir: str, root_pred_dir: str,
                 dataset_name: str, want_to_plot: bool = False, plot_threshold: float = 0.7):
        """
        初始化评估器。

        Args:
            model_names (List[str]): 需要评估的模型名称列表。
            img_dir (str): 原始输入图像所在的目录。
            mask_dir (str): 真实掩码（ground truth）所在的目录。
            root_pred_dir (str): 存放模型预测结果的根目录。
                                 每个模型的预测结果应存放在以模型名称命名的子目录中。
            dataset_name (str): 数据集名称，用于W&B运行命名。
            want_to_plot (bool): 是否为低分样本生成详细的对比图。
            plot_threshold (float): 用于确定哪些样本得分过低需要绘图的阈值。
        """
        self.model_names = model_names
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.root_pred_dir = root_pred_dir
        self.dataset_name = dataset_name
        self.want_to_plot = want_to_plot
        self.plot_threshold = plot_threshold

        self.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
        self.metrics_calculator = SegMetricsTorch(device=self.device)
        self.plotter = SegmentationComparator()

    def _calculate_metrics(self) -> Tuple[Dict, Dict, List]:
        """为所有模型计算并收集指标。"""
        model_metrics_for_summary = {}
        model_metrics_for_bins = {}
        all_filenames = []

        for model_name in self.model_names:
            print(f"--- Collecting data for model: {model_name} ---")
            self.metrics_calculator.reset()
            pred_dir_for_model = os.path.join(self.root_pred_dir, model_name)
            pred_files = sorted(glob.glob(os.path.join(pred_dir_for_model, '*.tif')))

            if not pred_files:
                print(f"Warning: 在'{pred_dir_for_model}'中未找到 .tif 文件。跳过此模型。")
                continue
            
            if not all_filenames:
                all_filenames = [os.path.basename(p) for p in pred_files]

            for pred_path in pred_files:
                pred_filename = os.path.basename(pred_path)
                mask_path = os.path.join(self.mask_dir, pred_filename)

                if not os.path.exists(mask_path):
                    print(f"Warning: Mask not found for {pred_filename} at {mask_path}. Skipping.")
                    continue

                try:
                    self.metrics_calculator.update(pred_path, mask_path)
                except Exception as e:
                    print(f"Error processing {pred_filename}: {e}. Skipping.")
                    continue
            
            model_metrics_for_summary[model_name] = self.metrics_calculator.compute('macro')
            model_metrics_for_bins[model_name] = self.metrics_calculator.get_metrics()
        
        return model_metrics_for_summary, model_metrics_for_bins, all_filenames

    def _generate_detailed_plots(self, model_metrics_for_bins: Dict, all_filenames: List) -> List:
        """为表现不佳的样本生成详细的可视化图表。"""
        plot_wandb_figs = []
        if not (self.want_to_plot and all_filenames and self.model_names and self.model_names[0] in model_metrics_for_bins):
            return plot_wandb_figs

        first_model_name = self.model_names[0]
        print(f"\n--- Generating detailed plots for scores below {self.plot_threshold} (based on model '{first_model_name}') ---")
        
        for i, filename in enumerate(all_filenames):
            dice_score = model_metrics_for_bins[first_model_name]['dice'][i]
            iou_score = model_metrics_for_bins[first_model_name]['iou'][i]

            if dice_score < self.plot_threshold or iou_score < self.plot_threshold:
                plot_data = {
                    'input': os.path.join(self.img_dir, filename),
                    'mask': os.path.join(self.mask_dir, filename),
                    'predictions': {}
                }

                for model_name in self.model_names:
                    if model_name not in model_metrics_for_bins:
                        continue
                    
                    image_specific_metrics = {
                        key: value[i] for key, value in model_metrics_for_bins[model_name].items()
                    }
                    
                    plot_data['predictions'][model_name] = {
                        'pred': os.path.join(self.root_pred_dir, model_name, filename),
                        'metrics': image_specific_metrics
                    }
                
                wandb_img = self.plotter.plot_detailed_comparison(plot_data, output_mode='wandb')
                plot_wandb_figs.append(wandb_img)
        
        return plot_wandb_figs

    def run(self, wandb_project: str, wandb_entity: str, wandb_run_name: str = None):
        """
        执行完整的评估流程：计算指标、生成图表并上传到 W&B。
        """
        if not wandb_run_name:
            wandb_run_name = f'{self.dataset_name}-compare'

        try:
            wandb.init(
                project=wandb_project,
                entity=wandb_entity,
                name=wandb_run_name,
                dir='experiment/metrics_logs',
                mode="offline"
            )

            metrics_summary, metrics_by_image, filenames = self._calculate_metrics()

            if not metrics_summary:
                print("No metrics were calculated. Exiting.")
                return

            # 生成并记录汇总图表
            summary_fig = plot_model_summary(metrics_summary, special_ranges={
                'dice': (0.5, 1.0), 'iou': (0.5, 1.0), 'precision': (0.5, 1.0),
                'recall': (0.5, 1.0), 'specificity': (0.8, 1.0)
            })
            
            # 生成并记录分布图
            distribution_figs = plot_score_distribution(metrics_by_image, {
                'dice': (0.7, 0.9), 'iou': (0.6, 0.8), 'precision': (0.7, 0.9),
                'recall': (0.7, 0.9), 'specificity': (0.7, 0.9) 
            })

            # 生成并记录低分样本的详细对比图
            detailed_figs = self._generate_detailed_plots(metrics_by_image, filenames)

            # 统一记录到 W&B
            log_payload = {
                "Summary": summary_fig,
                **distribution_figs # 解包字典
            }
            if detailed_figs:
                log_payload["Detailed Comparisons"] = detailed_figs

            wandb.log(log_payload)
            print("\nSuccessfully logged all artifacts to Weights & Biases.")

        except Exception as e:
            print(f"An error occurred during the evaluation run: {e}")
        finally:
            wandb.finish()


def main():
    """-   **原始图像目录 (img_dir)**: 存放用于测试的原始图像。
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
    """
    parser = argparse.ArgumentParser(description="Evaluate and compare segmentation models.")

    parser.add_argument('--model-names', nargs='+', 
                        default=['U-Net-livecell', 'Deeplabv3-livecell', 'cellpose-base-livecell'],
                        help='model_name_1, model_name_2 ...')

    parser.add_argument('--img-dir', type=str, 
                        default='/home/wsy_cellspace/livecell/livecell_coco_test/images',
                        help='/path/to/your/images/')

    parser.add_argument('--mask-dir', type=str, 
                        default='/home/wsy_cellspace/livecell/livecell_coco_test/masks',
                        help='/path/to/your/masks/')

    parser.add_argument('--root-pred-dir', type=str, 
                        default='/mnt/disk1/cell_space/preds',
                        help='/path/to/your/pred/')

    parser.add_argument('--dataset-name', type=str, 
                        default='livecell',
                        help='使用的数据集名称(deepcell、livecell、incucyte)，用于W&B运行命名.')

    parser.add_argument('--plot-bad-cases', action='store_false',
                        help='是否启动绘图功能，针对在第一个模型上表现不佳的样本生成详细对比图，默认开启')

    parser.add_argument('--plot-threshold', type=float, default=0.7,
                        help='用于确定哪些样本得分过低需要绘图的阈值')

    parser.add_argument('--wandb-project', type=str, default="cellinsight",
                        help='Weights & Biases project name.')

    parser.add_argument('--wandb-entity', type=str, default="crxc",
                        help='Weights & Biases entity.')

    args = parser.parse_args()

    evaluator = SegmentationEvaluator(
        model_names=args.model_names,
        img_dir=args.img_dir,
        mask_dir=args.mask_dir,
        root_pred_dir=args.root_pred_dir,
        dataset_name=args.dataset_name,
        want_to_plot=args.plot_bad_cases,
        plot_threshold=args.plot_threshold
    )
    
    evaluator.run(
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=f'{args.dataset_name}-compare',
        mode='offline' #线上自行选择
    )

if __name__ == "__main__":
    main()

"""
python prediction.py \
    --model-names 'deeplab' 'cellprob'\
    --data-root '/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1' \
    --root-pred-dir '/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/inference_results' \
    --dataset-name 'incucyte-cell-1' \
    --split 'test'
"""