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
from ..src.evaluation import SegMetricsTorch
from ..src.visualization import SegmentationComparator, plot_model_summary, plot_score_distribution

def get_metrics_from_tif(model_names: list, want_to_plot: bool = False, plot_threshold: float = 0.7): 
    img_dir = ''
    mask_dir = ''
    root_pred_dir = ''
    device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
    metrics_calculator = SegMetricsTorch(device=device)
    plotter = SegmentationComparator()

    wandb.init(
        project="cellinsight",
        entity='crxc',
        name= f'{dataset}-compare',
        mode="online"
    )

    model_metrics_for_summary = {}
    model_metrics_for_bins = {}

    all_filenames = [] 
    plot_wandb_fig = []

    for model_name in model_names:
        metrics_calculator.reset()
        pred_dir_for_model = os.path.join(root_pred_dir, model_name)
        pred_files = sorted(glob.glob(os.path.join(pred_dir_for_model, '*.tif')))
        if not pred_files:
            print(f"Warning: 在'{pred_dir_for_model}'中未找到 .tif 文件。跳过此模型。")
            continue
        
        if not all_filenames:
            all_filenames = [os.path.basename(p) for p in pred_files]
        
        print(f"--- Collecting data for model: {model_name} ---")
        for i, pred_path in enumerate(pred_files):
            pred_filename = os.path.basename(pred_path)
            mask_path = os.path.join(mask_dir, pred_filename)

            try:
                metrics = metrics_calculator.update(pred_path, mask_path)
            except Exception as e:
                print(f"Error processing {pred_filename}: {e}. Skipping.")
                continue

        avg_mes = metrics_calculator.compute('macro')
        mes_lists = metrics_calculator.get_metrics()
        model_metrics_for_summary[model_name] = avg_mes
        model_metrics_for_bins[model_name] = mes_lists
    
   
    if want_to_plot and all_filenames and model_names and model_names[0] in model_metrics_for_bins:
        first_model_name = model_names[0]
        for i, filename in enumerate(all_filenames):
            dice_score = model_metrics_for_bins[first_model_name]['dice'][i]
            iou_score = model_metrics_for_bins[first_model_name]['iou'][i]
            
            if dice_score < plot_threshold or iou_score < plot_threshold:
                plot_data = {
                    'input': os.path.join(img_dir, filename),
                    'mask': os.path.join(mask_dir, filename),
                    'predictions': {}
                }
                
                for model_name in model_names:
                    if model_name not in model_metrics_for_bins:
                        continue
                    
                    image_specific_metrics = {
                        key: value[i] for key, value in model_metrics_for_bins[model_name].items()
                    }
                    
                    plot_data['predictions'][model_name] = {
                        'pred': os.path.join(root_pred_dir, model_name, filename),
                        'metrics': image_specific_metrics
                    }
                wandb_img = plotter.plot_detailed_comparison(plot_data, output_mode='wandb')
                plot_wandb_fig.append(wandb_img)
    
    summmary_wandb_fig = plot_model_summary(model_metrics_for_summary, 
                                            special_ranges={
                                                'dice': (0.5, 1.0),
                                                'iou': (0.5, 1.0),
                                                'precision': (0.5, 1.0),
                                                'recall': (0.5, 1.0),
                                                'specificity': (0.8, 1.0),  
                                            })
    distribution_wandb_figs = plot_score_distribution(model_metrics_for_bins, 
                                            {'dice': (0.7, 0.9),
                                            'iou': (0.6, 0.8),
                                            'precision': (0.7, 0.9),
                                            'recall': (0.7, 0.9),
                                            'specificity': (0.7, 1.9)
                                            })  
    wandb.log({"Summary": summmary_wandb_fig})
    wandb.log(distribution_wandb_figs)
    wandb.log({"Detailed Comparisons": plot_wandb_fig})


