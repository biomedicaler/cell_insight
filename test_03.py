import os
import glob
from cellpose import models, plot
import cv2
import numpy as np
import matplotlib.pyplot as plt

base_input_folder = '/mnt/disk2/Dataset/Incucyte'
# cell_types_to_process = ['mEC-25', 'Huh7', 'JIMT-1', 'Skhep1']
cell_types_to_process = ['mEC-25', 'Huh7']
target_input_folder = 'Ph'
target_output_folder = 'cellpose_Ph_mask'
file_extension = 'tif'
custom_model_path = '/home/wsy_cellspace/data/cpsam'

print("正在加载模型...")
model = models.CellposeModel(gpu=True, use_bfloat16=False, pretrained_model=custom_model_path)
print("模型加载完毕。")
figure = plt.figure(figsize=(12, 8))
all_image_files = []
print("开始根据指定列表搜索文件...")

for cell_type in cell_types_to_process:
    current_search_root = os.path.join(base_input_folder, cell_type)
    if not os.path.isdir(current_search_root):
        print(f"  > 警告: 找不到指定文件夹 {current_search_root}，已跳过。")
        continue
    search_path = os.path.join(current_search_root, '**', target_input_folder, f'*.{file_extension}')
    found_files = glob.glob(search_path, recursive=True)
    all_image_files.extend(found_files)
total_files = len(all_image_files)

processed_count = 0
error_count = 0
if total_files == 0:
    print(f"\n在指定文件夹中未找到任何符合条件的 '.{file_extension}' 文件。")
else:
    print(f"\n总共找到了 {total_files} 个文件，开始处理...")
    for img_path in all_image_files:
        try:
            img = cv2.imread(img_path)
            if img is None:
                print(f"\n  > 警告: 无法读取图片 {img_path}，已跳过。")
                error_count += 1
                continue

            masks_img = model.eval(img, flow_threshold=0.4, cellprob_threshold=0.0, tile_overlap=0.1)
            base_filename = os.path.splitext(os.path.basename(img_path))[0]
            parent_dir = os.path.dirname(os.path.dirname(img_path))
            output_dir = os.path.join(parent_dir, target_output_folder)
            os.makedirs(output_dir, exist_ok=True)
            output_save_name = os.path.join(output_dir, base_filename)
            figure.clear()

            plot.show_segmentation(figure, img, masks_img[0], masks_img[1][0], file_name=output_save_name)
            processed_count += 1
            print(f" > 进度: {processed_count} / {total_files}")


        except Exception as e:
            print(f"\n  > 处理 {img_path} 时发生错误: {e}")
            error_count += 1

plt.close(figure)
print(f"\n所有图片处理完毕。")  # 用 \n 换行，避免覆盖最后一行进度
print(f"  > 成功处理: {processed_count} 张")
print(f"  > 失败/跳过: {error_count} 张")