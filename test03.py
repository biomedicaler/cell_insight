import pandas as pd
import os
import shutil
from pathlib import Path


def copy_test_dataset(csv_path, target_folder):
    """
    从CSV文件中读取test数据集，并复制到指定文件夹
    
    参数:
        csv_path: CSV文件路径，包含image_path、mask2_path、split三列
        target_folder: 目标文件夹路径，将在其中创建test文件夹
    """
    # 读取CSV文件
    df = pd.read_csv(csv_path)
    
    # 检查必要的列是否存在
    required_columns = ['image_path', 'mask2_path', 'split']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV文件缺少以下列: {missing_columns}")
    
    # 筛选test数据集
    test_df = df[df['split'] == 'test'].copy()
    
    if len(test_df) == 0:
        print("警告: 没有找到split为'test'的数据")
        return
    
    print(f"找到 {len(test_df)} 条test数据")
    
    # 创建目标文件夹结构
    test_folder = Path(target_folder) / 'test'
    image_folder = test_folder / 'image'
    mask_folder = test_folder / 'mask'
    
    image_folder.mkdir(parents=True, exist_ok=True)
    mask_folder.mkdir(parents=True, exist_ok=True)
    
    print(f"目标文件夹: {test_folder}")
    print(f"图片文件夹: {image_folder}")
    print(f"掩码文件夹: {mask_folder}")
    
    # 复制文件
    copied_images = 0
    copied_masks = 0
    failed_images = 0
    failed_masks = 0
    
    for idx, row in test_df.iterrows():
        image_path = Path(row['image_path'])
        mask_path = Path(row['mask2_path'])
        
        # 复制图片文件
        if image_path.exists():
            # 保持原文件名
            dest_image = image_folder / image_path.name
            try:
                shutil.copy2(image_path, dest_image)
                copied_images += 1
            except Exception as e:
                print(f"复制图片失败 {image_path}: {e}")
                failed_images += 1
        else:
            print(f"警告: 图片文件不存在 {image_path}")
            failed_images += 1
        
        # 复制掩码文件
        if mask_path.exists():
            # 保持原文件名
            dest_mask = mask_folder / mask_path.name
            try:
                shutil.copy2(mask_path, dest_mask)
                copied_masks += 1
            except Exception as e:
                print(f"复制掩码失败 {mask_path}: {e}")
                failed_masks += 1
        else:
            print(f"警告: 掩码文件不存在 {mask_path}")
            failed_masks += 1
    
    # 打印统计信息
    print("\n复制完成!")
    print(f"成功复制图片: {copied_images} 个")
    print(f"成功复制掩码: {copied_masks} 个")
    if failed_images > 0 or failed_masks > 0:
        print(f"失败图片: {failed_images} 个")
        print(f"失败掩码: {failed_masks} 个")


if __name__ == "__main__":
    # 示例用法
    csv_path = '/mnt/disk2/Dataset/csv_dataset/A172_0209.csv'
    target_folder = '/mnt/disk2/labeled_dataset/temp_data'
    
    copy_test_dataset(csv_path, target_folder)

