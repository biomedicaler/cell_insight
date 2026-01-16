import os
import pandas as pd
import argparse
from pathlib import Path
import shutil


def copy_file(src_path, dst_path, create_parents=True):
    """复制文件到目标路径"""
    if pd.isna(src_path) or not Path(src_path).exists():
        print(f"  警告: 文件不存在，跳过: {src_path}")
        return False
    
    if create_parents:
        Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
    
    try:
        shutil.copy2(src_path, dst_path)
        return True
    except Exception as e:
        print(f"  错误: 复制文件失败 {src_path} -> {dst_path}: {e}")
        return False


def extract_files(csv_path, output_dir, preserve_structure=True, filter_split=None, 
                  filter_indices=None, copy_images=True, copy_masks=True):
    """
    从 CSV 文件中提取图像和掩码文件到输出目录
    
    参数:
        csv_path: CSV 文件路径
        output_dir: 输出目录
        preserve_structure: 是否保持原始目录结构（True）或扁平化（False）
        filter_split: 过滤特定的 split 值（如 'train', 'val', 'test'），None 表示不过滤
        filter_indices: 过滤特定的行索引列表，None 表示不过滤
        copy_images: 是否复制图像文件
        copy_masks: 是否复制掩码文件
    """
    # 读取 CSV
    print(f"正在读取 CSV 文件: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # 检查必要的列
    if 'image_path' not in df.columns:
        raise ValueError("CSV 文件中缺少 'image_path' 列")
    
    # 过滤数据
    if filter_split is not None and 'split' in df.columns:
        df = df[df['split'] == filter_split]
        print(f"过滤后保留 split='{filter_split}' 的数据: {len(df)} 条")
    
    if filter_indices is not None:
        df = df.iloc[filter_indices]
        print(f"过滤后保留指定索引的数据: {len(df)} 条")
    
    if len(df) == 0:
        print("警告: 没有数据需要提取")
        return
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 创建子目录
    if copy_images:
        images_dir = output_path / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
    
    if copy_masks:
        masks_dir = output_path / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
    
    # 统计信息
    copied_images = 0
    copied_masks = 0
    failed_images = 0
    failed_masks = 0
    
    print(f"\n开始提取文件到: {output_path}")
    print(f"总共需要处理 {len(df)} 条记录\n")
    
    # 遍历每一行
    for idx, row in df.iterrows():
        print(f"处理第 {idx+1}/{len(df)} 条记录...")
        
        # 复制图像文件
        if copy_images and 'image_path' in row:
            src_image = row['image_path']
            if preserve_structure:
                # 保持相对路径结构
                rel_path = Path(src_image).relative_to(Path(src_image).anchor)
                dst_image = images_dir / rel_path
            else:
                # 扁平化：只保留文件名
                dst_image = images_dir / Path(src_image).name
            
            if copy_file(src_image, dst_image):
                copied_images += 1
            else:
                failed_images += 1
        
        # 复制掩码文件
        if copy_masks and 'mask_path' in row:
            src_mask = row['mask_path']
            if not pd.isna(src_mask):
                if preserve_structure:
                    # 保持相对路径结构
                    rel_path = Path(src_mask).relative_to(Path(src_mask).anchor)
                    dst_mask = masks_dir / rel_path
                else:
                    # 扁平化：只保留文件名
                    dst_mask = masks_dir / Path(src_mask).name
                
                if copy_file(src_mask, dst_mask):
                    copied_masks += 1
                else:
                    failed_masks += 1
    
    # 打印统计信息
    print("\n" + "="*50)
    print("提取完成！统计信息:")
    print(f"  成功复制图像: {copied_images} 个")
    print(f"  成功复制掩码: {copied_masks} 个")
    if failed_images > 0:
        print(f"  失败图像: {failed_images} 个")
    if failed_masks > 0:
        print(f"  失败掩码: {failed_masks} 个")
    print("="*50)


def get_args():
    parser = argparse.ArgumentParser(description="从 CSV 文件中提取图像和掩码文件到输出目录")
    
    parser.add_argument("--csv_path", type=str, required=True, 
                       help="输入的 CSV 文件路径（由 generate_dataset_csv.py 生成）")
    parser.add_argument("--output_dir", type=str, required=True, 
                       help="输出目录路径")
    parser.add_argument("--preserve_structure", action="store_true", default=False,
                       help="保持原始目录结构（默认：扁平化，只保留文件名）")
    parser.add_argument("--filter_split", type=str, default=None,
                       help="只提取指定 split 的数据（如 'train', 'val', 'test'）")
    parser.add_argument("--filter_indices", type=str, default=None,
                       help="只提取指定索引的数据，格式：'0,1,2' 或 '0:10' 或 '0:10:2'")
    parser.add_argument("--no_images", action="store_true",
                       help="不复制图像文件")
    parser.add_argument("--no_masks", action="store_true",
                       help="不复制掩码文件")
    
    return parser.parse_args()


def parse_indices(indices_str):
    """解析索引字符串，支持 '0,1,2' 或 '0:10' 或 '0:10:2' 格式"""
    if ',' in indices_str:
        # 逗号分隔的列表
        return [int(x.strip()) for x in indices_str.split(',')]
    elif ':' in indices_str:
        # 切片格式
        parts = indices_str.split(':')
        start = int(parts[0]) if parts[0] else None
        stop = int(parts[1]) if len(parts) > 1 and parts[1] else None
        step = int(parts[2]) if len(parts) > 2 and parts[2] else None
        return list(range(start or 0, stop or 1000000, step or 1))
    else:
        # 单个数字
        return [int(indices_str)]


def main():
    args = get_args()
    
    # 解析索引
    filter_indices = None
    if args.filter_indices:
        filter_indices = parse_indices(args.filter_indices)
    
    # 执行提取
    extract_files(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        preserve_structure=args.preserve_structure,
        filter_split=args.filter_split,
        filter_indices=filter_indices,
        copy_images=not args.no_images,
        copy_masks=not args.no_masks
    )


if __name__ == "__main__":
    main()
    
    """
    使用示例:
    
    1. 提取所有数据（扁平化）:
    python test04.py --csv_path  /mnt/disk2/Dataset/csv_dataset/fine-tune.csv --output_dir /mnt/disk2/Dataset/fine-tune-dataset
    
    2. 提取所有数据（保持目录结构）:
    python test04.py --csv_path dataset.csv --output_dir ./output --preserve_structure
    
    3. 只提取训练集:
    python test04.py --csv_path dataset.csv --output_dir ./output --filter_split train
    
    4. 只提取前10条数据:
    python test04.py --csv_path dataset.csv --output_dir ./output --filter_indices "0:10"
    
    5. 只提取指定索引的数据:
    python test04.py --csv_path dataset.csv --output_dir ./output --filter_indices "0,5,10,15"
    
    6. 只复制图像，不复制掩码:
    python test04.py --csv_path dataset.csv --output_dir ./output --no_masks
    
    7. 只复制掩码，不复制图像:
    python test04.py --csv_path dataset.csv --output_dir ./output --no_images
    """

