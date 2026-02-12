#!/usr/bin/env python3
"""
为CSV文件添加flows_path列，并清理数据

功能：
1. 从CSV读取image_path列（绝对路径，.tif文件）
2. 根据flows文件夹和image文件名匹配对应的.npy文件
3. 添加flows_path列
4. 删除image不为nan但flows为nan的行
5. 保存到指定路径
"""

import argparse
import logging
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# 设置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def add_flows_path_column(
    csv_path: Path,
    flows_dir: Path,
    image_key: str = 'image_path',
    flows_key: str = 'flows_path'
) -> pd.DataFrame:
    """
    为CSV添加flows_path列
    
    逻辑：
    1. 读取CSV，建立image文件名到行的映射
    2. 遍历flows_dir中的所有.npy文件
    3. 检查每个flow文件是否在CSV中有对应的image（如果找不到，报错）
    4. 为CSV中的每一行添加flows_path列
    
    Args:
        csv_path: CSV文件路径
        flows_dir: flows文件夹路径
        image_key: CSV中图像路径的列名
        flows_key: 要添加的flows路径列名
        
    Returns:
        添加了flows_path列的DataFrame
    """
    # 读取CSV
    logger.info(f"读取CSV文件: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # 检查image_path列是否存在
    if image_key not in df.columns:
        raise ValueError(f"CSV文件中不存在列 '{image_key}'")
    
    flows_dir = Path(flows_dir)
    if not flows_dir.exists():
        raise FileNotFoundError(f"flows文件夹不存在: {flows_dir}")
    
    # 1. 建立image文件名（不含扩展名）到行索引的映射
    logger.info("建立image文件名映射...")
    image_stem_to_indices = {}
    for idx, row in df.iterrows():
        image_path_str = row[image_key]
        
        # 跳过nan值
        if pd.isna(image_path_str):
            continue
        
        try:
            image_path = Path(str(image_path_str))
            image_stem = image_path.stem  # 不含扩展名的文件名
            
            if image_stem not in image_stem_to_indices:
                image_stem_to_indices[image_stem] = []
            image_stem_to_indices[image_stem].append(idx)
        except Exception as e:
            logger.warning(f"第 {idx+1} 行处理image_path失败: {e}")
    
    logger.info(f"CSV中共有 {len(image_stem_to_indices)} 个唯一的image文件名")
    
    # 2. 遍历flows_dir中的所有.npy文件，检查是否都有对应的image
    logger.info("检查flows文件夹中的所有.npy文件...")
    flow_files = list(flows_dir.glob("*.npy"))
    logger.info(f"flows文件夹中共有 {len(flow_files)} 个.npy文件")
    
    missing_images = []
    flow_stem_to_path = {}  # flow文件名（不含扩展名）到绝对路径的映射
    
    for flow_path in tqdm(flow_files, desc="检查flow文件"):
        flow_stem = flow_path.stem
        
        # 检查CSV中是否有对应的image
        if flow_stem not in image_stem_to_indices:
            missing_images.append(str(flow_path))
        else:
            flow_stem_to_path[flow_stem] = str(flow_path)
    
    # 3. 如果有flow文件找不到对应的image，报错
    if missing_images:
        error_msg = f"\n找到 {len(missing_images)} 个找不到对应image的flow文件:\n"
        for flow_path in missing_images[:20]:  # 只显示前20个
            error_msg += f"  {flow_path}\n"
        if len(missing_images) > 20:
            error_msg += f"  ... 还有 {len(missing_images) - 20} 个\n"
        raise FileNotFoundError(error_msg)
    
    # 4. 为CSV中的每一行添加flows_path列
    logger.info(f"为CSV添加列 '{flows_key}'...")
    df[flows_key] = None
    
    matched_count = 0
    for image_stem, indices in tqdm(image_stem_to_indices.items(), desc=f"添加{flows_key}列"):
        if image_stem in flow_stem_to_path:
            flow_path = flow_stem_to_path[image_stem]
            for idx in indices:
                df.at[idx, flows_key] = flow_path
                matched_count += 1
    
    logger.info(f"成功匹配 {matched_count} 个flow文件，已添加到列 '{flows_key}'")
    return df


def clean_dataframe(df: pd.DataFrame, image_key: str = 'image_path', flows_key: str = 'flows_path') -> pd.DataFrame:
    """
    清理DataFrame：删除image不为nan但flows为nan的行
    
    Args:
        df: 要清理的DataFrame
        image_key: 图像路径列名
        flows_key: flows路径列名
        
    Returns:
        清理后的DataFrame
    """
    original_len = len(df)
    
    # 找到image不为nan但flows为nan的行
    mask = df[image_key].notna() & df[flows_key].isna()
    rows_to_delete = mask.sum()
    
    if rows_to_delete > 0:
        logger.warning(f"发现 {rows_to_delete} 行数据：image不为nan但flows为nan，将被删除")
        df = df[~mask].copy()
        logger.info(f"删除后剩余 {len(df)} 行数据（删除了 {original_len - len(df)} 行）")
    else:
        logger.info("没有需要删除的行")
    
    return df


def main():
    parser = argparse.ArgumentParser(description="为CSV文件添加flows_path列并清理数据")
    parser.add_argument(
        "--csv_file",
        type=str,
        required=True,
        help="输入的CSV文件路径"
    )
    parser.add_argument(
        "--flows_dir",
        type=str,
        required=True,
        help="flows文件夹路径（包含.npy文件）"
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        required=True,
        help="输出的CSV文件路径"
    )
    parser.add_argument(
        "--image_key",
        type=str,
        default='image_path',
        help="CSV中图像路径的列名（默认: image_path）"
    )
    parser.add_argument(
        "--flows_key",
        type=str,
        default='flows_path',
        help="要添加的flows路径列名（默认: flows_path）。可以通过此参数自定义列名，例如：--flows_key flow_labels"
    )
    
    args = parser.parse_args()
    
    csv_path = Path(args.csv_file)
    flows_dir = Path(args.flows_dir)
    output_path = Path(args.output_csv)
    
    # 验证输入文件
    if not csv_path.exists():
        logger.error(f"CSV文件不存在: {csv_path}")
        return
    
    if not flows_dir.exists():
        logger.error(f"flows文件夹不存在: {flows_dir}")
        return
    
    # 创建输出目录
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        logger.info(f"配置参数:")
        logger.info(f"  image列名: {args.image_key}")
        logger.info(f"  flows列名: {args.flows_key}")
        
        # 1. 添加flows_path列
        df = add_flows_path_column(
            csv_path=csv_path,
            flows_dir=flows_dir,
            image_key=args.image_key,
            flows_key=args.flows_key
        )
        
        # 2. 清理数据：删除image不为nan但flows为nan的行
        df = clean_dataframe(df, image_key=args.image_key, flows_key=args.flows_key)
        
        # 3. 保存到指定路径
        logger.info(f"保存结果到: {output_path}")
        df.to_csv(output_path, index=False)
        
        logger.info("处理完成！")
        logger.info(f"最终数据行数: {len(df)}")
        logger.info(f"输出文件: {output_path}")
        
    except Exception as e:
        logger.error(f"处理失败: {e}")
        raise


if __name__ == "__main__":
    main()

"""
使用示例：

# 使用默认列名 flows_path
python test_03.py \
    --csv_file /mnt/disk2/Dataset/csv_dataset/A172.csv \
    --flows_dir  /mnt/disk2/Dataset/pred_dataset/cellpose_nuc/livecell_nuc/A549/flows_xy \
    --output_csv /mnt/disk2/Dataset/csv_dataset/A549.csv \
    --flows_key flows2_path

# 自定义列名
python test_03.py \
    --csv_file /mnt/disk2/Dataset/csv_dataset/unet_0120.csv \
    --flows_dir  /mnt/disk2/Dataset/pred_dataset/mEC-25-mask/flows_xy/train \
    --output_csv /mnt/disk2/Dataset/csv_dataset/cellpose_unet_0120.csv \
    --flows_key flow_labels

# 自定义image列名和flows列名
python test_03.py \
    --csv_file /mnt/disk2/Dataset/csv_dataset/A549.csv \
    --flows_dir  /mnt/disk2/Dataset/pred_dataset/cellpose_nuc/livecell_nuc/A549/flows_dp \
    --output_csv /mnt/disk2/Dataset/csv_dataset/A172.csv \
    --image_key image_path \
    --flows_key flows_path
"""