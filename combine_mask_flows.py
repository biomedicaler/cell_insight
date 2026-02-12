#!/usr/bin/env python3
"""
将现有的流场数据和掩码数据结合，生成包含细胞概率图的组合标签文件

用法:
    python test_01.py --csv_file /path/to/data.csv --output_dir /path/to/output
"""

import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm
import time
import pandas as pd


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_mask(mask_path: Path) -> np.ndarray:
    """加载掩码文件"""
    try:
        if mask_path.suffix.lower() in [".tif", ".tiff"]:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        else:
            mask = np.array(Image.open(mask_path))

        if len(mask.shape) == 3:
            mask = mask[:, :, 0]  # 取第一个通道

        # 转换为二值掩码
        # if mask.max() > 1:
        #     mask = (mask > 0).astype(np.float32)
        # else:
        #     mask = mask.astype(np.float32)

        return mask.astype(np.float32)
    except Exception as e:
        logger.error(f"加载掩码失败 {mask_path}: {e}")
        raise


def load_flow(flow_path: Path) -> np.ndarray:
    """加载流场文件"""
    try:
        flow = np.load(flow_path)

        # 确保流场格式为 [H, W, 2]
        if flow.ndim == 3 and flow.shape[0] == 2:
            flow = np.transpose(flow, (1, 2, 0))
        elif flow.ndim == 2:
            # 如果只有一个通道，创建第二个通道
            flow = np.stack([flow, np.zeros_like(flow)], axis=-1)

        return flow.astype(np.float32)
    except Exception as e:
        logger.error(f"加载流场失败 {flow_path}: {e}")
        raise


def load_csv_data(csv_path: Path) -> pd.DataFrame:
    """从CSV文件加载数据
    
    CSV文件应包含以下列：
    - image: 图像文件的绝对路径
    - mask: 掩码文件的绝对路径
    - flows: 流场文件的绝对路径
    """
    try:
        df = pd.read_csv(csv_path)
        
        required_columns = ['image_path', 'mask_path', 'flows2_path']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"CSV文件缺少必需的列: {missing_columns}")
        
        logger.info(f"从CSV文件加载了 {len(df)} 个样本")
        return df
        
    except Exception as e:
        logger.error(f"加载CSV文件失败 {csv_path}: {e}")
        raise


def combine_flow_and_mask(flow: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """将流场和掩码结合成组合标签格式"""
    if flow.shape[:2] != mask.shape:
        logger.warning(f"尺寸不匹配: flow {flow.shape[:2]}, mask {mask.shape}")
        # 调整掩码尺寸以匹配流场
        mask = cv2.resize(
            mask, (flow.shape[1], flow.shape[0]), interpolation=cv2.INTER_NEAREST
        )

    cell_prob = mask.astype(np.float32)

    # 确保流场格式为 [H, W, 2]
    if flow.ndim == 2:
        flow = np.stack([flow, np.zeros_like(flow)], axis=-1)
    elif flow.ndim == 3 and flow.shape[0] == 2:
        flow = np.transpose(flow, (1, 2, 0))

    # 组合为 [cell_prob, flow_y, flow_x] 格式
    combined_labels = np.stack(
        [
            cell_prob,  # 细胞概率图
            flow[:, :, 0],  # Y 方向流场
            flow[:, :, 1],  # X 方向流场
        ],
        axis=0,
    ).astype(np.float32)

    return combined_labels


def process_file_pair(flow_path: Path, mask_path: Path, image_path: Path, output_dir: Path) -> bool:
    """处理单个文件对"""
    try:
        # 验证文件是否存在
        if not flow_path.exists():
            logger.error(f"流场文件不存在: {flow_path}")
            return False
        
        if not mask_path.exists():
            logger.error(f"掩码文件不存在: {mask_path}")
            return False
        
        # 加载数据
        flow = load_flow(flow_path)
        mask = load_mask(mask_path)

        # 组合数据
        combined_labels = combine_flow_and_mask(flow, mask)

        # 根据image文件名生成输出文件名（保持原始文件名，但使用.npy扩展名）
        output_filename = image_path.stem + ".npy"
        output_path = output_dir / output_filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(output_path), combined_labels)

        logger.debug(f"成功处理: {image_path.name} -> {output_path}")
        return True

    except Exception as e:
        logger.error(f"处理文件对失败 {flow_path} + {mask_path}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="将流场和掩码数据结合生成组合标签文件")
    parser.add_argument("--csv_file", type=str, required=True, help="CSV文件路径，包含image、mask、flows列")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")

    args = parser.parse_args()

    csv_path = Path(args.csv_file)
    output_dir = Path(args.output_dir)

    # 验证CSV文件是否存在
    if not csv_path.exists():
        logger.error(f"CSV文件不存在: {csv_path}")
        return

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 从CSV加载数据
    try:
        df = load_csv_data(csv_path)
    except Exception as e:
        logger.error(f"加载CSV数据失败: {e}")
        return

    if len(df) == 0:
        logger.error("CSV文件中没有数据")
        return

    # 处理文件对
    logger.info(f"开始处理 {len(df)} 个样本...")

    success_count = 0
    start_time = time.time()

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="处理样本"):
        image_path = Path(row['image_path'])
        mask_path = Path(row['mask_path'])
        flow_path = Path(row['flows2_path'])
        
        if process_file_pair(flow_path, mask_path, image_path, output_dir):
            success_count += 1

    end_time = time.time()

    logger.info(f"处理完成!")
    logger.info(f"成功处理: {success_count}/{len(df)} 个样本")
    logger.info(f"总耗时: {end_time - start_time:.2f} 秒")
    logger.info(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()

"""
python combine_mask_flows.py \
    --csv_file /mnt/disk2/Dataset/csv_dataset/A549.csv \
    --output_dir /mnt/disk2/Dataset/pred_dataset/cellpose_nuc/livecell_nuc/A549/flows_dp
"""
