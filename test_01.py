#!/usr/bin/env python3
"""
将现有的流场数据和掩码数据结合，生成包含细胞概率图的组合标签文件

用法:
    python scripts/combine_flows_with_masks.py --flows_dir /path/to/flows --masks_dir /path/to/masks --output_dir /path/to/output
    python test_01.py --flows_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/train/flows_dP/masks \
                      --masks_dir  /mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/train/masks \
                      --output_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/train/flows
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

# 设置日志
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
        if mask.max() > 1:
            mask = (mask > 0).astype(np.float32)
        else:
            mask = mask.astype(np.float32)

        return mask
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


def find_matching_files(flows_dir: Path, masks_dir: Path) -> List[Tuple[Path, Path]]:
    """找到匹配的流场和掩码文件对

    假设文件命名模式：
    - 流场文件: image_mask.npy
    - 掩码文件: image_mask.tif (或其他图像格式)
    """
    flow_files = list(flows_dir.glob("*.npy"))

    # 支持的掩码格式
    mask_extensions = [".tif", ".tiff", ".png", ".jpg", ".jpeg"]

    logger.info(f"找到 {len(flow_files)} 个流场文件")

    matches = []

    for flow_file in flow_files:
        # 从流场文件名推断掩码文件名
        # 例如: image_mask.npy -> image_mask.tif
        base_name = flow_file.stem  # 去掉 .npy 扩展名

        # 尝试不同的掩码文件扩展名
        mask_found = None
        for mask_ext in mask_extensions:
            mask_candidate = masks_dir / f"{base_name}{mask_ext}"
            if mask_candidate.exists():
                mask_found = mask_candidate
                break

        if mask_found:
            matches.append((flow_file, mask_found))
            logger.debug(f"匹配: {flow_file.name} <-> {mask_found.name}")
        else:
            logger.warning(f"未找到匹配的掩码文件: {flow_file.name}")
            # 列出可能的掩码文件名供调试
            possible_names = [f"{base_name}{ext}" for ext in mask_extensions]
            logger.debug(f"尝试的文件名: {possible_names}")

    logger.info(f"找到 {len(matches)} 个匹配的文件对")
    return matches


def combine_flow_and_mask(flow: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """将流场和掩码结合成组合标签格式"""
    # 确保尺寸匹配
    if flow.shape[:2] != mask.shape:
        logger.warning(f"尺寸不匹配: flow {flow.shape[:2]}, mask {mask.shape}")
        # 调整掩码尺寸以匹配流场
        mask = cv2.resize(
            mask, (flow.shape[1], flow.shape[0]), interpolation=cv2.INTER_NEAREST
        )

    # 生成细胞概率图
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


def process_file_pair(flow_path: Path, mask_path: Path, output_dir: Path) -> bool:
    """处理单个文件对"""
    try:
        # 加载数据
        flow = load_flow(flow_path)
        mask = load_mask(mask_path)

        # 组合数据
        combined_labels = combine_flow_and_mask(flow, mask)

        # 保存结果
        output_path = output_dir / flow_path.name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(output_path), combined_labels)

        logger.debug(f"成功处理: {flow_path.name} -> {output_path}")
        return True

    except Exception as e:
        logger.error(f"处理文件对失败 {flow_path} + {mask_path}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="将流场和掩码数据结合生成组合标签文件")
    parser.add_argument("--flows_dir",default="/home/zhoucan/data/8-27-dataset/8-27-dataset/cell_3/test/flows/masks", type=str, help="流场文件目录")
    parser.add_argument("--masks_dir",default="/home/zhoucan/data/8-27-dataset/8-27-dataset/cell_3/test/masks", type=str, help="掩码文件目录")
    parser.add_argument("--output_dir",default="/home/zhoucan/data/8-27-dataset/8-27-dataset/cell_3/test/flows_with_masks", type=str, help="输出目录")
    parser.add_argument("--max_workers", type=int, default=8, help="最大并行工作数")

    args = parser.parse_args()

    flows_dir = Path(args.flows_dir)
    masks_dir = Path(args.masks_dir)
    output_dir = Path(args.output_dir)

    # 验证输入目录
    if not flows_dir.exists():
        logger.error(f"流场目录不存在: {flows_dir}")
        return

    if not masks_dir.exists():
        logger.error(f"掩码目录不存在: {masks_dir}")
        return

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 找到匹配的文件对
    matches = find_matching_files(flows_dir, masks_dir)

    if not matches:
        logger.error("未找到匹配的文件对")
        return

    # 处理文件对
    logger.info(f"开始处理 {len(matches)} 个文件对...")

    success_count = 0
    start_time = time.time()

    for flow_path, mask_path in tqdm(matches, desc="处理文件对"):
        if process_file_pair(flow_path, mask_path, output_dir):
            success_count += 1

    end_time = time.time()

    logger.info(f"处理完成!")
    logger.info(f"成功处理: {success_count}/{len(matches)} 个文件对")
    logger.info(f"总耗时: {end_time - start_time:.2f} 秒")
    logger.info(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()
