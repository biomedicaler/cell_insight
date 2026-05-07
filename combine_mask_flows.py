#!/usr/bin/env python3
"""
将现有的流场数据和掩码数据结合，生成包含细胞概率图的组合标签文件

用法:
    python combine_mask_flows.py \
        --mask_dir /path/to/masks \
        --flow_dir /path/to/flows_xy \
        --output_dir /path/to/output

    flow 与 mask 文件名 stem 不一致时（如 B4-9-Ph_T097.npy 与 B4-9-C2_T097.tif），
    可用 --suffix（或 --stem_replace）指定 OLD:NEW，在匹配 mask 前对 flow 的 stem 做替换。
"""

import argparse
import logging
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm
import time


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

MASK_EXTENSIONS = {".tif", ".tiff", ".png", ".npy"}


def stem_for_mask_lookup(flow_stem: str, stem_replace: str | None) -> str:
    """根据 flow 的 stem 得到用于查找 mask 文件的 stem。"""
    if not stem_replace:
        return flow_stem
    if ":" not in stem_replace:
        raise ValueError(
            "--suffix/--stem_replace 格式应为 OLD:NEW，例如 Ph:C2 或 -Ph:-C2"
        )
    old, new = stem_replace.split(":", 1)
    if old == "":
        raise ValueError("--suffix/--stem_replace 中 OLD 不能为空")
    return flow_stem.replace(old, new)


def load_mask(mask_path: Path) -> np.ndarray:
    """加载掩码文件（保留原始标签值，不做二值化）"""
    try:
        if mask_path.suffix.lower() in [".tif", ".tiff"]:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        elif mask_path.suffix.lower() == ".npy":
            mask = np.load(mask_path)
        else:
            mask = np.array(Image.open(mask_path))

        if mask.ndim == 3:
            mask = mask[:, :, 0]

        return mask.astype(np.float32)
    except Exception as e:
        logger.error(f"加载掩码失败 {mask_path}: {e}")
        raise


def load_flow(flow_path: Path) -> np.ndarray:
    """加载流场文件"""
    try:
        flow = np.load(flow_path)

        if flow.ndim == 3 and flow.shape[0] == 2:
            flow = np.transpose(flow, (1, 2, 0))
        elif flow.ndim == 2:
            flow = np.stack([flow, np.zeros_like(flow)], axis=-1)

        return flow.astype(np.float32)
    except Exception as e:
        logger.error(f"加载流场失败 {flow_path}: {e}")
        raise


def find_mask_files(mask_dir: Path) -> list:
    """查找所有mask文件"""
    mask_files = []
    for ext in MASK_EXTENSIONS:
        mask_files.extend(mask_dir.rglob(f"*{ext}"))
        mask_files.extend(mask_dir.rglob(f"*{ext.upper()}"))

    mask_files = [f for f in mask_files if "flow" not in f.name.lower()]
    return sorted(set(mask_files))


def find_flow_files(flow_dir: Path) -> list:
    """查找所有流场 npy 文件（以流场为处理列表基准）"""
    flows = list(flow_dir.rglob("*.npy"))
    flows.extend(flow_dir.rglob("*.NPY"))
    return sorted(set(flows))


def index_masks_by_stem(mask_dir: Path) -> dict:
    """将 mask 路径按 stem 索引；同一 stem 多文件时保留排序后的第一个"""
    stem_to_path = {}
    for p in find_mask_files(mask_dir):
        s = p.stem
        if s not in stem_to_path:
            stem_to_path[s] = p
    return stem_to_path


def combine_flow_and_mask(flow: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """将流场和掩码结合成组合标签格式"""
    if flow.shape[:2] != mask.shape:
        logger.warning(f"尺寸不匹配: flow {flow.shape[:2]}, mask {mask.shape}")
        mask = cv2.resize(
            mask, (flow.shape[1], flow.shape[0]), interpolation=cv2.INTER_NEAREST
        )

    cell_prob = mask.astype(np.float32)

    if flow.ndim == 2:
        flow = np.stack([flow, np.zeros_like(flow)], axis=-1)
    elif flow.ndim == 3 and flow.shape[0] == 2:
        flow = np.transpose(flow, (1, 2, 0))

    combined_labels = np.stack(
        [
            cell_prob,
            flow[:, :, 0],
            flow[:, :, 1],
        ],
        axis=0,
    ).astype(np.float32)

    return combined_labels


def process_single(mask_path: Path, flow_path: Path, output_path: Path) -> bool:
    """处理单对 mask + flow"""
    try:
        if not flow_path.exists():
            logger.error(f"流场文件不存在: {flow_path}")
            return False

        mask = load_mask(mask_path)
        flow = load_flow(flow_path)
        combined = combine_flow_and_mask(flow, mask)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(output_path), combined)
        return True

    except Exception as e:
        logger.error(f"处理失败 {flow_path.name}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="将流场和掩码数据结合生成组合标签文件")
    parser.add_argument("--mask_dir", type=str, required=True, help="mask文件目录")
    parser.add_argument("--flow_dir", type=str, required=True, help="流场文件目录（npy）")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument(
        "--suffix",
        "--stem_replace",
        dest="stem_replace",
        type=str,
        default=None,
        metavar="OLD:NEW",
        help=(
            "匹配 mask 前将 flow 的 stem 中 OLD 替换为 NEW，格式 OLD:NEW。"
            "例：flow 为 B4-9-Ph_T097.npy、mask 为 B4-9-C2_T097.tif 时使用 Ph:C2"
        ),
    )

    args = parser.parse_args()

    mask_dir = Path(args.mask_dir)
    flow_dir = Path(args.flow_dir)
    output_dir = Path(args.output_dir)

    if not mask_dir.exists():
        logger.error(f"mask目录不存在: {mask_dir}")
        return
    if not flow_dir.exists():
        logger.error(f"流场目录不存在: {flow_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    flow_files = list(flow_dir.rglob("*.npy")) # 1. 查找所有 flow 文件
    if not flow_files:
        logger.error("未找到任何流场文件")
        return

    logger.info(f"找到 {len(flow_files)} 个流场文件")
    logger.info(f"mask目录: {mask_dir}")
    logger.info(f"流场目录: {flow_dir}")
    logger.info(f"输出目录: {output_dir}")

    if args.stem_replace:
        try:
            stem_for_mask_lookup("_", args.stem_replace)
        except ValueError as e:
            logger.error(str(e))
            return

    success_count = 0
    skip_count = 0
    start_time = time.time()

    pbar = tqdm(flow_files, desc="合并标签", unit="file")
    for flow_path in pbar:
        stem = flow_path.stem
        output_path = output_dir / f"{stem}.npy"

        mask_stem = stem_for_mask_lookup(stem, args.stem_replace)

        # 2. 根据 flow 的名字去寻找对应 mask（尝试所有可能的后缀）
        mask_path = None
        for ext in MASK_EXTENSIONS:
            if (mask_dir / f"{mask_stem}{ext}").exists():
                mask_path = mask_dir / f"{mask_stem}{ext}"
                break
            elif (mask_dir / f"{mask_stem}{ext.upper()}").exists(): # 兼容大写后缀
                mask_path = mask_dir / f"{mask_stem}{ext.upper()}"
                break

        if not mask_path:
            logger.warning(
                f"未找到对应掩码，跳过: flow_stem={stem}, mask_stem={mask_stem}"
            )
            skip_count += 1
            continue

        if process_single(mask_path, flow_path, output_path):
            success_count += 1

        pbar.set_postfix({"成功": success_count, "跳过": skip_count})

    elapsed = time.time() - start_time
    logger.info(f"总耗时: {elapsed:.2f} 秒")
    logger.info(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()

"""
python combine_mask_flows.py \
    --mask_dir /mnt/disk2/szbl_dataset/dataset/SKOV3/clean_C2 \
    --flow_dir /mnt/disk2/szbl_dataset/dataset/SKOV3/flows_xy/mask \
    --output_dir /mnt/disk2/szbl_dataset/dataset/SKOV3/flows_nuc \
    --suffix Ph:C2
"""
