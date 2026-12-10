#!/usr/bin/env python3
"""
高效的GPU流场生成脚本
使用dynamics模块将masks转换为流场并输出到指定目录
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Optional
import time
import json

import torch
import numpy as np
import tifffile
from tqdm import tqdm
import fastremap

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.cellpose.dynamics import masks_to_flows_gpu, labels_to_flows


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """设置日志"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("flow_generator")


def find_mask_files(input_dir: Path, extensions: List[str] = None) -> List[Path]:
    """查找所有mask文件"""
    if extensions is None:
        extensions = [".tif", ".tiff", ".png", ".npy"]

    mask_files = []
    for ext in extensions:
        mask_files.extend(input_dir.rglob(f"*{ext}"))
        mask_files.extend(input_dir.rglob(f"*{ext.upper()}"))

    # 过滤掉可能包含"flow"的文件
    mask_files = [f for f in mask_files if "flow" not in f.name.lower()]

    return sorted(mask_files)


def load_mask(file_path: Path) -> np.ndarray:
    """加载mask文件"""
    try:
        if file_path.suffix.lower() in [".tif", ".tiff"]:
            mask = tifffile.imread(str(file_path))
        elif file_path.suffix.lower() == ".npy":
            mask = np.load(file_path)
        elif file_path.suffix.lower() == ".png":
            from PIL import Image

            mask = np.array(Image.open(file_path))
        else:
            raise ValueError(f"不支持的文件格式: {file_path.suffix}")

        # 确保mask是2D的
        if mask.ndim > 2:
            mask = mask.squeeze()

        return mask.astype(np.int32)

    except Exception as e:
        raise RuntimeError(f"加载mask文件失败 {file_path}: {e}")


def save_flow(flow: np.ndarray, output_path: Path, metadata: dict = None):
    """保存流场文件"""
    try:
        # 确保输出目录存在
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 保存为npy格式
        np.save(str(output_path), flow.astype(np.float32))

        # # 保存元数据
        # if metadata:
        #     metadata_path = output_path.with_suffix(".json")
        #     with open(metadata_path, "w", encoding="utf-8") as f:
        #         json.dump(metadata, f, indent=2, ensure_ascii=False)

    except Exception as e:
        raise RuntimeError(f"保存流场文件失败 {output_path}: {e}")


def process_single_mask(
    mask_path: Path,
    output_dir: Path,
    device: torch.device,
    niter: Optional[int] = None,
    logger: logging.Logger = None,
) -> Tuple[bool, str, float]:
    """处理单个mask文件"""
    if logger is None:
        logger = logging.getLogger("flow_generator")

    start_time = time.time()

    try:
        # 加载mask
        mask = load_mask(mask_path)

        # 检查mask是否为空，为空则生成全零流场
        if mask.max() == 0:
            logger.warning(f"Mask为空，生成全零流场: {mask_path}")
            flow = np.zeros((2, mask.shape[0], mask.shape[1]), dtype=np.float32)
        else:
            # 确保mask是唯一的标签
            mask = fastremap.renumber(mask, in_place=True)[0]
            # 生成流场
            flow = masks_to_flows_gpu(mask, device=device, niter=niter)

        # 构建输出路径
        relative_path = mask_path.relative_to(mask_path.parents[1])  # 相对于输入根目录
        output_path = output_dir / relative_path.with_suffix(".npy")

        # 准备元数据
        metadata = {
            "source_mask": str(mask_path),
            "flow_shape": flow.shape,
            "device": str(device),
            "niter": niter,
            "generation_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "unique_labels": int(mask.max()),
            "mask_shape": mask.shape,
        }

        # 保存流场
        save_flow(flow, output_path, metadata)

        processing_time = time.time() - start_time
        # logger.info(
        #     f"✅ 完成: {mask_path.name} -> {output_path.name} ({processing_time:.2f}s)"
        # )

        return True, str(output_path), processing_time

    except Exception as e:
        processing_time = time.time() - start_time
        error_msg = f"处理失败: {e}"
        logger.error(f"❌ {mask_path.name}: {error_msg}")
        return False, error_msg, processing_time


def process_batch_masks(
    mask_files: List[Path],
    output_dir: Path,
    device: torch.device,
    niter: Optional[int] = None,
    batch_size: int = 1,
    logger: logging.Logger = None,
) -> dict:
    """批量处理mask文件"""
    if logger is None:
        logger = logging.getLogger("flow_generator")

    total_files = len(mask_files)
    successful = 0
    failed = 0
    total_time = 0.0
    results = []

    logger.info(f"🚀 开始处理 {total_files} 个mask文件")
    logger.info(f"📱 使用设备: {device}")
    logger.info(f"📦 批处理大小: {batch_size}")

    # 创建进度条
    pbar = tqdm(mask_files, desc="生成流场", unit="file")

    for i, mask_file in enumerate(pbar):
        success, result, proc_time = process_single_mask(
            mask_file, output_dir, device, niter, logger
        )

        total_time += proc_time

        if success:
            successful += 1
            results.append(
                {
                    "file": str(mask_file),
                    "output": result,
                    "time": proc_time,
                    "status": "success",
                }
            )
        else:
            failed += 1
            results.append(
                {
                    "file": str(mask_file),
                    "error": result,
                    "time": proc_time,
                    "status": "failed",
                }
            )

        # 更新进度条
        pbar.set_postfix(
            {"成功": successful, "失败": failed, "平均时间": f"{total_time/(i+1):.2f}s"}
        )

    # 生成处理报告
    report = {
        "total_files": total_files,
        "successful": successful,
        "failed": failed,
        "total_time": total_time,
        "average_time": total_time / total_files if total_files > 0 else 0,
        "device": str(device),
        "niter": niter,
        "results": results,
    }

    # 保存报告
    report_path = output_dir / "flow_generation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"📊 处理完成: 成功 {successful}/{total_files}, 失败 {failed}")
    logger.info(
        f"⏱️  总耗时: {total_time:.2f}s, 平均: {total_time/total_files:.2f}s/文件"
    )
    logger.info(f"📋 报告已保存: {report_path}")

    return report


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="高效的GPU流场生成脚本")
    parser.add_argument(
        "--input_dir",
        default="/home/zhoucan/data/8-27-dataset/8-27-dataset/cell_3/test/masks",
        type=str,
        help="输入目录（包含mask文件）",
    )
    parser.add_argument(
        "--output_dir",
        default="/home/zhoucan/data/8-27-dataset/8-27-dataset/cell_3/test/flows",
        type=str,
        help="输出目录（保存流场文件）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="计算设备 (默认: auto)",
    )
    parser.add_argument(
        "--niter", type=int, default=None, help="扩散迭代次数 (默认: 2 * max_extent)"
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".tif", ".tiff", ".png", ".npy"],
        help="支持的mask文件扩展名",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="预览模式，不实际生成流场"
    )

    args = parser.parse_args()

    # 设置日志
    logger = setup_logging(args.log_level)

    # 解析路径
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        logger.error(f"输入目录不存在: {input_dir}")
        sys.exit(1)

    # 确定计算设备
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    logger.info(f"🔍 搜索mask文件: {input_dir}")
    logger.info(f"📁 输出目录: {output_dir}")
    logger.info(f"📱 计算设备: {device}")

    # 查找mask文件
    mask_files = find_mask_files(input_dir, args.extensions)

    if not mask_files:
        logger.warning("未找到任何mask文件")
        sys.exit(0)

    logger.info(f"📋 找到 {len(mask_files)} 个mask文件")

    # 预览模式
    if args.dry_run:
        logger.info("🔍 预览模式 - 将要处理的文件:")
        for i, mask_file in enumerate(mask_files[:10]):  # 只显示前10个
            logger.info(f"  {i+1}. {mask_file}")
        if len(mask_files) > 10:
            logger.info(f"  ... 还有 {len(mask_files) - 10} 个文件")
        return

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 开始处理
    start_time = time.time()

    try:
        report = process_batch_masks(
            mask_files=mask_files,
            output_dir=output_dir,
            device=device,
            niter=args.niter,
            batch_size=1,  # 单个处理，避免内存问题
            logger=logger,
        )

        total_time = time.time() - start_time
        logger.info(f"🎉 所有处理完成！总耗时: {total_time:.2f}s")

        # 打印最终统计
        success_rate = report["successful"] / report["total_files"] * 100
        logger.info(
            f"📊 成功率: {success_rate:.1f}% ({report['successful']}/{report['total_files']})"
        )

    except KeyboardInterrupt:
        logger.info("⏹️  用户中断处理")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ 处理过程中发生错误: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
    """
    python mask_to_flows.py \
    --input_dir /mnt/disk2/szbl_dataset/dataset/MDA-MB-231-A549/mask \
    --output_dir /mnt/disk2/szbl_dataset/dataset/MDA-MB-231-A549/flows_xy
    """