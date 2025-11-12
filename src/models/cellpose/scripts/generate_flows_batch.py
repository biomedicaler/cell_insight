#!/usr/bin/env python3
"""
高效的GPU批处理流场生成脚本
支持GPU批处理，最大化GPU利用率
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import time
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import torch
import numpy as np
import tifffile
from tqdm import tqdm
import fastremap

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.cellpose.dynamics import masks_to_flows_gpu


class FlowGenerator:
    """高效的流场生成器"""

    def __init__(
        self,
        device: torch.device,
        niter: Optional[int] = None,
        max_memory_gb: float = 8.0,
    ):
        self.device = device
        self.niter = niter
        self.max_memory_gb = max_memory_gb
        self.logger = logging.getLogger("flow_generator")

        # 计算GPU内存限制
        if device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(device).total_memory
            self.max_memory_bytes = int(total_memory * 0.8)  # 使用80%的GPU内存
        else:
            self.max_memory_bytes = int(max_memory_gb * 1024**3)

    def estimate_memory_usage(self, mask_shape: Tuple[int, int]) -> int:
        """估算处理单个mask所需的内存"""
        # 基于mask大小估算内存使用
        h, w = mask_shape
        # 包括padded mask, neighbors, isneighbor等
        estimated_bytes = h * w * 4 * 10  # 粗略估算
        return estimated_bytes

    def can_fit_in_memory(self, mask_shapes: List[Tuple[int, int]]) -> int:
        """计算能同时处理多少个mask"""
        total_memory = sum(self.estimate_memory_usage(shape) for shape in mask_shapes)
        if total_memory < self.max_memory_bytes:
            return len(mask_shapes)

        # 二分查找最大可处理数量
        left, right = 1, len(mask_shapes)
        while left < right:
            mid = (left + right + 1) // 2
            test_memory = sum(
                self.estimate_memory_usage(shape) for shape in mask_shapes[:mid]
            )
            if test_memory < self.max_memory_bytes:
                left = mid
            else:
                right = mid - 1

        return left

    def process_mask_batch(
        self, mask_batch: List[np.ndarray], mask_paths: List[Path]
    ) -> List[Dict[str, Any]]:
        """批量处理mask"""
        results = []

        for mask, path in zip(mask_batch, mask_paths):
            try:
                start_time = time.time()

                # 检查mask是否为空
                if mask.max() == 0:
                    results.append(
                        {
                            "path": str(path),
                            "success": False,
                            "error": "Empty mask",
                            "time": 0.0,
                        }
                    )
                    continue

                # 确保mask是唯一的标签
                mask = fastremap.renumber(mask, in_place=True)[0]

                # 生成流场
                flow = masks_to_flows_gpu(mask, device=self.device, niter=self.niter)

                # 生成细胞概率图（从mask生成）
                cell_prob = (mask > 0).astype(np.float32)

                processing_time = time.time() - start_time

                results.append(
                    {
                        "path": str(path),
                        "success": True,
                        "flow": flow,
                        "cell_prob": cell_prob,
                        "time": processing_time,
                        "unique_labels": int(mask.max()),
                        "mask_shape": mask.shape,
                    }
                )

            except Exception as e:
                processing_time = time.time() - start_time
                results.append(
                    {
                        "path": str(path),
                        "success": False,
                        "error": str(e),
                        "time": processing_time,
                    }
                )

        return results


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


def save_flow(
    flow: np.ndarray,
    output_path: Path,
    cell_prob: np.ndarray = None,
    metadata: dict = None,
):
    """保存流场文件

    Args:
        flow: 流场数据 [H, W, 2] 或 [2, H, W]
        output_path: 输出路径
        cell_prob: 细胞概率图 [H, W]，如果提供则保存为 [cell_prob, flow_y, flow_x] 格式
        metadata: 元数据
    """
    try:
        # 确保输出目录存在
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if cell_prob is not None:
            # 保存包含细胞概率的完整标签 [cell_prob, flow_y, flow_x]
            # 确保流场数据格式为 [H, W, 2]
            if flow.ndim == 3 and flow.shape[0] == 2:
                # [2, H, W] -> [H, W, 2]
                flow = np.transpose(flow, (1, 2, 0))

            # 确保细胞概率图为 [H, W]
            if cell_prob.ndim > 2:
                cell_prob = cell_prob.squeeze()

            # 组合为 [cell_prob, flow_y, flow_x] 格式
            labels = np.stack(
                [
                    cell_prob.astype(np.float32),  # cell probability
                    flow[:, :, 0].astype(np.float32),  # flow_y
                    flow[:, :, 1].astype(np.float32),  # flow_x
                ],
                axis=0,
            )  # [3, H, W]

            # 保存为npy格式
            np.save(str(output_path), labels)

            # 更新元数据
            if metadata is None:
                metadata = {}
            metadata["format"] = "cellpose_labels"
            metadata["channels"] = ["cell_probability", "flow_y", "flow_x"]
            metadata["shape"] = labels.shape

        else:
            # 只保存流场数据
            np.save(str(output_path), flow.astype(np.float32))

            # 更新元数据
            if metadata is None:
                metadata = {}
            metadata["format"] = "flow_only"
            metadata["shape"] = flow.shape

        # 保存元数据
        if metadata:
            metadata_path = output_path.with_suffix(".json")
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)

    except Exception as e:
        raise RuntimeError(f"保存流场文件失败 {output_path}: {e}")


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


def process_files_parallel(
    mask_files: List[Path],
    output_dir: Path,
    generator: FlowGenerator,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """并行处理文件（I/O和GPU计算分离）"""

    def load_and_process_batch(file_batch: List[Path]) -> List[Dict[str, Any]]:
        """加载并处理一批文件"""
        try:
            # 加载masks
            masks = []
            valid_paths = []

            for file_path in file_batch:
                try:
                    mask = load_mask(file_path)
                    masks.append(mask)
                    valid_paths.append(file_path)
                except Exception as e:
                    generator.logger.warning(f"跳过文件 {file_path}: {e}")

            if not masks:
                return []

            # 批量处理
            results = generator.process_mask_batch(masks, valid_paths)

            # 保存结果
            for result in results:
                if result["success"]:
                    # 构建输出路径
                    input_path = Path(result["path"])
                    relative_path = input_path.relative_to(input_path.parents[1])
                    output_path = output_dir / relative_path.with_suffix(".npy")

                    # 准备元数据
                    metadata = {
                        "source_mask": result["path"],
                        "flow_shape": result["flow"].shape,
                        "device": str(generator.device),
                        "niter": generator.niter,
                        "generation_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "unique_labels": result["unique_labels"],
                        "mask_shape": result["mask_shape"],
                    }

                    # 保存流场（包含细胞概率图）
                    save_flow(
                        result["flow"],
                        output_path,
                        cell_prob=result.get("cell_prob"),
                        metadata=metadata,
                    )
                    result["output_path"] = str(output_path)

            return results

        except Exception as e:
            generator.logger.error(f"批处理失败: {e}")
            return []

    # 按文件大小分组，优化批处理
    file_groups = []
    current_group = []
    current_size = 0

    for file_path in mask_files:
        try:
            # 估算文件大小
            file_size = file_path.stat().st_size
            if current_size + file_size > generator.max_memory_bytes // 4:  # 保守估计
                if current_group:
                    file_groups.append(current_group)
                current_group = [file_path]
                current_size = file_size
            else:
                current_group.append(file_path)
                current_size += file_size
        except:
            # 如果无法获取文件大小，单独处理
            if current_group:
                file_groups.append(current_group)
            file_groups.append([file_path])
            current_group = []
            current_size = 0

    if current_group:
        file_groups.append(current_group)

    generator.logger.info(f"📦 分为 {len(file_groups)} 个批次处理")

    # 并行处理
    all_results = []
    total_files = len(mask_files)
    processed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_batch = {
            executor.submit(load_and_process_batch, batch): batch
            for batch in file_groups
        }

        # 处理完成的任务
        with tqdm(total=total_files, desc="生成流场", unit="file") as pbar:
            for future in as_completed(future_to_batch):
                batch = future_to_batch[future]
                try:
                    results = future.result()
                    all_results.extend(results)
                    processed += len(batch)
                    pbar.update(len(batch))

                    # 更新进度条信息
                    successful = sum(1 for r in all_results if r["success"])
                    pbar.set_postfix(
                        {"成功": successful, "失败": len(all_results) - successful}
                    )

                except Exception as e:
                    generator.logger.error(f"批次处理失败: {e}")
                    pbar.update(len(batch))

    return {
        "total_files": total_files,
        "successful": sum(1 for r in all_results if r["success"]),
        "failed": sum(1 for r in all_results if not r["success"]),
        "results": all_results,
    }


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="高效的GPU批处理流场生成脚本")
    parser.add_argument(
        "--input_dir",
        default="/home/zhoucan/data/8-27-dataset/8-27-dataset/cell_3/train/removed_holes_masks",
        type=str,
        help="输入目录（包含mask文件）",
    )
    parser.add_argument(
        "--output_dir",
        default="/home/zhoucan/data/8-27-dataset/8-27-dataset/cell_3/train/flows",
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
        "--max-memory-gb", type=float, default=20.0, help="最大GPU内存使用量 (GB)"
    )
    parser.add_argument("--max-workers", type=int, default=4, help="最大并行工作线程数")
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
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger("flow_generator")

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
    logger.info(f"💾 最大内存: {args.max_memory_gb}GB")
    logger.info(f"🧵 并行线程: {args.max_workers}")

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

    # 创建流场生成器
    generator = FlowGenerator(device, args.niter, args.max_memory_gb)

    # 开始处理
    start_time = time.time()

    try:
        report = process_files_parallel(
            mask_files=mask_files,
            output_dir=output_dir,
            generator=generator,
            max_workers=args.max_workers,
        )

        total_time = time.time() - start_time

        # 保存最终报告
        final_report = {
            "total_files": report["total_files"],
            "successful": report["successful"],
            "failed": report["failed"],
            "total_time": total_time,
            "average_time": (
                total_time / report["total_files"] if report["total_files"] > 0 else 0
            ),
            "device": str(device),
            "niter": args.niter,
            "max_memory_gb": args.max_memory_gb,
            "max_workers": args.max_workers,
            "results": report["results"],
        }

        report_path = output_dir / "flow_generation_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(final_report, f, indent=2, ensure_ascii=False)

        logger.info(f"🎉 所有处理完成！总耗时: {total_time:.2f}s")
        logger.info(
            f"📊 成功率: {report['successful']/report['total_files']*100:.1f}% ({report['successful']}/{report['total_files']})"
        )
        logger.info(f"📋 报告已保存: {report_path}")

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
    python scripts/generate_flows_batch.py --input_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/train/masks --output_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/train/flows
    """