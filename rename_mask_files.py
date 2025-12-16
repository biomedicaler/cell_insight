#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Mask文件重命名工具

功能：
1. 遍历指定目录下的所有image通道文件夹
2. 找到对应的mask文件夹
3. 根据image文件名规范化mask文件名
4. 命名规范：image为 D4-5_Ph_T011.tif，mask应为 D4-5_Mask_T011.tif
"""

import os
import argparse
import re
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import shutil


def get_args():
    parser = argparse.ArgumentParser(description="Mask文件重命名工具")
    
    parser.add_argument("--dataroot", type=str, required=True,
                        help="数据根目录")
    parser.add_argument("--image_folder", type=str, default="Ph",
                        help="图像文件夹名称（例如: 'Ph', 'images'）")
    parser.add_argument("--mask_folder", type=str, default="Ph_Incucyte_Basic_Mask",
                        help="掩码文件夹名称（例如: 'masks', 'Ph_Incucyte_Basic_Mask'）")
    parser.add_argument("--dry_run", action="store_true",
                        help="干运行模式（只显示将要重命名的文件，不实际重命名）")
    parser.add_argument("--image_suffix", type=str, default="_Ph",
                        help="图像文件名后缀（例如: '_Ph'）")
    parser.add_argument("--mask_suffix", type=str, default="_Mask",
                        help="掩码文件名后缀（例如: '_Mask'）")
    parser.add_argument("--recursive", action="store_true", default=True,
                        help="递归搜索所有子目录（默认启用，类似hierarchical模式）")
    parser.add_argument("--verbose", action="store_true",
                        help="显示详细信息")
    
    return parser.parse_args()


def extract_base_name_and_timestamp(filename: str, image_suffix: str) -> Optional[Tuple[str, str]]:
    """
    从图像文件名提取基础名称和时间戳
    
    例如: D4-5_Ph_T011.tif -> (D4-5, T011)
    """
    stem = Path(filename).stem
    
    # 提取时间戳（格式通常是 T001, T011 等，以_T开头，后跟数字）
    timestamp_match = re.search(r'_T(\d+)(?:_|$)', stem)
    if not timestamp_match:
        return None
    
    timestamp = 'T' + timestamp_match.group(1)
    
    # 移除时间戳部分
    stem_without_timestamp = stem[:timestamp_match.start()]
    
    # 移除图像后缀
    if image_suffix:
        # 移除后缀（可能在时间戳之前或之后）
        stem_without_timestamp = stem_without_timestamp.replace(image_suffix, '')
    
    # 清理base_name（移除末尾的下划线）
    base_name = stem_without_timestamp.strip('_')
    
    if not base_name:
        return None
    
    return (base_name, timestamp)


def get_expected_mask_name(image_filename: str, image_suffix: str, mask_suffix: str) -> Optional[str]:
    """根据图像文件名生成期望的mask文件名"""
    result = extract_base_name_and_timestamp(image_filename, image_suffix)
    if result is None:
        return None
    
    base_name, timestamp = result
    image_ext = Path(image_filename).suffix
    expected_mask_name = f"{base_name}{mask_suffix}_{timestamp}{image_ext}"
    return expected_mask_name


def find_mask_file(mask_dir: Path, base_name: str, timestamp: str, 
                   image_ext: str, mask_suffix: str) -> Optional[Path]:
    """
    在mask目录中查找对应的mask文件
    
    优先查找标准命名，如果找不到，查找包含base_name和timestamp的文件
    """
    # 1. 先查找标准命名的文件
    expected_name = f"{base_name}{mask_suffix}_{timestamp}{image_ext}"
    expected_path = mask_dir / expected_name
    if expected_path.exists():
        return expected_path
    
    # 2. 查找包含base_name和timestamp的文件
    # 例如：C9-1_Incucyte_Basic_Mask_T054.tif 应该匹配 C9-1 和 T054
    pattern_base = re.escape(base_name)
    pattern_timestamp = re.escape(timestamp)
    
    # 匹配模式：{base_name}...{timestamp}.{ext}
    pattern = re.compile(
        rf"^{pattern_base}.*{pattern_timestamp}\.{image_ext.lstrip('.')}$",
        re.IGNORECASE
    )
    
    for mask_file in mask_dir.glob(f"*{image_ext}"):
        if pattern.match(mask_file.name):
            return mask_file
    
    # 3. 如果还是找不到，尝试更宽松的匹配
    # 查找包含base_name的文件（不要求timestamp完全匹配）
    for mask_file in mask_dir.glob(f"*{image_ext}"):
        if base_name in mask_file.stem and timestamp in mask_file.stem:
            return mask_file
    
    return None


def is_mask_name_valid(mask_filename: str, expected_name: str, 
                      base_name: str, timestamp: str, mask_suffix: str) -> bool:
    """检查mask文件名是否符合规范"""
    # 如果已经是期望的名称，直接返回True
    if mask_filename == expected_name:
        return True
    
    # 标准格式应该是：{base_name}{mask_suffix}_{timestamp}.ext
    # 例如: C9-1_Mask_T054.tif
    # 不允许有其他部分，如 C9-1_Incucyte_Basic_Mask_T054.tif
    
    mask_stem = Path(mask_filename).stem
    expected_stem = Path(expected_name).stem
    
    # 如果stem正好等于期望的stem，则规范
    if mask_stem == expected_stem:
        return True
    
    # 检查是否符合标准格式：{base_name}{mask_suffix}_{timestamp}
    # 使用正则表达式严格匹配
    pattern = re.compile(
        rf"^{re.escape(base_name)}{re.escape(mask_suffix)}_{re.escape(timestamp)}$",
        re.IGNORECASE
    )
    
    if pattern.match(mask_stem):
        return True
    
    # 不符合规范
    return False


def process_directory(image_dir: Path, args) -> Dict[str, int]:
    """处理单个目录"""
    stats = {
        'processed': 0,
        'renamed': 0,
        'skipped': 0,
        'not_found': 0,
        'errors': 0
    }
    
    # 找到mask目录
    mask_dir = image_dir.parent / args.mask_folder
    if not mask_dir.exists() or not mask_dir.is_dir():
        if args.verbose:
            print(f"  跳过: mask目录不存在 - {mask_dir}")
        return stats
    
    # 获取所有图像文件
    image_exts = ['.tif', '.tiff', '.png', '.jpg', '.jpeg']
    image_files = []
    for ext in image_exts:
        image_files.extend(image_dir.glob(f"*{ext}"))
    
    if len(image_files) == 0:
        if args.verbose:
            print(f"  跳过: 没有找到图像文件 - {image_dir}")
        return stats
    
    for image_file in image_files:
        stats['processed'] += 1
        
        # 提取基础名称和时间戳
        result = extract_base_name_and_timestamp(image_file.name, args.image_suffix)
        if result is None:
            if args.verbose:
                print(f"  警告: 无法解析图像文件名 - {image_file.name}")
            stats['skipped'] += 1
            continue
        
        base_name, timestamp = result
        
        # 生成期望的mask文件名
        expected_mask_name = get_expected_mask_name(
            image_file.name, args.image_suffix, args.mask_suffix
        )
        if expected_mask_name is None:
            if args.verbose:
                print(f"  警告: 无法生成期望的mask文件名 - {image_file.name}")
            stats['skipped'] += 1
            continue
        
        # 查找对应的mask文件
        mask_file = find_mask_file(
            mask_dir, base_name, timestamp, 
            image_file.suffix, args.mask_suffix
        )
        
        if mask_file is None:
            if args.verbose:
                print(f"  未找到: 找不到对应的mask文件 - {image_file.name}")
            stats['not_found'] += 1
            continue
        
        # 检查mask文件名是否包含image_suffix（这种情况需要重命名）
        # 例如: B2-13_Ph_T048.tif -> B2-13_Mask_T048.tif
        if args.image_suffix and args.image_suffix in mask_file.name:
            if args.verbose or args.dry_run:
                print(f"  检测到: mask文件名包含image后缀 '{args.image_suffix}'，将重命名为标准格式")
                print(f"    当前: {mask_file.name}")
                print(f"    目标: {expected_mask_name}")
            # 不跳过，继续执行重命名逻辑
        
        # 检查是否需要重命名
        if is_mask_name_valid(mask_file.name, expected_mask_name, 
                             base_name, timestamp, args.mask_suffix):
            if args.verbose:
                print(f"  跳过: mask文件名已规范 - {mask_file.name}")
            stats['skipped'] += 1
            continue
        
        # 执行重命名
        new_mask_path = mask_dir / expected_mask_name
        
        # 检查目标文件是否已存在
        if new_mask_path.exists() and new_mask_path != mask_file:
            print(f"  警告: 目标文件已存在，跳过 - {expected_mask_name}")
            stats['skipped'] += 1
            continue
        
        try:
            if args.dry_run:
                print(f"  [DRY RUN] 将重命名: {mask_file.name} -> {expected_mask_name}")
            else:
                mask_file.rename(new_mask_path)
                if args.verbose:
                    print(f"  ✓ 重命名: {mask_file.name} -> {expected_mask_name}")
            
            stats['renamed'] += 1
        except Exception as e:
            print(f"  错误: 重命名失败 - {mask_file.name}: {e}")
            stats['errors'] += 1
    
    return stats


def find_image_directories(dataroot: Path, image_folder: str, recursive: bool) -> List[Path]:
    """
    查找所有包含图像文件的目录
    
    参考 generate_dataset_csv.py 的 hierarchical 模式：
    - 使用 rglob 递归查找所有 image_folder 目录
    - 层级结构：Cell/Condition/Time/Ph 和 Cell/Condition/Time/masks
    """
    image_dirs = []
    
    # 使用 rglob 递归搜索所有 image_folder 目录（类似 hierarchical 模式）
    for image_dir in dataroot.rglob(image_folder):
        if image_dir.is_dir():
            image_dirs.append(image_dir)
    
    return sorted(set(image_dirs))


def main():
    global args
    args = get_args()
    
    dataroot = Path(args.dataroot)
    if not dataroot.exists():
        print(f"错误: 数据根目录不存在: {dataroot}")
        return
    
    if not dataroot.is_dir():
        print(f"错误: 路径不是目录: {dataroot}")
        return
    
    print(f"-> 扫描目录: {dataroot}")
    print(f"-> 模式: 层级结构（类似 hierarchical 模式）")
    print(f"-> 图像文件夹: {args.image_folder}")
    print(f"-> 掩码文件夹: {args.mask_folder}")
    print(f"-> 图像后缀: {args.image_suffix}")
    print(f"-> 掩码后缀: {args.mask_suffix}")
    print(f"-> 目录结构: Cell/Condition/Time/{args.image_folder} 和 Cell/Condition/Time/{args.mask_folder}")
    
    if args.dry_run:
        print("-> [DRY RUN模式] 不会实际重命名文件")
    
    print("="*80)
    
    # 查找所有图像目录
    image_dirs = find_image_directories(dataroot, args.image_folder, args.recursive)
    
    if len(image_dirs) == 0:
        print(f"未找到图像目录: {args.image_folder}")
        return
    
    print(f"-> 找到 {len(image_dirs)} 个图像目录\n")
    
    # 统计信息
    total_stats = {
        'processed': 0,
        'renamed': 0,
        'skipped': 0,
        'not_found': 0,
        'errors': 0
    }
    
    # 处理每个目录
    for i, image_dir in enumerate(image_dirs, 1):
        print(f"[{i}/{len(image_dirs)}] 处理: {image_dir}")
        
        stats = process_directory(image_dir, args)
        
        # 累计统计
        for key in total_stats:
            total_stats[key] += stats[key]
        
        print(f"  统计: 处理 {stats['processed']}, "
              f"重命名 {stats['renamed']}, "
              f"跳过 {stats['skipped']}, "
              f"未找到 {stats['not_found']}, "
              f"错误 {stats['errors']}\n")
    
    # 打印总统计
    print("="*80)
    print("总统计:")
    print(f"  处理文件数: {total_stats['processed']}")
    print(f"  重命名文件数: {total_stats['renamed']}")
    print(f"  跳过文件数: {total_stats['skipped']}")
    print(f"  未找到mask: {total_stats['not_found']}")
    print(f"  错误数: {total_stats['errors']}")
    
    if args.dry_run:
        print("\n注意: 这是DRY RUN模式，没有实际重命名文件")
        print("      去掉 --dry_run 参数以执行实际重命名")


if __name__ == "__main__":
    main()
    """
    使用示例:
    
    # 干运行模式（只显示将要重命名的文件）
    python rename_mask_files.py \
        --dataroot /mnt/disk2/Dataset/Incucyte \
        --image_folder Ph \
        --mask_folder Ph_Incucyte_Basic_Mask \
        --dry_run \
        --verbose
    
    # 实际执行重命名
    python rename_mask_files.py \
        --dataroot /mnt/disk2/Dataset/Incucyte \
        --image_folder Ph \
        --mask_folder Ph_Incucyte_Basic_Mask \
        --image_suffix _Ph \
        --mask_suffix _Mask \
        --recursive \
        --verbose
    
    # 扁平结构（images和masks文件夹）
    python rename_mask_files.py \
        --dataroot /mnt/disk2/Dataset/flat_dataset \
        --image_folder images \
        --mask_folder masks \
        --image_suffix _img \
        --mask_suffix _mask \
        --recursive
    """

