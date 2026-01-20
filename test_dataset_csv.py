#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CSV数据集验证脚本

功能：
1. 验证CSV文件格式和必需列
2. 检查文件路径是否存在
3. 验证图像和掩码文件的匹配关系
4. 检查图像和掩码的维度兼容性
5. 统计数据集分布信息
"""

import os
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import cv2
from PIL import Image
import warnings
warnings.filterwarnings('ignore')


def get_args():
    parser = argparse.ArgumentParser(description="CSV数据集验证工具")
    
    parser.add_argument("--csv_path", type=str, default=None, 
                        help="单个CSV文件路径")
    parser.add_argument("--csv_dataroot", type=str, default=None,
                        help="CSV数据集根目录（自动检测该目录下所有CSV文件）")
    parser.add_argument("--data_root", type=str, default=None, 
                        help="数据根目录（如果CSV中路径是相对路径）")
    parser.add_argument("--check_images", action="store_true", 
                        help="检查图像文件是否存在并可读")
    parser.add_argument("--check_masks", action="store_true", 
                        help="检查掩码文件是否存在并可读")
    parser.add_argument("--check_flows", action="store_true", 
                        help="检查流场文件是否存在")
    parser.add_argument("--check_dimensions", action="store_true", 
                        help="检查图像和掩码的维度是否匹配")
    parser.add_argument("--sample_size", type=int, default=10, 
                        help="随机采样检查的样本数量（用于维度检查）")
    parser.add_argument("--verbose", action="store_true", 
                        help="显示详细错误信息")
    parser.add_argument("--output_report", type=str, default=None,
                        help="批量测试时输出汇总报告的文件路径（CSV格式）")
    
    return parser.parse_args()


def check_file_exists(file_path: str, data_root: Optional[str] = None) -> bool:
    """检查文件是否存在"""
    path = Path(file_path)
    if not path.is_absolute() and data_root:
        path = Path(data_root) / path
    return path.exists() and path.is_file()


def load_image(path: str, data_root: Optional[str] = None) -> Optional[np.ndarray]:
    """加载图像文件"""
    try:
        file_path = Path(path)
        if not file_path.is_absolute() and data_root:
            file_path = Path(data_root) / file_path
        
        if not file_path.exists():
            return None
        
        # 尝试用OpenCV加载
        if file_path.suffix.lower() in ['.tif', '.tiff']:
            img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                # 尝试用PIL加载
                img = np.array(Image.open(file_path))
        elif file_path.suffix.lower() == '.npy':
            img = np.load(file_path)
        else:
            img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                img = np.array(Image.open(file_path))
        
        return img
    except Exception as e:
        if args.verbose:
            print(f"    加载失败: {path} - {e}")
        return None


def check_image_mask_match(image_path: str, mask_path: str, 
                          data_root: Optional[str] = None) -> Tuple[bool, str]:
    """检查图像和掩码文件名是否匹配"""
    if pd.isna(mask_path) or mask_path == '':
        return False, "掩码路径为空"
    
    img_name = Path(image_path).stem
    mask_name = Path(mask_path).stem
    
    # 简单的匹配检查：检查是否有共同的基础名称
    # 例如: B2-1_Ph_T001 和 B2-1_Mask_T001 应该有共同部分
    img_parts = img_name.replace('_Ph', '').replace('_ph', '').split('_')
    mask_parts = mask_name.replace('_Mask', '').replace('_mask', '').split('_')
    
    # 检查是否有足够的共同部分
    common_parts = set(img_parts) & set(mask_parts)
    if len(common_parts) >= 2:  # 至少有两个共同部分
        return True, "匹配"
    
    # 如果文件名差异太大，给出警告
    return True, f"文件名差异较大 (图像: {img_name}, 掩码: {mask_name})"


def validate_csv_structure(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """验证CSV文件结构"""
    errors = []
    required_cols = ['image_path']
    
    # 检查必需列
    for col in required_cols:
        if col not in df.columns:
            errors.append(f"缺少必需列: {col}")
    
    # 检查是否有数据
    if len(df) == 0:
        errors.append("CSV文件为空")
    
    return len(errors) == 0, errors


def check_paths(df: pd.DataFrame, data_root: Optional[str] = None, 
                check_images: bool = False, check_masks: bool = False, 
                check_flows: bool = False) -> Dict[str, any]:
    """检查文件路径"""
    results = {
        'total': len(df),
        'image_exists': 0,
        'image_missing': 0,
        'mask_exists': 0,
        'mask_missing': 0,
        'flow_exists': 0,
        'flow_missing': 0,
        'missing_image_paths': [],
        'missing_mask_paths': [],
        'missing_flow_paths': []
    }
    
    print("-> 检查文件路径...")
    
    for idx, row in df.iterrows():
        # 提取元数据信息
        metadata = {}
        for col in ['cell_type', 'condition', 'timing', 'split']:
            if col in row and not pd.isna(row[col]):
                metadata[col] = row[col]
            else:
                metadata[col] = 'N/A'
        
        # 检查图像路径
        if 'image_path' in row and not pd.isna(row['image_path']):
            if check_file_exists(row['image_path'], data_root):
                results['image_exists'] += 1
            else:
                results['image_missing'] += 1
                results['missing_image_paths'].append({
                    'idx': idx,
                    'path': row['image_path'],
                    'cell_type': metadata['cell_type'],
                    'condition': metadata['condition'],
                    'timing': metadata['timing'],
                    'split': metadata['split']
                })
        else:
            results['image_missing'] += 1
            results['missing_image_paths'].append({
                'idx': idx,
                'path': '路径为空',
                'cell_type': metadata['cell_type'],
                'condition': metadata['condition'],
                'timing': metadata['timing'],
                'split': metadata['split']
            })
        
        # 检查掩码路径
        if 'mask_path' in row and not pd.isna(row['mask_path']):
            if check_file_exists(row['mask_path'], data_root):
                results['mask_exists'] += 1
            else:
                results['mask_missing'] += 1
                results['missing_mask_paths'].append({
                    'idx': idx,
                    'path': row['mask_path'],
                    'cell_type': metadata['cell_type'],
                    'condition': metadata['condition'],
                    'timing': metadata['timing'],
                    'split': metadata['split']
                })
        else:
            results['mask_missing'] += 1
            # 即使路径为空，也记录到缺失列表中
            results['missing_mask_paths'].append({
                'idx': idx,
                'path': '路径为空',
                'cell_type': metadata['cell_type'],
                'condition': metadata['condition'],
                'timing': metadata['timing'],
                'split': metadata['split']
            })
        
        # 检查流场路径
        if 'flow_path' in row and not pd.isna(row['flow_path']):
            if check_file_exists(row['flow_path'], data_root):
                results['flow_exists'] += 1
            else:
                results['flow_missing'] += 1
                results['missing_flow_paths'].append({
                    'idx': idx,
                    'path': row['flow_path'],
                    'cell_type': metadata['cell_type'],
                    'condition': metadata['condition'],
                    'timing': metadata['timing'],
                    'split': metadata['split']
                })
        else:
            results['flow_missing'] += 1
    
    return results


def check_dimensions(df: pd.DataFrame, data_root: Optional[str] = None, 
                    sample_size: int = 10) -> Dict[str, any]:
    """检查图像和掩码的维度"""
    results = {
        'checked': 0,
        'matched': 0,
        'mismatched': 0,
        'errors': [],
        'dimension_stats': []
    }
    
    print(f"-> 随机采样 {sample_size} 个样本检查维度...")
    
    # 随机采样
    sample_df = df.sample(min(sample_size, len(df)), random_state=42)
    
    for idx, row in sample_df.iterrows():
        if 'image_path' not in row or 'mask_path' not in row:
            continue
        
        if pd.isna(row['image_path']) or pd.isna(row['mask_path']):
            continue
        
        img = load_image(row['image_path'], data_root)
        mask = load_image(row['mask_path'], data_root)
        
        if img is None or mask is None:
            results['errors'].append(f"行 {idx}: 无法加载文件")
            continue
        
        results['checked'] += 1
        
        # 获取空间维度（忽略通道维度）
        img_shape = img.shape[:2] if len(img.shape) >= 2 else img.shape
        mask_shape = mask.shape[:2] if len(mask.shape) >= 2 else mask.shape
        
        if img_shape == mask_shape:
            results['matched'] += 1
            results['dimension_stats'].append({
                'idx': idx,
                'image_shape': img.shape,
                'mask_shape': mask.shape,
                'status': '匹配'
            })
        else:
            results['mismatched'] += 1
            results['errors'].append(
                f"行 {idx}: 维度不匹配 - 图像 {img.shape} vs 掩码 {mask.shape}"
            )
            results['dimension_stats'].append({
                'idx': idx,
                'image_shape': img.shape,
                'mask_shape': mask.shape,
                'status': '不匹配'
            })
    
    return results


def print_statistics(df: pd.DataFrame):
    """打印数据集统计信息"""
    print("\n" + "="*60)
    print("数据集统计信息")
    print("="*60)
    
    print(f"\n总样本数: {len(df)}")
    
    # Split分布
    if 'split' in df.columns:
        split_counts = df['split'].value_counts()
        print(f"\nSplit分布:")
        for split, count in split_counts.items():
            if pd.notna(split):
                print(f"  {split}: {count} ({count/len(df)*100:.1f}%)")
        if df['split'].isna().any():
            print(f"  未分配: {df['split'].isna().sum()}")
    
    # Cell type分布
    if 'cell_type' in df.columns:
        cell_counts = df['cell_type'].value_counts()
        print(f"\nCell Type分布:")
        for cell_type, count in cell_counts.items():
            print(f"  {cell_type}: {count} ({count/len(df)*100:.1f}%)")
    
    # Condition分布
    if 'condition' in df.columns:
        cond_counts = df['condition'].value_counts()
        print(f"\nCondition分布:")
        for cond, count in cond_counts.head(10).items():
            print(f"  {cond}: {count}")
        if len(cond_counts) > 10:
            print(f"  ... 还有 {len(cond_counts)-10} 个condition")
    
    # 权重统计
    if 'sample_weight' in df.columns:
        weights = df['sample_weight']
        print(f"\n样本权重统计:")
        print(f"  均值: {weights.mean():.4f}")
        print(f"  标准差: {weights.std():.4f}")
        print(f"  最小值: {weights.min():.4f}")
        print(f"  最大值: {weights.max():.4f}")
    
    # 路径列统计
    print(f"\n路径完整性:")
    for col in ['image_path', 'mask_path', 'flow_path']:
        if col in df.columns:
            non_null = df[col].notna().sum()
            print(f"  {col}: {non_null}/{len(df)} ({non_null/len(df)*100:.1f}%)")


def find_csv_files(csv_dataroot: str) -> List[Path]:
    """扫描目录下的所有CSV文件（递归搜索）"""
    root = Path(csv_dataroot)
    if not root.exists():
        print(f"错误: 目录不存在: {root}")
        return []
    
    if not root.is_dir():
        print(f"错误: 路径不是目录: {root}")
        return []
    
    # 递归搜索所有CSV文件
    csv_files = list(root.rglob("*.csv"))
    
    # 去重并排序
    csv_files = sorted(set(csv_files))
    return csv_files


def test_single_csv(csv_path: Path, args, data_root: Optional[str] = None) -> Dict[str, any]:
    """测试单个CSV文件，返回结果字典"""
    result = {
        'csv_path': str(csv_path),
        'status': 'success',
        'error': None,
        'total_samples': 0,
        'image_exists': 0,
        'image_missing': 0,
        'mask_exists': 0,
        'mask_missing': 0,
        'flow_exists': 0,
        'flow_missing': 0,
        'dimension_checked': 0,
        'dimension_matched': 0,
        'dimension_mismatched': 0,
        'score': 0,
        'split_distribution': {},
        'cell_type_distribution': {}
    }
    
    try:
        df = pd.read_csv(csv_path)
        result['total_samples'] = len(df)
        
        # 验证结构
        is_valid, errors = validate_csv_structure(df)
        if not is_valid:
            result['status'] = 'failed'
            result['error'] = '; '.join(errors)
            return result
        
        # 检查文件路径
        path_results = None
        if args.check_images or args.check_masks or args.check_flows:
            path_results = check_paths(
                df,
                data_root=data_root or args.data_root,
                check_images=args.check_images,
                check_masks=args.check_masks,
                check_flows=args.check_flows
            )
            result['image_exists'] = path_results['image_exists']
            result['image_missing'] = path_results['image_missing']
            result['mask_exists'] = path_results['mask_exists']
            result['mask_missing'] = path_results['mask_missing']
            result['flow_exists'] = path_results['flow_exists']
            result['flow_missing'] = path_results['flow_missing']
        
        # 检查维度
        dim_results = None
        if args.check_dimensions:
            dim_results = check_dimensions(
                df,
                data_root=data_root or args.data_root,
                sample_size=args.sample_size
            )
            result['dimension_checked'] = dim_results['checked']
            result['dimension_matched'] = dim_results['matched']
            result['dimension_mismatched'] = dim_results['mismatched']
        
        # 统计信息
        if 'split' in df.columns:
            result['split_distribution'] = df['split'].value_counts().to_dict()
        if 'cell_type' in df.columns:
            result['cell_type_distribution'] = df['cell_type'].value_counts().to_dict()
        
        # 计算评分
        score = 100
        if path_results:
            if args.check_images and path_results['image_missing'] > 0:
                score -= (path_results['image_missing'] / path_results['total']) * 50
            if args.check_masks and path_results['mask_missing'] > 0:
                score -= (path_results['mask_missing'] / path_results['total']) * 30
        
        if dim_results and args.check_dimensions:
            if dim_results['mismatched'] > 0:
                score -= (dim_results['mismatched'] / max(dim_results['checked'], 1)) * 20
        
        result['score'] = score
        
    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
    
    return result


def batch_test(csv_dataroot: str, args) -> List[Dict[str, any]]:
    """批量测试目录下的所有CSV文件"""
    csv_files = find_csv_files(csv_dataroot)
    
    if len(csv_files) == 0:
        print(f"未找到CSV文件在目录: {csv_dataroot}")
        return []
    
    print(f"-> 找到 {len(csv_files)} 个CSV文件")
    print("="*80)
    
    results = []
    for i, csv_path in enumerate(csv_files, 1):
        print(f"\n[{i}/{len(csv_files)}] 测试: {csv_path.name}")
        print("-"*80)
        
        result = test_single_csv(csv_path, args)
        results.append(result)
        
        # 打印简要结果
        if result['status'] == 'success':
            print(f"✅ 成功 - 样本数: {result['total_samples']}, 评分: {result['score']:.1f}/100")
            if args.check_images:
                print(f"   图像: {result['image_exists']}/{result['total_samples']} 存在")
            if args.check_masks:
                print(f"   掩码: {result['mask_exists']}/{result['total_samples']} 存在")
        else:
            print(f"❌ 失败: {result['error']}")
    
    return results


def print_batch_summary(results: List[Dict[str, any]]):
    """打印批量测试汇总"""
    print("\n" + "="*80)
    print("批量测试汇总")
    print("="*80)
    
    total_files = len(results)
    success_files = sum(1 for r in results if r['status'] == 'success')
    failed_files = sum(1 for r in results if r['status'] != 'success')
    
    print(f"\n总计: {total_files} 个CSV文件")
    print(f"✅ 成功: {success_files}")
    print(f"❌ 失败: {failed_files}")
    
    if success_files > 0:
        total_samples = sum(r['total_samples'] for r in results if r['status'] == 'success')
        avg_score = sum(r['score'] for r in results if r['status'] == 'success') / success_files
        
        print(f"\n总样本数: {total_samples}")
        print(f"平均评分: {avg_score:.1f}/100")
        
        print(f"\n各文件详情:")
        for result in results:
            status_icon = "✅" if result['status'] == 'success' else "❌"
            print(f"  {status_icon} {Path(result['csv_path']).name}: "
                  f"{result['total_samples']} 样本, "
                  f"评分 {result['score']:.1f}/100")


def save_batch_report(results: List[Dict[str, any]], output_path: str):
    """保存批量测试报告到CSV文件"""
    report_data = []
    for result in results:
        row = {
            'csv_file': Path(result['csv_path']).name,
            'csv_path': result['csv_path'],
            'status': result['status'],
            'error': result.get('error', ''),
            'total_samples': result['total_samples'],
            'image_exists': result['image_exists'],
            'image_missing': result['image_missing'],
            'mask_exists': result['mask_exists'],
            'mask_missing': result['mask_missing'],
            'flow_exists': result['flow_exists'],
            'flow_missing': result['flow_missing'],
            'dimension_checked': result['dimension_checked'],
            'dimension_matched': result['dimension_matched'],
            'dimension_mismatched': result['dimension_mismatched'],
            'score': result['score']
        }
        report_data.append(row)
    
    df_report = pd.DataFrame(report_data)
    df_report.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n-> 汇总报告已保存: {output_path}")


def main():
    global args
    args = get_args()
    
    # 检查参数
    if not args.csv_path and not args.csv_dataroot:
        print("错误: 必须指定 --csv_path 或 --csv_dataroot")
        return
    
    if args.csv_path and args.csv_dataroot:
        print("错误: 不能同时指定 --csv_path 和 --csv_dataroot")
        return
    
    # 批量测试模式
    if args.csv_dataroot:
        results = batch_test(args.csv_dataroot, args)
        print_batch_summary(results)
        
        if args.output_report:
            save_batch_report(results, args.output_report)
        return
    
    # 单个文件测试模式
    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        print(f"错误: CSV文件不存在: {csv_path}")
        return
    
    print(f"-> 读取CSV文件: {csv_path}")
    try:
        df = pd.read_csv(csv_path)
        print(f"-> 成功读取 {len(df)} 行数据")
    except Exception as e:
        print(f"错误: 无法读取CSV文件: {e}")
        return
    
    # 1. 验证CSV结构
    print("\n" + "="*60)
    print("1. 验证CSV文件结构")
    print("="*60)
    is_valid, errors = validate_csv_structure(df)
    if not is_valid:
        print("❌ CSV结构验证失败:")
        for error in errors:
            print(f"  - {error}")
        return
    else:
        print("✅ CSV结构验证通过")
        print(f"   列名: {', '.join(df.columns.tolist())}")
    
    # 2. 检查文件路径
    path_results = None
    if args.check_images or args.check_masks or args.check_flows:
        print("\n" + "="*60)
        print("2. 检查文件路径")
        print("="*60)
        
        path_results = check_paths(
            df, 
            data_root=args.data_root,
            check_images=args.check_images,
            check_masks=args.check_masks,
            check_flows=args.check_flows
        )
        
        print(f"\n图像文件:")
        print(f"  ✅ 存在: {path_results['image_exists']}/{path_results['total']}")
        print(f"  ❌ 缺失: {path_results['image_missing']}/{path_results['total']}")
        # 只要有缺失，就显示详细信息（不依赖verbose）
        if path_results['image_missing'] > 0:
            print(f"  缺失路径详情 (显示前10个):")
            if path_results['missing_image_paths']:
                for item in path_results['missing_image_paths'][:10]:
                    if isinstance(item, dict):
                        print(f"    行 {item['idx']}: {item['path']}")
                        print(f"      Cell: {item['cell_type']}, Condition: {item['condition']}, Timing: {item['timing']}, Split: {item['split']}")
                    else:
                        # 兼容旧格式
                        idx, path = item
                        print(f"    行 {idx}: {path}")
                if len(path_results['missing_image_paths']) > 10:
                    print(f"    ... 还有 {len(path_results['missing_image_paths'])-10} 个缺失路径")
            else:
                print(f"    (缺失路径列表为空，但统计显示有 {path_results['image_missing']} 个缺失)")
            
            # 按cell_type和condition统计（使用verbose控制详细程度）
            if args.verbose and path_results['missing_image_paths']:
                print(f"\n  缺失路径统计 (按Cell/Condition):")
                cell_cond_stats = {}
                for item in path_results['missing_image_paths']:
                    if isinstance(item, dict):
                        key = f"{item['cell_type']}/{item['condition']}"
                        cell_cond_stats[key] = cell_cond_stats.get(key, 0) + 1
                for key, count in sorted(cell_cond_stats.items(), key=lambda x: -x[1])[:10]:
                    print(f"    {key}: {count} 个缺失")
        
        if args.check_masks:
            print(f"\n掩码文件:")
            print(f"  ✅ 存在: {path_results['mask_exists']}/{path_results['total']}")
            print(f"  ❌ 缺失: {path_results['mask_missing']}/{path_results['total']}")
            # 只要有缺失，就显示详细信息（不依赖verbose）
            if path_results['mask_missing'] > 0:
                print(f"  缺失路径详情 (显示前10个):")
                if path_results['missing_mask_paths']:
                    for item in path_results['missing_mask_paths'][:10]:
                        if isinstance(item, dict):
                            print(f"    行 {item['idx']}: {item['path']}")
                            print(f"      Cell: {item['cell_type']}, Condition: {item['condition']}, Timing: {item['timing']}, Split: {item['split']}")
                        else:
                            # 兼容旧格式
                            idx, path = item
                            print(f"    行 {idx}: {path}")
                    if len(path_results['missing_mask_paths']) > 10:
                        print(f"    ... 还有 {len(path_results['missing_mask_paths'])-10} 个缺失路径")
                else:
                    print(f"    (缺失路径列表为空，但统计显示有 {path_results['mask_missing']} 个缺失)")
                
                # 按cell_type和condition统计（使用verbose控制详细程度）
                if args.verbose and path_results['missing_mask_paths']:
                    print(f"\n  缺失路径统计 (按Cell/Condition):")
                    cell_cond_stats = {}
                    for item in path_results['missing_mask_paths']:
                        if isinstance(item, dict):
                            key = f"{item['cell_type']}/{item['condition']}"
                            cell_cond_stats[key] = cell_cond_stats.get(key, 0) + 1
                    for key, count in sorted(cell_cond_stats.items(), key=lambda x: -x[1])[:10]:
                        print(f"    {key}: {count} 个缺失")
        
        if args.check_flows:
            print(f"\n流场文件:")
            print(f"  ✅ 存在: {path_results['flow_exists']}/{path_results['total']}")
            print(f"  ❌ 缺失: {path_results['flow_missing']}/{path_results['total']}")
            if path_results['missing_flow_paths']:
                print(f"  缺失路径详情 (显示前10个):")
                for item in path_results['missing_flow_paths'][:10]:
                    if isinstance(item, dict):
                        print(f"    行 {item['idx']}: {item['path']}")
                        print(f"      Cell: {item['cell_type']}, Condition: {item['condition']}, Timing: {item['timing']}, Split: {item['split']}")
                    else:
                        # 兼容旧格式
                        idx, path = item
                        print(f"    行 {idx}: {path}")
                if len(path_results['missing_flow_paths']) > 10:
                    print(f"    ... 还有 {len(path_results['missing_flow_paths'])-10} 个缺失路径")
                
                # 按cell_type和condition统计
                if args.verbose:
                    print(f"\n  缺失路径统计 (按Cell/Condition):")
                    cell_cond_stats = {}
                    for item in path_results['missing_flow_paths']:
                        if isinstance(item, dict):
                            key = f"{item['cell_type']}/{item['condition']}"
                            cell_cond_stats[key] = cell_cond_stats.get(key, 0) + 1
                    for key, count in sorted(cell_cond_stats.items(), key=lambda x: -x[1])[:10]:
                        print(f"    {key}: {count} 个缺失")
    
    # 3. 检查维度匹配
    dim_results = None
    if args.check_dimensions:
        print("\n" + "="*60)
        print("3. 检查图像和掩码维度")
        print("="*60)
        
        dim_results = check_dimensions(df, data_root=args.data_root, 
                                      sample_size=args.sample_size)
        
        print(f"\n检查结果:")
        print(f"  已检查: {dim_results['checked']} 个样本")
        print(f"  ✅ 维度匹配: {dim_results['matched']}")
        print(f"  ❌ 维度不匹配: {dim_results['mismatched']}")
        
        if dim_results['errors']:
            print(f"\n错误详情:")
            for error in dim_results['errors'][:10]:
                print(f"  - {error}")
            if len(dim_results['errors']) > 10:
                print(f"  ... 还有 {len(dim_results['errors'])-10} 个错误")
    
    # 4. 打印统计信息
    print_statistics(df)
    
    # 5. 总结
    print("\n" + "="*60)
    print("验证完成")
    print("="*60)
    
    # 计算总体评分
    if args.check_images or args.check_masks or args.check_flows or args.check_dimensions:
        score = 100
        if args.check_images and path_results:
            if path_results['image_missing'] > 0:
                score -= (path_results['image_missing'] / path_results['total']) * 50
        
        if args.check_masks and path_results:
            if path_results['mask_missing'] > 0:
                score -= (path_results['mask_missing'] / path_results['total']) * 30
        
        if args.check_dimensions and dim_results:
            if dim_results['mismatched'] > 0:
                score -= (dim_results['mismatched'] / max(dim_results['checked'], 1)) * 20
        
        print(f"\n总体评分: {score:.1f}/100")
        if score >= 90:
            print("✅ 数据集质量优秀")
        elif score >= 70:
            print("⚠️  数据集质量良好，但有一些问题")
        else:
            print("❌ 数据集存在较多问题，建议检查")


if __name__ == "__main__":
    main()
    """
    使用示例:
    
    ========== 单个文件测试 ==========
    
    # 基础验证（只检查CSV结构和统计信息）
    python test_dataset_csv.py --csv_path /mnt/disk2/Dataset/csv_dataset/incucyte.csv
    
    # 完整验证（检查所有文件路径和维度）
    python test_dataset_csv.py \
        --csv_path /mnt/disk2/Dataset/csv_dataset/incucyte.csv \
        --check_images \
        --check_masks \
        --check_flows \
        --check_dimensions \
        --sample_size 20 \
        --verbose
    
    # 如果CSV中路径是相对路径，需要指定data_root
    python test_dataset_csv.py \
        --csv_path /mnt/disk2/Dataset/csv_dataset/livecell.csv \
        --data_root /mnt/disk2/Dataset/livecell_dataset \
        --check_images \
        --check_masks \
        --check_dimensions
    
    # 快速检查（只检查图像和掩码文件是否存在）
    python test_dataset_csv.py \
        --csv_path /mnt/disk2/Dataset/csv_dataset/unet_ph_to_nuc_szbl.csv \
        --check_images \
        --check_masks 
    
    ========== 批量测试模式 ==========
    
    # 批量测试目录下所有CSV文件（只检查结构）
    python test_dataset_csv.py \
        --csv_dataroot /mnt/disk2/Dataset/csv_dataset
    
    # 批量测试并检查文件路径
    python test_dataset_csv.py \
        --csv_dataroot /mnt/disk2/Dataset/csv_dataset \
        --check_images \
        --check_masks
    
    # 批量测试完整验证（包括维度检查）
    python test_dataset_csv.py \
        --csv_dataroot /mnt/disk2/Dataset/csv_dataset \
        --check_images \
        --check_masks \
        --check_flows \
        --check_dimensions \
        --sample_size 10
    
    # 批量测试并生成汇总报告
    python test_dataset_csv.py \
        --csv_dataroot /mnt/disk2/Dataset/csv_dataset \
        --check_images \
        --check_masks \
        --check_dimensions \
        --output_report /mnt/disk2/Dataset/csv_dataset/batch_test_report.csv
    """

