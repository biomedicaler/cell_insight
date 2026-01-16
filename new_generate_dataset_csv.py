import os
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

def get_args():
    parser = argparse.ArgumentParser(description="统一数据集索引生成工具 (支持灵活目录结构和层级信息提取)")

    # --- 核心路径 ---
    parser.add_argument("--data_root", type=str, required=True, help="数据根目录")
    parser.add_argument("--output_csv", type=str, required=True, help="输出 CSV 路径")

    # --- 文件夹匹配 ---
    parser.add_argument("--phase_folder", type=str, default="images", 
                        help="图像文件夹名 (例如: 'images' 或 'Ph')")
    parser.add_argument("--mask_folder", type=str, default="masks", 
                        help="掩码文件夹名 (例如: 'masks')")
    parser.add_argument("--flow_folder", type=str, default="flows", 
                        help="流场文件夹名 (可选)")

    # --- 文件名后缀清理 ---
    parser.add_argument("--phase_suffix", type=str, default=None, help="Phase文件名需移除的后缀")
    parser.add_argument("--mask_suffix", type=str, default=None, help="Mask文件名隐含的后缀")
    parser.add_argument("--flow_suffix", type=str, default=None, 
                        help="Flow文件名后缀 (如果指定，flow将基于phase文件名独立匹配)")
    parser.add_argument("--replace_mode", action="store_true", 
                        help="启用替换模式：将phase文件名中的phase_suffix替换为mask_suffix")

    # --- Cell Type 确定方式 ---
    parser.add_argument("--parse_cell_type", action="store_true", 
                        help="是否从文件名解析 Cell Type (例如: SHSY5Y_Phase_... -> SHSY5Y)")
    parser.add_argument("--cell_type_from_dir", action="store_true",
                        help="是否从 data_root 下一级目录名获取 cell_type (优先级低于 parse_cell_type)")
    parser.add_argument("--default_cell_type", type=str, default="mixed", 
                        help="默认填写的 cell_type (当两种方式都未启用时使用)")

    # --- 层级列名映射 (可选) ---
    parser.add_argument("--hierarchy_cols", type=str, default=None,
                        help="层级列名映射，用逗号分隔，例如: 'cell_type,condition,timing' (按从根到叶的顺序)")

    # --- 划分与权重 ---
    parser.add_argument("--no_split", action="store_true", 
                        help="强制不进行划分 (如果检测到预划分的 train/val/test，会自动忽略此参数)")
    parser.add_argument("--split_ratio", type=str, default="0.8,0.1,0.1", 
                        help="Train,Val,Test 比例 (仅当未检测到预划分时使用)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--calc_weights", action="store_true", help="是否计算类内平衡权重")

    return parser.parse_args()

def get_stem(filename, suffix=None):
    stem = Path(filename).stem
    if suffix and stem.endswith(suffix):
        stem = stem[:-len(suffix)]
    return stem

def extract_hierarchy_from_path(phase_dir, root, hierarchy_cols=None, exclude_split_dir=False):
    """
    从路径中提取层级信息
    
    例如: 
    - data_root/huh7/2012/0507/images -> 提取: huh7, 2012, 0507
    - data_root/train/huh7/images (exclude_split_dir=True) -> 提取: huh7
    
    参数:
        phase_dir: phase 文件夹路径
        root: 根目录
        hierarchy_cols: 列名映射，用逗号分隔
        exclude_split_dir: 是否排除 split 目录（train/val/test）
    
    返回: dict，包含层级信息
    """
    try:
        # 定义 split 目录名
        split_names = {'train', 'val', 'test', 'training', 'validation', 'valid', 'testing'}
        
        # 计算相对路径
        relative_path = phase_dir.relative_to(root)
        path_parts = list(relative_path.parts)
        
        # 移除最后的文件夹名（phase_folder）
        if path_parts and path_parts[-1] == phase_dir.name:
            path_parts = path_parts[:-1]
        
        # 如果启用 exclude_split_dir，排除 split 目录
        if exclude_split_dir:
            path_parts = [p for p in path_parts if p.lower() not in split_names]
        
        # 如果没有层级信息，返回空字典
        if not path_parts:
            return {}
        
        # 如果指定了列名映射，使用指定的列名
        if hierarchy_cols:
            col_names = [c.strip() for c in hierarchy_cols.split(',')]
            # 检查是否有重复的列名
            if len(col_names) != len(set(col_names)):
                duplicates = [name for name in set(col_names) if col_names.count(name) > 1]
                print(f"   警告: hierarchy_cols 中有重复的列名: {duplicates}")
                print(f"   后面的值会覆盖前面的值，可能导致数据丢失")
            
            result = {}
            for i, part in enumerate(path_parts):
                if i < len(col_names):
                    col_name = col_names[i]
                    # 如果列名已存在，使用 level_i 命名避免覆盖
                    if col_name in result:
                        result[f"level_{i}"] = part
                        print(f"   警告: 列名 '{col_name}' 重复，使用 'level_{i}' 代替")
                    else:
                        result[col_name] = part
                else:
                    # 如果层级深度超过列名数量，使用通用命名
                    result[f"level_{i}"] = part
            return result
        else:
            # 默认映射：根据层级深度使用标准列名
            result = {}
            if len(path_parts) >= 1:
                result["cell_type"] = path_parts[0]
            if len(path_parts) >= 2:
                result["condition"] = path_parts[1]
            if len(path_parts) >= 3:
                result["timing"] = path_parts[2]
            # 如果还有更多层级，使用 level_N 命名
            for i in range(3, len(path_parts)):
                result[f"level_{i}"] = path_parts[i]
            return result
    except Exception as e:
        print(f"   警告: 提取层级信息失败 ({phase_dir}): {e}")
        return {}

def match_files(phase_dir, mask_dir, flow_dir, root, metadata, args, exts):
    """通用的文件匹配逻辑（基于 generate_dataset_csv.py 的逻辑）"""
    samples = []
    
    # 扫描 Phase 文件
    phase_files = []
    for ext in exts:
        phase_files.extend(phase_dir.glob(f"*{ext}"))
        
    for p_path in phase_files:
        phase_stem = Path(p_path.name).stem
        entry = metadata.copy()
        
        # Cell Type 确定优先级：
        # 1. 从文件名解析 (parse_cell_type)
        # 2. 从目录层级提取 (cell_type_from_dir 或默认层级提取)
        # 3. 默认值
        if args.parse_cell_type:
            try:
                extracted_type = p_path.name.split('_')[0]
                entry["cell_type"] = extracted_type
            except IndexError:
                pass  # 解析失败则保留 metadata 中的值
        
        # 保存绝对路径
        entry["image_path"] = str(p_path.resolve())
            
        # 匹配 Mask（使用 generate_dataset_csv.py 的逻辑）
        entry["mask_path"] = np.nan
        if mask_dir and mask_dir.exists():
            # 根据模式选择匹配策略
            if args.replace_mode and args.phase_suffix and args.mask_suffix:
                # 替换模式：将phase文件名中的phase_suffix替换为mask_suffix
                # 例如: B2-1_Ph_T001 -> B2-1_Mask_T001
                if args.phase_suffix in phase_stem:
                    target_stem = phase_stem.replace(args.phase_suffix, args.mask_suffix)
                else:
                    # 如果找不到phase_suffix，尝试追加模式
                    match_stem = get_stem(p_path.name, args.phase_suffix)
                    target_stem = match_stem + args.mask_suffix
            else:
                # 追加模式：去除phase_suffix后追加mask_suffix
                match_stem = get_stem(p_path.name, args.phase_suffix)
                target_stem = match_stem + (args.mask_suffix if args.mask_suffix else "")
            
            for ext in exts:
                candidate = mask_dir / f"{target_stem}{ext}"
                if candidate.exists():
                    # 保存绝对路径
                    entry["mask_path"] = str(candidate.resolve())
                    break
        
        # 匹配 Flow（使用 generate_dataset_csv.py 的逻辑）
        # 命名规则：如果指定了flow_suffix则独立匹配，否则使用mask命名规则
        entry["flow_path"] = np.nan
        if flow_dir and flow_dir.exists():
            # 如果指定了 flow_suffix，使用独立的命名规则（基于 phase 文件名）
            if args.flow_suffix is not None:
                match_stem = get_stem(p_path.name, args.phase_suffix)
                target_stem = match_stem + args.flow_suffix
            else:
                # 否则使用与 mask 相同的命名规则（向后兼容）
                if args.replace_mode and args.phase_suffix and args.mask_suffix:
                    if args.phase_suffix in phase_stem:
                        target_stem = phase_stem.replace(args.phase_suffix, args.mask_suffix)
                    else:
                        match_stem = get_stem(p_path.name, args.phase_suffix)
                        target_stem = match_stem + args.mask_suffix
                else:
                    match_stem = get_stem(p_path.name, args.phase_suffix)
                    target_stem = match_stem + (args.mask_suffix if args.mask_suffix else "")
            
            candidate = flow_dir / f"{target_stem}.npy"
            if candidate.exists():
                # 保存绝对路径
                entry["flow_path"] = str(candidate.resolve())
        
        samples.append(entry)
    return samples

def scan_unified(args):
    """
    统一的目录结构扫描函数
    
    支持的结构：
    1. data_root/train/{images/masks/flows}  (预划分，强制 no_split)
    2. data_root/val/{images/masks/flows}    (预划分，强制 no_split)
    3. data_root/test/{images/masks/flows}   (预划分，强制 no_split)
    4. data_root/xxxx/{images/masks/flows}   (未划分，允许 no_split 参数)
    5. data_root/xxxx/yyyy/zzzz/{images/masks/flows}  (多层级，未划分)
    
    其中 xxxx 可以是任意层级结构
    """
    root = Path(args.data_root)
    print(f"-> [统一扫描模式] 正在扫描: {root} ...")
    
    if args.parse_cell_type:
        print("-> [Info] 已启用文件名 Cell Type 解析")
    if args.cell_type_from_dir:
        print("-> [Info] 已启用从目录名获取 Cell Type")
    
    # 定义 split 映射关键词
    split_map = {
        'train': 'train', 'training': 'train',
        'val': 'val', 'validation': 'val', 'valid': 'val',
        'test': 'test', 'testing': 'test'
    }
    
    exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy", ".bmp"}
    all_samples = []
    
    # 使用 rglob 递归查找所有 phase_folder 目录
    phase_dirs = [p for p in root.rglob(args.phase_folder) if p.is_dir()]
    
    if not phase_dirs:
        print(f"   错误: 未找到任何 '{args.phase_folder}' 文件夹")
        return pd.DataFrame(all_samples)
    
    # 检查是否有预划分的 train/val/test 结构
    # 方法：检查 phase_dirs 路径中是否包含 split 目录
    def find_split_in_path(path, root, split_map):
        """在路径中查找 split 目录，返回 (split_name, split_dir)"""
        try:
            relative_path = path.relative_to(root)
            parts = relative_path.parts
            for i, part in enumerate(parts):
                if part.lower() in split_map:
                    split_name = split_map[part.lower()]
                    # 构建到 split 目录的路径
                    split_path = root
                    for j in range(i + 1):
                        split_path = split_path / parts[j]
                    return split_name, split_path
        except:
            pass
        return None, None
    
    has_predefined_split = False
    for phase_dir in phase_dirs:
        split_name, _ = find_split_in_path(phase_dir, root, split_map)
        if split_name:
            has_predefined_split = True
            break
    
    if has_predefined_split:
        # 情况1：检测到预划分结构，强制 no_split
        print("-> 检测到 train/val/test 预划分结构，将强制 no_split")
        args.no_split = True  # 强制设置
        
        for phase_dir in phase_dirs:
            split_name, split_dir = find_split_in_path(phase_dir, root, split_map)
            
            if not split_name:
                # 如果路径中没有 split 目录，跳过
                continue
            
            # 提取层级信息（排除 split 目录本身）
            # 例如: data_root/train/huh7/images -> 提取 huh7
            hierarchy = extract_hierarchy_from_path(phase_dir, root, args.hierarchy_cols, exclude_split_dir=True)
            
            # 构建 metadata
            metadata = {
                "split": split_name,  # 预定义的 split
                "cell_type": args.default_cell_type,
                "condition": "default",
                "timing": "default"
            }
            
            # 更新层级信息
            metadata.update(hierarchy)
            
            # Cell Type 确定逻辑（与未划分情况一致）：
            # 1. 如果层级中有 cell_type，使用它
            # 2. 如果启用 cell_type_from_dir 但层级中没有 cell_type，尝试从路径获取
            # 3. 否则使用 default_cell_type（后续在 match_files 中可能被文件名解析覆盖）
            if "cell_type" in hierarchy:
                metadata["cell_type"] = hierarchy["cell_type"]
            elif args.cell_type_from_dir:
                try:
                    relative_path = phase_dir.relative_to(root)
                    path_parts = list(relative_path.parts)
                    # 移除最后的 phase_folder 和 split 目录
                    if path_parts and path_parts[-1] == phase_dir.name:
                        path_parts = path_parts[:-1]
                    # 移除 split 目录
                    path_parts = [p for p in path_parts if p.lower() not in {'train', 'val', 'test', 'training', 'validation', 'valid', 'testing'}]
                    if path_parts:
                        metadata["cell_type"] = path_parts[0]
                except:
                    pass
            
            # 查找对应的 mask 和 flow 目录
            # mask 和 flow 应该在 phase_dir 的同一父目录下
            parent_dir = phase_dir.parent
            mask_dir = parent_dir / args.mask_folder
            flow_dir = parent_dir / args.flow_folder
            
            samples = match_files(phase_dir, mask_dir, flow_dir, root, metadata, args, exts)
            if samples:
                print(f"   处理 {split_name} 集: {split_dir.name} -> {len(samples)} 个样本")
            all_samples.extend(samples)
    else:
        # 情况2：未检测到预划分结构，使用统一扫描逻辑
        print("-> 未检测到 train/val/test 预划分结构，使用统一扫描逻辑")
        
        for phase_dir in phase_dirs:
            # 提取层级信息
            hierarchy = extract_hierarchy_from_path(phase_dir, root, args.hierarchy_cols)
            
            # 构建 metadata
            metadata = {
                "split": np.nan,  # 待划分
                "cell_type": args.default_cell_type,
                "condition": "default",
                "timing": "default"
            }
            
            # 更新层级信息
            metadata.update(hierarchy)
            
            # Cell Type 确定逻辑：
            # 1. 如果层级中有 cell_type，使用它（这是从路径中提取的，即 data_root 下一级）
            # 2. 如果启用 cell_type_from_dir 但层级中没有 cell_type，尝试从 data_root 下一级获取
            # 3. 否则使用 default_cell_type（后续在 match_files 中可能被文件名解析覆盖）
            if "cell_type" in hierarchy:
                # 层级中已有 cell_type，直接使用
                metadata["cell_type"] = hierarchy["cell_type"]
            elif args.cell_type_from_dir:
                # 尝试从 data_root 下一级获取
                try:
                    relative_path = phase_dir.relative_to(root)
                    path_parts = list(relative_path.parts)
                    if len(path_parts) > 1:
                        # 移除最后的 phase_folder，取第一级
                        if path_parts[-1] == phase_dir.name:
                            path_parts = path_parts[:-1]
                        if path_parts:
                            metadata["cell_type"] = path_parts[0]
                except:
                    pass
            
            # 查找对应的 mask 和 flow 目录
            # mask 和 flow 应该在 phase_dir 的同一父目录下
            parent_dir = phase_dir.parent
            mask_dir = parent_dir / args.mask_folder
            flow_dir = parent_dir / args.flow_folder
            
            samples = match_files(phase_dir, mask_dir, flow_dir, root, metadata, args, exts)
            all_samples.extend(samples)
        
        if all_samples:
            print(f"   扫描到 {len(all_samples)} 个样本，将在后续步骤中处理 split")
    
    return pd.DataFrame(all_samples)

def process_data(df, args):
    """处理数据：划分和权重计算"""
    if len(df) == 0: 
        return df
    
    # 确保 split 列存在
    if 'split' not in df.columns:
        df['split'] = np.nan
    
    # 1. 划分逻辑
    if df['split'].isnull().any():
        # 如果有任何 split 是空的，且用户没说不划分，那就执行划分
        if not args.no_split:
            print("-> 检测到 split 为空，执行自动划分...")
            print("   当前 Cell Type 分布:", df['cell_type'].value_counts().to_dict())
            
            ratios = [float(x) for x in args.split_ratio.split(",")]
            if len(ratios) != 3 or sum(ratios) != 1.0: 
                ratios = [0.8, 0.1, 0.1]
            train_r, val_r, test_r = ratios
            
            # 尝试基于 cell_type 分层
            df['stratify'] = df['cell_type'].astype(str)
            try:
                train_df, rest = train_test_split(df, train_size=train_r, stratify=df['stratify'], random_state=args.seed)
                val_rel = val_r / (val_r + test_r)
                val_df, test_df = train_test_split(rest, train_size=val_rel, stratify=rest['stratify'], random_state=args.seed)
                print("   [Info] 成功执行分层采样 (Stratified Split)")
            except ValueError as e:
                print(f"   [Warn] 分层采样失败 (可能是某类样本太少): {e}")
                print("   退回随机采样")
                train_df, rest = train_test_split(df, train_size=train_r, random_state=args.seed)
                val_rel = val_r / (val_r + test_r)
                val_df, test_df = train_test_split(rest, train_size=val_rel, random_state=args.seed)
            
            df.loc[train_df.index, 'split'] = 'train'
            if len(val_df) > 0: 
                df.loc[val_df.index, 'split'] = 'val'
            if len(test_df) > 0: 
                df.loc[test_df.index, 'split'] = 'test'
            if 'stratify' in df.columns: 
                df = df.drop(columns=['stratify'])
        else:
            print("-> 保留原始 split (或全量保留)")
    else:
        print("-> 检测到预定义 split，跳过自动划分。")
        print("   Split 分布:", df['split'].value_counts().to_dict())
        print("   Cell Type 分布:", df['cell_type'].value_counts().to_dict())
    
    # 2. 权重计算
    if args.calc_weights:
        print("-> 计算类内样本权重...")
        class_counts = df['cell_type'].value_counts()
        if len(class_counts) > 1:
            total = len(df)
            df['sample_weight'] = df['cell_type'].apply(
                lambda x: total / (len(class_counts) * class_counts.get(x, 1))
            )
            df['sample_weight'] = df['sample_weight'] / df['sample_weight'].mean()
        else:
            df['sample_weight'] = 1.0
    else:
        df['sample_weight'] = 1.0
    
    return df

def main():
    args = get_args()
    
    # 使用统一的扫描函数
    df = scan_unified(args)
    
    if len(df) == 0:
        print("未找到数据，请检查路径和设置。")
        return
        
    print(f"-> 总计扫描到 {len(df)} 个样本")
    
    df = process_data(df, args)
    
    # 确保 split 列存在
    if 'split' not in df.columns:
        df['split'] = np.nan
    
    # 确定最终列顺序
    # 路径列
    path_cols = ['image_path', 'mask_path', 'flow_path']
    # 元数据列（按常见顺序）
    metadata_cols = ['split', 'sample_weight', 'cell_type', 'condition', 'timing']
    # 其他可能的层级列
    other_cols = [c for c in df.columns if c not in path_cols + metadata_cols and c.startswith('level_')]
    
    final_cols = []
    # 添加存在的列
    for col_list in [path_cols, metadata_cols, sorted(other_cols)]:
        for col in col_list:
            if col in df.columns:
                final_cols.append(col)
    
    # 确保 split 列总是存在
    if 'split' not in final_cols:
        df['split'] = np.nan
        final_cols.insert(len(path_cols), 'split')
    
    df = df[final_cols]
    
    # 保存
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False, na_rep='')
    print(f"-> 成功生成: {args.output_csv}")
    print(f"   列: {list(df.columns)}")

if __name__ == "__main__":
    main()
    """
    示例用法：
    
    # ========== 情况1：预划分的 train/val/test 结构 ==========
    # 结构: data_root/train/images, data_root/val/images, data_root/test/images
    # 注意：检测到预划分结构时会自动强制 no_split
    python new_generate_dataset_csv.py \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder images \
    --mask_folder masks \
    --flow_folder flows
    
    # 预划分结构 + 自定义层级列名（train/huh7/images -> huh7 作为 cell_type）
    python new_generate_dataset_csv.py \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder images \
    --mask_folder masks \
    --hierarchy_cols "cell_type,condition,timing"
    
    
    # ========== 情况2：未划分的层级结构 ==========
    # 结构: data_root/huh7/2012/0507/images
    # 自动提取层级信息：huh7 -> cell_type, 2012 -> condition, 0507 -> timing
    python new_generate_dataset_csv.py \
    --data_root /mnt/disk2/labeled_dataset/20251229/crop_data_512 \
    --output_csv /mnt/disk2/labeled_dataset/20251229/crop_data_512.csv \
    --phase_folder images \
    --mask_folder masks \
    --flow_folder flows \
    --mask_suffix '' \
    --flow_suffix '' \
    --no_split

    python new_generate_dataset_csv.py \
    --data_root /mnt/disk2/labeled_dataset/20251229/crop_data_v2 \
    --output_csv /mnt/disk2/labeled_dataset/20251229/crop_data_v2.csv \
    --phase_folder images \
    --no_split
    
    # 自定义层级列名映射
    python new_generate_dataset_csv.py \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder images \
    --mask_folder masks \
    --hierarchy_cols "cell_type,condition,timing"
    
    # 从目录名获取 cell_type（data_root 下一级）
    python new_generate_dataset_csv.py \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder images \
    --mask_folder masks \
    --cell_type_from_dir
    
    
    # ========== 情况3：从文件名解析 cell_type (LIVECell 格式) ==========
    # 文件名格式: SHSY5Y_Phase_A10_2_01d00h00m_4.tif -> cell_type = SHSY5Y
    python new_generate_dataset_csv.py \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder images \
    --mask_folder masks \
    --parse_cell_type \
    --calc_weights
    
    # LIVECell 格式 + 无后缀匹配
    python new_generate_dataset_csv.py \
    --data_root /mnt/disk2/Dataset/livecell_dataset \
    --output_csv /mnt/disk2/Dataset/csv_dataset/livecell.csv \
    --phase_folder images \
    --mask_folder masks \
    --flow_folder flows \
    --mask_suffix '' \
    --flow_suffix '' \
    --parse_cell_type \
    --calc_weights
    
    
    # ========== 情况4：使用 suffix 参数进行文件匹配 ==========
    # 替换模式：B2-1_Ph_T001 -> B2-1_Mask_T001
    python new_generate_dataset_csv.py \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder image \
    --mask_folder masks \
    --phase_suffix _Ph \
    --mask_suffix _seg.npy \
    --replace_mode
    
    # 追加模式：去除 phase_suffix 后追加 mask_suffix
    python new_generate_dataset_csv.py \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder images \
    --mask_folder masks \
    --phase_suffix _Phase \
    --mask_suffix _Mask
    
    # Flow 文件独立匹配（使用 flow_suffix）
    python new_generate_dataset_csv.py \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder images \
    --mask_folder masks \
    --flow_folder flows \
    --flow_suffix _seg
    
    
    # ========== 情况5：不进行划分 ==========
    # 保留所有样本，不划分 train/val/test
    python new_generate_dataset_csv.py \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder images \
    --mask_folder masks \
    --no_split
    
    
    # ========== 情况6：自定义划分比例 ==========
    # 自定义 train/val/test 比例（默认 0.8,0.1,0.1）
    python new_generate_dataset_csv.py \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder images \
    --mask_folder masks \
    --split_ratio 0.7,0.15,0.15 \
    --seed 42
    
    
    # ========== 情况7：Windows 路径示例 ==========
    python new_generate_dataset_csv.py \
    --data_root C:\\Users\\CellS\\Desktop\\PET\\incucyte1120\\cell1 \
    --output_csv C:\\Users\\CellS\\Desktop\\PET\\incucyte1120\\cell1\\fine-tune.csv \
    --phase_folder images \
    --mask_folder masks \
    --flow_folder flows
    
    
    # ========== 情况8：只有 flow 文件，没有 mask 文件 ==========
    python new_generate_dataset_csv.py \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder images \
    --flow_folder flows \
    --flow_suffix _seg \
    --no_split
    
    
    # ========== 情况9：复杂场景组合 ==========
    # 层级结构 + 文件名解析 + 自定义划分 + 权重计算
    python new_generate_dataset_csv.py \
    --data_root /mnt/disk2/labeled_dataset/20251229 \
    --output_csv /mnt/disk2/labeled_dataset/20251229/fine_tune_v1229.csv \
    --phase_folder image \
    --mask_folder masks \
    --phase_suffix _Ph \
    --mask_suffix _seg.npy \
    --replace_mode \
    --hierarchy_cols "cell_type,condition,timing" \
    --parse_cell_type \
    --split_ratio 0.8,0.1,0.1 \
    --calc_weights
    """
