import os
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

def get_args():
    parser = argparse.ArgumentParser(description="通用数据集索引生成工具 (支持层级/扁平结构)")

    # --- 核心路径 ---
    parser.add_argument("--data_root", type=str, required=True, help="数据根目录")
    parser.add_argument("--output_csv", type=str, required=True, help="输出 CSV 路径")

    # --- 模式选择 ---
    parser.add_argument("--mode", type=str, default="hierarchical", choices=["hierarchical", "flat"],
                        help="目录结构模式: 'hierarchical' (层级: Cell/Cond/Time/Ph) 或 'flat' (扁平: Train/Images)")

    # --- 文件夹匹配 ---
    # 在 flat 模式下，通常是 'images' 和 'masks'
    # 在 hierarchical 模式下，可能是 'Ph' 和 'masks'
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
                        help="Flow文件名后缀 (如果指定，flow将基于phase文件名独立匹配，不依赖mask命名规则)")
    parser.add_argument("--replace_mode", action="store_true", 
                        help="启用替换模式：将phase文件名中的phase_suffix替换为mask_suffix（而不是追加）")

    # --- 划分与权重 ---
    parser.add_argument("--no_split", action="store_true", 
                        help="强制不进行划分 (对 flat 模式无效，因为它是预划分的)")
    parser.add_argument("--split_ratio", type=str, default="0.8,0.1,0.1", 
                        help="Train,Val,Test 比例 (仅用于 hierarchical 模式且未开启 --no_split)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--calc_weights", action="store_true", help="是否计算类内平衡权重")
    
    # --- flat 模式专用 ---
    parser.add_argument("--default_cell_type", type=str, default="mixed", 
                        help="[Flat模式] 默认填写的 cell_type (因为目录里没有)")

    return parser.parse_args()

def get_stem(filename, suffix=None):
    stem = Path(filename).stem
    if suffix and stem.endswith(suffix):
        stem = stem[:-len(suffix)]
    return stem

def match_files(phase_dir, mask_dir, flow_dir, root, metadata, args, exts):
    """通用的文件匹配逻辑"""
    samples = []
    
    # 扫描 Phase 文件
    phase_files = []
    for ext in exts:
        phase_files.extend(phase_dir.glob(f"*{ext}"))
        
    for p_path in phase_files:
        phase_stem = Path(p_path.name).stem
        entry = metadata.copy()
        
        # 保存绝对路径
        entry["image_path"] = str(p_path.resolve())
            
        # 匹配 Mask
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
        
        # 匹配 Flow (命名规则：如果指定了flow_suffix则独立匹配，否则使用mask命名规则)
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

def scan_hierarchical(args):
    """模式1：层级扫描 (Cell/Condition/Time/Ph...)"""
    root = Path(args.data_root)
    print(f"-> [层级模式] 正在扫描: {root} ...")
    
    exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy", ".bmp"}
    phase_dirs = [p for p in root.rglob(args.phase_folder) if p.is_dir()]
    
    all_samples = []
    for phase_dir in phase_dirs:
        try:
            timing_dir = phase_dir.parent
            condition_dir = timing_dir.parent
            cell_dir = condition_dir.parent
            metadata = {
                "cell_type": cell_dir.name,
                "condition": condition_dir.name,
                "timing": timing_dir.name,
                "split": np.nan # 待划分
            }
        except: continue

        mask_dir = timing_dir / args.mask_folder
        flow_dir = timing_dir / args.flow_folder
        
        samples = match_files(phase_dir, mask_dir, flow_dir, root, metadata, args, exts)
        all_samples.extend(samples)
        
    return pd.DataFrame(all_samples)

def scan_flat(args):
    """模式2：扁平扫描 (Train/Images...)
    
    支持两种结构：
    1. 有 train/val/test 文件夹：train/images, train/masks, val/images, val/masks...
    2. 没有 train/val/test，直接是 images/masks：需要自动划分
    """
    root = Path(args.data_root)
    print(f"-> [扁平模式] 正在扫描: {root} ...")
    
    # 定义 split 映射关键词
    split_map = {
        'train': 'train', 'training': 'train',
        'val': 'val', 'validation': 'val', 'valid': 'val',
        'test': 'test', 'testing': 'test'
    }
    
    exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy", ".bmp"}
    all_samples = []
    
    # 检查根目录下是否有 train/val/test 文件夹
    subdirs = [d for d in root.iterdir() if d.is_dir()]
    has_split_folders = any(split_map.get(d.name.lower()) for d in subdirs)
    
    if has_split_folders:
        # 情况1：有 train/val/test 文件夹，使用文件夹名作为 split
        print("-> 检测到 train/val/test 文件夹结构")
        for subdir in subdirs:
            # 识别这个文件夹是属于哪个 split
            split_name = split_map.get(subdir.name.lower())
            if not split_name:
                print(f"   跳过未知文件夹: {subdir.name} (不是 train/val/test)")
                continue
                
            print(f"   处理 {split_name} 集: {subdir.name}")
            
            # 寻找 images 和 masks 文件夹
            phase_dir = subdir / args.phase_folder
            mask_dir = subdir / args.mask_folder
            flow_dir = subdir / args.flow_folder
            
            if not phase_dir.exists():
                print(f"     警告: 在 {subdir.name} 下未找到 '{args.phase_folder}' 文件夹")
                continue
                
            # 扁平模式下，元数据通常缺失，填默认值
            metadata = {
                "cell_type": args.default_cell_type,
                "condition": "default",
                "timing": "default",
                "split": split_name # 直接使用文件夹名作为 split
            }
            
            samples = match_files(phase_dir, mask_dir, flow_dir, root, metadata, args, exts)
            print(f"     找到 {len(samples)} 个样本")
            all_samples.extend(samples)
    else:
        # 情况2：没有 train/val/test，直接是 images/masks，需要自动划分
        print("-> 未检测到 train/val/test 文件夹，直接扫描根目录下的 images/masks")
        print("   将在后续步骤中自动划分 train/val/test")
        
        phase_dir = root / args.phase_folder
        mask_dir = root / args.mask_folder
        flow_dir = root / args.flow_folder
        
        if not phase_dir.exists():
            print(f"   错误: 在根目录下未找到 '{args.phase_folder}' 文件夹")
            return pd.DataFrame(all_samples)
        
        # split 设为 NaN，让 process_data 自动划分
        metadata = {
            "cell_type": args.default_cell_type,
            "condition": "default",
            "timing": "default",
            "split": np.nan  # 待自动划分
        }
        
        samples = match_files(phase_dir, mask_dir, flow_dir, root, metadata, args, exts)
        print(f"   找到 {len(samples)} 个样本")
        all_samples.extend(samples)
        
    return pd.DataFrame(all_samples)

def process_data(df, args):
    if len(df) == 0: return df
    
    # 确保 split 列存在
    if 'split' not in df.columns:
        df['split'] = np.nan
    
    # 1. 划分逻辑
    # 检查是否已经有 split (flat 模式会自带 split)
    if df['split'].isnull().any():
        # 如果有任何 split 是空的，且用户没说不划分，那就执行划分
        if not args.no_split:
            print("-> 检测到 split 为空，执行自动划分...")
            ratios = [float(x) for x in args.split_ratio.split(",")]
            if len(ratios) != 3 or sum(ratios) != 1.0: ratios = [0.8, 0.1, 0.1]
            train_r, val_r, test_r = ratios
            
            # 尝试基于 cell_type 分层
            df['stratify'] = df['cell_type'].astype(str)
            try:
                train_df, rest = train_test_split(df, train_size=train_r, stratify=df['stratify'], random_state=args.seed)
                val_rel = val_r / (val_r + test_r)
                val_df, test_df = train_test_split(rest, train_size=val_rel, stratify=rest['stratify'], random_state=args.seed)
            except:
                train_df, rest = train_test_split(df, train_size=train_r, random_state=args.seed)
                val_rel = val_r / (val_r + test_r)
                val_df, test_df = train_test_split(rest, train_size=val_rel, random_state=args.seed)
                
            df.loc[train_df.index, 'split'] = 'train'
            if len(val_df) > 0: df.loc[val_df.index, 'split'] = 'val'
            if len(test_df) > 0: df.loc[test_df.index, 'split'] = 'test'
            if 'stratify' in df.columns: df = df.drop(columns=['stratify'])
        else:
            print("-> 保留原始 split (或全量保留)")
    else:
        print("-> 检测到预定义 split (Flat模式)，跳过自动划分。")
        print("   Split 分布:", df['split'].value_counts().to_dict())

    # 2. 权重计算
    if args.calc_weights:
        print("-> 计算类内样本权重...")
        class_counts = df['cell_type'].value_counts()
        # 如果只有一种 cell_type (mixed)，权重全是 1.0
        if len(class_counts) > 1:
            total = len(df)
            df['sample_weight'] = df['cell_type'].apply(lambda x: total / (len(class_counts) * class_counts[x]))
            df['sample_weight'] = df['sample_weight'] / df['sample_weight'].mean()
        else:
            df['sample_weight'] = 1.0
    else:
        df['sample_weight'] = 1.0

    return df

def main():
    args = get_args()
    
    # 根据模式选择扫描函数
    if args.mode == "hierarchical":
        df = scan_hierarchical(args)
    elif args.mode == "flat":
        df = scan_flat(args)
    else:
        print("未知模式")
        return

    if len(df) == 0:
        print("未找到数据，请检查路径和模式设置。")
        return
        
    print(f"-> 总计扫描到 {len(df)} 个样本")
    
    df = process_data(df, args)
    
    # 确保 split 列存在（即使为空）
    if 'split' not in df.columns:
        df['split'] = np.nan
    
    # 保存 - 确保 split 列总是被包含
    potential_cols = ['image_path', 'mask_path', 'flow_path', 'split', 'sample_weight', 
                      'cell_type', 'condition', 'timing']
    final_cols = [c for c in potential_cols if c in df.columns]
    
    # 强制包含 split 列（即使它可能全是 NaN）
    if 'split' not in final_cols:
        df['split'] = np.nan
        final_cols.append('split')
    
    df = df[final_cols]
    
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    # 使用 na_rep='' 将 NaN 保存为空字符串，而不是完全省略列
    df.to_csv(args.output_csv, index=False, na_rep='')
    print(f"-> 成功生成: {args.output_csv}")

if __name__ == "__main__":
    main()
    """
    python generate_dataset_csv.py --mode flat --data_root C:\\Users\\CellS\\Desktop\\PET\\incucyte1120\\cell1 --output_csv C:\\Users\\CellS\\Desktop\\PET\\incucyte1120\\cell1\\fine-tune.csv --phase_folder images --mask_folder masks --flow_folder flows
    
    python generate_dataset_csv.py \
    --mode flat \
    --data_root /mnt/disk2/labeled_dataset/20251229/crop_data \
    --output_csv /mnt/disk2/labeled_dataset/20251229/crop_data.csv \
    --phase_folder images \
    --mask_folder masks \
    --flow_folder flows \
    --mask_suffix '' \
    --flow_suffix '' 

    python generate_dataset_csv.py \
    --mode hierarchical \
    --data_root  /mnt/disk2/labeled_dataset/20251229\
    --output_csv /mnt/disk2/labeled_dataset/20251229/fine_tune_v1229.csv \
    --phase_folder image \
    --mask_folder masks \
    # --phase_suffix _Ph 
    --mask_suffix _seg.npy \
    --replace_mode \
    --no-split

    # 示例：只有 flow 文件，没有 mask 文件
    python generate_dataset_csv.py \
    --mode flat \
    --data_root /path/to/data \
    --output_csv output.csv \
    --phase_folder images \
    --flow_folder flows \
    --flow_suffix _seg \
    --no_split
    

    """