import os
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split


def get_args():
    parser = argparse.ArgumentParser(description="单目录数据索引生成工具")

    # --- 核心路径 ---
    parser.add_argument("--data_root", type=str, required=True,
                        help="数据根目录")
    parser.add_argument("--output_csv", type=str, required=True,
                        help="输出 CSV 路径")

    # --- 文件夹匹配 ---
    parser.add_argument("--phase_folder", type=str, default="Ph", help="相位图文件夹名")
    parser.add_argument("--mask_folder", type=str, default="masks", help="掩码文件夹名")
    parser.add_argument("--flow_folder", type=str, default="flows", help="流场文件夹名")

    # --- 文件名后缀清理 ---
    parser.add_argument("--phase_suffix", type=str, default=None, help="Phase文件名需移除的后缀")
    parser.add_argument("--mask_suffix", type=str, default=None, help="Mask文件名隐含的后缀")

    # --- 划分与权重 ---
    parser.add_argument("--no_split", action="store_true",
                        help="如果设置，将不进行 Train/Val/Test 划分 (生成无 split 列的 CSV，适用于 Anchor 数据)")

    parser.add_argument("--split_ratio", type=str, default="0.8,0.1,0.1",
                        help="Train,Val,Test 比例 (逗号分隔，仅在不设置 --no_split 时生效)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    return parser.parse_args()


def get_stem(filename, suffix=None):
    """提取文件名主干"""
    stem = Path(filename).stem
    if suffix and stem.endswith(suffix):
        stem = stem[:-len(suffix)]
    return stem


def scan_directory(args):
    """扫描目录并匹配文件"""
    root = Path(args.data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data root not found: {root}")

    print(f"正在扫描: {root}")
    print(f"寻找文件夹: Phase='{args.phase_folder}', Mask='{args.mask_folder}', Flow='{args.flow_folder}'")

    samples = []
    # 扩展名支持
    exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy", ".bmp"}

    # 以 Phase 文件夹为锚点
    phase_dirs = [p for p in root.rglob(args.phase_folder) if p.is_dir()]
    print(f"-> 找到 {len(phase_dirs)} 个实验记录组 (名为 '{args.phase_folder}' 的文件夹)")

    if len(phase_dirs) == 0:
        print(
            f"警告: 没有找到任何名为 '{args.phase_folder}' 的文件夹。请检查 --phase_folder 参数是否与实际文件夹名称一致（区分大小写）。")

    for phase_dir in phase_dirs:
        try:
            timing_dir = phase_dir.parent
            condition_dir = timing_dir.parent
            cell_dir = condition_dir.parent

            metadata = {
                "cell_type": cell_dir.name,
                "condition": condition_dir.name,
                "timing": timing_dir.name
            }
        except Exception:
            continue

        mask_dir = timing_dir / args.mask_folder
        flow_dir = timing_dir / args.flow_folder

        # 【修改点1】不再检查 mask_dir.exists() 并 continue
        # 即使 mask_dir 不存在，也继续处理，因为我们要填入 NaN

        phase_files = []
        for ext in exts:
            phase_files.extend(phase_dir.glob(f"*{ext}"))

        # 调试信息：如果找到了文件夹但没文件
        if len(phase_files) == 0:
            # print(f"  [信息] 文件夹为空: {phase_dir}")
            pass

        for p_path in phase_files:
            match_stem = get_stem(p_path.name, args.phase_suffix)

            entry = metadata.copy()
            # 计算相对路径
            try:
                rel_p_path = p_path.relative_to(root)
            except ValueError:
                rel_p_path = p_path
            entry["image_path"] = str(rel_p_path)

            # --- 匹配 Mask ---
            # 【修改点2】默认设为 NaN，尝试查找，找不到也不跳过
            entry["mask_path"] = np.nan

            if mask_dir.exists():
                target_stem = match_stem + (args.mask_suffix if args.mask_suffix else "")
                for ext in exts:
                    candidate = mask_dir / f"{target_stem}{ext}"
                    if candidate.exists():
                        try:
                            entry["mask_path"] = str(candidate.relative_to(root))
                        except ValueError:
                            entry["mask_path"] = str(candidate)
                        break

            # 【修改点3】删除了 else: continue，即使没找到 mask 也保留 entry

            # --- 匹配 Flow ---
            entry["flow_path"] = np.nan
            if flow_dir.exists():
                for ext in exts:
                    candidate = flow_dir / f"{match_stem}{ext}"
                    if candidate.exists():
                        try:
                            entry["flow_path"] = str(candidate.relative_to(root))
                        except ValueError:
                            entry["flow_path"] = str(candidate)
                        break

            samples.append(entry)

    return pd.DataFrame(samples)


def process_data(df, args):
    """处理数据：划分(可选) + 权重计算"""
    if len(df) == 0: return df

    # 1. 数据集划分 (如果未开启 --no_split)
    if not args.no_split:
        ratios = [float(x) for x in args.split_ratio.split(",")]
        if len(ratios) != 3 or sum(ratios) != 1.0:
            print("警告: 比例配置错误，使用默认 0.8, 0.1, 0.1")
            ratios = [0.8, 0.1, 0.1]

        train_r, val_r, test_r = ratios
        print(f"-> 执行划分: Train={train_r}, Val={val_r}, Test={test_r}")

        # 简单分层
        df['stratify'] = df['cell_type'].astype(str) + "_" + df['condition'].astype(str)
        cnt = df['stratify'].value_counts()
        drop_cats = cnt[cnt < 2].index
        if len(drop_cats) > 0:
            df.loc[df['stratify'].isin(drop_cats), 'stratify'] = 'others'

        try:
            train_df, rest = train_test_split(df, train_size=train_r, stratify=df['stratify'], random_state=args.seed)
            val_rel = val_r / (val_r + test_r)
            val_df, test_df = train_test_split(rest, train_size=val_rel, stratify=rest['stratify'],
                                               random_state=args.seed)
        except ValueError:
            print("警告: 分层失败 (样本数过少)，回退到随机划分")
            # 如果样本极少，随机划分也可能报错，加一层保护
            if len(df) >= 3:
                train_df, rest = train_test_split(df, train_size=train_r, random_state=args.seed)
                val_rel = val_r / (val_r + test_r)
                val_df, test_df = train_test_split(rest, train_size=val_rel, random_state=args.seed)
            else:
                # 样本极少时，全部分配给 train
                print("警告: 样本数极少 (<3)，全部归入 train")
                train_df = df
                val_df = pd.DataFrame(columns=df.columns)
                test_df = pd.DataFrame(columns=df.columns)

        df.loc[train_df.index, 'split'] = 'train'
        if len(val_df) > 0: df.loc[val_df.index, 'split'] = 'val'
        if len(test_df) > 0: df.loc[test_df.index, 'split'] = 'test'

        if 'stratify' in df.columns:
            df = df.drop(columns=['stratify'])
    else:
        print("-> 跳过划分 (Anchor 模式)，所有数据保留在同一池中。")

    # 2. 权重计算 (始终执行)
    print("-> 计算类内样本权重...")
    class_counts = df['cell_type'].value_counts()
    total = len(df)
    # 逆频率权重
    df['sample_weight'] = df['cell_type'].apply(lambda x: total / (len(class_counts) * class_counts[x]))
    # 归一化
    df['sample_weight'] = df['sample_weight'] / df['sample_weight'].mean()

    return df


def main():
    args = get_args()

    # 1. 扫描
    df = scan_directory(args)
    if len(df) == 0:
        print("错误: 未找到任何数据。请检查：")
        print("1. --data_root 路径是否正确？")
        print(f"2. 目录下是否存在名为 '{args.phase_folder}' 的文件夹？")
        return

    print(f"-> 成功扫描到 {len(df)} 个样本")

    # 2. 处理 (划分+权重)
    df = process_data(df, args)

    # 3. 保存
    potential_cols = ['image_path', 'mask_path', 'flow_path', 'split', 'sample_weight1',
                      'cell_type', 'condition', 'timing']
    final_cols = [c for c in potential_cols if c in df.columns]

    df = df[final_cols]

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"-> CSV 已生成: {out_path}")
    # 打印前几行看看 mask 是否是 NaN
    print("   预览 (注意 mask_path 列):")
    print(df[['image_path', 'mask_path']].head())


if __name__ == "__main__":
    main()
    """

    python generate_dataset_csv.py --data_root "C:\\Users\\CellS\\Desktop\\PET\\Incucyte_20251106\\Incucyte" --output_csv "C:\\Users\\CellS\\Desktop\\PET\\Incucyte_20251106\\anchor.csv" --no_split


    python generate_dataset_csv.py --data_root "C:\\Users\\CellS\\Desktop\\PET\\Incucyte_20251106\\Incucyte" --output_csv "C:\\Users\\CellS\\Desktop\\PET\\Incucyte_20251106\\fine-tune.csv"

    """