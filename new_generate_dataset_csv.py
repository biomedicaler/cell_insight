import os
import re
import json
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split


def get_args():
    parser = argparse.ArgumentParser(
        description="统一数据集索引生成工具 (灵活列定义 + 孔板坐标 cell_type)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 三列 (phase, mask, mask2)，通过孔板坐标确定 cell_type
  python new_generate_dataset_csv.py \
    --data_root "/mnt/disk2/Dataset/livecell_dataset/livecell_nuc/A172" \
    --output_csv "/home/wsy_cellspace/data/test_csv/A172.csv" \
    --column flows:flows_nuc \
    --column nuc_channel:nuc \
    --column mask:mask \
    --column image:image \
    --default_cell_type livecell_A549


python new_generate_dataset_csv.py \
    --data_root "/mnt/disk2/Dataset/livecell_dataset/livecell_nuc/SKOV3" \
    --output_csv "/home/wsy_cellspace/data/test_csv/skov3.csv" \
    --column image:image \
    --column mask:mask \
    --no_split \
    --default_cell_type livecell_SKOV3

列定义格式:  name:folder[:suffix]
  - name:   输出 CSV 中的列名前缀 (生成 name_path 列)
  - folder: 对应的文件夹名
  - suffix: 可选，文件名后缀 (用于文件名匹配)
  第一个 --column 为锚定列 (主扫描列)

# 第一、Phase 有 suffix, 若其他列有 suffix, 则用替换
  第二、Phase 无 suffix, 其他列有suffix, 其他列在 stem 后拼接 suffix
  第三、Phase 与目标列 stem 相同，不需要 suffix

 python new_generate_dataset_csv.py \
    --data_root "/mnt/disk2/szbl_dataset/dataset/gt" \
    --output_csv "/home/wsy_cellspace/data/gt.csv" \
    --column image:image \
    --column mask:mask \
    --no_split



  # 两列 (image, mask)，不划分，固定 cell_type
  python new_generate_dataset_csv.py \\
    --data_root /mnt/disk2/labeled_dataset/temp_data/A172 \\
    --output_csv A172.csv \\
    --column image:image \\
    --column mask:mask \\
    --default_cell_type A172 \\
    --no_split

  # 单列，仅收集图像路径
  python new_generate_dataset_csv.py \\
    --data_root /path/to/data \\
    --output_csv images_only.csv \\
    --column phase:Ph \\
    --default_cell_type HeLa

  # 四列，替换模式
  python new_generate_dataset_csv.py \\
    --data_root /path/to/data \\
    --output_csv full.csv \\
    --column phase:Ph:_Ph \\
    --column mask:C1:_C1 \\
    --column mask2:C2:_C2 \\
    --column flow:flows:_flow \\
    --replace_mode


孔板坐标 cell_type:
  JSON 格式: {"cell_type名": ["坐标标识", ...]}
  标识支持三种格式:
    - 组合坐标: "C7"  匹配特定孔位 (C行7列)
    - 单行字母: "C"   匹配整行
    - 单列数字: "7"   匹配整列
  示例: '{"A172": ["C7","A7"], "HeLa": ["C","D"]}'
  也可传入 JSON 文件路径

  支持多种文件命名格式 (自动从文件名中定位孔板坐标):
    B10-1-Ph_T001.tif        -> B行 10列
    Phase_B10_xxxx.tif       -> B行 10列
    A172_Phase_B10_xxxx.tif  -> B行 10列 (不会误匹配 A172)
        """
    )

    parser.add_argument("--data_root", type=str, required=True, help="数据根目录")
    parser.add_argument("--output_csv", type=str, required=True, help="输出 CSV 路径")

    parser.add_argument("--column", action="append", required=True,
                        help="列定义，格式: name:folder[:suffix]。第一个为锚定列。"
                             "示例: --column phase:Ph:-Ph --column mask:C1:-C1")
    parser.add_argument("--replace_mode", action="store_true",
                        help="启用替换模式：将锚定列后缀直接替换为目标列后缀")

    parser.add_argument("--well_cell_type", type=str, default=None,
                        help='通过孔板坐标定义 cell_type (JSON 字符串或 JSON 文件路径)。'
                             '示例: \'{"A172": ["A","B"], "HeLa": ["C","D"]}\'')
    parser.add_argument("--well_regex", type=str,
                        default=r'(?:^|[_\-])([A-H])(\d{1,2})(?=[_\-.]|$)',
                        help="从文件名提取孔板坐标的正则 (默认自动匹配 A-H + 1-2位数字，"
                             "支持 B10-xxx / Phase_B10_xxx / A172_Phase_B10_xxx 等命名)")
    parser.add_argument("--default_cell_type", type=str, default="mixed",
                        help="默认 cell_type (无法从孔板坐标确定时使用)")

    parser.add_argument("--hierarchy_cols", type=str, default=None,
                        help="目录层级列名映射，逗号分隔 (如: 'condition,timing')")

    parser.add_argument("--no_split", action="store_true", help="不进行 train/val/test 划分")
    parser.add_argument("--split_ratio", type=str, default="0.8,0.1,0.1",
                        help="Train,Val,Test 比例 (默认: 0.8,0.1,0.1)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--calc_weights", action="store_true", help="计算类内平衡权重")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# 列定义解析
# ---------------------------------------------------------------------------

def parse_column_defs(column_args):
    """解析 --column 参数列表，返回 [{name, folder, suffix}, ...]"""
    columns = []
    seen_names = set()
    for col_str in column_args:
        parts = col_str.split(':')
        if len(parts) < 2:
            raise ValueError(
                f"无效列定义: '{col_str}'，格式应为 name:folder[:suffix]\n"
                f"示例: --column phase:Ph:-Ph"
            )
        name = parts[0]
        if name in seen_names:
            raise ValueError(f"列名重复: '{name}'")
        seen_names.add(name)
        columns.append({
            'name': name,
            'folder': parts[1],
            'suffix': parts[2] if len(parts) >= 3 else None,
        })
    return columns


# ---------------------------------------------------------------------------
# 文件名工具
# ---------------------------------------------------------------------------

def get_stem(filename, suffix=None):
    """获取文件名 stem，可选去除尾部 suffix"""
    stem = Path(filename).stem
    if suffix and stem.endswith(suffix):
        stem = stem[:-len(suffix)]
    return stem


# ---------------------------------------------------------------------------
# 孔板坐标 -> cell_type
# ---------------------------------------------------------------------------

def parse_well_coordinate(filename, well_regex):
    """从文件名提取孔板坐标，返回 (row_letter, col_number_str) 或 (None, None)
    使用 re.search 在文件名任意位置查找匹配，支持多种命名格式：
      B10-1-Ph_T001  /  Phase_B10_xxxx  /  A172_Phase_B10_xxxx
    """
    match = re.search(well_regex, Path(filename).stem)
    if match:
        return match.group(1), match.group(2)
    return None, None


def get_cell_type_from_well(filename, well_map, well_regex):
    """根据孔板坐标和映射 dict 确定 cell_type，未匹配返回 None
    支持三种 identifier 格式:
      - 组合坐标: "C7" -> 同时匹配行+列
      - 单行字母: "C"  -> 匹配整行
      - 单列数字: "7"  -> 匹配整列
    """
    row, col = parse_well_coordinate(filename, well_regex)
    if row is None:
        return None
    well_coord = (row + col).upper()
    for cell_type, identifiers in well_map.items():
        for ident in identifiers:
            s = str(ident).strip().upper()
            if s == well_coord or s == row.upper() or s == col:
                return cell_type
    return None


def load_well_map(well_cell_type_arg):
    """加载孔板映射，支持 JSON 字符串或 JSON 文件路径"""
    if os.path.isfile(well_cell_type_arg):
        with open(well_cell_type_arg, 'r') as f:
            return json.load(f)
    return json.loads(well_cell_type_arg)


# ---------------------------------------------------------------------------
# 目录层级信息提取
# ---------------------------------------------------------------------------

def extract_hierarchy_from_path(anchor_dir, root, hierarchy_cols=None, exclude_split_dir=False):
    """
    从 anchor_dir 相对于 root 的路径中提取层级信息。
    返回 dict，key 为列名，value 为路径部分。
    """
    try:
        split_names = {'train', 'val', 'test', 'training', 'validation', 'valid', 'testing'}
        relative_path = anchor_dir.relative_to(root)
        path_parts = list(relative_path.parts)

        # 移除末尾的 folder 名（锚定列文件夹本身）
        if path_parts and path_parts[-1] == anchor_dir.name:
            path_parts = path_parts[:-1]

        if exclude_split_dir:
            path_parts = [p for p in path_parts if p.lower() not in split_names]

        if not path_parts:
            return {}

        if hierarchy_cols:
            col_names = [c.strip() for c in hierarchy_cols.split(',')]
            result = {}
            for i, part in enumerate(path_parts):
                key = col_names[i] if i < len(col_names) else f"level_{i}"
                if key in result:
                    key = f"{key}_{i}"
                result[key] = part
            return result
        else:
            return {f"level_{i}": part for i, part in enumerate(path_parts)}
    except Exception as e:
        print(f"   警告: 提取层级信息失败 ({anchor_dir}): {e}")
        return {}


# ---------------------------------------------------------------------------
# 灵活文件匹配
# ---------------------------------------------------------------------------

SCAN_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy", ".bmp"}


def match_files_flexible(anchor_dir, column_dirs, metadata, columns, anchor_col,
                         exts, replace_mode, well_map, well_regex):
    """
    以锚定列文件为基准，匹配所有其他列的对应文件。
    所有列统一搜索相同的扩展名集合。
    """
    samples = []

    anchor_files = []
    for ext in exts:
        anchor_files.extend(anchor_dir.glob(f"*{ext}"))

    for a_path in sorted(anchor_files):
        anchor_stem = a_path.stem
        entry = metadata.copy()
        entry[f"{anchor_col['name']}_path"] = str(a_path.resolve())

        # 孔板坐标 -> cell_type
        if well_map:
            ct = get_cell_type_from_well(a_path.name, well_map, well_regex)
            if ct:
                entry["cell_type"] = ct

        # 匹配其余各列
        for col in columns:
            if col['name'] == anchor_col['name']:
                continue

            col_key = f"{col['name']}_path"
            entry[col_key] = np.nan

            col_dir = column_dirs.get(col['name'])
            if not (col_dir and col_dir.exists()):
                continue

            target_stem = _build_target_stem(
                anchor_stem, a_path.name, anchor_col['suffix'], col['suffix'], replace_mode
            )

            for ext in exts:
                candidate = col_dir / f"{target_stem}{ext}"
                if candidate.exists():
                    entry[col_key] = str(candidate.resolve())
                    break

        samples.append(entry)
    return samples


def _build_target_stem(anchor_stem, anchor_filename, anchor_suffix, target_suffix, replace_mode):
    """根据锚定文件名和后缀规则，构建目标文件的 stem"""
    if replace_mode and anchor_suffix and target_suffix:
        if anchor_suffix in anchor_stem:
            return anchor_stem.replace(anchor_suffix, target_suffix)
        return get_stem(anchor_filename, anchor_suffix) + target_suffix

    if anchor_suffix and target_suffix and anchor_suffix in anchor_stem:
        return anchor_stem.replace(anchor_suffix, target_suffix)

    match_stem = get_stem(anchor_filename, anchor_suffix)
    return match_stem + (target_suffix if target_suffix else "")


# ---------------------------------------------------------------------------
# 统一扫描
# ---------------------------------------------------------------------------

def scan_unified(args, columns):
    root = Path(args.data_root)
    anchor_col = columns[0]

    print(f"-> [统一扫描] 锚定列: {anchor_col['name']} (文件夹: {anchor_col['folder']})")
    col_info = ', '.join(c['name'] + ':' + c['folder'] for c in columns)
    print(f"   所有列: {col_info}")
    print(f"   扫描根目录: {root}")

    # 加载孔板映射
    well_map = None
    if args.well_cell_type:
        try:
            well_map = load_well_map(args.well_cell_type)
            print(f"-> [孔板映射] cell_type 定义:")
            for ct, ids in well_map.items():
                print(f"     {ct}: {ids}")
        except (json.JSONDecodeError, FileNotFoundError) as e:
            print(f"   错误: well_cell_type 解析失败: {e}")
            return pd.DataFrame()

    split_map = {
        'train': 'train', 'training': 'train',
        'val': 'val', 'validation': 'val', 'valid': 'val',
        'test': 'test', 'testing': 'test',
    }

    all_samples = []
    anchor_dirs = sorted(p for p in root.rglob(anchor_col['folder']) if p.is_dir())

    if not anchor_dirs:
        print(f"   错误: 未找到任何 '{anchor_col['folder']}' 文件夹")
        return pd.DataFrame()

    print(f"   找到 {len(anchor_dirs)} 个 '{anchor_col['folder']}' 目录")

    # 检测预划分
    def find_split_in_path(path):
        try:
            for part in path.relative_to(root).parts:
                if part.lower() in split_map:
                    return split_map[part.lower()]
        except ValueError:
            pass
        return None

    has_predefined_split = any(find_split_in_path(d) for d in anchor_dirs)
    if has_predefined_split:
        print("-> 检测到 train/val/test 预划分，强制 no_split")
        args.no_split = True

    for anchor_dir in anchor_dirs:
        split_name = find_split_in_path(anchor_dir) if has_predefined_split else None
        if has_predefined_split and not split_name:
            continue

        hierarchy = extract_hierarchy_from_path(
            anchor_dir, root, args.hierarchy_cols,
            exclude_split_dir=has_predefined_split,
        )

        metadata = {
            "split": split_name or np.nan,
            "cell_type": args.default_cell_type,
        }
        metadata.update(hierarchy)

        parent_dir = anchor_dir.parent
        column_dirs = {
            c['name']: parent_dir / c['folder']
            for c in columns if c['name'] != anchor_col['name']
        }

        samples = match_files_flexible(
            anchor_dir, column_dirs, metadata, columns, anchor_col,
            SCAN_EXTS, args.replace_mode, well_map, args.well_regex,
        )

        if samples:
            label = f"{split_name} 集" if split_name else anchor_dir.parent.name
            print(f"   {label}: {len(samples)} 个样本")
        all_samples.extend(samples)

    print(f"   总计: {len(all_samples)} 个样本")
    return pd.DataFrame(all_samples)


# ---------------------------------------------------------------------------
# 数据处理 (划分 & 权重)
# ---------------------------------------------------------------------------

def process_data(df, args):
    if len(df) == 0:
        return df

    if 'split' not in df.columns:
        df['split'] = np.nan

    if df['split'].isnull().any() and not args.no_split:
        print("-> 执行自动划分...")
        if 'cell_type' in df.columns:
            print("   Cell Type 分布:", df['cell_type'].value_counts().to_dict())

        ratios = [float(x) for x in args.split_ratio.split(",")]
        if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
            ratios = [0.8, 0.1, 0.1]
        train_r, val_r, test_r = ratios

        try:
            stratify = df['cell_type'].astype(str) if 'cell_type' in df.columns else None
            train_df, rest = train_test_split(
                df, train_size=train_r, stratify=stratify, random_state=args.seed,
            )
            val_rel = val_r / (val_r + test_r)
            rest_strat = rest['cell_type'].astype(str) if 'cell_type' in rest.columns else None
            val_df, test_df = train_test_split(
                rest, train_size=val_rel, stratify=rest_strat, random_state=args.seed,
            )
            print("   [Info] 成功执行分层采样")
        except ValueError as e:
            print(f"   [Warn] 分层采样失败: {e}，退回随机采样")
            train_df, rest = train_test_split(df, train_size=train_r, random_state=args.seed)
            val_rel = val_r / (val_r + test_r)
            val_df, test_df = train_test_split(rest, train_size=val_rel, random_state=args.seed)

        df.loc[train_df.index, 'split'] = 'train'
        if len(val_df) > 0:
            df.loc[val_df.index, 'split'] = 'val'
        if len(test_df) > 0:
            df.loc[test_df.index, 'split'] = 'test'
    elif not df['split'].isnull().any():
        print("-> 检测到预定义 split，跳过自动划分")
        print("   Split 分布:", df['split'].value_counts().to_dict())
    else:
        print("-> no_split 模式，保留原始状态")

    if args.calc_weights and 'cell_type' in df.columns:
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


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    args = get_args()
    columns = parse_column_defs(args.column)

    print("=" * 60)
    print("列定义:")
    for i, col in enumerate(columns):
        role = "锚定" if i == 0 else "匹配"
        sfx = f", suffix='{col['suffix']}'" if col['suffix'] else ""
        print(f"  [{role}] {col['name']}_path <- 文件夹 '{col['folder']}'{sfx}")
    print("=" * 60)

    df = scan_unified(args, columns)

    if len(df) == 0:
        print("未找到数据，请检查路径和设置。")
        return

    df = process_data(df, args)

    if 'split' not in df.columns:
        df['split'] = np.nan

    # 整理列顺序: 路径列 -> 元信息列 -> 层级列 -> 其余
    path_cols = [f"{col['name']}_path" for col in columns]
    meta_cols = ['split', 'sample_weight', 'cell_type']
    level_cols = sorted(c for c in df.columns if c.startswith('level_'))
    ordered = path_cols + meta_cols + level_cols
    extra_cols = [c for c in df.columns if c not in set(ordered)]

    final_cols = []
    for col in ordered + extra_cols:
        if col in df.columns and col not in final_cols:
            final_cols.append(col)

    df = df[final_cols]

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False, na_rep='')

    print(f"\n-> 成功生成: {args.output_csv}")
    print(f"   列: {list(df.columns)}")
    print(f"   样本数: {len(df)}")
    if 'cell_type' in df.columns:
        print(f"   Cell Type: {df['cell_type'].value_counts().to_dict()}")
    if 'split' in df.columns and not df['split'].isnull().all():
        print(f"   Split: {df['split'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
