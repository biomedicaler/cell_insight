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
        description="CSV 数据筛选工具：按孔位置/视野/序列进行灵活抽样，并重新划分 train/val/test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:

  # 基础用法：读取 CSV，按 image_path 列筛选，使用 JSON 筛选规则
  python select_data_sample.py \\
    --input_csv /home/wsy_cellspace/data/20260430/skov3.csv \\
    --output_csv /home/wsy_cellspace/data/20260430/selected/skov3.csv \\
    --column image_path \\
    --filter_config '{
        "well": {"candidates": ["D1","D2","D3","D4","D5","D6"], "mode": "sample", "n": 3},
        "field": {"candidates": ["1","2","3","4","5"], "mode": "all"},
        "sequence": {"range": [0, 100], "mode": "sample", "n": 50}
    }'

  # 使用 JSON 文件作为筛选规则
  python select_data_sample.py \\
    --input_csv input.csv \\
    --output_csv output.csv \\
    --column image_path \\
    --filter_config filter_rules.json

  # well/field 全选，只筛序列 (不写的维度自动全选)
  python select_data_sample.py \
    --input_csv input.csv \
    --output_csv output.csv \
    --column image_path \
    --filter_config '{"sequence": {"range": [0, 50], "mode": "all"}}'

  # well 全部候选中抽样3个，field 全选 (candidates="all" 表示用数据中全部值)
  python select_data_sample.py \
    --input_csv '/home/wsy_cellspace/data/20260430/mEC-25.csv' \
    --output_csv '/home/wsy_cellspace/data/20260430/selected/mEC-25.csv' \
    --column image_path \
    --filter_config '{
        "well": {"candidates": "all", "mode": "all"},
        "field": {"candidates": "all", "mode": "all"},
        "sequence": {
            "cell_type_col": "cell_type",
            "by_cell_type": {
                "K410": {"range": [1, 6], "mode": "all"},
                "HFF": {"range": [1, 20], "mode": "all"}
            },
            "default": {"range": [1, 97], "mode": "all"}
        }
    }'

  # sequence 按 cell_type 分规则 (多类分别指定 range 等)；未出现的类型可用 default 或顶层 range 回退
  python select_data_sample.py \\
    --input_csv in.csv --output_csv out.csv --column image_path \\
    --filter_config '{
        "sequence": {
            "cell_type_col": "cell_type",
            "by_cell_type": {
                "cell1": {"range": [1, 9], "mode": "all"},
                "cell2": {"range": [1, 15], "mode": "all"}
            },
            "default": {"range": [1, 20], "mode": "all"}
        }
    }'

筛选规则 (filter_config) 格式:
  JSON 对象，支持三个维度: well, field, sequence
  不写的维度自动全选。每个维度的配置:
    candidates : 候选值列表 (如 ["D1","D2","D3"]) 或 "all" 表示数据中全部值，不写也等同 "all"
    range      : [start, end] 范围 (仅 sequence 支持，与 candidates 二选一)
    mode       : "all" 全选候选值 / "sample" 从候选值中抽样
    n          : 抽样数量 (仅 mode="sample" 时需要)
  sequence 还可选按细胞类型拆分 (可与顶层 range/candidates 共存作回退):
    cell_type_col : 列名，默认 "cell_type"
    by_cell_type  : 对象，键为 cell_type 取值 (建议与 CSV 中 str 形式一致)，值为子规则 { range 或 candidates, mode, n }
    default       : 可选，未命中 by_cell_type 时使用的子规则；不写则再用顶层 range/candidates/mode/n

文件名格式 (自动解析):
  D6-3-C2_T289.tif
  ├─ D6   : 孔位置 (well), 行 A-H + 列 1-12
  ├─ 3    : 视野 (field), 1-5
  ├─ C2   : 模态 (modality)
  └─ T289 : 序列 (sequence), T000-T999
        """
    )

    parser.add_argument("--input_csv", type=str, required=True,
                        help="输入 CSV 文件路径")
    parser.add_argument("--output_csv", type=str, required=True,
                        help="输出 CSV 文件路径")
    parser.add_argument("--column", type=str, required=True,
                        help="用于筛选的列名 (该列存储文件绝对路径)")
    parser.add_argument("--filter_config", type=str, required=True,
                        help="筛选规则 (JSON 字符串或 JSON 文件路径)")
    parser.add_argument("--split_ratio", type=str, default="0.8,0.1,0.1",
                        help="Train,Val,Test 重新划分比例 (默认: 0.8,0.1,0.1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子 (默认: 42)")
    parser.add_argument("--no_resplit", action="store_true",
                        help="不重新划分 split，保留原始 split 列")
    parser.add_argument("--filename_pattern", type=str,
                        default=r'^([A-H]\d{1,2})-(\d+)-(\w+)_T(\d+)$',
                        help="文件名解析正则 (默认匹配 D6-3-C2_T289 格式)")
    parser.add_argument("--stratify_col", type=str, default="cell_type",
                        help="分层抽样的列名 (默认: cell_type)")
    parser.add_argument("--dry_run", action="store_true",
                        help="仅预览筛选结果统计，不写入文件")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# 文件名解析
# ---------------------------------------------------------------------------

def parse_filename(filepath, pattern):
    """从文件路径中提取 well, field, modality, sequence 信息"""
    filename = Path(str(filepath)).stem
    match = re.match(pattern, filename)
    if match:
        return {
            'well': match.group(1).upper(),
            'field': match.group(2),
            'modality': match.group(3),
            'sequence': int(match.group(4)),
        }
    return None


def parse_all_filenames(df, column, pattern):
    """解析整列文件路径，返回新增的解析列"""
    parsed = df[column].apply(lambda x: parse_filename(x, pattern))
    success_mask = parsed.notna()
    n_success = success_mask.sum()
    n_total = len(df)
    print(f"   文件名解析: {n_success}/{n_total} 成功")

    if n_success == 0:
        print("   错误: 无法解析任何文件名，请检查 --filename_pattern")
        return df, success_mask

    parsed_df = pd.DataFrame(parsed[success_mask].tolist(), index=df[success_mask].index)
    for col in ['well', 'field', 'modality', 'sequence']:
        df.loc[success_mask, f'__{col}'] = parsed_df[col]

    if n_success < n_total:
        failed = df[~success_mask][column].head(5).tolist()
        print(f"   警告: {n_total - n_success} 行解析失败，示例:")
        for f in failed:
            print(f"     {Path(f).name}")

    return df, success_mask


# ---------------------------------------------------------------------------
# 筛选规则加载与应用
# ---------------------------------------------------------------------------

def load_filter_config(config_arg):
    """加载筛选规则，支持 JSON 字符串或 JSON 文件路径"""
    if os.path.isfile(config_arg):
        with open(config_arg, 'r') as f:
            return json.load(f)
    return json.loads(config_arg)


def resolve_candidates(rule, available_values, dimension_name):
    """根据规则解析出候选值列表

    candidates 支持三种写法:
      - 列表: ["D1","D2","D3"]  → 仅从这些值中选
      - "all" 或不写           → 使用数据中所有值
    sequence 额外支持 range: [start, end]
    """
    if 'range' in rule and dimension_name == 'sequence':
        start, end = rule['range']
        all_in_range = [v for v in available_values if start <= v <= end]
        print(f"     序列范围 [{start}, {end}]: {len(all_in_range)} 个值可用")
        return sorted(all_in_range)

    candidates_raw = rule.get('candidates', 'all')

    if candidates_raw == 'all' or candidates_raw is None:
        print(f"     候选 {dimension_name}: 全部 ({len(available_values)} 个)")
        return sorted(available_values)

    candidates = candidates_raw
    if dimension_name == 'sequence':
        candidates = [int(c) for c in candidates]
    else:
        candidates = [str(c).upper() if dimension_name == 'well' else str(c)
                      for c in candidates]
    present = [c for c in candidates if c in available_values]
    missing = [c for c in candidates if c not in available_values]
    if missing:
        print(f"     警告: 以下 {dimension_name} 在数据中不存在: {missing}")
    print(f"     候选 {dimension_name}: {present}")
    return present


def apply_dimension_filter(candidates, rule, dimension_name, rng):
    """对候选值应用抽样或全选"""
    mode = rule.get('mode', 'all')

    if mode == 'all':
        print(f"     -> 全选 {len(candidates)} 个 {dimension_name}")
        return candidates

    if mode == 'sample':
        n = rule.get('n', len(candidates))
        n = min(n, len(candidates))
        selected = sorted(rng.choice(candidates, size=n, replace=False).tolist())
        print(f"     -> 抽样 {n}/{len(candidates)} 个 {dimension_name}: {selected}")
        return selected

    raise ValueError(f"未知 mode: '{mode}'，支持 'all' 或 'sample'")


_SEQUENCE_RULE_META_KEYS = frozenset({'by_cell_type', 'cell_type_col', 'default'})


def _sequence_base_rule(rule):
    """顶层 sequence 规则 (排除 by_cell_type / default 等元字段)，用于全局回退。"""
    return {k: v for k, v in rule.items() if k not in _SEQUENCE_RULE_META_KEYS}


def _pick_sequence_sub_rule(rule, lookup_key_str):
    """为某个 cell_type 字符串选取子规则: by_cell_type[键] -> default -> 顶层 range/candidates。"""
    by_ct = rule.get('by_cell_type') or {}
    if lookup_key_str in by_ct:
        return by_ct[lookup_key_str]
    if 'default' in rule and rule['default'] is not None:
        return rule['default']
    base = _sequence_base_rule(rule)
    return base if base else None


def apply_sequence_filter_by_cell_type(df, col_name, rule, valid_mask, rng):
    """按 cell_type 列分组，每组使用各自的 sequence 子规则；无规则则该行不通过。"""
    cell_col = rule.get('cell_type_col', 'cell_type')
    dim_mask = pd.Series(False, index=df.index)
    subset_idx = df.index[valid_mask & df[cell_col].notna()]
    if len(subset_idx) == 0:
        print(f"   警告: 列 {cell_col!r} 无有效值，按 cell_type 的 sequence 筛选结果为空")
        return dim_mask

    sub_df = df.loc[subset_idx]
    for ct_key, group in sub_df.groupby(cell_col, sort=False):
        if pd.isna(ct_key):
            continue
        lookup = str(ct_key).strip()
        sub_rule = _pick_sequence_sub_rule(rule, lookup)
        if sub_rule is None:
            print(f"     警告: cell_type={lookup!r} 无可用 sequence 子规则，对应行已排除")
            continue

        available = set(group[col_name].astype(int).unique())
        print(f"   [sequence | cell_type={lookup!r}] 数据中 {len(available)} 个不同序列值")
        candidates = resolve_candidates(sub_rule, available, 'sequence')
        if not candidates:
            print(f"     警告: cell_type={lookup!r} 无有效 sequence 候选，该组已排除")
            continue
        selected = apply_dimension_filter(candidates, sub_rule, 'sequence', rng)
        selected_set = set(int(s) for s in selected)
        seq_series = group[col_name]
        for idx in group.index:
            v = seq_series.loc[idx]
            if pd.notna(v) and int(v) in selected_set:
                dim_mask.loc[idx] = True
    return dim_mask


def apply_filters(df, filter_config, seed=42):
    """应用所有维度的筛选规则，返回筛选后的 mask"""
    rng = np.random.default_rng(seed)
    mask = pd.Series(True, index=df.index)

    dimension_map = {
        'well': '__well',
        'field': '__field',
        'sequence': '__sequence',
    }

    for dim_name, col_name in dimension_map.items():
        if dim_name not in filter_config:
            continue

        if col_name not in df.columns:
            print(f"   警告: 缺少解析列 {col_name}，跳过 {dim_name} 筛选")
            continue

        rule = filter_config[dim_name]
        valid_mask = df[col_name].notna()

        if dim_name == 'sequence':
            by_ct = rule.get('by_cell_type')
            use_per_type = isinstance(by_ct, dict) and len(by_ct) > 0
            if use_per_type:
                cell_col = rule.get('cell_type_col', 'cell_type')
                if cell_col not in df.columns:
                    print(
                        f"   警告: 无列 {cell_col!r}，无法按 cell_type 筛选 sequence；改用顶层规则"
                    )
                    use_per_type = False
            if use_per_type:
                print(f"   [{dim_name}] 按列 {cell_col!r} 分组的 sequence 筛选")
                dim_mask = apply_sequence_filter_by_cell_type(
                    df, col_name, rule, valid_mask, rng
                )
                mask &= dim_mask
                continue

            available = set(df.loc[valid_mask, col_name].astype(int).unique())
        else:
            available = set(df.loc[valid_mask, col_name].astype(str).unique())

        print(f"   [{dim_name}] 数据中共 {len(available)} 个不同值")

        candidates = resolve_candidates(rule, available, dim_name)
        if not candidates:
            print(f"   警告: {dim_name} 无有效候选值，该维度不筛选")
            continue

        selected = apply_dimension_filter(candidates, rule, dim_name, rng)

        if dim_name == 'sequence':
            selected_set = set(int(s) for s in selected)
            dim_mask = df[col_name].apply(
                lambda x: int(x) in selected_set if pd.notna(x) else False
            )
        else:
            selected_set = set(str(s) for s in selected)
            dim_mask = df[col_name].apply(
                lambda x: str(x) in selected_set if pd.notna(x) else False
            )
        mask &= dim_mask

    return mask


# ---------------------------------------------------------------------------
# 重新划分 split
# ---------------------------------------------------------------------------

def resplit(df, split_ratio, seed, stratify_col=None):
    """重新随机划分 train/val/test"""
    ratios = [float(x) for x in split_ratio.split(",")]
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        print(f"   警告: 比例 {ratios} 不合法，使用默认 0.8:0.1:0.1")
        ratios = [0.8, 0.1, 0.1]
    train_r, val_r, test_r = ratios

    stratify = None
    if stratify_col and stratify_col in df.columns:
        counts = df[stratify_col].value_counts()
        min_count = counts.min()
        if min_count >= 3:
            stratify = df[stratify_col].astype(str)
        else:
            print(f"   警告: {stratify_col} 中最少类别仅 {min_count} 样本，放弃分层抽样")

    try:
        train_df, rest = train_test_split(
            df, train_size=train_r, stratify=stratify, random_state=seed
        )
        val_rel = val_r / (val_r + test_r)
        rest_strat = rest[stratify_col].astype(str) if stratify is not None else None

        if rest_strat is not None:
            rest_counts = rest_strat.value_counts()
            if rest_counts.min() < 2:
                rest_strat = None

        val_df, test_df = train_test_split(
            rest, train_size=val_rel, stratify=rest_strat, random_state=seed
        )
        print(f"   分层划分成功" if stratify is not None else "   随机划分成功")
    except ValueError as e:
        print(f"   分层划分失败 ({e})，退回随机划分")
        train_df, rest = train_test_split(df, train_size=train_r, random_state=seed)
        val_rel = val_r / (val_r + test_r)
        val_df, test_df = train_test_split(rest, train_size=val_rel, random_state=seed)

    df.loc[train_df.index, 'split'] = 'train'
    df.loc[val_df.index, 'split'] = 'val'
    df.loc[test_df.index, 'split'] = 'test'
    return df


# ---------------------------------------------------------------------------
# 统计打印
# ---------------------------------------------------------------------------

def print_summary(df, title=""):
    """打印数据集统计摘要"""
    if title:
        print(f"\n{'=' * 60}")
        print(f"  {title}")
        print(f"{'=' * 60}")

    print(f"  总样本数: {len(df)}")

    for dim, col in [('well', '__well'), ('field', '__field'), ('sequence', '__sequence')]:
        if col in df.columns:
            unique = df[col].dropna().unique()
            print(f"  {dim}: {len(unique)} 个 — {sorted(unique)[:20]}"
                  + (f" ... (共 {len(unique)} 个)" if len(unique) > 20 else ""))

    if 'split' in df.columns and not df['split'].isnull().all():
        print(f"  split 分布: {df['split'].value_counts().to_dict()}")

    if 'cell_type' in df.columns:
        print(f"  cell_type 分布: {df['cell_type'].value_counts().to_dict()}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    args = get_args()

    print("=" * 60)
    print("  CSV 数据筛选工具")
    print("=" * 60)
    print(f"  输入: {args.input_csv}")
    print(f"  列名: {args.column}")
    print(f"  种子: {args.seed}")

    df = pd.read_csv(args.input_csv)
    print(f"\n-> 读取 CSV: {len(df)} 行, {len(df.columns)} 列")

    if args.column not in df.columns:
        print(f"   错误: 列 '{args.column}' 不存在，可用列: {list(df.columns)}")
        return

    print(f"\n-> 解析文件名...")
    df, parse_mask = parse_all_filenames(df, args.column, args.filename_pattern)
    if parse_mask.sum() == 0:
        return

    print_summary(df, "筛选前统计")

    print(f"\n-> 加载筛选规则...")
    filter_config = load_filter_config(args.filter_config)
    for dim in ['well', 'field', 'sequence']:
        if dim in filter_config:
            print(f"   {dim}: {json.dumps(filter_config[dim], ensure_ascii=False)}")

    print(f"\n-> 执行筛选...")
    keep_mask = apply_filters(df, filter_config, seed=args.seed)
    df_filtered = df[keep_mask].copy()
    print(f"   筛选结果: {keep_mask.sum()}/{len(df)} 行保留")

    if len(df_filtered) == 0:
        print("   错误: 筛选后无数据，请调整筛选规则")
        return

    if not args.no_resplit and 'split' in df_filtered.columns:
        print(f"\n-> 重新划分 split (比例 {args.split_ratio})...")
        df_filtered = resplit(df_filtered, args.split_ratio, args.seed, args.stratify_col)

    internal_cols = [c for c in df_filtered.columns if c.startswith('__')]
    df_filtered.drop(columns=internal_cols, inplace=True)

    print_summary(df_filtered, "筛选后统计")

    if args.dry_run:
        print("\n-> [Dry Run] 仅预览，未写入文件")
    else:
        Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
        df_filtered.to_csv(args.output_csv, index=False, na_rep='')
        print(f"\n-> 已保存: {args.output_csv}")


if __name__ == "__main__":
    main()
