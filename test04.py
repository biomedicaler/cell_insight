import pandas as pd
import cv2
import numpy as np
import os
from tqdm import tqdm

def calculate_stats_full(csv_path, mask_col='mask2_path', 
                         cell_type_col='cell_type', 
                         target_type='mEC-25'):
    """
    读取 CSV -> 筛选 -> 计算 Global Log1p Max 和 Robust Background
    """
    # 1. 基础检查
    if not os.path.exists(csv_path):
        print(f"❌ 错误：找不到 CSV 文件: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    if mask_col not in df.columns or cell_type_col not in df.columns:
        print(f"❌ 错误：列名不匹配。")
        return

    # 2. 筛选
    print(f"🔍 正在筛选 cell_type == '{target_type}' ...")
    df = df[df[cell_type_col] == target_type].copy()
    filtered_count = len(df)
    
    if filtered_count == 0:
        print(f"❌ 警告：没有找到 '{target_type}' 的数据！")
        return

    print(f"✅ 筛选完成，剩余 {filtered_count} 张图片。")
    print(f"🚀 开始全量扫描...")
    
    # ==========================================
    # 📊 统计容器
    # ==========================================
    global_max_log = 0.0
    
    # 列表用于存储单张图的统计量
    img_max_logs = []       # 每张图的最大值
    img_median_logs = []    # 每张图的中位数 (代表背景)
    img_floor_logs = []     # 每张图的5%分位数 (代表底噪)

    # 3. 遍历扫描
    for idx, row in tqdm(df.iterrows(), total=len(df), 
                         desc="Processing", mininterval=0.5, ncols=100):
        img_path = row[mask_col]
        
        # 读取 (保持原始位深 uint16/uint8)
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        
        if img is None:
            continue
            
        # 转 Log1p
        img_float = img.astype(np.float32)
        log_img = np.log1p(img_float)
        
        # --------------------------------------
        # ⚡ 核心计算
        # --------------------------------------
        # A. Max (信号峰值)
        current_max = np.max(log_img)
        if current_max > global_max_log:
            global_max_log = current_max
        img_max_logs.append(current_max)
        
        # B. Background (背景主要分布)
        # 对于稀疏荧光图，中位数(50%)几乎肯定落在背景上
        current_median = np.median(log_img)
        img_median_logs.append(current_median)
        
        # C. Noise Floor (底噪)
        # 5% 分位数，代表最暗的那些区域
        current_floor = np.percentile(log_img, 5)
        img_floor_logs.append(current_floor)

    if not img_max_logs:
        print("❌ 未处理任何有效图片。")
        return

    # ==========================================
    # 🧮 汇总计算
    # ==========================================
    # 1. 信号标尺 (用于归一化)
    robust_max = np.percentile(img_max_logs, 99.5)
    
    # 2. 背景统计 (用于监控数据质量)
    # 取所有图片背景值的中位数，代表“典型的背景强度”
    global_bg_median = np.median(img_median_logs) 
    global_bg_std = np.std(img_median_logs)
    
    # 取所有图片底噪的中位数
    global_floor_median = np.median(img_floor_logs)

    # 还原回线性值 (Raw Intensity) 方便直观理解
    linear_robust_max = np.expm1(robust_max)
    linear_bg = np.expm1(global_bg_median)
    linear_floor = np.expm1(global_floor_median)

    print("\n" + "="*60)
    print(f"🎯 统计报告 | 细胞类型: {target_type} | 图片数: {len(img_max_logs)}")
    print("="*60)
    
    print(f"\n🟢 【信号标尺 (Max)】 -> 用于 Loss 归一化")
    print(f"   🔹 鲁棒最大值 (Robust Max): {robust_max:.4f}  <-- 🔥 填这个！")
    print(f"      (对应原始强度: {linear_robust_max:.1f})")
    print(f"   🔸 绝对最大值 (Global Max): {global_max_log:.4f}")

    print(f"\n🟡 【背景分析 (Background)】 -> 用于检查数据稳定性")
    print(f"   🔹 典型背景值 (Median):     {global_bg_median:.4f} ± {global_bg_std:.4f}")
    print(f"      (对应原始强度: {linear_bg:.1f})")
    print(f"   🔸 典型底噪值 (5% Pctl):    {global_floor_median:.4f}")
    print(f"      (对应原始强度: {linear_floor:.1f})")
    
    # 简单的稳定性诊断
    if global_bg_std > 1.0:
        print(f"\n⚠️ 警告：背景值波动较大 (Std={global_bg_std:.2f})！")
        print("   说明不同批次的数据光照条件差异很大，模型可能很难学。")
    else:
        print(f"\n✅ 数据质量检查：背景波动较小 (Std={global_bg_std:.2f})，数据很稳。")
        
    print("="*60)

if __name__ == "__main__":
    # ================= 配置区域 =================
    MY_CSV_PATH = "/mnt/disk2/Dataset/csv_dataset/unet_0120.csv"
    MASK_COL = "mask2_path"
    TYPE_COL = "cell_type"
    TARGET_CELL = "mEC-25"
    # ===========================================
    
    calculate_stats_full(MY_CSV_PATH, MASK_COL, TYPE_COL, TARGET_CELL)