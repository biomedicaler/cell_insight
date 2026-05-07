import os
import re
from datetime import datetime
from collections import defaultdict

def rename_time_lapse_tifs(folder_path):
    pattern = re.compile(r'^[^_]+_([A-Za-z]\d+)_(\d+)_(\d{4}y\d{2}m\d{2}d_\d{2}h\d{2}m)\.tiff?$')

    grouped_files = defaultdict(list)

    print(f"正在扫描目录: {folder_path} ...\n")

    # 1. 遍历文件，提取信息并分组
    for filename in os.listdir(folder_path):
        match = pattern.match(filename)
        if match:
            well = match.group(1)
            fov = match.group(2)
            time_str = match.group(3)

            # 【已修复】使用 %d 代表天，%m 代表月，%M 代表分钟
            try:
                file_time = datetime.strptime(time_str, '%Yy%mm%dd_%Hh%Mm')
                grouped_files[(well, fov)].append((file_time, filename))
            except ValueError as e:
                print(f"⚠️ 警告: 无法解析 {filename} 的时间戳 ({time_str})，跳过该文件。报错: {e}")

    if not grouped_files:
        print("没有找到符合原命名规则的 .tif 文件，请检查文件夹路径或文件名格式。")
        return

    # 2. 针对每一个 (Well, FOV) 组进行排序并重命名
    rename_count = 0
    for (well, fov), files_list in grouped_files.items():
        # 按时间升序排序
        files_list.sort(key=lambda x: x[0])

        # 按时间先后生成 T001, T002... 独立计数
        for index, (file_time, original_filename) in enumerate(files_list, start=1):
            time_seq = f"T{index:03d}"
            # 生成新的文件名，C2 固定
            new_filename = f"{well}-{fov}-C2_{time_seq}.tif"

            original_path = os.path.join(folder_path, original_filename)
            new_path = os.path.join(folder_path, new_filename)

            # 安全检查：防止同名文件覆盖
            if os.path.exists(new_path) and original_path != new_path:
                print(f"⏭️ 跳过: {new_filename} 已存在！")
                continue

            # 执行重命名
            os.rename(original_path, new_path)
            print(f"✅ 成功: {original_filename} -> {new_filename}")
            rename_count += 1

    print(f"\n🎉 处理完成！共成功重命名 {rename_count} 个文件。")

if __name__ == "__main__":
    # 请在这里替换为你实际的文件夹路径
    TARGET_FOLDER = '/mnt/disk2/szbl_dataset/dataset/MDA-MB-231-A549/clean_C2'
    
    rename_time_lapse_tifs(TARGET_FOLDER)
