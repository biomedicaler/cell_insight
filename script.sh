# #!/bin/bash

# # 1. 定义一个包含所有 input 目录的数组
# # 注意：路径之间用空格隔开
# input_dirs=(
#     "/mnt/disk2/Dataset/livecell_dataset/train/masks"
#     "/mnt/disk2/Dataset/livecell_dataset/val/masks"
#     "/mnt/disk2/Dataset/livecell_dataset/test/masks"
#     "/mnt/disk2/Dataset/tissuenet_dataset/train/masks"
#     "/mnt/disk2/Dataset/tissuenet_dataset/val/masks"
#     "/mnt/disk2/Dataset/tissuenet_dataset/test/masks"
#     "/mnt/disk2/Dataset/cellpose_dataset/train/masks"
#     "/mnt/disk2/Dataset/cellpose_dataset/test/masks"
# )

# # 2. 开始循环遍历
# for input_path in "${input_dirs[@]}"
# do
#     output_path="${input_path/masks/flows_dP}"
#     python test_02.py \
#         --input_dir "$input_path" \
#         --output_dir "$output_path"

# done

# echo "所有任务处理完成！"

# python test_01.py --flows_dir /mnt/disk2/Dataset/livecell_dataset/train/flows_dP/masks \
#                       --masks_dir  /mnt/disk2/Dataset/livecell_dataset/train/masks \
#                       --output_dir /mnt/disk2/Dataset/livecell_dataset/train/flows
# python test_01.py --flows_dir /mnt/disk2/Dataset/livecell_dataset/val/flows_dP/masks \
#                         --masks_dir  /mnt/disk2/Dataset/livecell_dataset/val/masks \
#                         --output_dir /mnt/disk2/Dataset/livecell_dataset/val/flows
# python test_01.py --flows_dir /mnt/disk2/Dataset/livecell_dataset/test/flows_dP/masks \
#                       --masks_dir  /mnt/disk2/Dataset/livecell_dataset/test/masks \
#                       --output_dir /mnt/disk2/Dataset/livecell_dataset/test/flows
# python test_01.py --flows_dir /mnt/disk2/Dataset/tissuenet_dataset/train/flows_dP/masks \
#                       --masks_dir  /mnt/disk2/Dataset/tissuenet_dataset/train/masks \
#                       --output_dir /mnt/disk2/Dataset/tissuenet_dataset/train/flows
# python test_01.py --flows_dir /mnt/disk2/Dataset/tissuenet_dataset/val/flows_dP/masks \
#                     --masks_dir  /mnt/disk2/Dataset/tissuenet_dataset/val/masks \
#                     --output_dir /mnt/disk2/Dataset/tissuenet_dataset/val/flows
# python test_01.py --flows_dir /mnt/disk2/Dataset/tissuenet_dataset/test/flows_dP/masks \
#                     --masks_dir  /mnt/disk2/Dataset/tissuenet_dataset/test/masks \
#                     --output_dir /mnt/disk2/Dataset/tissuenet_dataset/test/flows
# python test_01.py --flows_dir /mnt/disk2/Dataset/cellpose_dataset/train/flows_dP/masks \
#                 --masks_dir  /mnt/disk2/Dataset/cellpose_dataset/train/masks \
#                 --output_dir /mnt/disk2/Dataset/cellpose_dataset/train/flows
# python test_01.py --flows_dir /mnt/disk2/Dataset/cellpose_dataset/test/flows_dP/masks \
#                     --masks_dir  /mnt/disk2/Dataset/cellpose_dataset/test/masks \
#                     --output_dir /mnt/disk2/Dataset/cellpose_dataset/test/flows



#!/bin/bash

# ================= 配置区域 =================
# 根目录
BASE_DIR="/mnt/disk2/Dataset"

# 数据集列表
DATASETS=("livecell_dataset" "tissuenet_dataset" "cellpose_dataset")

# 数据划分列表 (涵盖所有可能的情况)
SPLITS=("train" "val" "test")

# ================= 执行逻辑 =================
for dataset in "${DATASETS[@]}"
do
    for split in "${SPLITS[@]}"
    do
        # 1. 动态构建路径
        # 根据你的指令：flows在 flows_dP/masks 下
        FLOWS_DIR="${BASE_DIR}/${dataset}/${split}/flows_dP/masks"
        MASKS_DIR="${BASE_DIR}/${dataset}/${split}/masks"
        OUTPUT_DIR="${BASE_DIR}/${dataset}/${split}/flows"

        # 2. 关键检查：验证目录是否存在
        # 这一步非常重要，因为它会自动处理像 cellpose 没有 val 这种情况
        if [ -d "$FLOWS_DIR" ] && [ -d "$MASKS_DIR" ]; then
            
            echo "----------------------------------------"
            echo "正在处理: [Dataset: $dataset] -> [Split: $split]"
            
            # 确保输出目录存在
            mkdir -p "$OUTPUT_DIR"

            # 3. 执行 Python 命令
            python test_01.py \
                --flows_dir "$FLOWS_DIR" \
                --masks_dir "$MASKS_DIR" \
                --output_dir "$OUTPUT_DIR"
                
            echo "完成 -> 输出至: $OUTPUT_DIR"
            
        else
            # 如果目录不存在（比如 cellpose 的 val），静默跳过或提示
            # echo "跳过: $dataset/$split (目录不存在)"
            : 
        fi
    done
done

echo "----------------------------------------"
echo "所有数据集处理完毕！"