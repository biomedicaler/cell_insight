import os
import tifffile
import numpy as np
import cv2
from pathlib import Path

# --- 配置部分 ---
input_path = '/mnt/disk2/szbl_dataset/dataset/HT1080_10x/C2'
output_path = '/mnt/disk2/szbl_dataset/dataset/HT1080_10x/clean_C2'

RB_RADIUS = 60
denoise_kernel_size = 5
NOISE_CUTOFF_PERCENTILE = 3
USE_CLAHE = False


def fast_remove_background_clean(img, radius=60, downsample_factor=4):
    h, w = img.shape[:2]
    img_float = img.astype(np.float32)
    new_w, new_h = int(w / downsample_factor), int(h / downsample_factor)
    img_small = cv2.resize(img_float, (new_w, new_h), interpolation=cv2.INTER_AREA)
    img_small = cv2.GaussianBlur(img_small, (3, 3), 0)
    kernel_size = int((radius * 2) / downsample_factor)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background_small = cv2.morphologyEx(img_small, cv2.MORPH_OPEN, kernel)
    background_full = cv2.resize(
        background_small, (w, h), interpolation=cv2.INTER_LINEAR
    )
    img_corrected = np.clip(img_float - background_full, 0, None)
    denoise_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (denoise_kernel_size, denoise_kernel_size)
    )
    img_corrected = cv2.morphologyEx(img_corrected, cv2.MORPH_OPEN, denoise_kernel)

    return img_corrected


def normalize_image_clean(img, p_min=3):
    img_min, img_max = np.percentile(img, (p_min, 99.9))
    if img_max == img_min:
        return np.zeros_like(img)
    img_norm = np.clip((img - img_min) / (img_max - img_min), 0, 1)
    if USE_CLAHE:
        img_uint8 = (img_norm * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_norm = clahe.apply(img_uint8) / 255.0
    return img_norm*65535


def batch_process_fast(in_dir, out_dir, radius):
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(
        [f for f in os.listdir(in_dir) if f.lower().endswith((".tif", ".tiff"))]
    )
    print(f"开始极速去噪处理，共 {len(files)} 张图...")
    for filename in files:
        img = tifffile.imread(os.path.join(in_dir, filename))
        img_corrected = fast_remove_background_clean(
            img, radius=radius, downsample_factor=4
        )
        img_final = normalize_image_clean(img_corrected, p_min=NOISE_CUTOFF_PERCENTILE)
        save_name = os.path.join(out_dir, filename)
        tifffile.imwrite(save_name, img_final.astype(np.uint16))

    print(f"处理完成！保存在: {out_dir}")

if __name__ == "__main__":
    batch_process_fast(input_path, output_path, RB_RADIUS)


