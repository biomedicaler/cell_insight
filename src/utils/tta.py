import numpy as np
import cv2
from tqdm import tqdm
from src.utils import net_utils


def run_net_advanced_tta(
    model,
    inputs,
    scales=[0.75, 1.0, 1.5],
    use_flip=True,
    use_rotate=True,
    batch_size=1,
    tile_overlap=0.1,
    bsize=256
):
    transforms_list = [(0, False)]
    if use_flip:
        transforms_list.append((0, True))
    if use_rotate:
        for k in [1, 2, 3]:
            transforms_list.append((k, False))
            if use_flip:
                transforms_list.append((k, True))

    Lz, nchan, Ly_origin, Lx_origin = inputs.shape
    total_iters = len(scales) * len(transforms_list)

    y_accum = None
    count_accum = 0
    pbar = tqdm(total=total_iters, desc="Running Advanced TTA", leave=False)

    for s in scales:
        if s != 1.0:
            Ly_s, Lx_s = int(Ly_origin * s), int(Lx_origin * s)
            imgs_scaled = np.empty((Lz, nchan, Ly_s, Lx_s), dtype=inputs.dtype)
            for z in range(Lz):
                img_z = inputs[z].transpose(1, 2, 0)
                img_s = cv2.resize(img_z, (Lx_s, Ly_s), interpolation=cv2.INTER_LINEAR)
                if img_s.ndim == 2:
                    img_s = img_s[:, :, np.newaxis]
                imgs_scaled[z] = img_s.transpose(2, 0, 1)
        else:
            imgs_scaled = inputs
            Ly_s, Lx_s = Ly_origin, Lx_origin

        for (k_rot, do_flip) in transforms_list:
            if do_flip and k_rot == 0:
                imgs_aug = imgs_scaled[..., ::-1]
            elif k_rot > 0:
                imgs_aug = np.rot90(imgs_scaled, k=k_rot, axes=(-2, -1))
                if do_flip:
                    imgs_aug = imgs_aug[..., ::-1]
            else:
                imgs_aug = imgs_scaled

            y_pred = net_utils.run_net_tiled(
                model,
                imgs_aug,
                batch_size=batch_size,
                augment=False,
                tile_overlap=tile_overlap,
                bsize=bsize
            )

            if do_flip:
                y_pred = y_pred[:, :, ::-1, :]
                if y_pred.shape[-1] >= 2:
                    y_pred[..., 1] = -y_pred[..., 1]

            if k_rot > 0:
                if y_pred.shape[-1] >= 2:
                    flow_y = y_pred[..., 0].copy()
                    flow_x = y_pred[..., 1].copy()
                    if k_rot == 1:
                        y_pred[..., 0] = flow_x
                        y_pred[..., 1] = -flow_y
                    elif k_rot == 2:
                        y_pred[..., 0] = -flow_y
                        y_pred[..., 1] = -flow_x
                    elif k_rot == 3:
                        y_pred[..., 0] = -flow_x
                        y_pred[..., 1] = flow_y
                y_pred = np.rot90(y_pred, k=-k_rot, axes=(1, 2))

            if s != 1.0:
                y_restored = np.empty((Lz, Ly_origin, Lx_origin, y_pred.shape[-1]), dtype=np.float32)
                scale_factor = 1.0 / s
                for z in range(Lz):
                    y_restored[z] = cv2.resize(
                        y_pred[z],
                        (Lx_origin, Ly_origin),
                        interpolation=cv2.INTER_LINEAR
                    )
                    if y_pred.shape[-1] >= 2:
                        y_restored[z, ..., :2] *= scale_factor
            else:
                y_restored = y_pred

            if y_accum is None:
                y_accum = np.zeros_like(y_restored, dtype=np.float32)
            y_accum += y_restored

            count_accum += 1
            pbar.update(1)

    pbar.close()
    final_y = y_accum / count_accum
    return final_y
