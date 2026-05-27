"""
Unet / UNetCNNNet 图像级 embedding → t-SNE 可视化（无分类、无 PCA 散点图）。

- **模型**：``src.models.unet.model.UnetModel``，结构由 ``config.model.architecture`` 决定：
  ``unet``（经典 UNet）或 ``unet_cnnnet``（见 ``unet_cnnnet.py``）。
- **权重路径**：``--checkpoint`` 优先；否则 ``checkpoint.load_checkpoint``（``enabled`` 且
  ``load_weight``）的 ``path``；再否则 ``model.pretrained_model``。
  **Checkpoint 文件内容的解析不做第二套逻辑**：一律调用 ``UnetModel.load_model``（与训练相同，
  见 ``src/models/unet/model.py`` 的 ``load_model``）：``torch.load`` → 优先 ``model_state_dict``、
  否则把整个 checkpoint 当 state dict → 若有 ``model.`` 前缀则剥离 → ``self.model.load_state_dict(..., strict=False)``。
- **通道**：``CSVDataset`` 输出 ``[3,H,W]``（三路相同 phase）。进 backbone 前由脚本顶部
  ``MODEL_INPUT_MODE`` 手动选择：``phase_only``（``[phase]``）、``triple_phase``（``[phase,phase,phase]``）、
  ``phase_zero_pad``（``[phase,0,0]``）。encoder 路径仍按 ``model.architecture`` 自动分支。
- **大图**：``target_size=None``，不做 resize/crop；固定 ``bsize``（默认 256）由 ``extract_tile_features`` 滑窗切片推理。
- **Embedding**：与 Cellpose/Microsnoop 风格一致，对 encoder 最深层特征做全局均值池化 + L2 归一化
  （``makeStyle``）；tile 特征再按 ``--aggregations`` 聚合为图像级向量。
- **配对样本**：CSV 中 ``nuc_channel_path`` 列非空（且非纯空白字符串）的样本视为 5000 paired 子集，
  图中用不同 marker 额外标示。

用法（仓库根目录）::

    python mae_unet_test.py \
        --config src/models/unet/config.yaml \
        --checkpoint /home/wsy_cellspace/data/checkpoint/unet_semseg_origin/0521/best_model.pth \
        --output_dir  /home/wsy_cellspace/data/results/mae_unet_test/unet_for_semseg \
        --splits train val test \
        --nuc_column test

切换 ``config.yaml`` 中 ``model.architecture`` 为 ``unet`` 或 ``unet_cnnnet`` 即可对比两种结构。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

from src.models.microsnoop.net_blocks import makeStyle
from src.models.unet.model import UnetModel
from src.dataloader.csv_dataset import create_dataloader
from src.utils.net_utils import extract_tile_features

logger = logging.getLogger("mae_unet_test")

# 手动选择进模型的通道形式（与 config.model.architecture 独立配置）
#   phase_only      -> [B, 1, H, W]  即 [phase]
#   triple_phase    -> [B, 3, H, W]  即 [phase, phase, phase]（与 Dataset 一致）
#   phase_zero_pad  -> [B, 3, H, W]  即 [phase, 0, 0]
MODEL_INPUT_MODE = "triple_phase"

_VALID_INPUT_MODES = frozenset({"phase_only", "triple_phase", "phase_zero_pad"})


def prepare_unet_input(
    x: torch.Tensor,
    mode: str,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """将 ``extract_tile_features`` 送入的 ``[B, C, H, W]``（常为 C=3）转为目标通道布局。

    ``mode`` 为 ``phase_only`` / ``triple_phase`` / ``phase_zero_pad`` 之一；phase 始终取第 0 通道。
    """
    if mode not in _VALID_INPUT_MODES:
        raise ValueError(
            f"未知 MODEL_INPUT_MODE={mode!r}；允许: {sorted(_VALID_INPUT_MODES)}"
        )
    x = x.to(device=device, dtype=dtype)
    if mode == "triple_phase":
        return x.contiguous()
    phase = x[:, 0:1].contiguous()
    if mode == "phase_only":
        return phase
    z = torch.zeros(
        phase.shape[0],
        2,
        phase.shape[2],
        phase.shape[3],
        device=device,
        dtype=dtype,
    )
    return torch.cat([phase, z], dim=1)


# ----------------------------- 配置 & 路径 ----------------------------------- #


def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件不是 dict: {config_path}")
    return cfg


def normalize_path_key(p: Any) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    s = str(p).strip()
    if not s:
        return ""
    return os.path.normpath(os.path.expanduser(s))


def load_paired_path_set(
    csv_path: Path,
    *,
    image_key: str,
    nuc_column: str = "nuc_channel_path",
) -> Set[str]:
    """``nuc_column`` 有非空值的行对应的 ``image_key`` 路径视为 paired。"""
    if not csv_path.is_file():
        logger.warning("CSV 不存在，无法构建 paired 集合: %s", csv_path)
        return set()
    df = pd.read_csv(csv_path)
    if image_key not in df.columns:
        raise ValueError(f"CSV 缺少列 {image_key!r}: {csv_path}")
    if nuc_column not in df.columns:
        logger.warning(
            "CSV 无列 %r，paired 标记将全部为 False: %s",
            nuc_column,
            csv_path,
        )
        return set()

    paired: Set[str] = set()
    for _, row in df.iterrows():
        nuc = row[nuc_column]
        if pd.isna(nuc):
            continue
        if str(nuc).strip() == "":
            continue
        paired.add(normalize_path_key(row[image_key]))
    logger.info(
        "paired 样本（%s 非空）: %d 条（按 %s 路径键）",
        nuc_column,
        len(paired),
        image_key,
    )
    return paired


def resolve_checkpoint_path(config: Dict[str, Any], checkpoint_arg: Optional[Path]) -> Optional[str]:
    """只决定传入 ``UnetModel.load_model`` 的路径字符串；是否在磁盘、键如何解析均由 ``load_model`` 负责。"""
    if checkpoint_arg is not None:
        p = str(checkpoint_arg).strip()
        return p if p else None

    lc = config.get("checkpoint", {}).get("load_checkpoint", {})
    if lc.get("enabled") and lc.get("load_weight") and lc.get("path"):
        p = str(lc["path"]).strip()
        if p:
            return p

    pm = config.get("model", {}).get("pretrained_model")
    if pm and str(pm).strip():
        return str(pm).strip()

    return None


def _architecture_name(model_cfg: Dict[str, Any]) -> str:
    return str(model_cfg.get("architecture", "unet")).strip().lower()


def build_unet_model(
    model_cfg: Dict[str, Any],
    checkpoint_path: Optional[str],
    device: torch.device,
) -> UnetModel:
    mc = dict(model_cfg)
    mc["device"] = str(device)
    model = UnetModel(config=mc)
    model.model.eval()
    for p in model.model.parameters():
        p.requires_grad = False

    if checkpoint_path:
        # 与训练一致：参见 UnetModel.load_model（model_state_dict / 剥离 model. / strict=False）
        model.load_model(checkpoint_path)
        logger.info("已加载权重: %s", checkpoint_path)
    else:
        logger.warning("未提供有效 checkpoint，使用当前初始化权重（随机或仅 encoder 预训练）")

    arch = _architecture_name(mc)
    logger.info(
        "UnetModel 就绪: architecture=%s, n_channels=%s, bilinear=%s",
        arch,
        mc.get("n_channels"),
        mc.get("bilinear"),
    )
    return model


def make_unet_embedding_forward(model: UnetModel) -> Callable[[torch.Tensor], torch.Tensor]:
    """返回 forward_fn(x)->[B, D]。

    ``extract_tile_features`` 送入的 ``x`` 与 Dataset 一致，一般为 ``[B, 3, ly, lx]``（三路相同的 phase）。
    通道布局由模块常量 ``MODEL_INPUT_MODE`` 经 :func:`prepare_unet_input` 处理。
    """
    net = model.model
    device = model.device
    dtype = torch.float32
    style_mod = makeStyle().to(device).eval()
    input_mode = MODEL_INPUT_MODE

    arch = _architecture_name(model.config)
    logger.info("embedding 前向: architecture=%s, MODEL_INPUT_MODE=%s", arch, input_mode)

    if input_mode in ("triple_phase", "phase_zero_pad"):
        nc = int(model.config.get("n_channels", 1))
        if nc != 3:
            logger.warning(
                "MODEL_INPUT_MODE=%s 使用三通道输入，当前 config model.n_channels=%s。"
                "若与 checkpoint 首层卷积不匹配，请将配置改为 n_channels: 3（或与训练时一致）。",
                input_mode,
                nc,
            )

    if arch in ("unet_cnnnet", "cnnnet_unet"):

        def forward_fn(x: torch.Tensor) -> torch.Tensor:
            x_in = prepare_unet_input(x, input_mode, device=device, dtype=dtype)
            emb, _ = net.encoder(x_in, mask_ratio=None)
            return style_mod(emb[-1])

        return forward_fn

    if arch == "unet":

        def forward_fn(x: torch.Tensor) -> torch.Tensor:
            x_in = prepare_unet_input(x, input_mode, device=device, dtype=dtype)
            x1 = net.inc(x_in)
            x2 = net.down1(x1)
            x3 = net.down2(x2)
            x4 = net.down3(x3)
            x5 = net.down4(x4)
            return style_mod(x5)

        return forward_fn

    raise ValueError(
        f"不支持的 architecture: {arch!r}；请使用 unet 或 unet_cnnnet（见 src/models/unet/config.yaml）"
    )


# ----------------------------- 数据加载 -------------------------------------- #


def build_inference_loader(config: Dict[str, Any], split: str, num_workers: int):
    csv_cfg = config.get("csv", {})
    transform_cfg = dict(config.get("transform", {}))
    transform_cfg["target_size"] = None
    transform_cfg["enable_augmentation"] = False
    transform_cfg["rgb_input_channel_aug"] = {"enabled": False}
    transform_cfg["channel_augment"] = {"enabled": False}
    transform_cfg["degradation"] = {"enabled": False}

    preprocessing_cfg = config.get("preprocessing", {})
    if preprocessing_cfg:
        transform_cfg["preprocessing"] = preprocessing_cfg

    data_root = csv_cfg.get("data_root", "")
    data_root = data_root if data_root else None

    cache_cfg = config.get("cache", {})

    loader = create_dataloader(
        primary_csv_path=csv_cfg["csv_path"],
        secondary_csv_path=None,
        mix_ratio=1.0,
        batch_size=1,
        num_workers=num_workers,
        image_key=csv_cfg.get("image_key", "image_path"),
        target_key=csv_cfg.get("target_key", "image_path"),
        data_root=data_root,
        label_type=csv_cfg.get("label_type", "mask"),
        weight_key=csv_cfg.get("weight_key", "sample_weight"),
        filter_config=csv_cfg.get("filter_config", None),
        split=split,
        transform_config=transform_cfg,
        is_training=False,
        seed=config.get("seed", None),
        repeat=1,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=False,
        enable_cache=cache_cfg.get("enabled", False),
        cache_maxsize=cache_cfg.get("maxsize", 1000),
        cache_memory_mb=cache_cfg.get("memory_mb", 2048.0),
        epoch_samples=None,
    )
    return loader


# ----------------------------- 特征聚合 -------------------------------------- #

_AGG_FN = {
    "mean": lambda x: x.mean(axis=0),
    "std": lambda x: x.std(axis=0),
    "max": lambda x: x.max(axis=0),
    "min": lambda x: x.min(axis=0),
}


def aggregate_patch_embeddings(patch_emb: np.ndarray, aggregations: Sequence[str]) -> np.ndarray:
    if patch_emb.ndim != 2:
        raise ValueError(f"patch_emb 维度应为 2，实际 {patch_emb.shape}")
    parts: List[np.ndarray] = []
    for name in aggregations:
        if name not in _AGG_FN:
            raise ValueError(f"未知聚合方式: {name} (允许: {list(_AGG_FN)})")
        parts.append(_AGG_FN[name](patch_emb).astype(np.float32, copy=False))
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def _to_numpy_image(image: torch.Tensor) -> np.ndarray:
    """``[1, C, H, W]`` → ``[C, H, W]`` float32；保留 Dataset 通道（常为 C=3 的 phase 复制）。"""
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError(f"期望 batch_size=1 的图像，实际形状 {tuple(image.shape)}")
    return image[0].detach().cpu().float().numpy()


def extract_split_features(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    loader,
    *,
    paired_paths: Set[str],
    bsize: int,
    tile_overlap: float,
    tile_batch_size: int,
    aggregations: Sequence[str],
    device: torch.device,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    feats: List[np.ndarray] = []
    labels: List[str] = []
    image_paths: List[str] = []
    paired_flags: List[bool] = []
    n_skipped = 0

    t_start = time.time()
    log_every = max(1, len(loader) // 20) if hasattr(loader, "__len__") else 50

    for idx, batch in enumerate(loader):
        if max_samples is not None and len(feats) >= max_samples:
            break

        cell_type_field = batch.get("cell_type", "")
        if isinstance(cell_type_field, (list, tuple)):
            cell_type = str(cell_type_field[0]) if len(cell_type_field) > 0 else ""
        else:
            cell_type = str(cell_type_field)
        if not cell_type:
            cell_type = "__unknown__"

        image_path_field = batch.get("image_path", "")
        if isinstance(image_path_field, (list, tuple)):
            image_path = str(image_path_field[0]) if len(image_path_field) > 0 else ""
        else:
            image_path = str(image_path_field)

        image = batch["image"]
        if not isinstance(image, torch.Tensor):
            image = torch.as_tensor(image)
        # 保留 CSVDataset 的 [phase,phase,phase]（CHW=3），不在此处裁通道；由 forward_fn 按 backbone 处理。

        try:
            np_image = _to_numpy_image(image)
        except Exception as e:
            logger.warning("跳过非法样本（图像形状错误）: %s, err=%s", image_path, e)
            n_skipped += 1
            continue

        try:
            result = extract_tile_features(
                forward_fn=forward_fn,
                imgi=np_image,
                bsize=bsize,
                tile_overlap=tile_overlap,
                augment=False,
                batch_size=tile_batch_size,
                device=device,
                dtype=torch.float32,
            )
        except Exception as e:
            logger.warning("跳过样本（tile 推理失败）: %s, err=%s", image_path, e)
            n_skipped += 1
            continue

        patch_emb = result["features"][0]
        if patch_emb.shape[0] == 0:
            n_skipped += 1
            continue

        img_feat = aggregate_patch_embeddings(patch_emb, aggregations)
        feats.append(img_feat)
        labels.append(cell_type)
        image_paths.append(image_path)
        paired_flags.append(normalize_path_key(image_path) in paired_paths)

        if (idx + 1) % log_every == 0:
            elapsed = time.time() - t_start
            logger.info(
                "  进度 %d/%s, 已收集 %d 张, 跳过 %d 张, 耗时 %.1fs",
                idx + 1,
                getattr(loader, "__len__", lambda: "?")() if hasattr(loader, "__len__") else "?",
                len(feats),
                n_skipped,
                elapsed,
            )

    X = np.stack(feats, axis=0).astype(np.float32) if feats else np.zeros((0, 0), dtype=np.float32)
    y = np.asarray(labels, dtype=object)
    is_paired = np.asarray(paired_flags, dtype=bool)
    logger.info(
        "  完成：样本 %d（paired=%d），跳过 %d，特征维度 %s，耗时 %.1fs",
        len(feats),
        int(is_paired.sum()) if len(is_paired) else 0,
        n_skipped,
        X.shape,
        time.time() - t_start,
    )
    return {
        "X": X,
        "y": y,
        "is_paired": is_paired,
        "image_paths": np.asarray(image_paths, dtype=object),
    }


# ----------------------------- t-SNE 可视化 ---------------------------------- #


def _subsample_indices(n: int, max_samples: int, rng: np.random.Generator) -> np.ndarray:
    if n <= max_samples:
        return np.arange(n)
    return rng.choice(n, size=max_samples, replace=False)


def save_tsne_plot(
    X: np.ndarray,
    y_cell_type: np.ndarray,
    is_paired: np.ndarray,
    output_dir: Path,
    *,
    seed: Optional[int],
    tsne_max_samples: int,
    tsne_perplexity: int,
    scaler_fit_indices: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    meta: Dict[str, Any] = {"figures": []}
    if X.shape[0] == 0 or X.shape[1] == 0:
        logger.warning("t-SNE 跳过：特征为空")
        return meta

    rng = np.random.default_rng(seed if seed is not None else 0)
    n_total = X.shape[0]
    idx = _subsample_indices(n_total, tsne_max_samples, rng)
    X_sub = X[idx]
    y_sub = y_cell_type[idx]
    paired_sub = is_paired[idx]

    scaler = StandardScaler()
    if scaler_fit_indices is not None and scaler_fit_indices.size > 0:
        fit_set = {int(x) for x in scaler_fit_indices.tolist()}
        pos_fit = [j for j, g in enumerate(idx.tolist()) if int(g) in fit_set]
        if pos_fit:
            scaler.fit(X_sub[np.array(pos_fit, dtype=np.int64)])
        else:
            scaler.fit(X_sub)
    else:
        scaler.fit(X_sub)
    Z_scaled = scaler.transform(X_sub).astype(np.float32)

    n_sub = Z_scaled.shape[0]
    if n_sub < 2:
        logger.warning("t-SNE 跳过：有效样本数 %d < 2", n_sub)
        return meta

    perplexity = min(int(tsne_perplexity), n_sub - 1)
    perplexity = max(perplexity, 2)

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=seed if seed is not None else 0,
    )
    Z_tsne = tsne.fit_transform(Z_scaled).astype(np.float32)

    classes = sorted({str(x) for x in np.unique(y_sub)})
    tab_cols = getattr(plt.cm.tab20, "colors", None)
    if tab_cols is None:
        tab_cols = [plt.cm.tab20(i / 19.0) for i in range(20)]
    label_to_color = {c: tab_cols[i % len(tab_cols)] for i, c in enumerate(classes)}

    fig, ax = plt.subplots(1, 1, figsize=(10, 8), dpi=120)

    for cls in classes:
        for paired in (False, True):
            m = np.array([(str(t) == cls) and (paired_sub[i] == paired) for i, t in enumerate(y_sub)])
            if not np.any(m):
                continue
            c = label_to_color[cls]
            marker = "^" if paired else "o"
            sz = 55 if paired else 28
            label = f"{cls} | paired" if paired else f"{cls} | unpaired"
            ax.scatter(
                Z_tsne[m, 0],
                Z_tsne[m, 1],
                c=[c],
                marker=marker,
                s=sz,
                alpha=0.72,
                edgecolors="white",
                linewidths=0.35,
                label=label,
            )

    ax.legend(loc="best", fontsize=7, ncol=2, framealpha=0.92)
    ax.set_title(
        f"t-SNE (n={n_sub}/{n_total}, perplexity={perplexity})\n"
        f"marker: △=paired (nuc_channel_path 非空), ○=unpaired"
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, linestyle=":", alpha=0.35)

    out_tsne = output_dir / "embedding_tsne.png"
    fig.tight_layout()
    fig.savefig(out_tsne, bbox_inches="tight")
    plt.close(fig)
    meta["figures"].append(str(out_tsne))
    meta["tsne"] = {"n_used": n_sub, "n_total": n_total, "perplexity": perplexity}
    logger.info("已保存 t-SNE: %s", out_tsne)

    return meta


# ----------------------------- CLI ------------------------------------------- #


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unet / UNetCNNNet：图像级 embedding → t-SNE（paired 样本按 nuc_channel_path 标记）"
    )
    p.add_argument("--config", type=Path, required=True, help="如 src/models/unet/config.yaml")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="权重 .pth，传给 UnetModel.load_model（解析规则见 src/models/unet/model.py）",
    )
    p.add_argument("--output_dir", type=Path, default=Path("./eval_unet_embed_tsne"))
    p.add_argument("--bsize", type=int, default=None, help="tile 边长；默认取 transform.target_size 或 256")
    p.add_argument("--tile_overlap", type=float, default=0.1)
    p.add_argument("--tile_batch_size", type=int, default=32)
    p.add_argument(
        "--aggregations",
        type=str,
        nargs="+",
        default=["mean", "std", "max"],
        help="图像级聚合：mean std max min",
    )
    p.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train"],
        help="可多项，特征拼接后做一次 t-SNE",
    )
    p.add_argument("--train_split_for_scaler", type=str, default="train",
                   help="StandardScaler 仅用该 split 在子采样后的点拟合；无该 split 时退回全样本")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_samples_per_split", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--save_features", action="store_true")
    p.add_argument(
        "--nuc_column",
        type=str,
        default="test",
        help="非空则视为 paired（5000 子集）",
    )
    p.add_argument("--tsne_max_samples", type=int, default=20000)
    p.add_argument("--tsne_perplexity", type=int, default=30)
    return p


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def _default_bsize(config: Dict[str, Any], model_cfg: Dict[str, Any]) -> int:
    if model_cfg.get("img_size") is not None:
        return int(model_cfg["img_size"])
    ts = config.get("transform", {}).get("target_size")
    if isinstance(ts, int):
        return int(ts)
    if isinstance(ts, (list, tuple)) and len(ts) >= 1:
        return int(ts[0])
    return 256


def main():
    configure_logging()
    args = build_argparser().parse_args()

    if not args.config.exists():
        raise FileNotFoundError(f"配置文件不存在: {args.config}")
    config = load_config(args.config)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    model_cfg = config.get("model", {})
    arch = _architecture_name(model_cfg)
    if arch not in ("unet", "unet_cnnnet", "cnnnet_unet"):
        logger.warning(
            "当前 architecture=%s；本脚本主要针对 unet / unet_cnnnet，其它结构可能不被支持。",
            arch,
        )

    bsize = int(args.bsize) if args.bsize is not None else _default_bsize(config, model_cfg)

    ckpt_path = resolve_checkpoint_path(config, args.checkpoint)
    model = build_unet_model(model_cfg, ckpt_path, device)
    forward_fn = make_unet_embedding_forward(model)

    csv_cfg = config.get("csv", {})
    csv_path = Path(csv_cfg["csv_path"])
    image_key = csv_cfg.get("image_key", "image_path")
    paired_set = load_paired_path_set(csv_path, image_key=image_key, nuc_column=args.nuc_column)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_X: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    all_paired: List[np.ndarray] = []
    all_split: List[np.ndarray] = []

    split_offsets: Dict[str, Tuple[int, int]] = {}
    offset = 0

    for split in args.splits:
        logger.info("==> 提取 split: %s", split)
        loader = build_inference_loader(config, split, args.num_workers)
        data = extract_split_features(
            forward_fn,
            loader,
            paired_paths=paired_set,
            bsize=bsize,
            tile_overlap=args.tile_overlap,
            tile_batch_size=args.tile_batch_size,
            aggregations=args.aggregations,
            device=device,
            max_samples=args.max_samples_per_split,
        )
        n = data["X"].shape[0]
        split_offsets[split] = (offset, offset + n)
        offset += n

        if n > 0:
            all_X.append(data["X"])
            all_y.append(data["y"])
            all_paired.append(data["is_paired"])
            all_split.append(np.full(n, split, dtype=object))

    if not all_X:
        raise RuntimeError("所有 split 均无特征，请检查 CSV、split 列与数据路径")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    is_paired_arr = np.concatenate(all_paired, axis=0)
    split_names = np.concatenate(all_split, axis=0)

    scaler_fit_idx: Optional[np.ndarray] = None
    if args.train_split_for_scaler in split_offsets:
        lo, hi = split_offsets[args.train_split_for_scaler]
        if hi > lo:
            scaler_fit_idx = np.arange(lo, hi)
    elif args.train_split_for_scaler:
        logger.warning(
            "--train_split_for_scaler=%s 未出现在 --splits 中，StandardScaler 将用全部子采样点拟合",
            args.train_split_for_scaler,
        )

    if args.save_features:
        np.savez_compressed(
            args.output_dir / "features_all_splits.npz",
            X=X,
            y=y,
            is_paired=is_paired_arr,
            split=split_names,
        )
        logger.info("特征已保存: %s", args.output_dir / "features_all_splits.npz")

    embed_meta = save_tsne_plot(
        X,
        y,
        is_paired_arr,
        args.output_dir,
        seed=config.get("seed", None),
        tsne_max_samples=args.tsne_max_samples,
        tsne_perplexity=args.tsne_perplexity,
        scaler_fit_indices=scaler_fit_idx,
    )

    summary = {
        "config_path": str(args.config),
        "architecture": arch,
        "input_mode": MODEL_INPUT_MODE,
        "checkpoint": ckpt_path,
        "bsize": bsize,
        "splits": list(args.splits),
        "aggregations": list(args.aggregations),
        "feature_dim": int(X.shape[1]),
        "n_samples": int(X.shape[0]),
        "n_paired": int(is_paired_arr.sum()),
        "nuc_column": args.nuc_column,
        "embedding_tsne": embed_meta,
    }
    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("摘要: %s", args.output_dir / "summary.json")


if __name__ == "__main__":
    main()
