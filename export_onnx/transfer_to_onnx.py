#!/usr/bin/env python3
"""
将 PyTorch 模型及 checkpoint 导出为 ONNX。

模型结构由 config 中的 model 段初始化；权重由命令行 --checkpoint 指定，不读取 config 中的 pretrained_model。
导出过程固定使用 CPU（与最终 ONNX Runtime 推理设备无关）。

示例:
    python export_onnx/transfer_to_onnx.py \
        --model unet \
        --checkpoint /home/wsy_cellspace/data/checkpoint/unet_semseg/0601/best_model.pth \
        --output_dir /home/wsy_cellspace/data/export_onnx/unet_for_semseg

    # 指定 --config 时可省略 --model（从 config 路径自动推断）
    python export_onnx/transfer_to_onnx.py \\
        --config src/models/cellpose/config.yaml \\
        --checkpoint /path/to/cellpose.pth \\
        --output_dir ./export_onnx/output
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.auto_factory import AutoModelFactory, list_models
from src.models.registry import ModelRegistry
from src.utils.yaml_loader import load_model_config_with_wandb_vars

# ONNX 导出固定使用 CPU，避免 GPU 环境差异；推理设备由 ONNX Runtime provider 另行指定
EXPORT_DEVICE = "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将模型权重导出为 ONNX")
    parser.add_argument(
        "--model",
        default=None,
        help="注册模型名称，例如 unet / mae_unet / cellpose；"
        "省略时可通过 --config 路径自动推断",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="权重 checkpoint 路径（运行时指定，不从 config 读取）",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="ONNX 文件输出目录",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="可选：自定义 config.yaml 路径；默认使用 src/models/<model>/config.yaml",
    )
    parser.add_argument(
        "--output_name",
        default=None,
        help="可选：输出 ONNX 文件名；默认为 <model>.onnx",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="导出时使用的 batch size，默认 1",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="输入高度；默认从 config 推断",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="输入宽度；默认从 config 推断",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset 版本，默认 17",
    )
    parser.add_argument(
        "--dynamic_batch",
        action="store_true",
        help=(
            "兼容旧参数：当前默认已启用 dynamic_axes，"
            "batch(0) + height(2) + width(3) 均为动态维度"
        ),
    )
    parser.add_argument(
        "--static_input",
        action="store_true",
        help="关闭 dynamic_axes，导出固定 batch/height/width 的 ONNX 输入",
    )
    return parser.parse_args()


MODEL_FOLDER_ALIASES = {
    "hiera": "hiera_mae",
}


def infer_model_name_from_config(config_path: str) -> str:
    """根据 config 路径推断注册模型名。"""
    path = Path(config_path).expanduser().resolve()
    models_root = (PROJECT_ROOT / "src" / "models").resolve()
    matches: List[str] = []

    for name, info in ModelRegistry._models.items():
        config_file = info.get("config_file")
        if not config_file:
            continue
        default_path = (models_root / config_file).resolve()
        if default_path == path:
            matches.append(name)

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"配置文件 {path} 对应多个模型 {matches}，请显式指定 --model"
        )

    if path.is_relative_to(models_root) and path.name == "config.yaml":
        folder = path.parent.name
        candidate = MODEL_FOLDER_ALIASES.get(folder, folder)
        if candidate in ModelRegistry._models:
            return candidate

    raise ValueError(
        f"无法从配置文件推断模型名: {path}，请显式指定 --model"
    )


def resolve_model_name(model_name: Optional[str], config_path: Optional[str]) -> str:
    if model_name:
        return model_name
    if config_path:
        inferred = infer_model_name_from_config(config_path)
        print(f"ℹ️  从 config 推断模型名: {inferred}")
        return inferred
    raise ValueError("请指定 --model，或通过 --config 提供配置文件以便自动推断模型名")


def load_full_config(model_name: str, config_path: Optional[str]) -> Dict[str, Any]:
    if config_path:
        path = Path(config_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"配置文件不存在: {path}")
        return load_model_config_with_wandb_vars(model_name, str(path))

    model_info = ModelRegistry.get_model(model_name)
    if not model_info or not model_info.get("config_file"):
        raise ValueError(f"未找到模型 {model_name} 的默认配置文件")

    config_file = Path(__file__).resolve().parent.parent / "src" / "models" / model_info["config_file"]
    if not config_file.exists():
        raise FileNotFoundError(f"默认配置文件不存在: {config_file}")

    return load_model_config_with_wandb_vars(model_name, str(config_file))


def extract_model_config(full_config: Dict[str, Any]) -> Dict[str, Any]:
    model_config = full_config.get("model")
    if not isinstance(model_config, dict):
        raise ValueError("配置文件中缺少 model 段，无法初始化模型")
    return dict(model_config)


def prepare_model_config(model_config: Dict[str, Any]) -> Dict[str, Any]:
    prepared = dict(model_config)
    prepared.pop("pretrained_model", None)
    prepared["device"] = EXPORT_DEVICE
    prepared["use_bfloat16"] = False
    return prepared


def infer_input_shape(
    full_config: Dict[str, Any],
    model_config: Dict[str, Any],
    height: Optional[int],
    width: Optional[int],
) -> Tuple[int, int, int]:
    channels = (
        model_config.get("n_channels")
        or model_config.get("in_chans")
        or model_config.get("input_channels")
        or 3
    )
    channels = int(channels)

    inferred_h, inferred_w = None, None

    input_size = model_config.get("input_size")
    if isinstance(input_size, (list, tuple)) and len(input_size) >= 2:
        inferred_h, inferred_w = int(input_size[0]), int(input_size[1])
    elif "img_size" in model_config:
        size = int(model_config["img_size"])
        inferred_h = inferred_w = size
    elif "bsize" in model_config:
        size = int(model_config["bsize"])
        inferred_h = inferred_w = size

    if inferred_h is None:
        target_size = full_config.get("transform", {}).get("target_size")
        if isinstance(target_size, (list, tuple)) and len(target_size) >= 2:
            inferred_h, inferred_w = int(target_size[0]), int(target_size[1])

    final_h = height or inferred_h or 256
    final_w = width or inferred_w or final_h
    return channels, final_h, final_w


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if not any(key.startswith("model.") for key in state_dict):
        return state_dict
    return {
        key[6:] if key.startswith("model.") else key: value
        for key, value in state_dict.items()
    }


def _extract_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint 格式不支持，期望 dict 或包含 state_dict 的 dict")

    for key in ("model_state_dict", "model", "state_dict"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]

    tensor_items = {
        key: value
        for key, value in checkpoint.items()
        if isinstance(value, torch.Tensor)
    }
    if tensor_items:
        return tensor_items

    raise ValueError("checkpoint 中未找到可用的模型权重")


def _warn_load_state_dict_result(
    result: Any,
    target_name: str,
    checkpoint_path: Path,
) -> None:
    missing_keys = list(getattr(result, "missing_keys", []) or [])
    unexpected_keys = list(getattr(result, "unexpected_keys", []) or [])

    if missing_keys:
        print(
            f"⚠️ [{target_name}] checkpoint 存在 missing keys "
            f"({len(missing_keys)}): {checkpoint_path}"
        )
        for key in missing_keys[:20]:
            print(f"   - {key}")
        if len(missing_keys) > 20:
            print(f"   ... 还有 {len(missing_keys) - 20} 个")

    if unexpected_keys:
        print(
            f"⚠️ [{target_name}] checkpoint 存在 unexpected keys "
            f"({len(unexpected_keys)}): {checkpoint_path}"
        )
        for key in unexpected_keys[:20]:
            print(f"   - {key}")
        if len(unexpected_keys) > 20:
            print(f"   ... 还有 {len(unexpected_keys) - 20} 个")


def _load_state_dict_with_warnings(
    module: nn.Module,
    state_dict: Dict[str, torch.Tensor],
    target_name: str,
    checkpoint_path: Path,
    strict: bool = False,
) -> Any:
    result = module.load_state_dict(state_dict, strict=strict)
    _warn_load_state_dict_result(result, target_name, checkpoint_path)
    print(f"✅ 权重已加载到 {target_name}: {checkpoint_path}")
    return result


def load_checkpoint_weights(model: nn.Module, checkpoint_path: str) -> None:
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {path}")

    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    state_dict = _extract_state_dict(checkpoint)
    state_dict = _strip_module_prefix(state_dict)

    loaded = False
    if hasattr(model, "model") and isinstance(model.model, nn.Module):
        try:
            _load_state_dict_with_warnings(
                model.model, state_dict, "model.model", path
            )
            loaded = True
        except Exception as exc:
            print(f"⚠️ 加载到 model.model 失败: {exc}")

    if not loaded and hasattr(model, "net") and isinstance(model.net, nn.Module):
        if hasattr(model.net, "load_model"):
            try:
                model.net.load_model(
                    str(path),
                    device=torch.device(EXPORT_DEVICE),
                    strict=False,
                )
                print(f"✅ 权重已通过 net.load_model 加载: {path}")
                print(
                    "⚠️ net.load_model 未返回 missing/unexpected keys，"
                    "若需校验请检查 cellpose 内部实现"
                )
                loaded = True
            except Exception as exc:
                print(f"⚠️ net.load_model 失败: {exc}")

        if not loaded:
            try:
                _load_state_dict_with_warnings(
                    model.net, state_dict, "model.net", path
                )
                loaded = True
            except Exception as exc:
                print(f"⚠️ 加载到 model.net 失败: {exc}")

    if not loaded:
        _load_state_dict_with_warnings(model, state_dict, "model", path)


def _resolve_output_names(output: Any) -> List[str]:
    if isinstance(output, dict):
        return list(output.keys())
    if isinstance(output, (tuple, list)):
        return [f"output_{idx}" for idx in range(len(output))]
    return ["output"]


def _build_dynamic_axes(
    output_names: List[str],
    sample_output: Any,
    enabled: bool,
) -> Optional[Dict[str, Dict[int, str]]]:
    if not enabled:
        return None

    dynamic_axes: Dict[str, Dict[int, str]] = {
        "input": {0: "batch", 2: "height", 3: "width"},
    }

    if isinstance(sample_output, dict):
        outputs = list(sample_output.values())
        output_names = list(sample_output.keys())
    elif isinstance(sample_output, (tuple, list)):
        outputs = list(sample_output)
    else:
        outputs = [sample_output]

    for name, output in zip(output_names, outputs):
        if not isinstance(output, torch.Tensor):
            continue
        axes: Dict[int, str] = {0: "batch"}
        if output.ndim >= 4:
            axes[2] = "height"
            axes[3] = "width"
        dynamic_axes[name] = axes

    return dynamic_axes


def export_onnx(
    model: nn.Module,
    output_path: Path,
    batch_size: int,
    channels: int,
    height: int,
    width: int,
    opset: int,
    dynamic_input: bool,
) -> None:
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "导出 ONNX 需要安装 onnx 包，请执行: pip install onnx"
        ) from exc

    model.eval()
    device = torch.device(EXPORT_DEVICE)
    model.to(device)

    dummy_input = torch.randn(batch_size, channels, height, width, device=device)
    try:
        with torch.no_grad():
            sample_output = model(dummy_input)
    except Exception as exc:
        raise RuntimeError(
            f"模型前向失败（导出设备={EXPORT_DEVICE}），请检查模型是否含硬编码 CUDA 依赖: {exc}"
        ) from exc

    output_names = _resolve_output_names(sample_output)
    dynamic_axes = _build_dynamic_axes(output_names, sample_output, dynamic_input)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )
    print(f"✅ ONNX 已导出: {output_path}")
    if dynamic_axes:
        print("ℹ️  ONNX 输入动态维度: input[0]=batch, input[2]=height, input[3]=width")
    else:
        print("ℹ️  ONNX 输入为固定形状")


def main() -> None:
    args = parse_args()
    model_name = resolve_model_name(args.model, args.config)

    available_models = list_models()
    if model_name not in available_models:
        hint = ""
        if model_name == "cellpose":
            hint = "（cellpose 依赖 sam2，请先安装并确保 src.models.cellpose 可正常 import）"
        elif model_name == "unet":
            hint = "（unet 若使用 unet_cnnnet 架构，依赖 scellseg）"
        raise ValueError(
            f"未知或未成功注册的模型: {model_name}{hint}。"
            f"当前可用: {', '.join(available_models) or '无'}"
        )

    full_config = load_full_config(model_name, args.config)
    model_config = extract_model_config(full_config)
    model_config = prepare_model_config(model_config)

    print(f"ℹ️  ONNX 导出固定使用设备: {EXPORT_DEVICE}")

    factory = AutoModelFactory()
    model = factory.create_model(model_name, model_config)

    load_checkpoint_weights(model, args.checkpoint)

    channels, height, width = infer_input_shape(
        full_config,
        model_config,
        args.height,
        args.width,
    )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_name = args.output_name or f"{model_name}.onnx"
    output_path = output_dir / output_name

    export_onnx(
        model=model,
        output_path=output_path,
        batch_size=args.batch_size,
        channels=channels,
        height=height,
        width=width,
        opset=args.opset,
        dynamic_input=not args.static_input,
    )

    print(
        f"模型={model_name}, checkpoint={args.checkpoint}, "
        f"device={EXPORT_DEVICE}, "
        f"input=[{args.batch_size}, {channels}, {height}, {width}]"
    )


if __name__ == "__main__":
    main()
