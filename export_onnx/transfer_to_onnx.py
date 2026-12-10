#!/usr/bin/env python3
"""
将 PyTorch 模型及 checkpoint 导出为 ONNX。

模型结构由 config 中的 model 段初始化；权重由命令行 --checkpoint 指定，不读取 config 中的 pretrained_model。
导出过程固定使用 CPU（与最终 ONNX Runtime 推理设备无关）。

示例:
    python export_onnx/transfer_to_onnx.py \
        --model unet \
        --checkpoint /home/wsy_cellspace/data/checkpoint/unet_semseg/0621/best_model.pth \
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

from src.models.registry import ModelRegistry, list_models
from src.utils.yaml_loader import load_model_config_with_wandb_vars

# ONNX 导出固定使用 CPU，避免 GPU 环境差异；推理设备由 ONNX Runtime provider 另行指定
EXPORT_DEVICE = "cpu"


def parse_args():
    from src.utils.config import add_set_argument
    parser=argparse.ArgumentParser(description="Export a checkpoint to ONNX using the shared experiment config")
    parser.add_argument("--model")
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    for key,kind in (("output_dir",str),("output_name",str),("batch_size",int),("height",int),("width",int),("opset",int)):
        flags=["--"+key]
        if "_" in key:
            flags.append("--"+key.replace("_","-"))
        parser.add_argument(*flags,dest=key,type=kind,default=None)
    parser.add_argument("--dynamic_batch",action="store_true",default=None,help="Compatibility alias: dynamic input")
    parser.add_argument("--static_input","--static-input",action="store_true",default=None)
    add_set_argument(parser)
    return parser.parse_args()


def infer_model_name_from_config(config_path):
    path = Path(config_path).expanduser().resolve()
    import yaml
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    name = config.get("model", {}).get("name")
    if name in ModelRegistry.list_models():
        return name
    for candidate in ModelRegistry.list_models():
        if path == (PROJECT_ROOT / "src/models" / candidate / "config.yaml").resolve():
            return candidate
    raise ValueError("Cannot infer model from config; specify --model")


def resolve_model_name(model_name: Optional[str], config_path: Optional[str]) -> str:
    if model_name:
        return model_name
    if config_path:
        inferred = infer_model_name_from_config(config_path)
        print(f"ℹ️  从 config 推断模型名: {inferred}")
        return inferred
    raise ValueError("请指定 --model，或通过 --config 提供配置文件以便自动推断模型名")


def load_full_config(model_name, config_path):
    from src.utils.config import resolve_config
    return resolve_config(model_name,config_path=config_path,mode="export")


def extract_model_config(full_config: Dict[str, Any]) -> Dict[str, Any]:
    model_config = full_config.get("model")
    if not isinstance(model_config, dict):
        raise ValueError("配置文件中缺少 model 段，无法初始化模型")
    return dict(model_config)


def prepare_model_config(model_config: Dict[str, Any]) -> Dict[str, Any]:
    prepared = dict(model_config)
    prepared.pop("pretrained_model", None)
    prepared["hiera_checkpoint"] = None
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


def load_checkpoint_weights(model: nn.Module, checkpoint_path: str) -> None:
    from src.training.weight_loading import load_model_weights

    path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    # Export must represent the complete requested checkpoint, not partial defaults.
    load_model_weights(model, checkpoint, strict=True)
    print(f"Weights loaded and verified: {path}")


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
    from src.utils.config import parse_overrides,resolve_config,read_experiment,model_settings
    from src.utils.run_record import create_run,finish_run,write_record
    args=parse_args()
    supplied=read_experiment(args.config)
    name=args.model or supplied.get("model",{}).get("name")
    if not name:
        raise ValueError("Specify --model or model.name in the experiment YAML")
    named={f"export.{key}":value for key,value in {
        "checkpoint_path":args.checkpoint,"output_dir":args.output_dir,"output_name":args.output_name,
        "batch_size":args.batch_size,"height":args.height,"width":args.width,"opset":args.opset}.items() if value is not None}
    if args.static_input and args.dynamic_batch:
        raise ValueError("--static_input and --dynamic_batch conflict")
    if args.static_input is not None or args.dynamic_batch is not None:
        named["export.dynamic_input"]=not bool(args.static_input)
    config=resolve_config(name,config_path=args.config,overrides=parse_overrides(args.set,named),mode="export")
    settings=config["export"]
    if not settings["checkpoint_path"]:
        raise ValueError("Export requires export.checkpoint_path or --checkpoint")
    model_config=prepare_model_config(model_settings(config))
    if "use_bfloat16" in config["model"]:
        config["model"]["use_bfloat16"]=False
    channels,height,width=infer_input_shape(config,model_config,settings["height"],settings["width"])
    settings.update(height=height,width=width)
    if settings["output_name"] is None:
        settings["output_name"]=f"{name}.onnx"
    if Path(settings["output_name"]).name != settings["output_name"]:
        raise ValueError("export.output_name must be a filename, not a path")
    run_dir=create_run(config,"export")
    try:
        model=ModelRegistry.create_model(name,model_config)
        load_checkpoint_weights(model,settings["checkpoint_path"])
        output=Path(settings["output_dir"])/settings["output_name"]
        if output.exists():
            raise FileExistsError(f"Export already exists: {output}")
        export_onnx(model=model,output_path=output,batch_size=settings["batch_size"],channels=channels,
                    height=height,width=width,opset=settings["opset"],dynamic_input=settings["dynamic_input"])
        write_record(run_dir,"export_result.json",{"artifact":str(output),"device":"cpu",
                    "input_shape":[settings["batch_size"],channels,height,width]})
        finish_run(run_dir)
    except Exception as error:
        finish_run(run_dir,error)
        raise
    print(f"Exported {output}; run record: {run_dir}")


if __name__ == "__main__":
    main()
