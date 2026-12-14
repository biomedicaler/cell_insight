"""Presentation only. No training types, ranges, enums or defaults live here."""
from __future__ import annotations

from copy import deepcopy


GROUP_LABELS = {
    "general": "基础设置", "experiment": "运行目录", "data": "数据来源", "csv": "数据清单",
    "preprocessing": "预处理", "transform": "变换与增强", "cache": "缓存", "training": "训练",
    "lr_scheduler": "学习率调度", "validation": "验证", "early_stopping": "提前停止",
    "checkpoint": "Checkpoint", "logging": "日志", "visualization": "训练可视化", "wandb": "W&B",
    "pipeline": "Pipeline", "inference": "推理", "evaluation": "评估", "export": "导出", "model": "模型",
}

# Only presentation overrides need to be listed; all other existing fields
# still receive a generic label and schema-driven editor. Never hide/drop them.
FIELD_UI = {
    "device": {"label": "运行设备", "description": "留空时由现有 Python resolver 选择设备。"},
    "seed": {"label": "随机种子"},
    "experiment.name": {"label": "实验名称"},
    "experiment.output_dir": {"label": "运行输出目录"},
    "csv.csv_path": {"label": "主数据清单"},
    "csv.secondary_csv": {"label": "辅助数据清单"},
    "csv.data_root": {"label": "原始数据根目录"},
    "csv.filter_config": {"label": "样本筛选", "widget": "json", "advanced": True},
    "training.epochs": {"label": "训练轮数"},
    "training.batch_size": {"label": "批大小"},
    "training.accumulation_steps": {"label": "梯度累积步数", "advanced": True},
    "training.num_workers": {"label": "数据加载进程数"},
    "training.optimizer.lr": {"label": "学习率"},
    "training.optimizer.differential_lr": {"label": "分组学习率", "advanced": True},
    "training.lora": {"label": "LoRA", "advanced": True},
    "transform.target_size": {"label": "目标图像尺寸", "widget": "json"},
    "transform.rescale": {"label": "重缩放参数", "widget": "json", "advanced": True},
    "checkpoint.load_checkpoint": {"label": "Checkpoint 加载与恢复", "advanced": True},
    "inference.ensemble.model1_config": {"label": "辅助模型配置", "widget": "json", "advanced": True},
    "evaluation.prediction_dirs": {"label": "预测结果目录映射", "widget": "json"},
    "model.pretrained_model": {"label": "预训练权重", "description": "保留现有命名权重或本地路径语义。"},
}
PRESENTATION_KEYS = frozenset({"label", "description", "group", "order", "widget", "advanced"})
WIDGETS = frozenset({"text", "number", "checkbox", "select", "array", "object", "json"})


def _widget(field):
    if field.choices is not None:
        return "select"
    types = set(field.python_types)
    if types == {bool}:
        return "checkbox"
    if types <= {int, float}:
        return "number"
    if types == {str}:
        return "text"
    if types <= {list, tuple}:
        return "array"
    if types == {dict}:
        return "json" if field.open_mapping else "object"
    return "json"


def build_ui_schema(provider):
    """Create a fresh presentation tree from Provider paths, without I/O."""
    for path, metadata in FIELD_UI.items():
        if not isinstance(path, str) or not isinstance(metadata, dict) or not metadata.keys() <= PRESENTATION_KEYS:
            raise ValueError("UI metadata may contain presentation keys only")
        for key in ("label", "description", "group"):
            if key in metadata and not isinstance(metadata[key], str):
                raise ValueError("UI text metadata must be strings")
        if "order" in metadata and type(metadata["order"]) is not int:
            raise ValueError("UI order must be an integer")
        if "advanced" in metadata and type(metadata["advanced"]) is not bool:
            raise ValueError("UI advanced flag must be boolean")
        if "widget" in metadata and metadata["widget"] not in WIDGETS:
            raise ValueError("Unsupported UI widget")
    fields, used_groups = {}, set()
    for index, (path, field) in enumerate(provider.fields.items()):
        if not path:
            continue
        root = path.split(".", 1)[0]
        group = "general" if root in {"device", "seed"} else root
        metadata = {"label": path.rsplit(".", 1)[-1].replace("_", " "), "group": group,
                    "order": index, "widget": _widget(field), "advanced": False}
        metadata.update(deepcopy(FIELD_UI.get(path, {})))
        fields[path] = metadata
        used_groups.add(metadata["group"])
    ordered = [group for group in GROUP_LABELS if group in used_groups]
    ordered += sorted(used_groups - set(ordered))
    return {"groups": [{"id": group, "label": GROUP_LABELS.get(group, group), "order": index}
                       for index, group in enumerate(ordered)], "fields": fields}
