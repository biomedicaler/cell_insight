# 实验配置与追溯

## 三层配置

运行配置严格按以下顺序产生：

```text
src/utils/defaults.py 中的代码默认值
    < --config 指定的一份实验 YAML
    < 显式命令行参数与 --set
```

`src/models/cellpose/config.yaml` 和 `src/models/unet/config.yaml` 是完整模板，只有显式通过 `--config` 指定时才读取。`configs/cellpose_sam2.yaml`、`configs/unet.yaml`、`configs/unet_cnnnet.yaml` 是可独立使用的完整实验配置，不再依赖隐式模型 YAML。模型架构选择由 `--model` 或实验文件的 `model.name` 指定；两者冲突会报错。

代码默认值用于稳定的基础行为；实验 YAML 描述某次实验；CLI 用于临时调整。运行不会反写输入 YAML。改变模板不会影响使用另一份独立实验 YAML 的运行。

## 命令行覆盖

四个入口 `train_models.py`、`predict.py`、`evaluate.py`、`export_onnx/transfer_to_onnx.py` 都支持重复的 `--set path=value`。常用参数保留简写；没有显式传入的简写不会覆盖 YAML。

```powershell
python train_models.py --model unet --config configs/unet.yaml `
  --set csv.csv_path=data/dataset.csv `
  --set experiment.name=unet_run001 `
  --set training.batch_size=16 `
  --set training.optimizer.differential_lr.enabled=false `
  --learning_rate 0.0001 `
  --set seed=null
```

值采用 YAML 类型语法，可指定数字、布尔值、`null`、列表或字典。包含空格时给整个参数加引号：

```powershell
--set "wandb.tags=[baseline, experiment001]"
--set "training.optimizer={type: adamw, lr: 0.0001}"
```

字典递归合并，列表整体替换。未知字段、非法类型、非法范围会报错。简写与 `--set` 覆盖同一个字段但值不同会报错；同次 CLI 同时覆盖父字典和子字段也报错，建议使用叶子字段。

`evaluation.prediction_dirs` 的模型名称、`csv.filter_config` 的 CSV 列名属于动态键。辅助模型配置按 `inference.ensemble.model1_type` 对应的模型字段校验。

## 缺失值与 null

| 配置 | 意义 |
| --- | --- |
| 字段缺失 | 继承代码默认值 |
| `seed: null` | 不设置固定随机种子 |
| `device: null` | 自动选择 CUDA 或 CPU |
| `training.max_grad_norm: null` | 不裁剪梯度 |
| `model.pretrained_model: null` | 不指定预训练文件 |
| `training.epoch_samples: null` | 不指定分组配额基数 |
| `lr_scheduler.config.max_epochs: null` | 使用最终训练轮数 |
| `pipeline.config.tile_bsize: null` | Cellpose 跟随模型固定尺寸，UNet 默认 256 |
| `differential_lr.encoder/decoder: null` | 分别从基础 LR 推导 0.1 倍 / 1 倍 |
| 各产物目录为 `null` | 放入本次独立实验目录 |
| `false`、合法的 `0`、空列表 | 保留原值，不按假值回退默认 |

`batch_size`、`epochs` 等必需数值不允许为 `null`。`transform.target_size: null` 仅适合非训练使用；训练仍需固定尺寸，关闭随机增强也会中心裁剪/补边。推理 Loader 会保留完整图像并交给 Predictor 分块。

## 学习率、续训与采样

开启差分学习率时，显式分组值决定实际 LR。可以使用 `--encoder_lr` / `--decoder_lr`，或者对应的 `--set training.optimizer.differential_lr.*`。基础 LR 的 CLI 覆盖与已有固定分组 LR 冲突时会报错，不会静默变成等学习率。

Scheduler 周期写具体值时不随 `--epochs` 改变；只有写 `null` 才跟随。启动日志显示两者。完整续训恢复 Checkpoint 中的 Optimizer/Scheduler 状态，与显式优化配置修改冲突时会拒绝加载。Checkpoint 中存在配置时，还会在加载权重前检查优化配置兼容性；旧 Checkpoint 没有配置时会警告无法验证。需要换优化策略时，请仅加载权重重新开始训练。`epochs` 始终是总目标轮数。

`training.epoch_samples` 是分组采样的基数，每组数量约为该值乘该组权重，再乘 `csv.repeat`；它不是整个 epoch 的总量。只有单 CSV 且存在 `cell_type` 和权重列时才使用。其他采样分支会明确提示忽略该参数。该次修改没有改变采样算法。

## 路径与变量

配置、命令行中的相对项目路径统一相对项目根目录。CSV 内相对文件路径相对 `csv.data_root`，该字段为 `null` 时使用项目根目录。输入路径可用绝对路径。

支持 `${model_name}`、`${project_root}` 和 `${环境变量名}`，未解析变量会报错。变量替换作用于 YAML 解析后的字符串，不把环境变量内容重新解释为 YAML。旧全局 W&B 文件已移除，不再隐式注入项目名、实体或实验名。

SAM2 的 `model.hiera_config_file` 是依赖库内部的配置标识，不转换成项目绝对路径；本地权重文件路径仍按项目根目录解析。

## 每次运行的记录

`experiment.output_dir` 默认 `outputs/runs`。每次执行产生带 UTC 时间和随机标识的独立目录：

```text
outputs/runs/<run-id>/
  input_config.yaml          # 输入文件原文；Python API 则记录输入字典
  resolved_config.yaml       # 默认值补齐、CLI 覆盖、路径和派生值解析后的配置
  run.json                   # 命令、CLI 覆盖、模式、完成/失败状态、代码状态
  training_start_state.json  # 训练开始时的实际 Optimizer 参数组、Epoch、Global Step
  training_results.json      # 训练结果
  logs/
  checkpoints/
  predictions/
  evaluation/
  export/
```

具体子目录按实际使用创建。显式配置外部产物目录时仍尊重该目录，但实验记录始终独立保存。`--output_dir` 在训练入口表示实验记录父目录，不再强制覆盖推理目录；`--checkpoint_save_dir` 按给定路径使用，不再自动追加模型名。

`resolved_config.yaml` 记录本次解析后的设定；恢复训练后的实际参数组 LR 等记录在 `training_start_state.json`，因为 LR 是随 Scheduler 演化的运行状态。`run.json` 保存 Git commit、branch、working-tree 状态和源文件哈希，包括未跟踪的源码。哈希用于识别代码，不能替代保存或提交未提交源码。

训练后自动推理与独立推理使用同一组 `inference` 参数。`inference.save_results` 控制预测 TIFF 保存；`inference.compute_metrics` 控制 Pipeline 推理中的实例指标计算，阈值使用 `evaluation`。独立评估对预测文件计算指标，需要 `evaluation.csv_path` 和 `evaluation.prediction_dirs`。

离线评估明确使用 CPU。ONNX 导出也明确固定 CPU，并禁用模型 BF16，实际设备、输入尺寸和导出参数会进入快照；导出测试使用 mock 验证参数传递，不等于真实模型导出或 ONNX Runtime 验收。

## Python API

```python
from src.utils.config import resolve_config, model_settings
from src.models.registry import ModelRegistry

config = resolve_config("unet", config_path="configs/unet.yaml", mode="train")
pipeline = ModelRegistry.create_pipeline("unet", config)
model = ModelRegistry.create_model("unet", model_settings(config))
pipeline.setup_model(model)
result = pipeline.train()
```

Pipeline 在构造时完成配置解析；组件创建后修改字典不会自动重建组件。每次实验应创建新的 Pipeline。直接构造模型也使用 Python 默认值，不会读取模型目录 YAML。

## 迁移说明

仓库实验 YAML 已一次性展开旧模型 YAML 中实际继承的参数，保留原有模型与训练设置。产物目录改为 `null`，默认每次隔离保存；原来的显式 `seed: null` 现在真正表示不固定种子。

规范字段：顶层 `device`、`training` 下的 Loader 参数、`training.optimizer.lr`、`csv` 数据参数、`preprocessing`、`checkpoint.save_frequency` / `monitor`。已知旧别名在统一入口转换并警告，新旧值冲突时报错。

清理了没有实际消费者的历史字段，例如 `transform.scale`、`input_channel_selection`、未接入的 RGB augmentation 开关、`loss`/`div_reg` 配置、历史可视化/推理输出字段。`metrics.*` 兼容映射到 `inference.compute_metrics` 和 `evaluation` 阈值。UNet 的可视化开关、频率和样本数量现已明确接入验证回调。

验证命令：

```powershell
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_tests.py
```

覆盖配置优先级、CLI 任意字段覆盖、类型/null/别名/冲突、路径稳定性、实验快照、CPU 小样本训练与实际 Checkpoint 续训，以及既有数据、推理和评估回归。未执行业务数据训练、真实 GPU Backbone 训练或实际 ONNX 导出。
