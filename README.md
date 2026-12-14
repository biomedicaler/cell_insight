# CellInsight

面向细胞图像的模型训练、整图推理、离线评估和 ONNX 导出项目，并提供 Windows 本地 Web Training Workbench 管理现有 Pipeline。Workbench 面向个人、单机单 GPU，采用 React / FastAPI、独立 Worker、SQLite 与本地文件系统。

Workbench Phase 1 已提供配置、任务、实时监控、Checkpoint pin / 恢复和结果查询。**实际 Cellpose SAM ViT-L、BF16 + LoRA、batch size 1 的 GPU 训练 / 安全停止 / full 与 weights-only 恢复已通过。** 验证限于该组合，全参数训练、FP16 AMP 及其他 backbone 尚未验证。详见 [GPU 验证报告](docs/WORKBENCH_G5_CELLPOSE_VALIDATION.md)、[操作手册](docs/WORKBENCH_PHASE1_OPERATIONS.md) 和 [P1-17 验证记录](docs/WORKBENCH_P1_17_IMPLEMENTATION.md)。

## 本地 Training Workbench

使用安装了候选 wheel 及 `workbench` extra 的直接 Conda Python：

```powershell
python -B -m workbench --workspace C:\CellInsight\workspace --enable-task-management --serve-ui
```

打开 `http://127.0.0.1:8765/`，输入启动终端的本地会话密钥。关闭页面 / API 不会取消训练；安全停止、Checkpoint pin 和新恢复 Run 均在 UI 显式操作。源码开发模式及构建候选包见[前端说明](frontend/README.md)。本机 Windows venv redirector 不满足进程身份核验，启动器会明确拒绝，使用直接 Conda `python.exe`。

工作区恢复必须同时保留数据库与运行文件，使用显式离线命令，详见操作手册：

```powershell
python -B -m workbench inspect --workspace C:\CellInsight\workspace
python -B -m workbench backup --workspace C:\CellInsight\workspace --destination D:\CellInsightBackups\snapshot-001
```

备份前完成 / 取消任务、等待资源释放并关闭 API。还原拒绝覆盖，只恢复到原绝对工作区路径。当前提供本地候选包，未发布到外部包仓库。

## 支持范围

| 模型族 | 实现 | 任务 |
| --- | --- | --- |
| Cellpose | SAM / Hiera-SAM2 / DINOv3 | 离线 mask + flow 监督，输出流场与前景概率，重建实例 mask |
| UNet | 经典 UNet / UNetCNNNet | 图像到图像预测，现有任务为 phase → 荧光强度 |

训练与评估统一使用 CSV。W&B 可选，默认关闭。没有旧模型兼容入口；旧配置迁移见 [精简说明](docs/PROJECT_SIMPLIFICATION.md)。

## 目录与职责

```text
train_models.py                  训练命令；配置合并、日志、训练结果
predict.py                       独立推理；不构造训练器或 optimizer
evaluate.py                      对保存的预测进行 CSV 对齐评估
export_onnx/transfer_to_onnx.py    模型网络导出
src/
  dataloader/                    CSV 读取、采样、缓存、变换、共享预处理
  models/                        显式延迟注册；Cellpose / UNet
  pipeline/                      BasePipeline + 两个任务的监督逻辑
  training/                      Checkpoint、权重加载、Scheduler、LoRA、可选 W&B
  inference/                     Predictor；训练后推理和 CLI 共用
  evaluation/                    二值指标、实例指标
  visualization/                 本地比较图及独立绘图进程
  utils/                         配置合并、图像变换、tiling
configs/                         模型运行示例与可选 W&B 元数据
tools/                          CSV 生成/检查、离线 flow 生成和组合
tests/                          unittest 回归测试
```

`tools/` 和 `tests/` 位于项目根目录。模型与 Pipeline 均只有 `cellpose`、`unet` 两个正式注册名。

## 数据与尺寸约定

训练 CSV 至少包含 `image_path`、所配置的 target 列、`split`。`split` 使用 `train`、`val`、`test`；缺列直接报错。路径相对于 `csv.data_root`，未设置时相对于工作目录。

```csv
image_path,flow_path,mask_path,split
images/a.tif,targets/a.npy,masks/a.tif,train
images/b.tif,targets/b.npy,masks/b.tif,val
images/c.tif,targets/c.npy,masks/c.tif,test
```

- Cellpose target：NPY `[foreground_or_mask, dy, dx]`，形状 `[3,H,W]`。训练中 mask 二值化，不把训练 mask ID 当作实例身份使用；flow 监督保留现有乘 5 的约定。
- UNet target：`mask_path` 对应现有强度图；保持归一化后的加权 MSE。额外 flow 约束仍是显式可选的任务实验，不作为基础框架必需能力。
- 实例评估使用原始 `mask_path` 中的实例 label map，不使用训练时二值化的 target 替代实例 GT。
- 训练/验证的 `target_size: [256,256]` 是独立尺寸要求。`enable_augmentation: false` 仍执行确定性中心裁剪/补零；验证不需要打开随机增强。
- 整图推理显式使用 `target_size: null`，然后按模型固定输入尺寸 tiling。不同尺寸图像逐张送入 predictor，`inference.tile_batch_size` 控制网络 tile batch。
- 输入数组采用 HW 或 HWC；验证与独立推理共用确定性通道和归一化逻辑。缺少的通道补零。UNet 依据 `model.n_channels` 使用 1 或 3 通道。

CSV 自动划分工具仍按样本划分；同一视野、同一来源的相关图像需要业务侧预先分组并固定 split，不能把它视为已实现的 group leakage 防护。

## 使用现有环境

本轮验证环境：`C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe`。未安装或升级任何依赖。

依赖定义统一在 [setup.py](setup.py)。`environment.yml` 仅为新环境引导模板，不是当前环境的完整 lock file。SAM2、DINOv3、scellseg 等架构依赖需按所选模型单独准备；缺少它们不会阻止经典 UNet 或模型目录查询。

以下命令在项目根目录执行；`python` 应指向上述环境。示例中的数据、checkpoint 路径需要替换成实际路径。

```powershell
python train_models.py --list-models
python train_models.py --models unet --config configs/unet.yaml --device cuda
python train_models.py --models cellpose --config configs/cellpose_sam2.yaml --device cuda
python train_models.py --models unet --config configs/unet.yaml --resume outputs/runs/RUN_ID/checkpoints/checkpoint_epoch_0010.pth
```

配置优先级：显式 CLI / `--set` > 一份实验 YAML > 稳定的 Python 默认值。模型目录中的 `config.yaml` 是完整模板，不再隐式叠加。每次运行在 `experiment.output_dir` 下创建独立目录，保存输入 YAML、最终配置、命令、代码状态、日志与产物。完整规则和迁移变化见 [配置与实验追溯](docs/CONFIGURATION.md)。`configs/unet_cnnnet.yaml` 显式选择 CNNNet encoder。正式运行前应设置 CSV、预训练权重、训练轮数和实验名称。

任意已定义参数均可通过 CLI 覆盖，例如：

```powershell
python train_models.py --model unet --config configs/unet.yaml --set experiment.name=unet_run001 --set training.batch_size=16 --set training.optimizer.differential_lr.enabled=false --learning_rate 0.0001
```

## 推理

```powershell
python predict.py --model cellpose --config configs/cellpose_sam2.yaml --checkpoint outputs/runs/RUN_ID/checkpoints/best_model.pth --csv data/infer.csv --set inference.save_results=true --output-dir outputs/prediction_run --device cuda
python predict.py --model unet --config configs/unet.yaml --checkpoint outputs/runs/RUN_ID/checkpoints/best_model.pth --images data/a.tif data/b.tif --output-dir outputs/unet_predict --device cuda
```

推理 CSV 只需要 `image_path`，无需 target 或 split；相对路径可配 `--data-root`。输出同名 TIFF 和 `manifest.json`。输入同名冲突、输出覆盖、权重不匹配直接报错。UNet TIFF 为现有归一化 uint8 输出；API 同时返回未量化的预测值。Cellpose 保存整数实例 ID。

独立 API：

```python
from src.inference import Predictor
predictor = Predictor.from_checkpoint("unet", full_config, "model.pth", device="cpu")
result = predictor.predict_image(image_hwc)
```

`full_config` 需包含匹配权重的模型结构与 `pipeline.type`。入口不加载训练数据、不创建 optimizer、不启动 W&B。当前正式推理范围为独立二维图像，不支持三维体数据拼接。

## 评估与导出

```powershell
python evaluate.py --csv data/dataset.csv --split test --mode instance --prediction-dir model_a=outputs/run_a --prediction-dir model_b=outputs/run_b --output-dir outputs/comparison
python evaluate.py --csv data/dataset.csv --split test --mode binary --prediction-dir unet=outputs/unet_predict --output-dir outputs/unet_evaluation --plot-bad-cases
python export_onnx/transfer_to_onnx.py --model unet --config configs/unet.yaml --checkpoint outputs/runs/RUN_ID/checkpoints/best_model.pth --output_dir outputs/export --static_input
```

评估在同一 CSV 样本集比较模型，缺少 GT/预测时直接失败；输出 `metrics.json` 和 `samples.csv`。无置信度的离线实例评估不会输出伪 AP；`jaccard_50` 与置信度排序 AP 分开命名。图表通过不导入 PyTorch 的独立进程生成，避免当前 Windows 环境的 OpenMP 冲突。W&B 标量上传需显式加 `--wandb`。

ONNX 仅导出网络，不包含文件读取、归一化、tiling 和 Cellpose dynamics。固定输入网络应优先用 `--static_input`；本轮未执行真实模型导出及 Runtime 数值对齐，不能把导出脚本存在等同于部署验收通过。

## 离线数据工具

```powershell
python -m tools.create_dataset_csv --help
python -m tools.validate_dataset --csv_path data/dataset.csv --check_images --check_masks --check_flows
python -m tools.mask_to_flows --help
python -m tools.combine_mask_flows --help
```

生成/转换工具会写入输出；检查工具的具体参数可通过 `--help` 查看。本轮没有对业务数据执行这些转换。

## 回归验证

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' tests/run_tests.py
```

测试使用临时数据、小型 CPU 网络和部分 mock；覆盖训练控制流、恢复状态、数据尺寸、权重加载、独立推理、CSV 对齐评估与实际图表生成。详细测试边界与迁移记录见 [精简说明](docs/PROJECT_SIMPLIFICATION.md)。
