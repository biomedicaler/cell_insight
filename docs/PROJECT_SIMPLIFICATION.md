# 项目精简与迁移记录

日期：2026-12-08。工作分支：`wsy_cell`。对照 Git HEAD：`ceb53309ad96a9f4634e5980791a93cd97def595`。

本次直接修改本地工作区，未建立备份目录、兼容副本、新分支或 worktree，未提交或推送。开始时工作区已有未提交的修复和删除；这些既有状态没有被回滚。未修改业务图像、标签或权重文件，未安装/升级依赖，未启动服务或真实训练任务。

## 1. 已执行的业务范围

| 范围 | 当前结果 | 主要位置 |
| --- | --- | --- |
| 模型族 | 仅 Cellpose、UNet | `src/models/registry.py` |
| Cellpose backbone | 保留 SAM、Hiera-SAM2、DINOv3；删除 Specialist | `src/models/cellpose/model.py` 及三个 backbone 文件 |
| UNet 结构 | 保留经典 UNet、UNetCNNNet | `src/models/unet/architecture.py`、`unet_cnnnet.py` |
| CNNNet encoder | 从 Microsnoop 训练工程中抽出必要 encoder；保留 state_dict 结构 | `src/models/unet/cnn_encoder.py` |
| 数据入口 | 仅 CSV；删除 ImageDataManager/COCO 与选择工厂 | `src/dataloader/csv_data_manager.py` |
| 训练任务 | 每个模型族一个正式 Pipeline | `src/pipeline/cellpose/cellpose_pipeline.py`、`unet/unet_pipeline.py` |
| 推理 | 训练后推理和独立 CLI 共用 Predictor | `src/inference/predictor.py`、`predict.py` |
| 指标 | 一个实例指标组件、一个二值指标组件；不再继承训练器 | `src/evaluation/` |
| 实验跟踪 | 一个可选 W&B adapter；关闭时不导入 W&B | `src/training/experiment_logger.py` |
| 数据工具 | 一个 CSV 生成器、一个检查器、一套 flow 生成/组合工具 | `tools/` |
| 回归 | 单一 unittest 入口；移除旧模型和旧数据入口测试，保留有效回归并补充新契约 | `tests/run_tests.py` |
| 部署边界 | 保留 ONNX 网络导出；部署服务尚未实现 | `export_onnx/transfer_to_onnx.py` |

删除了 DeepLab、独立 Cellprob、Hiera MAE、MAE-UNet、Specialist、Microsnoop 独立模型工程；删除 Cellpose 上游重复训练/CLI 程序、重复 transforms、旧推理脚本、FFT/诊断分支、失效 data engine 入口、一次性清理/重命名/抽样脚本、旧 Docker 空壳、历史 `nohup.out`。EMA/HPO 和 data engine 的既有删除状态保持退出。

Cellpose dynamics、flow 生成、mask 过滤等任务必需算法仍保留。`src/models/cellpose/metrics.py` 仅保留 stitching 使用的 overlap helper，不再提供第二套公开实例评估接口。

## 2. 结构变化

```mermaid
flowchart LR
    CSV[CSV manifest] --> DM[CSVDataManager / CSVDataset]
    DM --> PP[尺寸处理与预处理]
    PP --> TASK[Cellpose 或 UNet 监督逻辑]
    TASK --> ENGINE[BasePipeline]
    REG[延迟加载 ModelRegistry] --> MODEL[Cellpose / UNet]
    MODEL --> ENGINE
    ENGINE --> CKPT[CheckpointManager]
    CKPT --> PRED[Predictor]
    IMG[图像或 image_path CSV] --> PRED
    PRED --> ART[预测 TIFF + manifest]
    ART --> EVAL[CSV 对齐评估]
    EVAL --> PLOT[独立绘图进程]
    CKPT --> ONNX[网络 ONNX 导出]
```

取消了目录扫描自动注册、元类注册和 AutoModelFactory 转发层。列出模型、读取配置不会导入全部模型及可选 backbone。新模型扩展只需实际实现和明确的注册目录，不引入额外框架。

对照 HEAD，`src/` 的 Python 文件从 **123 个变为 47 个**，物理行数从 **42,021 变为 12,071**。这里统计所有实际 `.py` 文件，包含注释、空行、`__init__.py`，也包含本轮开始前已有的未提交修复；不能把所有差异都归因于本轮。

## 3. 必须注意的迁移

| 原入口/配置 | 当前入口/行为 |
| --- | --- |
| `w_cellpose`、`wandb_cellpose`、`cellpose_v2` | `pipeline.type: cellpose` |
| `w_unet`、`wandb_unet` | `pipeline.type: unet` |
| `new_cellpose_pipeline.py`、`new_unet.py` | 各自唯一的 `cellpose_pipeline.py`、`unet_pipeline.py` |
| `AutoModelFactory` / 自动发现 | `ModelRegistry.create_model/create_pipeline` |
| `InstanceMetricPipeline` / `InstanceSegMetricsTorch` | `InstanceMetrics`，通过组合使用，不继承 BasePipeline |
| 根目录 `prediction.py` | `evaluate.py --csv ... --prediction-dir NAME=DIR`；参数已经改变 |
| `inference/cellpose_infer.py` | `predict.py`；没有硬编码图像或 checkpoint 路径 |
| `new_generate_dataset_csv.py` | `python -m tools.create_dataset_csv` |
| `test_dataset_csv.py` | `python -m tools.validate_dataset` |
| `mask_to_flows.py` / `combine_mask_flows.py` | `python -m tools.mask_to_flows` / `tools.combine_mask_flows` |
| `configs/unet_run1.yaml` / `unet_run2.yaml` | `configs/unet_cnnnet.yaml` / `unet.yaml` |
| `--data_dir` | CSV 的相对路径根目录 `csv.data_root` |
| 多套 pytest 配置、生成测试文档脚本 | `python tests/run_tests.py` |

没有保留兼容别名或旧文件副本。外部脚本和旧 YAML 应按表更新。

模型内层参数结构未为“架构先进”而重写；权重加载仍支持已识别的 `module.`、`_orig_mod.`、`model.`、`net.` 前缀及常见 checkpoint 包装。不能保证跨 backbone、通道数或网络结构的权重兼容；不匹配会明确失败。旧 UNet 3 通道 checkpoint 应保持 `n_channels: 3`，不能直接套用新的单通道默认配置。

运行示例移除了个人 Linux 路径和历史 run 的自动恢复设置。默认 UNet 为经典结构，默认关闭 W&B、历史 checkpoint 自动加载和训练后自动推理。选择 CNNNet/Hiera/DINO 时仍需补全真实数据、模型依赖与预训练权重。删除旧参数不代表自动猜测用户的实验意图。

## 4. 保留与明确化的业务行为

### 4.1 数据、loss 与尺寸

- 继续使用离线转换好的 mask/flows。Cellpose target 第 0 通道二值化，后两通道为 flow；训练不是根据实例 ID 在线重算 flow。
- Cellpose 保留实际运行的 MSE flow + BCE 前景概率监督及语义忽略区域逻辑。
- UNet 保留现有加权 MSE，移除没有参加 loss 的占位 SSIM/gradient 指标和无效 alpha 参数。冻结辅助模型的可选 flow loss 仍保留，不列为框架必需能力。
- `enable_augmentation=False` 不取消固定尺寸裁剪。验证仍中心裁剪/补零为 256×256；整图推理单独使用 `target_size=None`。
- CSV 缓存支持 Windows spawn 序列化，不传递 RLock 或复制已缓存图像。

### 4.2 推理

`Predictor.predict_image` 接受原图，`predict_tensor` 接受已归一化的 BCHW。共享确定性预处理与网络 tiling，不要求 target、训练 split 或 optimizer。

Cellpose 保留 flow dynamics 后处理。UNet 保留 128 像素上下文 padding 和已有归一化输出，但网络前向改为 tile 处理，因此**旧的整张 UNet 前向与新 tile 前向在 tile 边缘可能有数值差异**，真实图像质量和吞吐需单独对比。正式入口仅支持独立二维图像；3D/stitch 参数会报错。

原 Cellpose v2 的多线程队列 GPU/CPU/IO 重叠处理改成顺序、逐输入 batch 的执行。这样去掉队列关闭和异常传播复杂性；**没有声称吞吐更高**。GPU tile batch 仍可配置。内部 tiler 仍会为当前图片收集 tiles，不是无限大图像流式处理器。

API 支持传入明确加载的辅助模型用于既有级联实验；独立 CLI 不会隐式创建级联模型。不要把可选实验扩充成基础任务框架。

### 4.3 评估和日志

- 实例评估组件独立于训练器；label map 与 raw logits 的职责分离。
- 离线比较以 CSV 固定样本集为准；缺预测/GT、同名输出冲突直接报错，不静默比较不同样本集合。
- 无置信度时不输出 AP；`jaccard_50` 和排序 AP 的含义分开。
- 二值指标复用既有混淆矩阵累计逻辑，避免为了 TP/FP/TN/FN 引入完整指标库。Hausdorff 仍为可选依赖路径，未在本轮验收。
- W&B 通过一个 adapter 按需加载。训练日志、配置/结果 JSON、预测 manifest、评估 CSV/JSON 不依赖 W&B。
- 当前环境的 PyTorch/Matplotlib 同进程绘图出现 OpenMP 原生冲突。离线绘图改为不导入 PyTorch 的独立进程；实际 summary、distribution 和案例图均已生成验证。未设置 `KMP_DUPLICATE_LIB_OK`，未修改环境 DLL。

## 5. 实际验证记录

使用环境：`C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe`。

已观察版本：Python 3.13.5、PyTorch 2.7.1+cu128、NumPy 2.1.2、W&B 0.21.1、protobuf 6.33.6。SAM 与 SAM2 模块可发现；DINOv3、scellseg 未安装。本轮未修改依赖。

| 验证 | 结果 | 边界 |
| --- | --- | --- |
| `python tests/run_tests.py` | 48 项通过，0 失败、0 跳过 | 小型 CPU 回归，不是真实业务训练 |
| 增强后的错误案例绘图定向测试 | 1 项通过 | 实际保存 `case_00000.png`、summary、distribution |
| 8 个用户命令入口 help/list | 全部返回 0 | 未执行 flow 转换、训练、导出任务 |
| Python AST | 剩余代码可解析 | 不等价于运行覆盖 |
| 删除后引用检查 | 检查正式模型、Pipeline、数据入口 | 历史审计文档保留旧证据路径并标注历史性 |
| `git diff --check` | 无 diff 格式错误 | Git 仍提示少量既有文件 LF/CRLF 自动转换 |

回归覆盖 checkpoint/RNG/epoch/global step 状态、最佳权重路径迁移、权重零匹配与形状失败、配置覆盖、空验证集、256 裁剪与完整 target、离线 flow 二值监督、Windows worker、两个正式 task 的可选依赖隔离、经典 UNet CPU forward、真实临时 checkpoint 的独立推理 CLI、整图形状、实例 ID 保存、同样本评估、二值指标及图表。

Cellpose postprocess 契约测试使用小型模型与 dynamics mock，**没有证明真实 SAM/Hiera/DINO 权重的预测质量**。独立推理 CLI 的集成测试用小型替身网络，验证路径/权重/预处理/结果闭环，而非业务精度。

## 6. 当前还没有完成的企业交付条件

| 事项 | 状态与下一步 |
| --- | --- |
| 真实 Cellpose / UNetCNNNet / DINO 回归 | 使用实际数据和对应权重验证 loss、推理结果及显存；CNNNet/DINO 当前缺依赖 |
| UNet 整图与 tile 质量对比 | 在固定样本集比较边缘和拼接处，决定 overlap 与 tile size |
| GPU AMP、LoRA、长任务恢复 | 本轮没有跑真实训练；不能用 CPU 控制流测试替代验收 |
| ONNX Runtime 对齐 | 已保留导出和加载入口；尚未执行真实导出及 PyTorch/ORT 数值对齐 |
| 数据划分的业务防泄漏 | 现有工具缺少视野/批次分组约束，需固定 group split 和数据版本 |
| 生产部署 | 尚无 serving API、部署镜像、健康检查、限流和资源隔离；先确定模型输入输出与 artifact 后再做 |
| 严格实验复现 | checkpoint 状态保存有回归；依赖 lock、persistent worker 随机过程、跨 GPU 非确定性仍需专项验收 |
| 长期可靠性 | 梯度累积尾批归一化、指标按 batch 平均等既有训练细节仍值得用真实训练场景复核；本轮未宣称完成所有算法审计 |

优先亲自查看三条链：**CSV → crop/target → task loss**，**checkpoint → Predictor → TIFF**，**CSV 样本对齐 → 指标与案例图**。这三条链稳定后再增加部署服务。当前无需引入 HPO、EMA、MAE 预训练平台、模型中心、分布式调度或新的通用框架。
