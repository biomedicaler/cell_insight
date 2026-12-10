> **历史审计快照说明（2026-12-08）：** 下文记录大规模精简前的代码状态，原行号和部分路径已因删除/合并失效，不应作为当前能力清单使用。当前结构、迁移和验证结果见 [项目精简记录](PROJECT_SIMPLIFICATION.md) 与 [README](../README.md)。保留本文用于追溯审计依据，没有保留旧业务代码副本。

# AI Model Training Pipeline 功能审计与能力评估

## 0. 审计基线、方法与结论边界

| 项目 | 记录 |
| -- | -- |
| 日期 | 2026-12-08，Asia/Shanghai |
| 仓库 | `C:\Users\CellS\Desktop\week_report\20261207\cell_insight` |
| 分支 / HEAD | `wsy_cell` / `ceb53309ad96a9f4634e5980791a93cd97def595` |
| 审计对象 | **当前未提交工作树**，不是仅审计 HEAD，也不是对历史版本的认证 |
| 初始状态 | 多处业务代码已有修改；`run_hpo.py`、`train_model_hpo.py`、`src/training/ema.py` 及整个 `data_engine_workflow/` 的已跟踪文件处于删除状态；报告、权重加载辅助模块和审计回归测试尚未跟踪 |
| 本轮授权 | 用户确认允许更新已存在的本报告；其他文件不得修改 |
| 审查方式 | 文件阅读、文本搜索、实际调用链追踪、Git 状态和文件摘要检查；读取环境包元数据，不导入项目运行 |
| 未执行 | 训练、推理、测试、模型下载、导出、依赖安装、应用或服务启动；报告中的建议均未实施 |

本报告按“项目理解 → 功能盘点 → 核心实现复核 → 综合评价”完成。代码证据采用相对路径链接与当前工作树行号；第三方复核必须同时取得这些未提交文件，单独 checkout 上述 HEAD 无法得到同一审计对象。

**状态定义：**COMPLETE＝在该行限定的职责和输入范围内，静态代码形成完整链路；PARTIAL＝已实现但有实质限制；BASIC＝具备基础能力，工程保障较少；PLACEHOLDER＝入口存在但实际为空操作；MISSING＝在限定的项目主流程及相关工具中未找到实现；UNVERIFIED＝当前证据不足。COMPLETE 不等于所有真实模型、数据、硬件组合已通过运行验收。MISSING 不自动意味着应该开发。表格中“通用”仅指可供本项目多个任务复用。

### 0.1 与既有报告、历史测试的区别

1. **现有数据引擎已经不在工作树中。** `scripts/run_data_engine.py:15–27`、`scripts/run_cached_cellpose_inference.py:13–17` 仍导入 `data_engine_workflow`；`tests/test_data_engine_workflow.py:10–32` 与 `tests/test_audit_regressions.py:423` 也保留引用。当前仓库不能提供这些模块，不能再把缓存推理、稳定性分桶、自动选样等历史数据引擎功能列为现有能力。删除是否符合后续产品规划不作推断；本报告不建议默认恢复它。
2. 同一聊天中，**在删除数据引擎之前**，使用 `cellspace_wsy` 运行审计回归集得到过 **28 tests / OK**。这是历史证据，本轮没有重跑；当前残留导入使该结果不能直接沿用为当前工作树全通过的证明。不存在本轮“测试通过率”或“覆盖率”结果。
3. 本轮只读包元数据：Python 3.13.5、PyTorch 2.7.1+cu128、NumPy 2.1.2、W&B 0.21.1、protobuf 6.33.6、PEFT 0.18.1、timm 1.0.25；未找到 pytest、piq、scellseg 的 distribution 元数据。元数据不等于运行成功；此前确有 piq/scellseg 导入提示。
4. 业务前提：用户离线生成 mask 与 flows 组合 target；训练前景通道二值化符合任务定义，不要求该通道保留实例 ID。实例指标需另有原始实例 GT。固定输入尺寸为 256×256 的任务，val 必须裁剪或补边；这不属于随机增强。EMA、HPO 已主动移除；级联算法属于实验 idea，不作为 Pipeline 必备能力。

## 1. 项目整体功能架构与定位

### 1.1 实际架构

项目是**面向细胞图像分割与重建预训练的模块化 PyTorch 训练框架**，具备部分可复用的 AI Training Pipeline 能力。它超过基础脚本集合，但尚不是任意任务通用平台，也不是具备任务调度、资源配额、实验数据库和模型生命周期服务的完整训练平台。

技术栈以 Python / PyTorch 为核心；pandas、NumPy、OpenCV、tifffile、YAML 支撑数据与配置；模型分支包含 SAM、Hiera、DINO、UNet、DeepLab、MAE 等；W&B、PEFT、ONNX 为可选集成。模型目录存在不代表当前环境均能构建、训练或导出。

```mermaid
flowchart TD
    CLI[train_models.py: YAML + CLI] --> FACTORY[AutoModelFactory / ModelRegistry]
    FACTORY --> MODEL[模型包装器与 backbone]
    FACTORY --> TASK[任务 Pipeline]
    TASK --> BASE[BasePipeline 公共训练循环]
    BASE --> MANAGER[DataManagerFactory]
    MANAGER --> DATA[CSV / Image / LiveCell COCO]
    DATA --> PROCESS[通道、归一化、裁剪、增强、采样]
    PROCESS --> STEP[prepare_data → forward → task loss]
    STEP --> BASE
    BASE --> VAL[独立 val loader / eval / no_grad]
    BASE --> CKPT[CheckpointManager / 训练状态]
    BASE --> LOG[本地日志、结果 JSON、可选 W&B]
    CKPT --> RESUME[epoch 边界续训]
    RESUME --> BASE
    BASE --> SELECT[可选 run_inference / current、best、显式权重]
    SELECT --> INFER[已实现的任务推理入口]
    INFER --> TILE[Cellpose 分块、融合、flows 后处理]
    TILE --> METRIC[实例 GT、指标、可视化、结果保存]
    MODEL --> EXPORT[独立 ONNX 导出脚本]
```

| 层次 | 实际责任与证据 | 边界 |
| -- | -- | -- |
| 入口 / 配置 | [train_models.py:59、112、408][entry]：合并配置、CLI 覆盖、模型序列与结果保存 | 进程脚本，不是任务服务 |
| 注册与发现 | [registry.py:112、135][registry]、[auto_discovery.py:56][discovery]：注册、导入发现、实例化 | 某些可选依赖导入失败只告警；发现成功不等于训练验收 |
| 数据适配 | [data_manager_factory.py:19][dm-factory]：三类 manager；Dataset 返回 image、label 和路径元数据 | 数据契约仍有任务差异，不能任意替换 |
| 训练控制 | [base_pipeline.py:727、750、1028][base]：公共更新、验证、恢复、回调 | BasePipeline 职责较宽，但已有可用扩展点 |
| 任务实现 | `src/pipeline/cellpose/`、`unet/`、`deeplab/`、`hiera_mae/`、`mae_unet/` | 输入、loss、输出、推理覆盖程度不同 |
| 支撑能力 | `src/training/`、`src/evaluation/`、`src/visualization/`、`src/utils/` | 训练状态和加载校验已有复用；指标与可视化存在多套实现 |
| 独立工具 | [prediction.py:529][prediction]、[诊断脚本:76、317][diagnose]、[ONNX 导出:277][export]、离线 target/CSV 脚本 | 需要显式执行，不会由训练入口自动完成 |

### 1.2 入口能力不能互相代替

| 入口 | 静态确认的用途 | 不应推断的能力 |
| -- | -- | -- |
| `cellpose` | `CellposePipeline.prepare_data/compute_loss/inference_dataset` 接入训练、分块推理与 mask 保存，见 [136、292、363 行][cp] | 不代表任意 DataManager 的整图推理契约都一致 |
| `wandb_cellpose` | 通过协作式 `super()` 组合 Cellpose 与实例 W&B 层，见 [25–29 行][wcp] | W&B 服务连接与实际 GPU 训练本轮未验证 |
| `w_cellpose` | 专用 flow loss、语义忽略区域、验证与可视化；[new_cellpose_pipeline.py:113、393、523][newcp] | `inference_dataset:457` 只发警告，状态为 PLACEHOLDER；不能承诺训练后自动导出实例预测 |
| `cellpose_v2` | 专门的实例推理、指标与可视化，[216、329 行][cpv2] | `compute_loss/validate_epoch` 明确拒绝训练，是用途约束，不是缺少训练 loop |
| `mae` / `mae_unet` | 各自实现重建训练与验证；[Hiera MAE:168][mae]、[MAE UNet:259、327][mae-unet] | MAE forward 内计算 loss，不能因公共 `compute_loss` 拒绝调用就判为无 loss |
| 数据引擎两个 scripts | 残留 CLI 文件引用已删除包 | 当前仓库功能链断开，不能标为 COMPLETE |

## 2. 一次训练任务的实际执行流程

1. **确定配置。** `train_models.main → train_single_model` 读取模型默认 YAML 和用户配置，经递归覆盖及 CLI 参数定稿，统一 device、batch size、checkpoint 和 resume 参数。组件构造在此之后，避免构造时缓存旧值。[entry:59、112、291][entry]
2. **建立任务与数据层。** 工厂构造任务 Pipeline；BasePipeline 设置随机种子、设备、AMP、累积步数、数据 manager、调度配置与 CheckpointManager。CSV manager 创建三个 split；第二数据源只混入 train，val/test 不混入。[base:31、142][base]；[csv_data_manager.py:156][csv-manager]
3. **读取并准备样本。** CSV 依照显式路径读取图像与 target，进行通道构造、归一化、空间变换，返回 Tensor 与元数据。flow target 是三通道 `[前景, flow_y, flow_x]`；实例 GT 路径作为独立字段保留。val 采用确定性中心裁剪/补边，训练增强按任务配置启用。[csv_dataset.py:277、391、455、625][csv]
4. **构建模型并设置更新器。** `setup_model` 将模型移至设备，可选 PEFT LoRA / torch.compile；构造 Adam、AdamW 或 SGD，可按参数前缀做 encoder/decoder 差分 LR；建立 scheduler，然后加载待恢复的模型、optimizer、scheduler。[base:1028–1126][base]
5. **恢复运行状态。** `_load_pending_checkpoint` 得到 epoch+1；`train` 在训练开始回调后恢复 Scaler、global step、历史、patience、best 指标/路径、Python/NumPy/Torch/CUDA/loader RNG。旧 Checkpoint 缺字段会告警；它不是任意 batch 的精确暂停快照。[base:204、318、342、799][base]
6. **训练更新。** 设置 epoch，任务 `prepare_data → model → compute_loss`（MAE 可重写 train_step），autocast 前向、loss 反向、梯度累积、可选裁剪、optimizer/Scaler 更新、global step 和可视化回调。[base:727、844][base]
7. **验证与选择。** 按频率进入 val 的 eval/no_grad 任务 loss；验证集为空不产生伪造的零 loss。scheduler、early stopping 和 best 选择使用实际返回指标；公共实例层不将 flow/logits 强转实例标签算分。中心 256×256 的 val loss 不等于整图实例指标。[base:562、778、905][base]；[instance_metrics_pipeline.py:473][imetrics]
8. **保存与清理。** 保存 best、周期及配置要求的末 epoch 文件；模型权重或 LoRA adapter 引用、优化器、调度器、配置和训练状态一起保存；普通旧 checkpoint 按数量清理。[checkpoint_manager.py:76、148、367][ckpt]
9. **完成与可选推理。** 回调收尾，按 `run_after_train` 决定是否推理。推理选择 current / 本次训练历史的 best / 显式路径，再调用任务实现。`w_cellpose` 在此没有实际数据集推理。入口成功返回后写 `training_results.json`；失败返回错误字典，当前 CLI 未将部分失败统一变成非零退出码。[base:1013、1195、1213][base]；[entry:330、351、618][entry]

## 3. 十个核心模块的功能状态

### 3.1 Dataset Management

#### A. 功能清单

| 功能 | 实现状态 | 实际实现方式 | 代码位置 | 完成度评价 |
| -- | -- | -- | -- | -- |
| 数据源注册 / 导入 | COMPLETE | 工厂选择 csv、image、livecell_coco manager | [data_manager_factory.py:19、26][dm-factory] | 项目内通用入口已接入 |
| CSV 解析和读取 | COMPLETE | pandas 清单、配置化 image/target 列、相对根目录、元数据列 | [csv_dataset.py:151、259、929][csv] | 显式清单路径完整；不负责发现隐藏数据问题 |
| 目录图像 / 标注匹配 | BASIC | 预划分目录、文件扩展名、label_suffix 与 label_dir | [image_data_manager.py:85、182][image-manager]；[image_dataset.py][image] | 适合约定命名；不是通用标注修复器 |
| 图像与 target 格式 | PARTIAL | TIFF、OpenCV 可读图像、mask；flow 为三通道 NPY | [csv_dataset.py:277、391][csv] | 任意维度/多页 TIFF 语义不保证；flow shape 有检查 |
| COCO 标注 | PARTIAL | 多边形、bbox 前景合并，RLE 分支尝试 pycocotools | [coco_dataset.py:73][coco] | 输出二值前景；不保留实例 ID；标准 RLE dict 兼容性待验证 |
| 完整性与标注检查 | BASIC | 必需列、split、读取失败、flow 通道、COCO batch 一致性校验 | [csv_dataset.py:202、391、929][csv]；[coco_dataset.py:250][coco] | 没有启动前全量形状、NaN、重复和标注质量报告 |
| Train / Val / Test | COMPLETE | CSV 强制 split；目录 manager 使用预划分目录 | [csv_dataset.py:929][csv]；[csv_data_manager.py:191、204、223][csv-manager] | 对已正确标注 split 的数据成立；不能证明无泄漏 |
| 离线清单生成 / 划分 | PARTIAL | 扫描、名称匹配、预划分识别或按行随机/分层划分 | [new_generate_dataset_csv.py:257、324、415][csv-tool] | 独立工具；未保证同井/同序列分组隔离 |
| 多数据源 / 合并 / 采样 | PARTIAL | 主次 CSV ConcatDataset、WeightedRandomSampler、按 cell_type 子采样 | [csv_dataset.py:760、1045、1090][csv] | 两源混合有实现；不是任意多源/多任务调度系统 |
| 统计 / 可视化 | BASIC | 样本数量、采样/缓存信息；任务层抽取图像可视化 | [base_data_manager.py:129][base-dm]；[instance_wandb_pipeline.py:142][iwandb] | 不等同于完整 dataset profiling |
| 数据版本 / 可追溯清单 | BASIC | 配置和 CSV 路径、样本 metadata | [csv_dataset.py:214、711][csv]；[entry:330][entry] | 没有不可变数据 manifest、内容摘要和版本绑定 |
| 泄漏防护 | MISSING | 主流程过滤 split，未核查路径/组 ID 跨 split、跨源交集 | [csv_dataset.py:929、1090][csv]；[csv-tool:415][csv-tool] | 未确认真实数据已泄漏；是缺少防护，不是已发生事故 |

#### B. 模块能力评价

CSV + 离线 flow 路径最贴近当前需求，具备训练输入闭环。目录和 COCO 是额外适配器，支持范围不应与 CSV 等同。数据健康主要依赖清单制作与人工约定；`BaseDataManager.validate_data` 只检查 loader 和样本数量，不是全面数据审查，也未见主入口把它作为全量训练前质量门禁。

#### C. 优势与不足

- **值得保留：**显式 split、可配置列、训练独立采样、原始实例 GT 路径与 flow target 分离。
- **最值得改善：**启动前检查 image/target 空间一致性、重复与分组交集，保存最终样本清单及内容/版本身份。无需先引入完整数据版本平台。

### 3.2 Data Processing

#### A. 功能清单

| 功能 | 实现状态 | 实际实现方式 | 代码位置 | 完成度评价 |
| -- | -- | -- | -- | -- |
| 图像预处理 / Normalization | PARTIAL | CSV 读取后调用 normalize_img；Image / COCO 有各自路径 | [csv_dataset.py:277、323][csv]；[coco_dataset.py:292][coco] | 有实现，但 COCO 依赖不可用时改用另一归一化公式，不能视为严格等价 |
| Channel Processing | COMPLETE | CSV 将 1/2/多通道构造成 HWC3；train 随机组合，eval 固定组合 | [csv_dataset.py:332][csv] | 对该任务约定完整；不代表任意多通道输入原样保留 |
| 固定尺寸 Crop / Padding | COMPLETE | target_size 非空时，eval 或关闭空间增强均中心裁剪/补零 | [image_dataset.py:156][image]；[csv_dataset.py:455、575][csv] | 图像、mask、flow、可选 semantic_mask 同步；满足 256×256 网络需求 |
| Resize / 随机几何增强 | PARTIAL | train 调用 random_rotate_and_resize；缩放、旋转、翻转及 flow 向量处理 | [csv_dataset.py:479][csv]；[image_dataset.py:180][image]；[transforms.py][transforms] | CSV/Image 已接入；COCO transform 没有同等固定尺寸/随机增强链 |
| 空间增强开关 | COMPLETE | `enable_augmentation=False` 保留尺寸处理；`target_size=None` 才整图返回 | [csv_dataset.py:463、466][csv]；[image_dataset.py:169、172][image] | 仅约束空间分支，不能理解为所有随机性总开关 |
| 光度 / 通道 / 退化增强 | PARTIAL | CSV 通道策略、transform 配置与任务 batch-level degradation | [csv_dataset.py:332、455][csv]；[cellpose_pipeline.py:165][cp] | 控制散布在 Dataset 和 Pipeline；batch-level 由 model.training 与独立 enabled 控制 |
| Sampling Strategy | PARTIAL | repeat、cell_type/weight 子采样、两源有放回混合 | [csv_dataset.py:622、760、1045][csv] | 改变训练分布；weight 不自动意味着 loss 权重 |
| Label Transformation | COMPLETE | 组合 target 拆成前景与 flows；任务 loss 二值化前景 | [new_cellpose_pipeline.py:113、263、393][newcp] | 适用于用户离线 target；训练无需保留实例 ID，不应误报为丢失实例信息 |
| Patch Generation | PARTIAL | 训练在线 crop，推理 tiling；MAE 内部 patch 化 | [net_utils.py:64、182、240][net]；[mae_unet_pipeline.py:241][mae-unet] | 没有通用离线 patch 数据版本系统；当前不必建设 |
| Online / Offline | COMPLETE | 在线 Dataset 处理；独立 mask→flow 和组合 target 工具 | [mask_to_flows.py:100][flow-tool]；[combine_mask_flows.py:110][combine-tool] | 分工清楚；离线工具不会被训练入口自动执行 |
| 数据缓存 | PARTIAL | 内存 LRU，数量/内存预算，返回副本，统计命中 | [csv_dataset.py:25、54、113、230][csv] | 缓存带 RLock；Windows spawn、多 worker 总 RAM 与恢复需验证 |
| Train / Val / Test 隔离 | PARTIAL | main train 调用 manager 切模式，val/test 保持 eval | [base:774][base]；[image_data_manager.py:326][image-manager]；[csv_data_manager.py:280][csv-manager] | 主流程成立；Image manager 初始化 val/test 为 True，绕开模式切换直接使用需谨慎 |
| 整图推理处理契约 | PARTIAL | CSV manager 关闭增强；Cellpose 再直接改 Dataset `_target_size` | [csv_data_manager.py:151、305][csv-manager]；[cp:380][cp] | ImageDataset 使用 transform_config，不识别该字段；不同入口可能仍裁剪，见 F03 |
| 配置复用 | BASIC | YAML transform/preprocessing 与任务专属参数 | [csv_data_manager.py:85][csv-manager]；[newcp:87][newcp] | 缺少统一 schema 与跨入口语义验证 |

#### B. 模块能力评价

当前固定尺寸训练/验证已经具备明确实现。**val 不需要开启随机增强，仍须按 target_size 裁剪/补边**；中心区域评估不等于整图质量。真正未完全统一的是整图推理：关闭 augmentation 本身不会关闭尺寸处理，推理入口必须明确指定整图或 patch 协议。

#### C. 优势与不足

- **值得保留：**确定性 val、图像/target 同步变换、离线生成监督目标、内存有界缓存。
- **最值得改善：**统一少量输入尺寸/通道/归一化契约，明确各增强开关边界；验证多 worker 缓存与 epoch 状态传播。无需更换数据框架。

### 3.3 Model Management

#### A. 功能清单

| 功能 | 实现状态 | 实际实现方式 | 代码位置 | 完成度评价 |
| -- | -- | -- | -- | -- |
| 注册 / 构建 | COMPLETE | 装饰器注册、ModelRegistry、AutoModelFactory 创建 | [registry.py:24、55、112、135][registry] | 主训练入口实际调用，不只是接口 |
| 架构管理 / 多模型 | PARTIAL | 独立模型目录及 YAML；Cellpose 可切 SAM/Hiera/DINO backbone | [cellpose/model.py:149][cp-model]；[registry][registry] | 声明可选模型不等于当前依赖全满足 |
| 预训练加载 | PARTIAL | Cellpose 内置名称解析/缓存或本地权重；任务模型加载器 | [cellpose/model.py:71、90、load_model][cp-model] | Cellpose 指定路径不存在仍告警后继续；DeepLab 捕获加载异常只打印，见 F09 |
| 权重格式 / shape 校验 | COMPLETE | 统一提取 model_state_dict/state_dict/model，前缀对齐，拒绝零参数匹配和 shape 错误 | [weight_loading.py:13、26][weights] | 对已接入 helper 的入口完整；不是所有旧模型入口统一 |
| 恢复与导出严格加载 | COMPLETE | Checkpoint 标准恢复 strict=True，导出也使用校验；诊断脚本接入 helper | [ckpt:285][ckpt]；[export][export]；[diagnose:105][diagnose] | 部分预训练加载允许 partial，会警告而非完整匹配保证 |
| 模型参数统计 | BASIC | BaseModel 统计可训练参数及参数/buffer 字节；W&B 上传 | [base_model.py:39、52、60][base-model]；[iwandb:318][iwandb] | `num_parameters` 实为可训练数，不一定是总参数数 |
| Freeze / Unfreeze | PARTIAL | requires_grad 与 PEFT adapter 参数选择；差分 LR 按前缀筛选 | [base:1039、1076][base]；[lora_utils.py:64][lora] | 无统一按 epoch 解冻策略；是否需要取决于实验方案 |
| LoRA | PARTIAL | PEFT 构建、训练、adapter 保存与加载 | [lora_utils.py:24、83][lora]；[ckpt:126、216][ckpt] | modules_to_save 被读取但未传入 LoraConfig；真实模型续训待验证 |
| 输入输出规范 | PARTIAL | BaseModel forward + 任务 prepare_data/compute_loss/train_step | [base:517、727][base]；[mae:168][mae] | Tensor、tuple、内部 loss 等共存，通过任务适配；不存在单一万能输出协议 |
| 模型版本 | BASIC | 本地权重、配置、epoch 与 Git 源码 | [ckpt:119、148][ckpt] | 未绑定代码/数据摘要，不是版本化 Model Registry |

#### B. 模块能力评价

已有注册与任务适配足以增加同类模型。主恢复路径的校验明显优于直接 strict=False 加载。构建环境、预训练文件存在性、任务/模型组合仍依赖使用者理解；`create_model_with_pipeline` 辅助 API 传 pipeline.config 并调用 set_model，和 CLI 传全配置再 setup_model 的路径不同，不能认为两者完全等价。[registry.py:152–182][registry]

#### C. 优势与不足

- **值得保留：**模型包装器、集中注册、已复用的加载校验与任务适配。
- **最值得改善：**明确支持的 model/pipeline/target 组合和必需权重错误策略；按实际需要验证 LoRA。没有必要先增加复杂模型注册服务。

### 3.4 Training Engine

#### A. 功能清单

| 功能 | 实现状态 | 实际实现方式 | 代码位置 | 完成度评价 |
| -- | -- | -- | -- | -- |
| Training Loop | COMPLETE | epoch/batch、反向、step、global step 与 hook | [base:727、750、844][base] | 适配成功的任务可形成训练闭环；不是本轮真实训练验收 |
| Loss / Multi-loss | COMPLETE | Cellpose flow MSE/2 + 前景 BCE，语义忽略权重；MAE 重建 loss | [newcp:113、393][newcp]；[cp:292][cp]；[mae:168][mae] | 任务专属组合完整；无需统一为大型 loss registry |
| Optimizer / 差分 LR | COMPLETE | Adam/AdamW/SGD，指定 encoder 前缀和 decoder 参数组 | [base:1059–1126][base] | 前缀不匹配时告警，分组需与实际 wrapper 对齐 |
| Scheduler | PARTIAL | 工厂支持 step、cosine、plateau、warmup、Cellpose 等；每 epoch step | [lr_scheduler.py:36、594][lr]；[base:922][base] | 构造失败降为 None；Plateau 固定读取 loss；配置有效性门禁不足 |
| AMP / Mixed Precision | PARTIAL | autocast BF16/FP16，CUDA FP16 使用 GradScaler | [base:51、727、863][base] | 控制链已接入，实际 GPU/模型数值稳定性 UNVERIFIED |
| Gradient Clipping | COMPLETE | FP16 先 unscale，再 clip；普通路径直接 clip | [base:868–884][base] | 正常 optimizer step 前接入 |
| Gradient Accumulation | PARTIAL | 每微批次除 K，完整或最后窗口 step | [base:861、868][base] | 不足 K 的尾窗口仍除 K，更新尺度见 F01 |
| EMA | MISSING | 主集成与模块已按需求删除 | 初始 Git 状态；[base:844][base] | 当前主动不需要，不列为能力欠账 |
| Checkpoint | PARTIAL | best、epoch、保留数量、模型/optimizer/scheduler/附加状态 | [ckpt:76][ckpt] | 正常保存完整；非原子写入，异常可靠性仍有边界 |
| Resume Training | PARTIAL | 模型、optimizer、scheduler、Scaler、epoch、step、RNG、patience、history、best 引用 | [base:204、318、342、799][base] | epoch 边界恢复；未保存 worker RNG、在途 batch、未 step 梯度；旧文件能力较少 |
| Early Stopping | COMPLETE | 指定 monitor/mode/min_delta/patience；空 val 不驱动 | [base:778、937、983][base] | monitor 必须由当前验证器实际返回 |
| 单 GPU / CPU | COMPLETE | device 配置、模型与张量迁移、tiler 读取参数设备 | [base:43、1034][base]；[net:41][net] | 设备选择链已实现；具体硬件性能未测 |
| 多 GPU / 分布式训练 | MISSING | 主训练链未见进程组、DDP、DistributedSampler | [base:1028、844][base]；[csv:1045][csv] | 当前单机需求不要求补齐；模型内部历史代码不算主流程集成 |
| 异常 / 数值控制 | BASIC | 加载错误上抛，best 忽略非有限 metric，训练外层捕获异常 | [ckpt:351][ckpt]；[entry:351][entry] | 无统一 loss/grad 有限值门禁、异常时应急 checkpoint 或 OOM 重试 |
| 效率优化 | PARTIAL | compile、AMP、累积、pin_memory、prefetch、cache | [base:65、1051][base]；[csv:1045][csv] | 实际提速、峰值资源和正确性收益需实测 |

#### B. 模块能力评价

这是项目最成熟的通用能力之一，已具备日常单机训练的主要控制机制。恢复明显超过“仅载入模型权重”，不能将 Scaler/RNG/global step 等重新判为缺失。可靠性尚未达到精确中断恢复或无人值守平台级保证；尾窗口、异常退出、配置降级和实际 Windows worker 路径需要重点验收。

#### C. 优势与不足

- **值得保留：**公共 loop 与任务 loss 分离，完整训练状态快照，best/current 显式选择，空 val 行为清楚。
- **最值得改善：**确认梯度累积尾窗口语义、必要配置 fail-fast、原子保存及真实连续/中断恢复对照。无需替换整个训练框架。

### 3.5 Experiment Management

#### A. 功能清单

| 功能 | 实现状态 | 实际实现方式 | 代码位置 | 完成度评价 |
| -- | -- | -- | -- | -- |
| Experiment ID | BASIC | W&B 可生成 run；本地按 model_name、目录、timestamp 识别 | [iwandb:304][iwandb]；[entry:268、330][entry] | 本地没有统一不可变 run ID；续训未绑定 W&B 原 run ID |
| 配置快照 / 参数记录 | PARTIAL | Checkpoint additional_info.config、结果 JSON、W&B config | [base:964][base]；[entry:330][entry]；[iwandb:308][iwandb] | 已有快照；启动即持久化、数据/代码/环境摘要不完整 |
| 训练日志 | COMPLETE | Python logging、文件/控制台、错误 traceback | [entry:88、351][entry]；[base:929][base] | 日常单进程可用；不是持久任务事件系统 |
| Loss / Metric / LR | PARTIAL | epoch 统计、本地历史、W&B log，任务可记录 loss 分项 | [base:905、989][base]；[iwandb:381][iwandb]；[newcp:113][newcp] | 记录指标取决于所选 Pipeline；差分 LR 不能只靠单个 get_current_lr 完整解释 |
| 耗时 / 吞吐 | BASIC | epoch 秒数、batch 数×batch_size 估算 samples/s、总耗时 | [base:900][base]；[entry:323][entry]；[iwandb:394][iwandb] | 吞吐包含估算且未统一同步 GPU，不是规范 benchmark |
| GPU 资源监控 | UNVERIFIED | 没有项目级资源采样器；W&B SDK 可能提供系统指标 | [iwandb:304][iwandb]；[base:900][base] | 本轮未连接 W&B，不能宣称已记录显存峰值或利用率 |
| 多实验对比 | BASIC | 多模型顺序执行、summary；外部 W&B run 比较；离线 prediction 对比 | [entry:364、585][entry]；[prediction:529][prediction] | 缺统一实验索引与固定评估集合协议 |
| 结果追溯 | PARTIAL | 配置、epoch、metrics、结果 JSON 与权重目录 | [ckpt:119、148][ckpt]；[entry:330][entry] | 同模型复用目录可能覆盖；没有代码 dirty diff 和数据内容身份绑定 |
| 可复现性 | PARTIAL | 随机 seed、cuDNN 设置、训练状态恢复 | [base:117、318][base]；[csv-manager:265][csv-manager] | 不保证依赖、数据和多 worker 状态一致；恢复不等于逐位复现 |
| 标签与备注 | BASIC | W&B tags/name/config；未见统一备注及本地标签索引 | [iwandb:86、304][iwandb] | 足够个人实验命名，团队检索能力有限 |

#### B. 模块能力评价

项目具备实验记录能力，W&B 已通过回调接入，不是只保留 import。薄弱处是本地产物、外部 run、数据与代码版本之间缺少稳定身份关联；没有网络或 W&B 初始化失败时，仍有本地日志与成功结果 JSON，但失败任务的完整配置快照和状态文件不受统一保障。

#### C. 优势与不足

- **值得保留：**可选 W&B、本地结果与配置存档、任务专属分项 loss、统一 global step。
- **最值得改善：**每次运行独立目录与轻量 manifest，记录代码/数据身份、环境及 best 引用。当前不需要实验数据库服务。

### 3.6 Evaluation

#### A. 功能清单

| 功能 | 实现状态 | 实际实现方式 | 代码位置 | 完成度评价 |
| -- | -- | -- | -- | -- |
| Validation / Test 分离 | PARTIAL | 独立 loader；训练只用 val 做选择，test 可独立推理 | [csv-manager:204、223][csv-manager]；[base:905、1292][base] | 结构已分离；数据是否重叠、是否人为根据 test 调参无法静态确认 |
| 验证 loss | PARTIAL | eval/no_grad、任务 loss、batch 平均 | [base:562][base]；[newcp:523][newcp] | 尾 batch 与满 batch 等权；中心裁剪分数不是整图分数，见 F06 |
| Metric Registry | MISSING | 指标通过任务类/继承接入，未见独立动态注册表 | [metric_pipeline.py][metrics]；[instance_metrics_pipeline.py][imetrics] | 当前任务数下不必为形式完整新增 registry |
| 语义分割指标 | COMPLETE | 二值 TP/FP/FN/TN、Dice/IoU/precision/recall，micro/macro | [metric_pipeline.py:72、109][metrics]；[segmentation_metrics.py:73][seg-metrics] | 已实现限定口径；实际验证器是否返回指标取决于任务类 |
| 实例分割指标 | COMPLETE | 实例 IoU 匹配、P/R/F1、PQ/SQ/RQ、Jaccard、逐图和全局统计 | [instance_metrics_pipeline.py:100、207][imetrics] | 输入必须是实例 label map；不能直接用二值前景 target 替代实例 GT |
| AP 与置信度 | PARTIAL | 有 cellprob 时积累实例得分并做 PR 积分；无置信度不返回 ap_50 | [imetrics:147、234][imetrics] | `paper_ap` 仍指逐图 Jaccard 平均，需明确口径，不是所有名称带 AP 都相同 |
| 样本级 / 数据集级 | COMPLETE | per_image_stats、micro/macro、mean/std；在线 success/failed/skipped 计数 | [imetrics:176、207、318、393][imetrics] | 聚合已实现；需关注缺失样本和空图政策 |
| 分组评估 | BASIC | prediction 按模型与指标区间分析；metadata 可供分组 | [prediction:529][prediction]；[csv:214][csv] | 未见训练主流程按来源/井/细胞类型统一输出分组表 |
| 预测可视化 | PARTIAL | W&B 图像/拼图、mask/flow/频率图；独立可视化函数 | [iwandb:142、374][iwandb]；[newcp:523][newcp]；`src/visualization/` | 已有任务实现，抽象 visualization hook 本身不算成品 |
| 错误案例分析 | BASIC | flow endpoint dispersion、GT/pred flow 与概率组合诊断、离线对比 | [diagnose:199、229、317、446][diagnose]；[prediction][prediction] | 可辅助科研判断，不是统一自动根因分析服务 |
| 模型 / Checkpoint 横向对比 | PARTIAL | 离线读取各模型预测目录并统计 | [prediction.py:529–590][prediction] | 不同模型各自跳过缺失文件，可能形成不同有效样本集合 |
| 鲁棒性 / 泛化评估 | BASIC | test split、变换/TTA 工具和任务增强可支持人工实验 | [net:64、240][net]；[tta.py:7][tta]；[base:1292][base] | 无当前可用的统一扰动 benchmark；已删除数据引擎不能计入 |
| 模型性能测试 | UNVERIFIED | 有运行耗时与吞吐日志，无统一 benchmark 实测 | [base:900][base]；[net:240][net] | 本轮无 latency、memory、accuracy 或收敛结果 |

#### B. 模块能力评价

实例评估有实际匹配与聚合实现，不应误判为只有接口。训练 val loss、整图实例指标、逐图宏平均和全数据微平均属于不同协议。当前最大的评估风险不是指标不够多，而是有效样本集合、空图处理、输入空间范围及 AP/Jaccard 名称需要一致说明。MAE val 仍传入 mask_ratio，由模型的掩码策略决定随机性；确定性空间裁剪不能保证重建验证逐位确定。[mae:190–222][mae]

#### C. 优势与不足

- **值得保留：**正确区分 flow loss 与实例 ID 指标、显式置信度依赖、在线计数和逐图统计。
- **最值得改善：**固定评估集合、明确样本失败政策，样本加权 val loss，输出评估配置与指标定义。无需追求不相关任务的指标大全。

### 3.7 Model Artifact & Registry

#### A. 功能清单

| 功能 | 实现状态 | 实际实现方式 | 代码位置 | 完成度评价 |
| -- | -- | -- | -- | -- |
| Checkpoint 保存 / 清理 | PARTIAL | epoch 命名、best 独立、数量保留，清理对应 LoRA 目录 | [ckpt:76、367][ckpt] | 正常路径完整；直接写目标文件，不是事务或原子保存 |
| Best / Latest / Final | PARTIAL | best_model.pth；按 epoch 查 latest；配置保存末 epoch | [ckpt:108、311、322][ckpt]；[base:970][base] | 无固定 final 文件也不必强求；提前停止点不保证额外保存 final |
| Best 引用恢复 | COMPLETE | 保存 best 自引用或相对引用，按恢复来源目录解析 | [ckpt:148–164][ckpt]；[base:342、1195][base] | 新状态支持目录搬迁和无改善续训；旧文件缺引用时要求显式指定 |
| 模型元数据 | BASIC | epoch、metrics、config、LoRA 标记、附加训练状态 | [ckpt:119、148][ckpt] | 缺统一 schema 版本、权重摘要和数据/代码身份 |
| 模型与实验关联 | PARTIAL | 配置与输出目录关联 | [entry:268、330][entry]；[base:964][base] | 没有独立 run/model ID 外键，复用目录容易混淆 |
| 加载兼容性 | PARTIAL | 公共 key/shape 检查、LoRA adapter 目录、旧 RNG tuple 兼容 | [weights:26][weights]；[ckpt:210][ckpt]；[base:365][base] | LoRA 依赖相容基础模型与参数集合；不是跨架构自动迁移 |
| 模型导出 | PARTIAL | 独立 ONNX 脚本构建模型、严格载入、dummy forward、dynamic axes | [export:277][export] | 有真实 torch.onnx.export 调用；未包含完整前后处理，未验证 Runtime 数值一致 |
| 版本化 Registry | MISSING | 当前是本地文件与 Git 源码管理 | [ckpt][ckpt]；[entry][entry] | 不必马上建设服务；优先轻量 manifest |
| 模型回滚 | BASIC | 使用显式 checkpoint 路径重新加载 | [base:1195、1213][base] | 手工选择旧模型，不是线上自动回滚 |
| 生命周期管理 | MISSING | 无候选/验收/发布/归档状态机 | [ckpt][ckpt] | 当前研究训练需求不要求此类平台功能 |

#### B. 模块能力评价

本地训练产物管理已具备实用基础，尤其 best 与 resume 的关联已实现。最值得改善的是身份、写入可靠性与旧目录复用，而不是补一个名为 Registry 的复杂服务。加载兼容性不等于任意 checkpoint 可信或任意架构相容；本报告仅评价本项目正常产物路径。

#### C. 优势与不足

- **值得保留：**best/周期文件分工、受控清理、训练状态附带保存、可迁移引用。
- **最值得改善：**独立 run 目录、manifest、原子文件替换、必要时实际 LoRA/ONNX 对照验收。

### 3.8 Inference

#### A. 功能清单

| 功能 | 实现状态 | 实际实现方式 | 代码位置 | 完成度评价 |
| -- | -- | -- | -- | -- |
| 统一推理调度入口 | PARTIAL | run_inference 切 manager 模式、选 split、调用任务 inference_dataset | [base:1213、1292][base] | 调度统一，任务实现不齐；w_cellpose 是 PLACEHOLDER |
| 权重选择 | COMPLETE | 显式参数 > inference.checkpoint_path > current/best | [base:1195][base] | 不再回退到训练初始化路径；缺失 best 明确报错 |
| Batch Inference | PARTIAL | DataLoader batch 与 tile batch | [net:240][net]；[cp:363][cp]；[cpv2:329][cpv2] | 默认 collate 要求同尺寸；不能由 tile batch 解决上游异尺寸 stack |
| 大图分块与融合 | COMPLETE | 切 tile、重叠融合、分批前向、恢复输出空间 | [net_utils.py:64、182、240][net] | Cellpose 路径真实接入；输入契约和边缘行为仍需真实样本验证 |
| 预处理一致性 | PARTIAL | 主推理重用 Dataset；Cellpose 单独覆盖空间大小 | [csv-manager:301][csv-manager]；[cp:380][cp] | 归一化可复用，Image/CSV 尺寸开关不同；不能宣称所有入口完全一致 |
| 模型推理 / 后处理 | COMPLETE | no_grad/eval、flow/概率拆分、动力学生成实例 mask | [net:41][net]；[cp:220、328、363][cp] | 对已实现的 Cellpose 任务完整；3D/stitch 不由本次静态检查认证 |
| 参数管理 | BASIC | pipeline.config / inference / model.bsize 等 YAML 参数 | [cp:39][cp]；[cpv2:117][cpv2] | 有可配置阈值、tile 等；来源分散，需入口约束 |
| 结果保存 | PARTIAL | 按 image stem 写 TIFF，可写原图附近或指定输出目录 | [cp:699–746][cp]；[cpv2:606–628][cpv2] | 同名来源可能覆盖；未检查 imwrite 布尔结果，见 F02 |
| 后处理 / IO 并行 | PARTIAL | GPU 主线程、CPU 后处理线程、有界队列、IO 线程、错误事件与清理 | [cp:399–628][cp]；[cpv2:352–556][cpv2] | 真正有资源协调；错误退出可靠性、速度与峰值内存待测 |
| 耗时 / 资源统计 | BASIC | 后处理时长、任务日志、可选 W&B 推理时间 | [cp:280][cp]；[iwandb:506][iwandb] | 无统一 warmup/P50/P95/显存峰值报告 |
| 独立诊断入口加载 | COMPLETE | 诊断脚本调用公共 load_model_weights，禁止零匹配“成功” | [diagnose:76–105][diagnose] | 当前文件存在；不能把已删除数据引擎的历史加载修复算成当前能力 |
| 重复实现控制 | PARTIAL | tiler/加载 helper 共用；Cellpose 与 V2 的线程流水线、保存等仍重复 | [cp:363][cp]；[cpv2:329][cpv2] | 用途不同不等于应合并，先保持契约测试一致 |

#### B. 模块能力评价

Cellpose 的分块推理与实例后处理是较成熟的任务能力，但“有统一入口”不等于每个注册 Pipeline 都能推理。当前最需要明确的是固定尺寸验证与整图推理边界、异尺寸 batching、输出文件身份。网络只接收 256×256 并不要求原图被永久丢弃到中心块；完整图像推理应由已有 tiler 分块完成。

#### C. 优势与不足

- **值得保留：**现有 tiling、按真实参数设备前向、在线指标、有界后处理和 IO 队列。
- **最值得改善：**复用同一尺寸/预处理协议，输出绑定样本身份与 run，声明训练专用入口。无需重复实现新的推理引擎。

### 3.9 Task & Resource Management

#### A. 功能清单

| 功能 | 实现状态 | 实际实现方式 | 代码位置 | 完成度评价 |
| -- | -- | -- | -- | -- |
| 任务创建 / 启动 | COMPLETE | CLI 参数和配置构造一次或多个模型训练 | [entry:112、408、585][entry] | 适合研究者直接执行 |
| 任务状态管理 | BASIC | 日志、结果字典、success_count、成功结果 JSON | [entry:330、351、604][entry] | 无持久状态机；部分失败只打印，退出码语义不足 |
| 启动 / 终止控制 | BASIC | 进程运行、early stopping、外部终止 | [base:983][base]；[entry:408][entry] | 无统一停止接口与 SIGTERM/KeyboardInterrupt 保存收尾 |
| 暂停 / 恢复 | PARTIAL | 通过 Checkpoint 重启恢复 epoch | [base:204、799][base] | 无进程内暂停或任意 batch 精确恢复；当前可接受 epoch 级需求 |
| 多任务顺序执行 | COMPLETE | models 顺序循环；UNet 顺序/延迟 shell 工具 | [entry:585][entry]；[run_unet_sequential_tonight.sh:43][sequential] | 不是队列服务；shell 的失败中断仍依赖训练进程正确退出码 |
| 并行训练 / 调度 | MISSING | 主入口无并发训练分配与排队 | [entry:585][entry] | 手工多进程不等于实现资源调度；当前不必补平台 |
| GPU 资源管理 | BASIC | device、AMP、可选 empty_cache、分块 batch | [base:43、1015][base]；[net:240][net] | 无显存配额、GPU 分配器、OOM 自适应 batch |
| CPU / RAM 管理 | PARTIAL | worker、prefetch、cache 预算、推理有界队列 | [csv:25、1045][csv]；[cp:407][cp] | 没有跨 worker / 跨任务总内存预算；多进程缓存可能放大占用 |
| 任务日志管理 | BASIC | logging、结果目录、shell master/run 日志 | [entry:88][entry]；[sequential:22][sequential] | 无统一日志索引、保留策略和状态关联 |
| 异常处理 / 失败传播 | PARTIAL | 入口返回错误字典，推理线程传播错误事件 | [entry:351、618][entry]；[cp:411][cp] | 与 CLI、shell、测试端到端的失败语义尚未闭合 |

#### B. 模块能力评价

当前是可配置训练作业脚本，不是训练任务平台。单机个人/小团队操作基本适用；无人值守任务首先需要准确退出码、失败记录和可靠 checkpoint，而不是先建设 UI、数据库或调度集群。

#### C. 优势与不足

- **值得保留：**直接 CLI、可读日志、顺序实验脚本、现有内存和队列上限。
- **最值得改善：**任务成功/失败语义和进程收尾，再按真实需要补资源监控。并行调度不是当前必备项。

### 3.10 Engineering Quality

#### A. 功能清单

| 功能 | 实现状态 | 实际实现方式 | 代码位置 | 完成度评价 |
| -- | -- | -- | -- | -- |
| Configuration Management | PARTIAL | YAML、变量替换、深度合并、CLI 覆盖后构造 | [yaml_loader.py:15、94][yaml]；[entry:59、291][entry] | 缺跨 model/task/target、监控 key、范围合法性的统一 schema |
| Logging | BASIC | 模块 logger、entry 文件日志、print 与 W&B 并存 | [entry:88][entry]；[iwandb:304][iwandb] | 实用但失败与结构化字段不统一 |
| Exception Handling | PARTIAL | 核心加载上抛；部分配置/预训练路径仅告警降级 | [base:283][base]；[cp-model:71][cp-model]；[deeplab:70][deeplab] | 必需与可选能力失败策略未统一 |
| Seed / Reproducibility | PARTIAL | Python/NumPy/Torch、CUDA、worker init、epoch seed、RNG 快照 | [base:117、318][base]；[csv-manager:20、265][csv-manager] | 不保证 persistent worker 的 epoch/RNG 同步和跨环境一致 |
| Dependency Management | PARTIAL | setup.py、environment.yml、Docker/CI | [setup.py:7、45][setup]；[environment.yml:8][environment] | 包声明较宽且非全部任务依赖；environment 为 Linux 导出，不是当前 Windows 环境锁定 |
| Unit Testing | BASIC | helper、数据契约、loss、RNG、入口等合成数据断言 | [test_audit_regressions.py:68][tests] | 有行为验证价值；部分使用 mock，不等同于真实 backbone 训练 |
| Integration Testing | PARTIAL | pytest 下训练/推理/端到端脚本测试 | [test_end_to_end.py:143、185][e2e]；`tests/test_training_workflow.py` | 有测试代码；依赖外部数据/环境，部分产物断言为条件执行 |
| Regression Testing | PARTIAL | 当前有 28 个审计 test 方法，包含尺寸契约、加载、恢复 | [tests:240、256、313、358、423][tests] | 历史执行曾通过；当前仍引用已删除数据引擎，本轮未运行 |
| CI | UNVERIFIED | GitLab 配置调用 tests/run_tests.py 并保存报告 | [.gitlab-ci.yml:31][ci] | 配置存在不代表 runner 执行成功；分支列表无 wsy_cell 直接 push，但包含 merge_requests |
| Documentation | BASIC | README、测试文档、配置示例与本报告 | [README.md][readme]；`tests/README.md` | 非功能实现证据；部分入口/删除模块/环境说明需与当前代码同步 |
| 模块组织 / 解耦 | PARTIAL | manager、model、pipeline、training、evaluation 分层 | [registry][registry]；[base][base] | Base 职责宽；自动发现会导入任务依赖；存在耦合而非已证实致命循环依赖 |
| 扩展性 / 可维护性 | PARTIAL | 注册和重写 hook 可增加同类模型/任务 | [registry:24、55][registry]；[base:517、727][base] | 多套 Cellpose/W&B/metric 实现需维护一致性；不建议无收益整体重构 |
| 删除模块后的边界维护 | PARTIAL | 包已删除，但 scripts/test/config 引用仍留存 | [run_data_engine.py:15][engine-entry]；[tests:423][tests]；[test_data_engine_workflow.py:10][engine-tests] | 当前可见逻辑断层；应按是否继续需要工具来处理，见 F07 |

#### B. 模块能力评价

项目有可维护的框架基础和实际回归测试，不是缺少工程化的零散实验代码。但现有质量保障主要围绕局部与合成场景；自动化成功条件、环境可复制性、当前工作区的测试闭环还不充分。主链路中存在可选功能降级，不应把所有 catch 都视为错误；必需权重、调度或任务失败继续执行则需单独约束。

#### C. 优势与不足

- **值得保留：**递归配置合并、已有工厂和任务接口、集中加载校验、与业务行为相关的回归测试。
- **最值得改善：**实际使用路径的小数据验收、当前残留引用处理、必需产物强断言和可重建的环境记录；以契约测试减少重复实现漂移。

## 4. 关键逻辑断层、缺失能力与改进建议

优先级按照实际影响判定，不按功能数量打分。P0 是影响核心数值或产物正确性的**条件项**，不代表已经观察到真实训练事故；P1 影响当前可靠性与研发效率；P2 是按需求补足；P3 是当前不安排的高级能力。本轮未运行复现或实施修复。

### 4.1 P0：需要先确认和约束的正确性条件

#### F01 — 梯度累积尾窗口按完整窗口缩放

- **当前状态与证据：**PARTIAL。`BasePipeline.train` 对所有微批次 `loss / accumulation_steps`，但最后一批即使未凑满 K 也 step；[base_pipeline.py:861、868][base]。
- **触发与影响：**假设 5 个微批次、K=4，最后一个微批次的梯度仍乘 1/4。相对于“每次更新取实际窗口平均梯度”的语义，尾窗口被缩小为 r/K。K=1 或整除不触发该差异。这是静态计算结论，不是已证明模型收敛错误；若设计本来就要求固定尺度，则应明确说明。
- **为什么需要 / 解决问题：**避免训练样本数、batch size 或 accumulation_steps 改变时，出现未说明的末次更新尺度差异。
- **建议方向：**先确认预期归一化语义；若希望实际窗口均值，在现有循环按有效微批次数或样本数归一化，并验证非整除窗口、AMP、尾 batch。
- **适用性 / 优先级：**仅启用累积且出现不足窗口时适用；P0 条件核验，修复规模低，数值回归风险中等。

#### F02 — 预测产物缺少稳定身份，可能覆盖或未落盘却未报错

- **当前状态与证据：**PARTIAL。V2 用 `output_dir / image_path.stem + '.tif'`；Cellpose 指定集中目录时同样只用 stem，默认原图附近目录也不区分每次 run；两者调用 `cv2.imwrite` 后未检查返回值。[cellpose_pipeline_v2.py:606–628][cpv2]；[cellpose_pipeline.py:699–746][cp]
- **触发与影响：**不同来源同名样本写入同一输出目录会落到同一路径；同输入不同 checkpoint 重用目录会覆盖旧预测。写入失败未抛异常而返回 False 时，不会被当前代码显式发现。此处没有声称用户数据已经发生覆盖。
- **为什么需要 / 解决问题：**保证预测与真实样本、模型版本一一对应，避免后续模型对比读取被替换或缺失的结果。
- **建议方向：**复用当前保存函数，引入来源相对路径或稳定 sample ID 与 run 子目录，写出 manifest，并检查写入返回值；无需引入新的存储框架。
- **适用性 / 优先级：**多来源或多 checkpoint 对比直接适用；P0 产物正确性条件项，成本低至中。若文件名全局唯一且每次目录独立，则碰撞条件不成立。

### 4.2 P1：当前最有实际收益的完善项

| 编号 | 当前状态与具体证据 | 为什么需要 / 解决什么问题 | 建议方向 | 当前适用性与优先级 |
| -- | -- | -- | -- | -- |
| F03 | PARTIAL：CSV `_no_transform_config` 只关闭增强；Cellpose 依赖 `_target_size=None`；ImageDataset 读取 transform_config；默认 collate 直接堆叠。 [csv-manager:151、305][csv-manager]、[cp:380][cp]、[image:156][image]、[csv:1073][csv] | 固定 val 与整图推理边界混淆，可导致仍被裁剪或异尺寸 batch 失败 | 明确固定尺寸训练/val 与 whole-image inference 两种契约；复用已有 tiler，整图入口显式关闭尺寸变换，必要时 batch=1 或同形状分组 | P1，当前 256 网络与大图输入直接适用；不是建议取消 val 裁剪 |
| F04 | UNVERIFIED：CSV Dataset 引用持有 RLock 的 LRU；未见序列化重建；persistent worker 状态不在快照中。 [csv:25、38、230][csv]、[csv-manager:20、265][csv-manager] | 当前 Windows spawn、多 worker、缓存和严格续训是实际运行门槛 | 先验证 num_workers=0/1/4、cache 与 persistent_workers 组合；必要时 worker 内创建缓存与明确 epoch/sample seed；报告总 RAM | P1 验证优先，不能写成已复现崩溃；先不改架构 |
| F05 | BASIC/MISSING：split 过滤但没有跨 split/跨源路径与组交集检查；离线按行划分。 [csv:929、1090][csv]、[csv-tool:415][csv-tool] | 同图、同井或相邻时间帧进入不同集合会使泛化评估偏乐观 | 用现有清单/metadata 做重复、组交集和空间尺寸预检；保存最终输入 manifest | P1，多来源/细胞时序适用；未确认真实数据已经泄漏 |
| F06 | PARTIAL：val loss 按 batch 均值；离线对比各自跳过缺失预测；多套空集/命名口径。 [base:594–600][base]、[newcp:523][newcp]、[prediction:551–579][prediction] | 不同尾 batch、有效集合或指标定义使比较难以解释 | 对目标指标按样本/像素约定加权；导出成功/失败/跳过清单；固定比较集合，写明 Jaccard、AP、micro/macro | P1，模型选择与横向对比直接适用；不需要扩充无关指标 |
| F07 | PARTIAL：data_engine_workflow 已删除，两个 scripts 和两份测试仍引用。 [engine-entry:15][engine-entry]、[cached-entry:13][cached-entry]、[engine-tests:10][engine-tests]、[tests:423][tests] | 仓库无法独立提供这些导入，旧“28 项通过”不能作为当前证据，独立评估可能失败 | 先明确工具是否退出范围；若已退出，后续同步入口、测试和说明；若仍需要再恢复依赖链。本轮不改这些文件 | P1，当前即存在的功能边界断层；**不默认要求恢复数据引擎** |
| F08 | BASIC：train_single_model 失败返回字典，main 仅打印；E2E 对 checkpoint 目录存在才断言。 [entry:351、618][entry]、[e2e:185–200][e2e] | 失败训练可能退出码为 0，顺序 shell 与测试将其当成成功 | 非零失败退出、失败 manifest、必需权重和结果强断言；增加实际小模型 update→save→resume→infer 验收 | P1，CLI/无人值守/CI 直接适用；成本低至中 |
| F09 | PARTIAL：scheduler 构造失败变 None；monitor key 缺失跳过选择；Cellpose 预训练路径缺失仅警告、DeepLab 捕获加载异常。 [base:283、937][base]、[ckpt:339][ckpt]、[cp-model:71][cp-model]、[deeplab:70][deeplab] | 配置要求的关键能力可能未生效但流程继续 | 在构造时验证 model/task/target/monitor 与必需权重；区分可选降级与必须失败；继续复用公共加载 helper | P1，优先实际使用入口，非要求一次改完所有模型 |
| F10 | BASIC/PARTIAL：本地目录按 model_name 复用，Checkpoint 直接写最终路径，无 run/data/code 身份。 [entry:268、330][entry]、[ckpt:108、167][ckpt] | 历史覆盖、恢复文件写入中断、结果归属不清影响复现 | 每 run 独立目录、启动 manifest、配置/代码/数据摘要；临时文件写完后替换；绑定 W&B ID 与 best | P1，所有真实实验适用；无需数据库或模型注册服务 |
| F11 | PLACEHOLDER：w_cellpose.inference_dataset 仅告警；配置示例选用该 Pipeline。 [newcp:457][newcp]、[configs/cellpose_sam2.yaml:179][example] | 用户若期望训练后实例推理，会得到无预测的结束流程 | 声明训练专用并在请求不支持的能力时拒绝；或显式切换已有推理 Pipeline，复用模型/预处理协议 | P1 条件项；若本就分开训练和推理，只需明确入口约束，不需重复开发推理 |
| F12 | PARTIAL：依赖声明不足以重建所有任务环境，CI 执行成功无本轮证据。 [setup:7][setup]、[environment:8][environment]、[ci:31][ci] | 独立评估者无法仅凭目录和注册表确定可运行范围 | 记录经过验证的核心 Windows 环境与按模型可选依赖；小数据 smoke test 与单元回归分开，确认 MR/分支执行策略 | P1，先覆盖实际 Cellpose 任务；不批量安装所有分支依赖 |

F03 的契约差异、F07 的本地文件缺失和 F08 的返回/退出代码可静态确认；Windows worker 行为、真实输入尺寸失败以及服务集成结果仍需运行确认。建议的“验证优先级”不等于“已复现问题严重程度”。

### 4.3 P2：按明确需求补强

| 功能 | 当前状态 / 证据 | 价值、解决方向 | 适用性 / 优先级 |
| -- | -- | -- | -- |
| 共享契约与小范围复用 | Cellpose/V2 的推理线程、保存和两套 W&B/metrics 有重叠；[cp:363][cp]、[cpv2:329][cpv2]、[iwandb][iwandb] | 先统一输入/输出、错误与指标契约测试；反复修复相同逻辑时再提取小函数 | P2，不建议整体合并继承树或更换框架 |
| LoRA 额外 head 保存 | modules_to_save 已读取但未传入 LoraConfig；[lora:34、83][lora] | 需要额外训练 head 时明确 trainable 集合、adapter/base model 身份和恢复对照 | P2，仅实际启用此配置时适用；当前不用 LoRA 可后置 |
| 分组泛化与鲁棒性基线 | 现有 metadata 与 test 能支撑，但缺统一来源/井/扰动报告；[csv:214][csv]、[prediction:529][prediction] | 固定一组有业务代表性的外部来源和扰动，复用现有评估器 | P2，有跨域目标时有价值，不重新建设已退出的数据引擎作为前提 |
| ONNX 部署验收 | 有导出，无 Runtime 输出误差与端到端前后处理包；[export:277][export] | 部署前做固定输入数值对照、动态尺寸和性能验证 | P2，仅部署时需要；训练阶段可后置 |
| 参数/资源可观测性 | 有当前 LR 与吞吐估算；[base:462、900][base] | 需要性能优化时记录全部参数组 LR、GPU 峰值和规范计时 | P2，先有瓶颈证据再优化，不引入完整监控平台 |

### 4.4 P3：现阶段不需要实现的高级能力

| 能力 | 当前状态 | 为什么暂不需要 / 优先级 |
| -- | -- | -- |
| EMA、自动 HPO | 主流程已移除 | 用户明确不需要；P3，不安排恢复 |
| 多机多卡、集群调度、Web 训练平台、租户配额 | 主训练框架未实现 | 无当前规模需求证据；P3，先保证单机作业可靠 |
| 完整模型生命周期 / 自动发布回滚服务 | 本地文件管理之外未实现 | 当前 run manifest + 显式 checkpoint 可满足主要追溯；P3 |
| 任意任务通用 Metric/Loss Registry | 任务类实现已有支持 | 当前分割/重建任务数有限，无需只为抽象完整增加层次；P3 |
| 在线生成所有 flows、强制保留 target 实例 ID | 当前用户走离线组合 target | 不符合当前数据工作流；实例 GT 留给评估即可，不构成缺失 |
| 级联算法及其他研究 idea | 部分任务有实验路径 | 属于算法选择，不是 Pipeline 完整性的必要条件；P3 |

## 5. 整体功能成熟度评价

| 评价维度 | 评价 | 依据与实际边界 |
| -- | -- | -- |
| 功能完整性 | **研究训练生命周期基本闭环，按入口成立** | CSV → loss → val → checkpoint/resume 已接入；Cellpose 有推理/评估；w_cellpose 推理占位、数据引擎删除导致部分入口不闭环 |
| 技术合理性 | **主要方案合理，数值与协议边界需明确** | 离线 flow 监督、确定性 val、实例指标独立、AMP/裁剪/恢复均有价值；尾窗口与 batch 平均不能忽略 |
| 架构完整性 | **模块化结构成立，接口不完全一致** | registry/manager/task/base/training 分层可读；Base 职责较宽，多入口配置与返回协议有差异 |
| 扩展能力 | **适合同类图像任务，中等** | 增加 model/pipeline/manager 有现成注册点；跨不同任务仍需适配 Tensor/tuple/loss 和后处理，不能直接泛化为任意 AI 框架 |
| 实验管理能力 | **基础到中等** | W&B 与本地配置/结果真实存在；本地统一 run ID、不可变产物及代码/数据关联薄弱 |
| 可复现性 | **具备状态恢复基础，尚无严格复现保证** | 多 RNG/Scaler/step/history 已保存；环境、数据身份、worker 与在途状态未闭合 |
| 可靠性 | **日常受控研究可用基础，自动化保障不足** | 正确加载和空 val 保护是优势；直接写文件、告警降级、退出码与残留导入限制无人值守可信度 |
| 易用性 | **熟悉项目的研究者可用，新使用者门槛较高** | CLI/YAML 与示例齐备；同名任务入口用途、平台路径、可选依赖及 monitor 语义需要说明 |
| 可维护性 | **值得继续迭代现有设计** | 公共循环与加载 helper 可复用；重复实现/导入耦合需契约测试约束，证据不足以支持全面重构 |

上述评价不使用虚构分数，也不表示已获得真实数据精度、训练稳定性或性能验收。与“完整训练平台”相比的差距主要在实验身份、任务/资源服务与验收保障；其中只有前者和基础作业可靠性当前最有价值。

## 6. 项目功能定位与三个最值得投入的方向

**定位：模块化模型训练框架，具有面向细胞图像任务的 Pipeline 闭环；不是完整实验管理与训练平台。**

- **最成熟的通用能力：**公共单机训练循环、任务 loss 扩展、优化器/调度器、完整度较高的 epoch 级恢复。
- **最成熟的任务能力：**CSV + 离线 mask/flow target、固定 256×256 训练/val、Cellpose 分块推理与实例后处理/指标。
- **最薄弱的能力：**实验/数据/代码身份关联、当前工作树的自动化验收、整图输入与输出产物协议，以及平台级任务管理。最后一项目前不一定需要开发。

三个投资方向按顺序为：

1. **正确性与失败边界。** 核验尾窗口更新，统一 val/整图输入契约和预测保存身份，保证必要配置/任务失败能被上游识别。收益是减少无效训练与错误比较。
2. **轻量实验可追溯。** 在现有目录和 Checkpoint 上补 run manifest、最终数据清单与代码/环境身份、原子保存。收益是独立评估者能重建一次实验，不需要新的复杂框架。
3. **真实使用路径验收。** 以 cellspace_wsy 和当前实际 Cellpose 模型，完成小数据训练、保存、恢复、整图推理、指标对照；先处理已删除模块的残留引用，再检查 worker/cache、AMP、按需 LoRA/导出。收益是把“代码已接入”推进到“当前配置可运行”。

### 建议实施路线（本轮未实施）

| 阶段 | 任务 | 验收标准 |
| -- | -- | -- |
| 短期 | F01/F02 条件核验，F03 输入契约，F07/F08 残留入口与失败语义；验证 Windows cache/worker | 非整除累积、同名输出、异尺寸输入、故意失败任务有明确且可重复的结果 |
| 中期 | F05/F06/F09/F10 数据与评估协议、必要配置检查、manifest/原子保存 | 任一分数能追溯有效样本、指标口径、代码、配置和模型；不会把失败当成功 |
| 中期 | F12 实际 Cellpose 小数据验收，必要时 LoRA/ONNX | 保存重载输出与恢复状态有数值对照，不仅检查日志字符串；环境可重建 |
| 长期 | 在重复修复热点做小范围复用；按业务补分组鲁棒性/部署性能 | 每项新增能力有实际使用者和验收样例，不以框架复杂度作为成果 |

## 7. 十个模块状态总览与最终总结

| 模块 | 综合状态 | 已具备的主要能力 | 最重要的限制 |
| -- | -- | -- | -- |
| Dataset Management | PARTIAL | 三类数据适配、显式 split、混合采样 | 无系统性质量/泄漏门禁、不可变数据版本 |
| Data Processing | PARTIAL | 归一化、通道、同步 crop/pad、flow 增强、缓存 | 整图契约、多入口语义、Windows worker 待验收 |
| Model Management | PARTIAL | 注册、backbone 选择、主加载校验、LoRA 路径 | 组合和依赖有约束，旧加载器行为不同 |
| Training Engine | PARTIAL | 公共 loop、loss、AMP、scheduler、early stop、恢复 | 尾窗口与异常可靠性，严格恢复未证明 |
| Experiment Management | BASIC | 本地日志/结果/配置、可选 W&B | run/data/code/artifact 身份关联薄弱 |
| Evaluation | PARTIAL | 任务 loss、实例/语义指标、micro/macro、诊断 | 固定评估集合、聚合口径、真实泛化尚未验收 |
| Model Artifact & Registry | PARTIAL | best/epoch、清理、状态、加载、ONNX 入口 | 非原子写、版本与部署验收不足 |
| Inference | PARTIAL | Cellpose tile/后处理/线程队列/保存 | w_cellpose 占位、不同尺寸契约、输出身份 |
| Task & Resource Management | BASIC | CLI、顺序运行、设备和局部资源预算 | 无统一状态/调度，失败退出不闭合 |
| Engineering Quality | PARTIAL | 分层、配置合并、helper、回归/集成测试代码 | 当前残留导入、环境复制、真实端到端证据不足 |

1. **整体架构：**配置入口 → 工厂 → 数据/模型/任务 Pipeline → 公共训练控制 → 验证/Checkpoint → 已实现任务推理与评估，辅以 W&B、可视化和独立工具。
2. **主要实现：**离线 flow 监督、固定尺寸 val、采样与缓存、模型注册、多 loss、AMP/裁剪/累积、训练状态恢复、early stopping、best 选择、大图分块、实例指标及 ONNX 导出入口。
3. **关键欠缺：**不可变实验/数据身份、统一输入/输出与失败契约、当前工作树可运行性证明。已删除数据引擎不计入现有功能，残留调用需明确归属。
4. **非必要高级功能：**EMA、HPO、集群调度、模型发布服务、任意任务通用 registry、级联算法均不因本次功能清单而要求新增。
5. **整体成熟度：**具备可持续迭代的研究训练框架基础；按当前证据不能称为全模型可用、严格可复现、无人值守可靠的通用训练平台。
6. **优先任务：**先验证数值/产物正确性及输入契约，再完善 manifest/失败语义，最后用实际模型和小数据完成恢复与推理验收。
7. **静态不能确认：**详见下一节；本轮没有新增任何执行结果、性能数字或精度结论。

## 8. 待验证事项与建议验证方式

以下均为后续可执行方案，**本轮没有执行**。

| 事项 | 为什么静态证据不足 | 建议验证方式 |
| -- | -- | -- |
| 当前回归集是否可执行 | 数据引擎删除后测试仍导入；环境/运行路径也影响发现 | 明确退役范围后，在 cellspace_wsy 运行现有回归集，记录完整失败/跳过与产物，不引用历史绿灯代替 |
| 真实训练闭环 | 现有小测试使用合成数据、Linear/Identity、mock 或合成 loss | 真实目标模型及少量有效 flow 样本完成更新、val、save、load、推理和指标；检查参数确有更新 |
| 梯度累积数值语义 | 静态可见 r/K，尚未执行等价性对照 | 与不累积的等效 batch 对比完整/不完整窗口，覆盖 AMP 与不等尾 batch |
| Windows 多 worker 与缓存 | RLock、spawn、persistent worker 的对象/状态传播取决于实际运行 | workers=0/1/4、cache 开关、persistent 开关组合；检查序列化、内存、样本次序和 epoch 增强变化 |
| 严格续训复现 | 仅保存主进程与部分 loader 状态，旧文件缺字段、worker 未覆盖 | 连续 N epoch 与中断恢复对照模型、optimizer/scheduler/Scaler、step、样本序列和 loss |
| 真实数据无泄漏 / 标注一致性 | 未打开训练数据或完整清单，不能判断组交集和 target 质量 | 路径/内容/井/序列分组检查，随机可视化 image、mask、flows；核对离线生成参数 |
| GPU AMP / compile | 代码路径存在不代表该模型/设备稳定或提速 | 固定输入 FP32 对照 AMP/BF16，观察有限梯度、loss 和内存；compile 单独验证 |
| 所有模型分支可构建 | 可选依赖、权重路径与自动发现有关 | 仅对实际需要的模型做构造和 forward smoke test，记录依赖版本与未支持组合 |
| LoRA | 基础权重、adapter、参数集合和 optimizer 状态共同决定恢复 | 对照 trainable 参数、modules_to_save、保存加载输出和续训一次更新 |
| 整图 / 异形 batch / 3D | Dataset、collate、tile 和动态后处理有多种契约 | 不同尺寸图在 batch=1/2 下对照；确认原图尺寸输出；3D/stitch 单独验收，不以 2D 代替 |
| 预测写入与模型对比 | 静态有碰撞与未检查 imwrite 的分支，未用实际路径触发 | 同名不同来源、多个 checkpoint、受控写入失败；检查 manifest、数量、有效集合一致 |
| ONNX 部署可用性 | 本轮未导出，也未运行 ONNX Runtime | 相同输入 PyTorch/Runtime 数值对照，覆盖支持的动态维度；验证前后处理契约 |
| W&B / CI / GPU 监控 | 只有调用和配置，未连接服务或读取运行结果 | 核对实际 run ID、config、LR/loss/资源项与续训；核对 MR/分支 job 和必需产物 |
| 泛化、鲁棒性与性能 | 无独立测试数据或 benchmark 执行 | 固定外部来源、扰动和样本清单；报告成功/失败、准确率、latency 分位数及显存峰值 |

## 附录 A. 证据导航与复核说明

链接对应当前工作树文件；表格正文给出的行号用于定位具体实现。辅助工具、测试文件、注释仅用于确认调用/断言与配置范围，不能单独证明功能已经运行。

- **配置与训练链：**`train_models.train_single_model → AutoModelFactory.create_pipeline/create_model → BasePipeline.setup_model → _load_pending_checkpoint → train → validate_epoch / save_checkpoint / run_inference`。
- **CSV 输入链：**`DataManagerFactory.create_manager → CSVDataManager._init_dataloaders → create_dataloader → create_dataset → CSVDataset.__getitem__ → _load_image/_load_target/_apply_transforms → task.prepare_data`。
- **Cellpose 整图链：**`BasePipeline.run_inference → manager.set_inference_mode → task.inference_dataset → net_utils.run_net_tiled → _compute_masks → 实例指标/保存`。`w_cellpose` 在任务 inference_dataset 处中止为日志占位。
- **正式负面证据范围：**分布式训练、任务调度、全量质量门禁、run manifest、模型生命周期等结论以当前 `train_models.py`、`src/dataloader/`、`src/pipeline/`、`src/training/` 及相关 scripts 的实际调用为边界；不声称第三方模型库内部绝无类似代码。
- **未跟踪文件很重要：**`src/training/weight_loading.py`、`tests/test_audit_regressions.py` 包含本报告引用的现有修复与测试，第三方只取 HEAD 会缺少它们。
- **历史报告纠正：**撤回已删除数据引擎能力、撤回把历史 28 项通过当作当前测试结论的暗示；不把恢复状态、固定尺寸 val、离线 flow target 重新误报为缺失。

[entry]: ../train_models.py#L112
[registry]: ../src/models/registry.py#L112
[discovery]: ../src/models/auto_discovery.py#L56
[dm-factory]: ../src/dataloader/data_manager_factory.py#L19
[base]: ../src/pipeline/base_pipeline.py#L750
[base-dm]: ../src/dataloader/base_data_manager.py#L129
[csv-manager]: ../src/dataloader/csv_data_manager.py#L156
[csv]: ../src/dataloader/csv_dataset.py#L455
[image-manager]: ../src/dataloader/image_data_manager.py#L182
[image]: ../src/dataloader/image_dataset.py#L156
[coco]: ../src/dataloader/coco_dataset.py#L73
[csv-tool]: ../new_generate_dataset_csv.py#L415
[transforms]: ../src/utils/transforms.py
[flow-tool]: ../mask_to_flows.py#L100
[combine-tool]: ../combine_mask_flows.py#L110
[cp-model]: ../src/models/cellpose/model.py#L71
[base-model]: ../src/models/base_model.py#L39
[deeplab]: ../src/models/deeplab/model.py#L70
[cp]: ../src/pipeline/cellpose/cellpose_pipeline.py#L363
[wcp]: ../src/pipeline/cellpose/wandb_cellpose_pipeline.py#L25
[newcp]: ../src/pipeline/cellpose/new_cellpose_pipeline.py#L393
[cpv2]: ../src/pipeline/cellpose/cellpose_pipeline_v2.py#L329
[mae]: ../src/pipeline/hiera_mae/hiera_mae_pipeline.py#L168
[mae-unet]: ../src/pipeline/mae_unet/mae_unet_pipeline.py#L259
[ckpt]: ../src/training/checkpoint_manager.py#L76
[weights]: ../src/training/weight_loading.py#L26
[lr]: ../src/training/lr_scheduler.py#L594
[lora]: ../src/training/lora_utils.py#L64
[iwandb]: ../src/pipeline/instance_wandb_pipeline.py#L284
[metrics]: ../src/pipeline/metric_pipeline.py#L72
[imetrics]: ../src/pipeline/instance_metrics_pipeline.py#L100
[seg-metrics]: ../src/evaluation/segmentation_metrics.py#L288
[prediction]: ../prediction.py#L529
[diagnose]: ../scripts/diagnose_cellpose_endpoint_dispersion.py#L76
[export]: ../export_onnx/transfer_to_onnx.py#L277
[net]: ../src/utils/net_utils.py#L240
[tta]: ../src/utils/tta.py#L7
[sequential]: ../scripts/run_unet_sequential_tonight.sh#L43
[yaml]: ../src/utils/yaml_loader.py#L15
[setup]: ../setup.py#L7
[environment]: ../environment.yml#L8
[ci]: ../.gitlab-ci.yml#L31
[tests]: ../tests/test_audit_regressions.py#L68
[e2e]: ../tests/test_end_to_end.py#L143
[engine-entry]: ../scripts/run_data_engine.py#L15
[cached-entry]: ../scripts/run_cached_cellpose_inference.py#L13
[engine-tests]: ../tests/test_data_engine_workflow.py#L10
[example]: ../configs/cellpose_sam2.yaml#L179
[readme]: ../README.md

## 附录 B. 工作树身份与本轮文件边界核验

本轮对 Git 已跟踪及未忽略的未跟踪文件建立 SHA-256 清单，缺失文件以 null 记录；前后比较确认，仅 `docs/PIPELINE_FUNCTIONAL_AUDIT.md` 发生变化。业务代码、配置、测试及其他文件保持本轮开始时的内容和缺失状态。没有执行测试来生成此核验。

不包含本报告自身的工作树清单指纹：

`ddcba2c05fab468910ae0481bad781e9273aa5891ce8011d04192a6487ca422e`

计算口径：`git ls-files --cached --others --exclude-standard -z` 路径去重 → 每文件 SHA-256 / 缺失为 null → 排除本报告 → 按路径排序的 JSON（UTF-8、ensure_ascii=False、紧凑分隔符）→ SHA-256。此指纹用于说明本轮代码证据身份，**不包含被 Git 忽略的外部数据、权重或 Python 环境，不能替代数据版本记录**。

| 关键文件 | SHA-256 |
| -- | -- |
| `train_models.py` | `e841c9c83a02c7acbc6bd6423820a6be885d646977609578a86dc8b9893cb4fa` |
| `src/pipeline/base_pipeline.py` | `90320646a00864a04bd827b1ae4473f4ceb73d9cea3dd0e23e3b06f9e247394f` |
| `src/dataloader/csv_dataset.py` | `999a235e7b59650dc42fb2d0349cccdbe12d9e850f91dc57c202880967fc4be1` |
| `src/dataloader/image_dataset.py` | `8fcd4f73d38e43a9dc73508d733aa5e586aece882ceeacdff18e79bf3c3591fa` |
| `src/training/checkpoint_manager.py` | `462fb0896a199ec9dd64389b3e5d1a9f1e5bb8f2aabfa5d90f7f628904263263` |
| `src/training/weight_loading.py` | `20760d5fceea34c792b242b5521a1c940f2d05d506a5ab7e51d2a739c149787b` |
| `tests/test_audit_regressions.py` | `238089454c5fb8ed1b5e63c50f35befc58f0df9237de1021941e5d42c0de61b5` |

文档自检确认：10 个模块均包含 A/B/C 三部分，功能表仅使用约定的六种状态，49 个引用链接的本地目标存在且锚点行号在文件范围内。测试源码静态计数为 28 个 test 方法；此计数不代表本轮执行或通过。
