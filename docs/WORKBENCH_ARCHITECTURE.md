# Cell Insight — AI Training Workbench Architecture（Revision 2）

> 设计/复核日期：2026-12-11（Asia/Shanghai）。状态：Revision 2 设计决策，尚未实施。
> 源码审计基线：HEAD `2f8bfe0da3a33822cdc14b82b9cf0083b6ebe1b9`。Revision 1 开始时工作树干净；Revision 2 开始时仅本文档为未跟踪文件，保留并原位修订。
> 本轮只修改本文档；未修改业务代码、创建应用、安装依赖、启动训练/服务、执行推理/导出或运行测试。第 2 节保留有效代码审计；其余模块/API/数据库均为设计，不代表已有实现。
> Phase 1 的详细开发顺序、文件清单、前置验证与验收任务见第 11 节；这是追加的实施规划，所有开发任务均尚未执行。

## 1. 产品定位与设计原则

建设个人使用、单机单 GPU 的本地 Web AI Training Workbench，为现有 Python Pipeline 提供配置、任务管理、监控和结果查询。React + TypeScript + Vite 提供界面，FastAPI 提供管理 API，独立 Python Worker 调用现有训练、数据、模型、推理、评估及导出代码。优先完成训练配置、任务管理和实时监控，随后覆盖当前 Pipeline 的其余实际能力。

设计约束：

1. 不重写优化循环、模型工厂、损失函数、数据增强或推理算法。适配层复用现有函数；确需增加事件、协作停止和原子产物提交时，以小范围扩展实现。
2. Web 进程不运行训练，不持有模型或 CUDA context，不承担图像批处理。关闭页面或重启 Web 服务不应终止已获准运行的 Worker。
3. SQLite 保存任务与索引；文件系统保存配置快照、日志、事件、Checkpoint、图像和报告。WebSocket 只是通知通道，重连以持久化记录为准。
4. 单后端实例、单调度器、单 GPU 执行槽。第一版不采用 Redis、Celery、Kubernetes、分布式锁或消息中间件；当前代码和个人规模没有证明这些组件的必要性。
5. Pipeline 配置规则由 Python 端统一拥有。前端根据后端 Schema 渲染，不再手写一套模型/训练校验规则。
6. 停止不是暂停；恢复必须创建新 Run。未实现并验证进程内状态冻结前，不提供“暂停/继续原进程”功能。
7. 代码存在与运行验证分开。真实 GPU、特定 backbone、LoRA、ONNX 数值一致性等不能仅凭静态审计宣称可用。
8. 默认监听 loopback；开发时前后端独立，发布时可由 FastAPI 托管构建后的静态文件，保持模块与 API 边界。文件访问通过已登记资源 ID，不提供任意文件读取或命令执行接口。

### 1.1 审计方法与证据边界

检查了四个执行入口、`src/` 中的配置/模型/数据/训练/推理/评估/可视化模块、`tools/`、配置样例、打包声明和测试源码，并沿实际调用链核对。本文以当前源码为依据。[历史功能审计](PIPELINE_FUNCTIONAL_AUDIT.md) 明确声明部分路径已经失效，不作为当前能力清单；不得从中恢复已删除的工厂、数据引擎、EMA、HPO 或其他模型。

[tests/README.md](../tests/README.md) 记录的 2026-12-09、67 项通过属于历史证据。本轮没有重跑；其中配置测试包含真实 CPU 优化步骤，因此不能以“只运行测试”为由绕过本轮不训练限制。

状态含义如下，描述的是相应粒度的接入工作量，不代表生产认证：

| 标记 | 含义 |
| --- | --- |
| DIRECT | 已有可调用接口；在声明的输入范围内直接复用 |
| WRAPPER | 已有实现，但需 DTO、生命周期、文件索引或进程适配 |
| EXTEND | 已有实现存在契约缺口，需扩展当前模块 |
| NEW | 当前未实现，需要新建 Workbench 能力 |
| UNVERIFIED | 静态检查不能确定实际运行能力，必须补运行证据 |

### 1.2 Revision 2 结论与状态用语

**最终推荐：Phase 1 采用 FastAPI 进程内 Task Supervisor + 独立 Worker，七张业务表，文件型配置 Presets，以及现有 Python 验证器驱动的动态表单。** API 停机期间保留已开始的训练，暂停派发新任务与接收新控制请求；不要求 API 关闭后继续自动调度整个队列。详见 4.1.1 的两方案比较。

全文明确区分四种状态：**已有实现**指第 2 节引用的源码；**已确定设计**指本次选定的边界与协议；**拟建功能**指需要后续编码的产品能力；**尚未验证**指 Windows/真实模型等运行机制尚待实验。已确定设计不等于已经实现，UNVERIFIED 也不是批准上线的兼容性承诺。

### 1.3 Architecture Decision Records

下列 ADR 在本设计中采纳；实现与运行验证均未完成。改变决策须记录触发原因，不通过偷偷增加依赖改变第一版范围。

| ADR | 决策与原因 | 代价/约束及重新评估触发条件 |
| --- | --- | --- |
| ADR-01 Worker 拓扑 | 选进程内 Task Supervisor + 独立 Worker；单 API、单调度器、文件通信，复用现有重启对账方案 | API 离线不派发队列。若产品要求后台常驻调度，或 Windows 脱离 API/Job 约束验证不通过，再评估独立 Supervisor；不是同时实现两套 |
| ADR-02 存储分期 | Phase 1 只建 experiments/runs/tasks/metrics/task_events/artifacts/settings；reservation 和单流游标放 tasks | Phase 2/3 再建实体/关联表，不先建空表和指向未来表的 FK；完整关系在第 6 节保留 |
| ADR-03 配置权威 | 保留 `resolve_config` 的三层优先级，公共 Python 字段规格供验证与 Schema 导出共用 | 不改成前端 Zod 训练规则，也不同时保留旧/新两套字段约束；未知组合仍通过 Python 语义校验 |
| ADR-04 Presets/Diff | Preset 是一个显式实验 YAML，运行时只选择一个；保存输入 diff 与 resolved diff | 不新增隐式第四层；不把解析后的设备/目录/派生值自动固化为通用模板 |
| ADR-05 Preflight | Phase 1 必做 Static 与 Resource & Environment；Runtime Smoke Test 延至 Phase 2 显式任务 | preflight 通过不证明真实 forward/backward 成功；运行初始化失败仍可 FAILED |
| ADR-06 事件与停止 | 保留 JSONL、SQLite 重放游标、WS 通知；新增最小 observer 和 epoch 提交边界停止 | 不重写训练循环；安全停止必须真实保存/确认退出，不能以强杀替代；不提供 pause |
| ADR-07 Dataset/Model | Phase 1 用 manifest 快照和 Registry 选择，Phase 2 才管理 Dataset Version/模型权重目录 | 完整训练配置仍可表达主/辅 CSV、backbone、预训练与辅助模型路径；目录管理推迟不等于训练功能阉割 |
| ADR-08 评估样本索引 | Phase 3 增加 evaluation_samples 作为可重建逐样本索引 | 原始 samples.csv/manifest 仍保留；只有进入评估页面阶段才建设，不在 Phase 1 建全量样本库 |

第一版明确延后：独立常驻 Supervisor、独立资源租约表、多流游标表、Preset 数据库/继承树、图像查看器、跨实验比较、评估/ONNX、复杂模型生命周期、通用任务 DAG。基础 checkpoint pin、停止和恢复属于 Phase 1 必须项，不能随完整 Artifact 管理一起延后。

## 2. 现有 Pipeline 能力映射

### 2.1 Training Integration

| 能力 | 标记 | 当前代码、调用关系与接入结论 |
| --- | --- | --- |
| 训练入口与参数 | WRAPPER | [train_models.py](../train_models.py) `build_parser → main → train_single_model`；`main` 可顺序处理多个模型。Workbench 拆为每个模型一个 Task/Run，不将整批模型藏在一个任务里 |
| 配置加载/合并 | DIRECT | [config.py](../src/utils/config.py) `read_experiment / ConfigLoader / parse_overrides / canonicalize / resolve_config`；优先级是代码默认值 < 一个实验 YAML < 显式 CLI；`merge_configs(base_config, model_config)` 中第一个参数覆盖第二个，不能按参数名猜反 |
| 默认值与派生值 | DIRECT | [defaults.py](../src/utils/defaults.py) `COMMON_DEFAULTS / MODEL_DEFAULTS`；`resolve_config` 派生设备、tile、差分 LR、scheduler 参数及路径。`src/models/*/config.yaml` 不是隐式默认配置层 |
| 类型与组合校验 | DIRECT | `config.py::_check_tree / validate_config / validate_resume_config` 拒绝未知字段、冲突别名、错误类型和部分组合；模式 `train` 才要求训练 CSV。并非所有 backbone 枚举和文件存在性都已校验 |
| JSON Schema / 字段错误协议 | EXTEND | 当前规则是 Python 字典和过程式校验，没有 JSON Schema、UI 元数据或结构化错误列表；不能把默认值推断出来的类型当作完整规则 |
| Pipeline 构建 | DIRECT | `train_single_model → ModelRegistry.create_pipeline → BasePipeline.__init__ → CSVDataManager`；随后 `ModelRegistry.create_model(model_name, model_settings(config)) → pipeline.setup_model`。见 [registry.py](../src/models/registry.py)、[base_pipeline.py](../src/pipeline/base_pipeline.py) |
| 训练执行 | DIRECT | `BasePipeline.train → _train_impl → train_step → prepare_data / model / compute_loss`；模型设置含 LoRA、compile、optimizer、scheduler 和待加载 Checkpoint。UNet/Cellpose 子类实现数据和 loss，不能由 Web 层重写 |
| Run 起止与结果 | WRAPPER | `train_single_model → create_run → setup_logging → pipeline.train → write_record(training_results.json) → finish_run`；`BasePipeline.train` 自身也调用 `finish_run`。不能把其中一次写入的 `completed` 当作整个 Worker 已成功退出 |
| Checkpoint 保存/清理 | WRAPPER | [CheckpointManager](../src/training/checkpoint_manager.py) `should_save / save_checkpoint / _cleanup_old_checkpoints` 保存 best、按 epoch 保存、保留最近 N 个，LoRA 为 `.pth + adapter 目录`；需要 Artifact 索引和固定版本副本 |
| Checkpoint 原子性 | EXTEND | `save_checkpoint` 直接 `torch.save` 到目标，best 文件/LoRA 目录可被覆盖；`run_record.write_record` 直接写 JSON。没有原子提交/完成标记；不能仅以文件存在判断可恢复 |
| 恢复训练状态 | DIRECT | `BasePipeline._load_pending_checkpoint → CheckpointManager.load_checkpoint → validate_resume_config`；`_capture_training_state / _restore_training_state` 包含 global step、early stopping、最佳路径、历史、scaler、Python/NumPy/Torch/CUDA/loader RNG；恢复从 checkpoint epoch + 1 开始 |
| 完全可复现的真实续训 | UNVERIFIED | 代码保存多种状态，但 persistent DataLoader workers、GPU 算子、真实 LoRA/backbone 与运行环境组合尚无本轮验证；不能承诺逐 bit 一致，也不支持 batch 中途无损恢复 |
| 文本日志 | WRAPPER | `setup_logging` 写 `logs/training.log` 和 stdout；`_train_impl` 输出 epoch 文本，模型构造也有 `print`。Worker 还需直接落盘 stdout/stderr，避免只抓 logging 遗漏信息 |
| 实时结构化 Metrics | EXTEND | `BasePipeline.on_step_callback / on_epoch_callback` 有扩展点；两子类 `on_epoch_callback` 主要服务 W&B，禁用时直接返回。`ExperimentLogger.log` 不会自动保存本地指标。当前没有独立、持久化、完整的实时 Metrics 流 |
| 中断、异常与停止 | EXTEND | `train_single_model` 捕获 `Exception` 并返回含 `error/success=False` 的字典，CLI `main` 再转为非零退出；`BasePipeline.train` 捕获 `Exception` 后重抛。`KeyboardInterrupt/SystemExit` 不在该范围，无 stop token、signal handler 或安全暂停协议 |
| 持久任务队列/进程恢复 | NEW | 当前没有 Task Manager、SQLite 状态机、PID 身份核验、WebSocket 或 GPU 调度锁 |

训练观察必须尊重当前时序：`global_step` 是 optimizer 更新次数，受梯度累积影响；epoch 是 0-based。验证按 `validation.frequency` 运行，epoch callback 又受 `logging.epoch_frequency` 控制。没有验证的 epoch 中 `train_metrics/val_metrics` 可能为空，而文本日志的 Train Loss 可能显示默认 `0`；不能解析这些文本伪造真实的零损失或完整时间序列。最终 loss history 也不能简单按数组下标当作每个 epoch。

Checkpoint 的 `should_save` 当前使用 `epoch % save_frequency == 0`，并单独处理最后 epoch；不能在 UI 将其描述为“完成第 N、2N 轮才保存”。`checkpoint.enabled`、W&B、训练后推理的代码默认值均为 false。Workbench 可提供明确命名的可恢复训练预设，但不得静默改变代码默认值。

### 2.2 Dataset Integration

| 能力 | 标记 | 真实接口与边界 |
| --- | --- | --- |
| Dataset 发现/注册 | NEW | 目前仅 `data.type=csv`；`BasePipeline._init_data_manager` 直接构造 `CSVDataManager`。没有 Dataset Registry 或数据库目录；Workbench 新建的是 CSV manifest 资产目录，不是另一套训练 Dataset |
| Dataset Manager | DIRECT | [csv_data_manager.py](../src/dataloader/csv_data_manager.py) `CSVDataManager._init_dataloaders → csv_dataset.create_dataloader → create_dataset → CSVDataset`；支持主/辅 CSV、mix、repeat、分组采样和缓存 |
| Loader 模式切换 | DIRECT | `set_training_mode / set_inference_mode / _rebuild_loaders_for_inference`；推理重建 loader，batch=1、repeat=1、全图、无增强、无子采样。不要直接使用训练 loader 生成数据集浏览缩略图 |
| 扫描与 CSV 生成 | WRAPPER | [create_dataset_csv.py](../tools/create_dataset_csv.py) `scan_unified / match_files_flexible / process_data`，依赖 argparse 参数对象；需要转换任务 DTO、预览匹配结果及新 manifest 输出路径 |
| CSV/路径/尺寸检查 | WRAPPER | [validate_dataset.py](../tools/validate_dataset.py) `find_csv_files / validate_csv_structure / check_paths / check_dimensions / test_single_csv` 可复用。结构校验只要求非空及 `image_path`，不能代替训练 split/target/flow 契约校验；适配自定义列名 |
| Dataset 基础统计 | WRAPPER | [base_data_manager.py](../src/dataloader/base_data_manager.py) `get_data_stats` 实际只统计 loader 的样本数，不计算均值/标准差/尺寸分布；repeat 后长度不等于唯一 CSV 行数。Workbench 分别显示 manifest 行数、唯一图像数、有效 split 数与每 epoch 采样数 |
| Dataset 信息入口 | EXTEND | `BasePipeline.get_dataset_info()` 调用 `self.data_manager.get_dataset_info()`，但当前 `BaseDataManager/CSVDataManager` 未定义该方法；`CSVDataManager.dataset_info` 有字典。封装可直接读取字典，后续补正式只读接口 |
| 样本元数据 | WRAPPER | [csv_dataset.py](../src/dataloader/csv_dataset.py) `CSVDataset.__getitem__` 返回 image、label、image_path、label_path、mask_path、label_type、sample_weight、cell_type、metadata，另有条件字段 semantic_mask/ratio/coverage；metadata 缓存选取 cell_type/condition/source/split，不等于保留 CSV 所有列 |
| 样本预览入口 | EXTEND | `BaseDataManager.get_sample_data` 当前返回空列表；浏览原始样本需新封装 [preprocessing.py](../src/dataloader/preprocessing.py) `read_image`、mask/flow 解码。增强预览需显式使用训练变换、固定 seed 并标明裁剪后的视图 |
| Image/Mask overlay | WRAPPER | [group_visual.py](../src/visualization/group_visual.py) `SegmentationComparator.plot_detailed_comparison`、私有 `_cellpose_style_overlay` 提供离线绘图；[render.py](../src/visualization/render.py) `render` 生成报告。没有 HTTP PNG/瓦片接口 |
| Flow 展示 | EXTEND | [CellposePipeline](../src/pipeline/cellpose/cellpose_pipeline.py) `_flow_to_rgb / _build_flow_visual_wandb_from_reservoir` 属于内部/W&B 展示路径；需提取不创建训练对象的纯渲染接口。浏览器颜色图不能替代原始数值 flow |
| Mask 转 flow/合并 target | WRAPPER | [mask_to_flows.py](../tools/mask_to_flows.py) `process_single_mask / process_batch_masks`；[combine_mask_flows.py](../tools/combine_mask_flows.py) `combine_flow_and_mask / process_single`。GPU flow 生成必须共享 GPU 槽，转换输出新数据版本 |
| 全量统计/深度缩放 | NEW | 尺寸分布、缩略图缓存、样本分页、稳定 sample ID、金字塔瓦片与浏览索引需新建；原始数据不复制进 SQLite |

训练 CSV 的 `target_key` 可定制，而 `mask_path` 在部分下游仍硬编码。[evaluate.py](../evaluate.py) 强制 `image_path/mask_path/split`。服务需要显式生成列名规范化的评估 manifest 并保留映射；不能把训练组合标签的前景通道当作实例 ID GT。`CSVDataset.__getitem__` 的部分路径字符串使用拼接，而 `_resolve_path` 是另一条读取路径；绝对 CSV 路径与非空 data_root 的组合必须增加对照测试，不能假设所有返回的路径均正确。

### 2.3 Model Integration

| 能力 | 标记 | 真实接口与边界 |
| --- | --- | --- |
| Registry 与列表 | DIRECT | [ModelRegistry](../src/models/registry.py) `list_models / list_pipelines / get_model_info`；内置目录仅 `cellpose/unet`，惰性导入。内置 `get_model_info` 用 `code_defaults`，不构建网络 |
| Model Factory | DIRECT | `ModelRegistry.create_model / create_pipeline` 就是当前工厂；没有需要再接入的 AutoModelFactory。动态注册机制存在，但配置默认值/校验并非任意插件通用 |
| UNet 架构 | DIRECT | [UnetModel](../src/models/unet/model.py) `_build_model` 支持 `unet/unet_cnnnet/cnnnet_unet`，后两者是 architecture 值，不是新增 Registry 模型名 |
| Cellpose backbone | WRAPPER | [CellposeModel](../src/models/cellpose/model.py) `_build_model` 分支为 vit_sam、hiera_sam、DINO 系列；按需导入对应模块。UI 显示“已声明”和“依赖探测结果”，不要用构造网络实现目录查询 |
| Pipeline compatibility | EXTEND | `validate_config` 要求 `model.name == pipeline.type == selected model`，但 Dataset label、输入通道、backbone、LoRA、导出的兼容矩阵不完整。后端补 capability 描述及 preflight 检查 |
| 权重解析与加载 | DIRECT | `CellposeModel._resolve_pretrained_model / _cache_builtin_model` 支持本地文件与部分内置名称缓存下载；UNet 有 encoder 预训练适配。 [weight_loading.py](../src/training/weight_loading.py) `extract_state_dict / load_model_weights` 检查键、前缀和形状；训练初始化允许部分权重，完整预测/导出严格加载 |
| 预训练资产管理 | NEW | 没有统一下载任务、校验和目录、来源/许可证记录或可用性状态。目录查看不得触发自动下载；选用内置名称时应解析本地缓存或显式下载任务，记录实际加载文件 hash |
| 模型动态配置 | WRAPPER | `get_model_info → code_defaults` 可提供默认树；需结合后端 Schema，不能读取老模型 YAML 作为完整当前配置规则 |
| 全模型真实可用性 | UNVERIFIED | [tests/README.md](../tests/README.md) 明示未覆盖真实 SAM/Hiera/DINO/CNNNet 权重、GPU AMP、真实 LoRA 恢复。`setup.py` 的 extras 声明不等于当前环境已安装或全部兼容 |

### 2.4 Experiment Integration

| 能力 | 标记 | 真实接口与边界 |
| --- | --- | --- |
| Run 分配 | DIRECT | [run_record.py](../src/utils/run_record.py) `create_run(config, mode, command=None)` 创建时间戳+mode+名称+随机后缀目录；填充为 null 的 checkpoint/log/prediction/evaluation/export 目录 |
| 配置追溯 | DIRECT | `input_config.yaml`、`resolved_config.yaml`、`run.json.cli_overrides`；`ResolvedConfig` 保留输入与来源。生成 Web 配置时仍保留原始 YAML 与 patch，不能只留下最终值 |
| 代码版本记录 | WRAPPER | `create_run` 记录 commit/branch/status 和 Git 管理范围内含未跟踪的 Python/YAML/TOML 文件 hash；不是源码归档、依赖锁或完整环境快照，也不包括数据/权重内容 |
| 本地训练结果 | WRAPPER | `training_results.json`、`training_start_state.json`、Checkpoint 中的 histories；未形成通用 metrics DB。W&B 是可选 `ExperimentLogger`，不是本地系统依赖 |
| Experiment 分组 | NEW | `experiment.name` 只是配置字段和 Run 命名输入；没有持久 Experiment 实体、标签、备注和多 Run 分组 |
| Checkpoint 关联 | WRAPPER | Checkpoint `additional_info.config/training_state` 和 Run `resume_checkpoint` 是文件级关联；需要 artifact ID、版本、parent_run_id、恢复血缘和删除保护 |
| Experiment Comparison | NEW | 没有通用配置 diff、训练曲线比较服务；已有 `evaluate.evaluate` 可对同一 CSV 的多个 prediction_dirs 比较，及 `group_visual` 离线图表，可作为评估比较底层 |

### 2.5 Inference & Evaluation Integration

| 能力 | 标记 | 真实接口与边界 |
| --- | --- | --- |
| Predictor | DIRECT | [predictor.py](../src/inference/predictor.py) `Predictor.from_checkpoint / predict_image / predict_tensor / predict_loader / save_prediction`；`predict_image` 接原始 HW/HWC，`predict_tensor` 接归一化 BCHW 三通道，内部适配 UNet 1/3 通道 |
| 独立预测入口 | WRAPPER | [predict.py](../predict.py) `main → resolve_config(mode=predict) → create_run → Predictor.from_checkpoint`；images 与 CSV 互斥、拒绝重名输出；独立 CLI 拒绝 auxiliary ensemble |
| 训练后推理 | WRAPPER | `BasePipeline._train_impl → run_inference → _inference_dataset → inference_dataset → Predictor.predict_loader`；选择 current/best/显式 checkpoint；可使用 `self.model1` 辅助模型。此阶段仍属于 Worker 执行，必须继续持有 GPU 槽 |
| 预测结果索引 | EXTEND | 独立 CLI 输出 TIFF 和 `manifest.json`（原图、输出、耗时）；`predict_loader` 写 split 目录 TIFF 与 `metrics.json`，没有相同逐样本 manifest。需要统一结果 manifest，不能假设两入口同格式 |
| Mask/原始输出 | WRAPPER | Cellpose 输出实例 mask，同时内存有 raw flow/cellprob；UNet prediction 为归一化 uint8 强度图，不自动等于实例 mask。当前保存路径主要落盘 prediction；保存 raw/flow/cellprob 需显式扩展与磁盘预算 |
| 评估入口 | DIRECT | [evaluate.py](../evaluate.py) `evaluate(csv_path, prediction_dirs, output_dir, ...)` 直接评估既有预测；`main` 另负责配置、Run 和 tracker。固定 split、检查 GT/预测缺失及 basename 冲突，CPU 执行 |
| 评估指标 | DIRECT | [InstanceMetrics](../src/evaluation/instance_metrics.py) `update / compute`；[SegMetricsTorch](../src/evaluation/segmentation_metrics.py) `update / compute`。输出 `metrics.json/samples.csv`；AP 需要置信度，单独 mask 评估不能声称有 confidence AP；`jaccard_50/paper_ap` 与 AP 不是同一指标 |
| 图表/坏例 | WRAPPER | `evaluate.evaluate(plot_bad_cases=True)` 通过独立 `python -m src.visualization.render` 运行绘图，避免 PyTorch 与绘图 OpenMP runtime 冲突；Workbench 保留进程隔离 |
| ONNX 导出入口 | WRAPPER | [transfer_to_onnx.py](../export_onnx/transfer_to_onnx.py) `main → prepare_model_config → infer_input_shape → load_checkpoint_weights → export_onnx`；固定 CPU、严格加载权重、写 `export_result.json` |
| ONNX 范围与兼容性 | UNVERIFIED | `torch.onnx.export` 导出模型 forward，不含 Predictor 的归一化、tiling、Cellpose dynamics；未做 ONNX Runtime 对齐，动态轴声明不保证每个 backbone 支持任意尺寸。导出路径没有显式 LoRA adapter 合并流程，不能承诺直接支持 adapter-only Checkpoint |
| 2D/3D 与交互查看 | NEW | Predictor 明确拒绝 `do_3D` 和 stitch；Web 查看器、透明度叠加、像素值查询/缩放均需新建。完整覆盖现有能力不等于增加 3D 推理 |

### 2.6 关键调用图

```mermaid
flowchart TD
    CLI[train_models.main] --> TRAIN[train_single_model]
    TRAIN --> CFG[resolve_config]
    CFG --> RUN[create_run / setup_logging]
    RUN --> PIPE[ModelRegistry.create_pipeline]
    PIPE --> DATA[BasePipeline / CSVDataManager]
    DATA --> LOADER[create_dataloader / CSVDataset]
    RUN --> MODEL[ModelRegistry.create_model]
    MODEL --> SETUP[pipeline.setup_model]
    SETUP --> LOOP[BasePipeline.train / _train_impl]
    LOOP --> SUB[UnetPipeline / CellposePipeline]
    LOOP --> CP[CheckpointManager]
    LOOP --> PRED[可选 run_inference / Predictor]
    LOOP --> END[training_results.json / finish_run]
    PCLI[predict.main] --> PRED
    PRED --> TIFF[预测 TIFF / manifest 或 metrics]
    TIFF --> EVAL[evaluate.evaluate]
    EVAL --> REPORT[metrics.json / samples.csv / render 子进程]
    CP --> EXPORT[transfer_to_onnx.main / export_onnx]
```

## 3. Frontend 架构

### 3.1 技术选型及边界

采用 React + TypeScript + Vite SPA。以下是基于官方资料的设计选择，实施时锁定经兼容性验证的版本；本文不指定未经本项目验证的“最新版”组合。

| 技术 | 选择与用途 | 使用边界与官方资料 |
| --- | --- | --- |
| Vite | 构建、开发代理、按页面拆包 | 不引入服务端 React 渲染；[Vite Guide](https://vite.dev/guide/) |
| Ant Design | Layout、Table、Tabs、Modal、Input、Upload 风格的配置导入控件 | 使用基础组件，不引入整套 Pro 框架；文件导入仅配置/manifest，不默认上传海量数据；[官方介绍](https://ant.design/docs/react/introduce/) |
| React Router | 路由、嵌套布局、URL 搜索参数和懒加载 | 采用 SPA 的 Declarative 模式；数据缓存统一交给 Query，避免重复 loader 缓存；[模式说明](https://reactrouter.com/start/modes) |
| TanStack Query | REST server state、分页、mutation、失效与重新获取 | Task/Run/metrics 不复制到 Zustand；[Overview](https://tanstack.com/query/latest/docs/framework/react/overview) |
| Zustand | 仅跨组件 UI 状态：侧栏、比较选择、查看器图层 | 小范围使用，单组件状态仍用 React；不存第二份任务真相；[官方仓库](https://github.com/pmndrs/zustand) |
| React Hook Form | 动态字段、dirty 状态、field array、服务端字段错误 | Ant Design 作为输入控件，通过 Controller 连接；不再同时维护 Ant Form 的值/校验状态；[Get Started](https://react-hook-form.com/get-started) |
| Zod | API/event envelope 的运行时解析，可由协议生成类型 | 不手写训练模型业务 schema；不得复制 Python 的 LR/尺寸/恢复规则；[官方文档](https://zod.dev/) |
| ECharts | loss/LR/吞吐/资源曲线、指标比较 | 按需加载，前端保留有界数据窗，大范围历史由后端降采样；[官方介绍](https://echarts.apache.org/en/index.html) |
| OpenSeadragon | Phase 4 的高分辨率缩放与同步视口 | 需要后端提供瓦片/金字塔；不能期待浏览器直接处理任意 TIFF/NPY。Phase 2 先用 PNG 缩略图；[官方介绍](https://openseadragon.github.io/) |

### 3.2 配置 Schema：服务端单一规则源

**已有实现：**当前没有 Schema，`defaults.py` 提供值，`config.py` 执行过程式验证。**已确定设计/拟建：**Phase 1 逐项迁出已有类型、nullable、范围、枚举声明为共享 Python 字段规格，`validate_config` 和 Schema 导出使用同一份规格；不为此重构训练引擎，也不改用一套全新的配置框架。

| 模块 | 负责 | 不负责/禁止 |
| --- | --- | --- |
| 现有 `defaults.py` | `COMMON_DEFAULTS/MODEL_DEFAULTS`，保持代码默认值唯一来源 | 不承载布局、设备探测；Exporter 不复制默认值 |
| 现有 `config.py` | 保留 read/merge/alias/override/resolve/validate/resume 入口、模式语义、派生值和路径规则；调用共享规格做字段验证 | 不依赖 FastAPI、React 或 UI Metadata；业务交叉规则仍由这里执行 |
| Schema Provider（拟建纯 Python 模块） | 组合默认树与显式 FieldSpec，向验证器/Exporter 提供类型、nullable、元素类型、范围、enum、只读性质；字段集合与 defaults 对齐 | 不访问 GPU、构造模型或扫描文件；不复制一份 validate_config；不能仅靠默认值猜出所有规则 |
| UI Metadata（拟建静态元数据） | 字段标题、说明、分组、顺序、控件提示、展示条件及高级参数标记 | 不定义第二份 min/max/enum/default 或训练合法性；隐藏字段不自动改变有效配置 |
| Schema Exporter（拟建纯函数） | FieldSpec → JSON Schema；拼接 UI Metadata，生成 schema_hash，列出需要服务端验证的约束 | 不执行新业务验证，不承诺 JSON Schema 表达所有 Python 条件 |
| Configuration Service（拟建应用层） | 调用 resolver/Exporter，管理 YAML 导入导出、Preset、Diff、preflight、DTO/错误适配、快照与摘要 | 不手写另一套参数约束；FastAPI/Pydantic 只校验请求外壳，不重新定义训练参数模型 |

依赖方向为 `defaults + FieldSpec → config.py 验证`、`defaults + FieldSpec → Schema Provider/Exporter → 前端`；UI Metadata 只在导出端加入。FieldSpec 不反向导入 Configuration Service。保留复杂语义函数而不是强求所有规则声明化：设备可用性、恢复优化器冲突、Cellpose 尺寸约束等仍由 Python 执行，Schema 可引用 rule ID/说明，但不生成第二套独立 JS 逻辑。

CLI 兼容迁移要求：一次迁移一种既有规则，同时删除对应旧声明，并用既有测试保护 `defaults < YAML < explicit overrides`、ALIASES、null/false/0/列表、路径基准、差分 LR 和 scheduler 派生行为。保持函数签名与 `ResolvedConfig` 来源属性，错误仍兼容 `ValueError`；新结构化错误可使用其子类附带字段信息。不得把此前合法配置在 Schema 迁移中悄悄收紧，新增约束需单独说明/测试。内置两模型先覆盖，通用第三方配置插件框架延后。

配置响应包含 `schema_version`、`schema_hash`、`pipeline_revision`、JSON Schema、`ui_schema`、原始默认值、模式/能力限制，以及只能通过服务器判断的规则说明。不能仅从 `COMMON_DEFAULTS` 猜出 list 元素类型、nullable 类型或完整枚举。对复杂 union 用通用控件；未知 Schema 版本应阻止提交并提示刷新。

配置流程：

1. 选择 model + mode，获取 Schema 和代码默认树。字段以路径如 `training.optimizer.lr` 标识；object/array/enum/nullable 均动态渲染。
2. 用户可导入一个 YAML、编辑字段、追加显式 overrides。表单区分“继承默认”“显式 null”“false”“0”“空数组”；隐藏条件字段保留/移除由后端声明，不能偷偷重置。
3. `POST /configurations/resolve` 调用现有 `resolve_config(..., mode=...)`；返回最终值、变更来源、派生值、alias warning、errors。来源包括 defaults/YAML/override/derived/Workbench-managed，派生值不可反向误当为用户显式输入。
4. 当前 ValueError 不总能可靠提取字段路径；扩展结构化错误，响应 `{path, code, message, related_paths}`。无法定位的旧错误保留为表单级错误，不能靠英文错误文本正则硬编码业务。
5. 前端用后端 Schema 做基础类型提示，跨字段与文件/设备检查交由服务端；最终创建任务必须重做权威校验。Zod 只验证协议结构。
6. Submit 带 `schema_hash/config_digest`，后端发现代码/Schema 变化返回 409，先重新解析再提交。训练启动前再次核对数据和权重指纹，防止排队期间输入变化。

`resolve_config(device=None)` 会导入 torch 并探测 CUDA。Web 进程的解析工作通过短生命周期 CPU/preflight 辅助进程执行；设备自动选择由资源服务提供明确快照并在执行时复核。`create_pipeline` 会初始化数据管理器，不能用它生成表单。

#### 3.2.1 Configuration Presets 与 Configuration Diff（Phase 1 必须，拟建）

Preset 保存为 `<workspace-data>/presets/<preset_id>/vN.yaml`，旁边 metadata.json 记录名字、model、schema_hash、版本和内容 hash；使用不可变版本文件及原子提交，不新增 presets 表。内置样例只读，保存修改创建用户版本；禁止隐式合并多个模板。选择 Preset 等同选择这一个实验 YAML，后续表单改动是显式 overrides，原来的 CLI 三层优先级不变。

保存模板时提供两个清楚区分的操作：“保存实验模板”导出 authored YAML（选择 YAML 与表单显式修改的合并结果，保留 null/false/列表语义）；“导出执行快照”导出完整 resolved YAML 供追溯。前者不自动固化 managed 输出目录、自动设备结果和派生学习率，也不自动带入旧 resume checkpoint；用户显式写入的本地 dataset/weight 路径可保留但标为不可移植，并必须在新机器重新 preflight。Preset 不是源码模型 YAML 的隐式继承层。

Configuration Diff 有两种：①输入 Diff 比较两个 authored 配置，标明新增/删除/继承/null/列表变化；②有效值 Diff 对同一 resolver/Schema/环境快照下的 before/after 重新解析，显示 path、old/new、来源、derived 影响与 managed 输出替换。模型/设备/输入 hash 或 Schema 不同应展示差异原因；与历史 Run 比较用已保存 resolved 值，不以当前 defaults 重写历史。数组默认按整体值比较，数值不为显示方便丢精度；本功能是当前配置与模板/既有快照的审阅，不是 Phase 3 跨实验性能比较。

#### 3.2.2 三类 Preflight 的边界

| 能力 | 检查范围与输出 | 阶段/资源边界 |
| --- | --- | --- |
| Static Preflight | 配置解析、模型/Pipeline 相同、CSV 表头/split/必需目标列、主/辅 CSV、路径存在、输出冲突、恢复声明与 snapshot 可比性；报告 errors/warnings/unverified | **Phase 1 必须**；CPU，无模型构造/训练/下载。图片尺寸可抽样检查并注明范围，非全量数据质量认证 |
| Resource & Environment Preflight | 解释器与包版本/依赖、目标设备可见性、GPU 外部占用/当前空闲显存、RAM/磁盘与读写权限、原始权重/adapter 是否齐全 | **Phase 1 必须**；短 CPU helper/设备查询，有超时。当前空闲显存不保证峰值训练内存充足；GPU 忙通常进入 QUEUED，依赖缺失或设备不可用才阻止提交 |
| Runtime Smoke Test | 构造选定模型、实际读取少量样本、forward/loss；可显式选择一次 backward/optimizer step 来诊断训练路径 | **Phase 2 可选显式 Task**，不是每次 submit 自动运行。GPU 时占同一锁，隔离临时模型/RNG/目录，不更改训练 Run；默认无下载，结果带配置/数据/权重/环境 hash |

Phase 1 的“执行 Preflight”在创建训练 Task 前返回表单级报告，使用有超时的 CPU helper、异步等待，不阻塞事件循环；不在每次按键时启动子进程。检查超时返回未完成项，不宣称通过。真正 submit 的 CREATED→PREFLIGHT 必须再次检查并持久化报告；表单报告不是永久通行证。排队启动前复核可变输入与资源，报告含 checked_at、scope、fingerprints、rule/schema revision、未检查项。模型实际加载/训练失败仍可能发生在 RUNNING.initializing；不能把 smoke test 延后解释为 Phase 1 不做基本环境检查。

### 3.3 状态和组件组织（拟建）

```text
frontend/src/
  app/             router、providers、AppShell、ErrorBoundary
  api/             生成的 DTO、HTTP client、WS client、cursor 管理
  features/        overview、tasks、configuration、monitor、datasets、models
                   experiments、evaluation、comparison、prediction、artifacts、settings
  components/      SchemaForm、TaskStatus、LogViewer、MetricChart、ArtifactTable
  stores/          UI 偏好、CompareSelection、ViewerLayers
```

Query key 至少包括实体 ID、筛选条件和配置版本。WS `task.state_changed` 触发对应 query 失效；metrics 增量按 event ID 去重；断线恢复后重新拉取任务快照。日志使用虚拟列表/有界缓存，不能每次刷新下载全部日志。页面 loading、empty、stale、permission/error 和 backend disconnected 均要有明确状态；连接断开不等于训练停止。

## 4. Backend 架构

### 4.1 部署与职责

```mermaid
flowchart LR
    UI[React SPA] -->|REST| API[FastAPI / 单实例]
    API -->|WebSocket| UI
    API --> SERVICES[配置 / 数据 / 模型 / 实验 / 评估 / 产物服务]
    API --> TM[进程内 Task Supervisor / Task Manager]
    SERVICES --> DB[(SQLite WAL)]
    TM --> DB
    TM -->|启动 / 控制文件| WORKER[独立 Python Worker]
    WORKER --> ADAPTER[Pipeline Adapter]
    ADAPTER --> PIPE[现有 Pipeline / Predictor / evaluate / export]
    WORKER --> LOCK[进程持有的 GPU OS 锁]
    WORKER --> FILES[(日志 / events.jsonl / 状态 / Run 产物)]
    FILES --> INGEST[Metrics 与 Event Ingester]
    INGEST --> DB
    INGEST --> API
    RM[Resource Monitor] --> API
```

单 FastAPI 进程内运行 Task Supervisor（合并 Dispatcher、Process Manager、Reconciler 的执行协调职责）与事件导入协程；它们随 API 重启。Task Manager 是业务状态事务模块，不是另一个常驻进程。训练 Worker 独立于 API 生命周期、先写本地文件，不等待 HTTP/WS 消费。只有 API 进程内的写入协调器写 SQLite，Worker/辅助进程不写业务表。

模块名表达职责，不要求每项都建框架、服务或独立线程。Phase 1 使用一个应用、一个 Supervisor 实例和一个数据库仓储即可；禁止多 Uvicorn workers，生产运行关闭 autoreload。开发重载的行为不能作为 Windows 服务重启验收的替代。

#### 4.1.1 Worker 方案比较与最终决策（ADR-01）

| 维度 | 方案一：FastAPI + 进程内 Task Supervisor + Worker | 方案二：FastAPI + 独立 Supervisor + Worker |
| --- | --- | --- |
| 实现复杂度 | 一个管理进程；复用 SQLite/文件协议和统一写入器 | 另增常驻进程的启动、停止、升级、单实例检查与通信；本地 IPC 或 SQLite 命令轮询都需定义一致性 |
| Windows 生命周期 | Worker 自持资源/Job 句柄，API 退出不关闭它们；宿主 Job 约束须实测 | Supervisor 可持续持有 Worker/Job 句柄，API 重启更直接；Supervisor 自身退出/宿主 Job 仍需明确处理 |
| API 重启恢复 | 活跃 Worker 继续；API 返回后核验身份并补 JSONL/result；离线时不调度新任务 | API 离线也可派发/收尾，重连 Supervisor 即可；还要测试 Supervisor 崩溃这一额外故障域 |
| PID 身份核验 | 必须持久 task/nonce/PID/create_time，并交叉验证 executable | 同样必须；常驻父进程不能覆盖 Supervisor 重启后的 PID 重用问题 |
| GPU Lock | Worker 持有 OS 锁，tasks 行提供持久 reservation | 仍应让 Worker 持锁；不能随 API/Supervisor 崩溃释放 GPU 资格 |
| 子进程清理 | Worker 自持 Job 方案与不可继承句柄需验证；API 重启后不能依赖旧 Popen handle | Supervisor 持 Job/等待退出较直接；其崩溃时是 kill-on-close 还是存活接管仍需选择 |
| 故障恢复 | 一套 launch/ready/start、结果文件、DB 对账 | 除同类进程/文件对账，还需 API–Supervisor 断连、重复命令与写入归属恢复 |
| 维护成本 | 符合个人、单机、单 GPU，部署点少 | 只有常驻队列需求带来的收益足够时才值得；不是分布式组件，但仍增加本地维护面 |

**已确定设计：选方案一用于 Phase 1。** 方案二延后，不预建 IPC/RPC 抽象。停止请求已被 API 持久化时，重启后可补投；API 离线期间新请求不能被接受，界面必须显示离线。已运行 Worker 完成后继续保存 result/JSONL，下一任务等 API 回来再派发。

**尚未验证：**Worker 自持 Job、隐藏启动、宿主 Job breakaway/嵌套以及 API 被强制结束后的存活。在 Phase 0 实施准备中用 fake Worker 验证，不需要真实训练。若该 Windows 宿主无法满足方案一的进程独立/清理契约，则阻止上线并重新评估方案二的常驻启动方式；不能降低“API 重启不杀已运行训练”的要求。选方案二时必须另作单写者/控制协议决策，不能同时宣称两进程自由写库与全局单写者。

### 4.2 模块设计

| 模块（拟建） | 输入/输出与职责 | 复用点、隔离与依赖 |
| --- | --- | --- |
| Configuration Service | YAML/patch → Schema、resolved config、errors、digest | `config.py/defaults.py`；短辅助进程执行解析/preflight；依赖模型能力与数据引用 |
| Dataset Service | manifest 注册、版本、分页样本、扫描、统计、预览、转换 | 包装 CSV/tools；后台 CPU 任务，GPU flow 任务进入统一 GPU 队列；不为列表创建 DataLoader |
| Model Service | catalog、defaults、依赖可用性、权重登记/探测 | `ModelRegistry.get_model_info`；构造/加载检查放入 Worker；已有权重文件不重命名或覆盖 |
| Task Manager | create/validate/enqueue/cancel/retry、状态事务、调度顺序 | SQLite 乐观版本与 reservation；只调用 Process Manager，不执行训练 |
| Worker / Process Manager | 启动握手、身份、心跳、控制请求、进程树、恢复对账 | Python subprocess + OS adapter；独立进程执行 Pipeline Adapter |
| Experiment Service | experiment 分组、Run 快照、血缘、历史导入、比较 | `run_record` 文件索引；导入不重写历史记录，无 PID 的历史 Run 不伪装成可控制任务 |
| Metrics & Event Service | JSONL 导入、去重、游标、历史查询、WS fanout | 本地事件先持久化再入库再推送；不靠 W&B 或日志正则作为指标主源 |
| Evaluation Service | 固定数据版本+预测集合+协议 → evaluation job/report | `evaluate.evaluate / InstanceMetrics / SegMetricsTorch`；绘图子进程；Phase 3 允许导入已有预测，无需依赖 Phase 4 新推理任务 |
| Artifact Service | 注册、hash、下载、预览、pin、版本、引用保护、清理 | Checkpoint bundles、manifest、ONNX；重型哈希/解码放后台；只在允许目录访问登记路径 |
| Resource Monitor | CPU/RAM/磁盘/GPU 显存/利用率与可用性 | 新建；可选 psutil 与 NVML/nvidia-smi adapter；不可用返回 null+reason，不以 0 冒充；Web 进程不导入 torch 做资源采样 |

#### 4.2.1 Phase 1 基础选择与 Phase 2 完整管理

| 对象 | Phase 1 必须的基础能力（拟建） | Phase 2 增量（拟建） |
| --- | --- | --- |
| Dataset Manifest | 选择已有主 CSV、可选 secondary_csv、data_root、列映射、filter；保留原始 manifest 字节与 hash 到 Run 快照；不是图像上传平台 | datasets family/version、目录扫描、统计缓存、分页预览、转换任务和 run_datasets |
| 原始数据路径 | 记录 source CSV 路径、各 manifest 的解析上下文；快照搬进 Run 后仍使用原 data_root。当前 resolver 默认 data_root 是 PROJECT_ROOT，不是 CSV 所在目录 | 新 data_root/列映射/filter 形成新版本；迁移/重定位显式操作，不改旧 Run 的来源 |
| Dataset Version | 仅“本次输入快照标识”，包含 manifest hash + data_root + 列映射/filter/角色；不声称已经有完整版本管理 | 每版本冻结 manifest 与解释上下文；原始图片可选内容 hash，否则只能证明清单与解释一致，不能证明图像内容不变 |
| 样本身份与数量 | 校验保留原始行号；显示原始行数、过滤后行数、按规范绝对路径去重的唯一图像数。训练实际每 epoch 数以 loader/sampler 返回为准，启动前不确定则标估计 | sample_id=版本指纹+原始行身份，排序/过滤不改变 ID；保留重复行，原始图像内容去重单独定义；repeat/mix/weight/epoch_samples 分开展示 |
| Model/Pipeline | `list_models/get_model_info` 提供 cellpose/unet；选择模型后展示同名 Pipeline，遵守现有相等约束；backbone/architecture 仍是完整配置字段 | models catalog 快照、依赖探测记录、受控 runtime probe 和管理页 |
| Model Capability | 分别显示 declared、dependency-detected、runtime-verified 证据；未测状态不能显示可运行保证 | 按模型/配置/环境版本保存实际诊断结果；依赖安装后旧 probe 可失效 |
| 预训练权重 | 允许选择可信本地文件，登记 artifacts 的 path/hash/用途/来源声明；包括辅助模型及 LoRA 必要文件；无需 models 表 | 权重目录/搜索/显式下载与导入任务、模型关联、run_artifacts；目录浏览不触发下载 |

Phase 1 用 `settings` 保存允许的根目录和少量最近使用路径；`runs.input_snapshot_json` 保存权威输入，不从最近使用列表还原历史。已有内置预训练名称若本地无缓存，preflight 要求用户先准备本地文件；不在启动中默默下载。两类配置仍可由 YAML 表达全部既有训练参数，不做不必要的 Dataset/Model CRUD。

辅助 CSV、sample_weight、filter、repeat 和 epoch_samples 可能改变采样数，唯一图像数不能代表工作量。不存在的过滤列在当前 `create_dataset` 路径可能被忽略，Static Preflight 至少给出明确告警。实例评估的稳定 sample ID/规范化列映射继续按 Phase 3 契约实现。

### 4.3 Execution Adapter 的选择

Phase 1 使用薄 Python Adapter，在独立 Worker 中沿现有调用链执行：`resolve_config → create_run → setup_logging → ModelRegistry.create_pipeline → create_model(model_settings) → setup_model → train → write_record(training_results.json)`。必须沿用同一份 `ResolvedConfig`，在调用 `train` 前执行现有入口同样的 `pipeline.run_dir = run_dir`，否则 `BasePipeline.train` 会自行分配第二个 Run。它只接管编排、事件连接和退出协议，不复制 `_train_impl`。调用公共函数时记录 adapter 版本，保留 tracker/file handler 的 finally 清理。

原 `train_single_model` 仍为 CLI 主入口；若直接复用它，必须检查返回值的 `error/success=False`，不能把“函数正常返回”当作成功。正式接入可抽出共享编排函数并加可选 observer，使 CLI 与 Worker 共用，属于 Phase 1 有测试保护的小范围扩展；不允许后续形成两套训练初始化规则。

对现有 Pipeline 拟增加的最小契约：

- 独立于 W&B 的可选 `event_sink`，默认空操作；step 标量采样、每 epoch 训练汇总/实际验证汇总、checkpoint committed、训练/推理阶段边界。保留原有 callback/W&B 行为，事件中不传 tensor 或模型对象。
- 可选 stop token，在一个 epoch 完成验证、调度器、early stopping 状态和 Checkpoint 提交之后检查；返回明确 cancellation outcome，跳过训练后推理。`BasePipeline.train` 与外层编排的完成记录也须识别该 outcome，不能无条件 `finish_run(error=None)` 把取消写成成功。不能在现有 `on_epoch_callback` 直接抛异常实现安全停止，因为此回调发生在 early stopping 和 Checkpoint 状态更新之前。
- Checkpoint 与结构化记录的原子提交，以及带版本的产物完成事件。LoRA 多文件 bundle 需目录版本/manifest 提交，不是单文件 rename 即可完成。

上述都是 **EXTEND**，现阶段未实现。只有这些契约落地并通过测试后才可宣称 Phase 1 有结构化实时监控和“保存后停止”。无扩展接入只能提供日志跟踪、已有 Checkpoint 恢复及强制终止，不能作为完整 Phase 1 验收。

### 4.4 文件布局与复现

所有路径均为未来运行时目录，不在本轮创建：

```text
<workspace-data>/
  workbench.sqlite3                  # 本地盘，配套 WAL/SHM
  locks/                             # scheduler singleton 与 GPU OS 锁
  tasks/<task_id>/<attempt_nonce>/
    submission.json                  # 用户输入、引用、Schema/hash
    launch.json                      # 启动规格和确定的 Python/cwd
    identity.json                    # Worker 原子写入
    heartbeat.json                   # Worker 独立线程原子更新
    control/                         # start/stop 请求，按 request_id 去重
    events.jsonl                     # 单 writer、递增 source_seq
    stdout.log / stderr.log
    result.json                      # 原子最终 outcome + run_dir + 错误
    runs/<pipeline_generated_run_id>/ # create_run 保留现有命名
      input_config.yaml / resolved_config.yaml / run.json
      logs/ / checkpoints/ / predictions/ / evaluation/ / export/
  datasets/<dataset_id>/              # manifest 快照、统计与索引
  artifacts/<artifact_id>/            # pin 的不可变 bundle / 校验清单
  cache/previews/                     # 可重建的缩略图/瓦片
```

Workbench 的 `runs.id` 在创建时分配；Pipeline 实际目录 ID 由 `create_run` 分配后通过事件绑定为 `pipeline_run_id/run_dir`。不预测时间戳目录，也不假设传入 experiment.name 能指定 Run ID。Worker 为 task 设置独占 `experiment.output_dir`，并将各类输出目录设置为 null 交由 `create_run` 填充；用户的外部输出偏好保存在原始提交中，托管运行不允许两个任务共写固定目录。外部导出是单独复制操作。

除现有代码快照记录，Workbench 另存 Python 路径/版本、关键包版本、平台/GPU/驱动、Schema/adapter 版本、manifest hash 和实际权重 hash。hash 证明输入身份，不等于可还原环境；数据文件默认记录路径+size+mtime，提供可选内容 hash，并在 UI 标注复现等级。排队期间代码变更应重新 preflight；需要严格运行中源码隔离时，后续提供只读代码快照，不能声称现有 `source_sha256` 已经归档源码。

## 5. Worker 与 Task Lifecycle

### 5.1 Task、Run、Experiment 的关系

- Experiment：用户对多个 Run 的分组，删除/归档分组不自动删除数据文件。
- Run：一次不可变的 train/predict/evaluate/export 执行定义及结果。运行失败也保留；重新训练或恢复创建新 Run。
- Task：执行与调度记录，描述命令类型、状态、进程身份及资源需求。第一版每个执行型 Run 对应一个 Task；扫描/预览/权重探测等辅助 Task 可无 Run。
- Attempt nonce：一次进程启动的唯一身份。第一版不在终态 Task 内自动重试训练，retry 创建新 Task/Run；进程 spawn 与恢复对账仍需要 nonce 防重复启动。
- `runs.status` 是其 Task 状态的事务性投影；Pipeline `run.json.status` 是底层执行证据，保留原值，不充当管理层真相。历史导入无法确定是否完成时标为 INTERRUPTED，并注明 imported/unknown provenance。

### 5.2 状态、合法转换与不变量

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> PREFLIGHT: submit
    CREATED --> CANCELLED: cancel
    PREFLIGHT --> QUEUED: passed
    PREFLIGHT --> FAILED: invalid
    PREFLIGHT --> CANCELLED: cancel
    QUEUED --> PREFLIGHT: inputs changed
    QUEUED --> RUNNING: identity verified and start authorized
    QUEUED --> FAILED: launch failed
    QUEUED --> CANCELLED: cancel before execution
    RUNNING --> FINALIZING: execution ended or loss confirmed
    FINALIZING --> COMPLETED: success and required artifacts verified
    FINALIZING --> FAILED: known execution or finalization error
    FINALIZING --> CANCELLED: cancellation acknowledged and exited
    FINALIZING --> INTERRUPTED: exit without reliable outcome
```

| 状态 | 含义与允许操作 | 离开状态的条件 |
| --- | --- | --- |
| CREATED | 提交载荷已持久化；可编辑草稿/submit/cancel | submit 冻结配置版本；输入修改增加 version |
| PREFLIGHT | 检查 Schema、配置、输入路径/列/格式、依赖、磁盘、恢复兼容性 | 成功到 QUEUED；失败到 FAILED；取消需停止本次辅助检查并确认未授权训练 |
| QUEUED | 等资源，或已保留启动 nonce、处于握手阶段 | 身份核验、OS 资源锁、持久 start 授权后到 RUNNING；未执行可取消 |
| RUNNING | 已授权独立进程执行，phase 可为 initializing/training/validating/predicting/stopping | 只发 stop request，不立即终态；确认执行/子进程结束后进入 FINALIZING |
| FINALIZING | 执行已结束；导入最终事件、结果、清单与错误，核验产物 | 重入幂等；终态必须附 outcome/evidence；不能从这里再次启动训练 |
| COMPLETED | 执行成功、结果协议完整、必需产物可用 | 不可修改；可派生 predict/evaluate/export 或新训练 |
| FAILED | 有明确失败：配置、启动、CUDA/OOM、异常、退出码或必要产物损坏 | 不自动重跑；retry 新建任务，保留原错误 |
| CANCELLED | 未开始时取消，或运行时已确认执行停止且 cancellation 被确认 | 保留已有有效产物，可从已提交 Checkpoint 新建 Run |
| INTERRUPTED | 非正常终止且缺乏可信最终结果，如断电、系统重启、未记录的外部 kill | 不假定最后写入的文件完整；只能验证已有 Checkpoint 后新建恢复 Run |

补充规则：

1. 终态不可转回 RUNNING。所有转换用 `UPDATE ... WHERE state=? AND version=?` 比较交换，在同一事务更新 Run 投影并写 `task_events`。
2. `stop_requested_at` 是 API 已接受请求；可选 `stop_seen_at` 是 Worker 已看到；`stop_ack_at` 专指 Worker 在安全边界实际应用取消。`phase=stopping` 是展示子阶段，CANCELLED 还需进程树退出，不额外虚构 PAUSED 状态。
3. 心跳超时只是 `health=unresponsive`。仍活着或身份不明的进程不自动标 INTERRUPTED，不释放 GPU，不启动第二个 GPU 任务。
4. PREFLIGHT 是幂等只读检查，后端重启可重做；检查本身不构造 GPU 模型。需要真实权重加载/forward 的深度探测作为受资源约束的独立 Task，或放入 RUNNING.initializing。
5. 已有 `run_after_train` 推理属于 RUNNING.predicting；训练 epochs 结束不代表任务完成。正常 early stopping 属 COMPLETED，并记录 `completion_reason=early_stopping`。
6. 对已有活跃 Worker，Web 服务停止不发 cancel。关闭整个工作台时可另提供显式“停止全部任务”，不能与关闭浏览器混为一谈。

### 5.3 创建、启动与消除重复启动窗口

按以下顺序执行，数据库事务不跨进程等待：

1. API 校验请求 envelope、`Idempotency-Key` 和配置版本，事务创建 Run/Task（CREATED）及输入引用。相同幂等键且相同内容返回原记录，不同内容返回 409。
2. submit 固化输入并进入 PREFLIGHT。检查训练 split 非空、目标列/flow 形状、val 是否存在、monitor 可用性、Checkpoint bundle、来源可信性和输出容量。缺少 val 时显示无法进行验证驱动 best/early stopping，不静默宣称这两项有效。
3. 成功写 QUEUED 和 preflight 指纹。单调度器按 priority、queued_at、id 稳定排序；执行前复核指纹，变化则回 PREFLIGHT。
4. `BEGIN IMMEDIATE` 内确认任务可调度，生成 attempt nonce，写入 tasks 的 launch intent；requires_gpu 任务设置 `reserved_resource=gpu:<UUID>`，CPU 训练/asset_prepare 使用 `cpu:heavy` 单槽。唯一约束保证同一资源只被一个 Task 保留。提交后原子生成 `launch.json`。若配置持久化失败，标记启动失败并回收确认未使用的 reservation。Phase 1 不建 resource_leases 表；表单 preflight 的短 CPU helper 不走 GPU 调度。
5. Process Manager 用固定解释器绝对路径、参数数组、固定 cwd、`shell=False` 启动一个 Worker。stdout/stderr 直接写任务文件，stdin 关闭，不用依赖 API 持续读出的 PIPE。环境仅加入所需变量，不能从 UI 接受任意可执行命令。
6. Worker 在导入训练模块前设置 `CUBLAS_WORKSPACE_CONFIG` 等运行环境，核对 launch nonce，建立进程树保护；仅 requires_gpu 任务取得 GPU OS 锁，CPU 任务不得申请 GPU 槽。写原子 `identity.json` 与 ready 事件，此时不分配 GPU 模型、不训练。
7. API/调度器验证 identity 与 reservation，以事务将 Task 转 RUNNING，随后原子写 `control/start.<nonce>.json`。Worker 只对匹配授权执行。若 API 在提交前后崩溃，重启对账可完成同一授权，不再 spawn 第二个 Worker。未授权 ready 等待设有限时，超时退出并写结果。
8. Worker 执行 Adapter；训练创建 Pipeline Run 后立即回报目录和 pipeline_run_id，asset_prepare 不创建训练 Run。先完成必需产物校验、事件/日志 flush 和 DataLoader/绘图等子进程清理，之后才原子写最终 `result.json`，含 nonce、outcome、cleanup_complete、final_source_seq；清理失败不得写 success。最终记录后只释放持有的资源锁并退出，后端仍需核验 OS 退出/树清理证据，不能仅信结果文件。
9. 后端确认进程身份已退出、子进程已清理，再进入 FINALIZING。核验结果、返回值、退出证据及必需文件；结果有效后终态提交，随后 WS 通知。

spawn intent 已提交但 PID 未登记的窗口，必须先扫描该 nonce 的 identity、控制文件和 OS 中带该任务身份的进程。无证据仍有歧义时阻塞该 reservation 并显示待核验，不能靠超时重新启动训练。通过启动握手故障注入证明同一 nonce 最多执行一次，是 Phase 1 的发布条件。

### 5.4 进程身份与平台策略

最小持久化身份为 `task_id + attempt_nonce + pid + process_create_time`，交叉核验 executable_realpath/launch_digest，记录 cwd、参数摘要、GPU UUID、启动方式和版本。host_boot_id 是平台可获得时的辅助证据，不先开发通用机器身份系统。PID 单独不足以识别训练进程；重启后 PID 可能重用。控制前必须核验 PID/create_time/nonce/可执行文件及命令身份，不能杀死仅 PID 相同的进程。参数文件不含密钥，日志不转储完整环境变量。

当前开发机是 Windows，应优先验收 Windows：

- 使用独立于 Web 进程生命周期的启动方式，隐藏控制台；Windows flags 必须在目标 Python/启动宿主下验证，不能机械混用 detached console 与 CTRL_BREAK 假设。
- 采用 Worker 自身持有的 Windows Job Object 管理 Worker 与其子进程，配置最后句柄关闭时清理进程树，并禁止子进程逃逸。关键句柄不能由 API 独占或被 DataLoader 无意继承，否则 API 重启会误杀训练，或 Worker 崩溃后子进程残留。嵌套 Job、宿主自身 Job 限制和自身加入 Job 的行为纳入 Phase 0 可行性验证。
- 正常停止使用控制文件与 Pipeline token；强制停止由 OS adapter 核验后终止对应 Job/已确认的进程树，不能假设 `Popen.terminate()` 在 Windows 会发可捕获的 POSIX SIGTERM。
- Linux 后续兼容使用独立 session/process group，并验证 Worker 异常退出时的子进程清理；支持前不得宣称已经具备同等可靠性。

这是拟建管理契约，当前仓库没有这些 OS adapter。Python subprocess 的参数数组、重定向和平台 flags 以 [官方文档](https://docs.python.org/3/library/subprocess.html) 为依据；Windows 进程组生命周期依据 [Job Objects 文档](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects)。

### 5.5 后端重启与异常退出对账

启动时先取得 scheduler singleton OS 锁并进入 `reconciling`，完成对账后再调度：

| 观察结果 | 处理 |
| --- | --- |
| CREATED/未启动 QUEUED | 保留；已冻结载荷核验后继续排队 |
| PREFLIGHT | 中止旧辅助检查或确认其已退出，再幂等重做；不得并行两次有输出的转换任务 |
| launch intent + ready Worker，无 start 授权 | 根据数据库状态补发同 nonce start 或 cancel；绝不新起另一个训练进程 |
| RUNNING，身份匹配且存活 | 重新关联文件日志、心跳和导入游标；继续运行，不重新训练 |
| RUNNING，心跳陈旧但 OS 进程存活 | 标 health 异常，检查资源/日志；可能只是长 CUDA/IO 操作。保留锁，允许用户明确请求强停 |
| 身份无法读取/核验，或进程树清理不明 | 将 resource health 标 blocked/reconciling；不盲目终止或回收 GPU |
| 进程已退出且有完整可信 result | 导入剩余完整事件，进入 FINALIZING，按结果和退出证据决策 |
| 无 result，但有明确非零退出证据 | FAILED，记录来源为 OS exit；已知是用户 force-stop 则需同时有已执行的终止控制记录 |
| 机器 boot ID 改变、进程已消失且无可信结果 | FINALIZING → INTERRUPTED；隔离半成品文件，保留日志和已有提交 Checkpoint |
| PID 已被其他进程复用 | 不控制新进程；旧任务按退出证据对账，未有结果则 INTERRUPTED |
| FINALIZING 未完成 | 幂等重做索引/核验，不运行模型；有限重试后若必要产物无法确认，FAILED，注明 `execution_outcome` 与 `finalization_error` |

后端重启后通常不能对已不是其子进程的 Worker 再 `wait()` 取得退出码，因此 `result.json` 是重要证据，但必须有匹配 nonce、完整最终序号和正常收尾标记。仅 `run.json=completed`、只有一条“训练完成”日志、或仅进程消失，都不够推断成功。Worker 在底层返回后还可能发生写盘错误；`result.success` 与可观察非零退出矛盾时按 FAILED 处理并保留两份证据。

### 5.6 停止、恢复、暂停

| 操作 | 产品语义 | 实现及限制 |
| --- | --- | --- |
| 取消未启动任务 | 不执行训练 | CREATED/PREFLIGHT/QUEUED 的取消事务与 launch 授权互斥；若 ready Worker 存在，先让其退出后释放 reservation |
| 保存后停止 | 完成当前 epoch 的一致性边界，保存并退出 | **依赖新增 stop token + checkpoint commit 契约**；会等待当前 epoch/验证完成，UI 显示 stop pending。保存失败为 FAILED，不伪报安全取消 |
| 不额外保存的边界停止 | 到 epoch 边界退出 | 明确返回最后一个已有有效 Checkpoint，可能没有。`checkpoint.enabled=false` 时不声称可续训 |
| 强制终止 | 尽快结束经过核验的进程树 | 可能丢失本 epoch 及正在写的 checkpoint。请求已收 ≠ 已终止，只有树已退出才 CANCELLED；无法确认则仍 RUNNING/health 异常 |
| 从 Checkpoint 恢复 | 新建 Run、Task 和输出目录 | `parent_run_id/resume_artifact_id` 记录血缘；原 Run 不复活。显示“从 epoch k 的提交点恢复，下一轮 k+1”及丢失范围 |
| 仅权重初始化 | 新训练优化过程 | load_weight=true；load_optimizer/load_lr_scheduler/resume_epoch=false；UI 标为 fine-tune，不称 full resume |
| 进程内暂停/继续 | 保留模型、优化器、DataLoader/CUDA 状态后原地继续 | 当前 **NEW/未支持**，不提供按钮/API；OS suspend 既不释放 GPU，也不能代替安全暂停 |

停止与自然结束竞争时，以 Worker 确认的执行结果为准：如果成功结束先于 stop ack，则 COMPLETED，响应 stop-too-late；如果已确认取消并提前退出，则 CANCELLED。FINALIZING 后不再接受执行停止（409），但允许查询/重试结果索引。

force 路径通常没有 Worker 安全边界 ack；它以持久 stop_request_id、核验身份后的终止执行记录和 OS 进程树退出证据判定 forced cancellation，并在任务 outcome 中保留原因。不能伪造 stop_ack_at，也不能仅凭“用户发过 force 请求”把随后身份不明的消失都归为 CANCELLED；无可信终止证据仍按 FAILED/INTERRUPTED 对账。

Phase 1 的安全停止必须覆盖用户可配置的训练执行阶段，但不能承诺固定延迟：initializing 在初始化操作前后检查 token，可能尚无 Checkpoint；training/validating 等到当前 epoch 的提交边界；启用 run_after_train 时，predicting 在当前样本/批次完成后检查 token，保留已提交训练 Checkpoint 与部分预测清单。后一处需要最小 Predictor/推理循环观察点扩展，不能把 epoch hook 宣称为已覆盖推理。长时间卡在 CUDA/文件读取时显示“等待安全点”，用户可显式升级 force；强停不算安全停止验收通过。

checkpoint.enabled=false 时 UI 提供“边界停止，不新增恢复点”；需要“保存后停止”必须在提交配置时明确启用 Checkpoint，Phase 1 不做隐藏配置变更。full resume 使用用户选定、已核验 COMMITTED 的不可变 bundle；默认可推荐最近有效版本，但不自动替换指定 checkpoint_artifact_id，也不能用停止按钮点击时间估计已保存进度。

恢复 preflight 要检查：artifact 已 committed 且 hash 未变、配置/模型架构与 dtype/shape 兼容、optimizer/scheduler 状态存在、LoRA adapter/base 权重完整、目标 epochs 大于恢复起点。完整恢复使用 `validate_resume_config` 的现有规则，不能任意改变 optimizer/LR scheduler；调整总 epochs 可能改变派生 scheduler.max_epochs，需展示冲突，不暗中覆盖。旧 Checkpoint 缺少完整配置/训练状态时显示“有限恢复”，不保证等价续训。

恢复引用必须 pin 成不可变 bundle，包含 adapter 与所引用的最佳 Checkpoint（如需保留 best 推理语义）。不能只保存路径指向会被后续覆盖的 `best_model.pth`，或被 `_cleanup_old_checkpoints` 删除的周期文件。Phase 1 必须有基础 pin；完整资产管理在 Phase 4 扩充。

### 5.7 单 GPU 资源互斥

使用两层互斥：Phase 1 由 `tasks.reserved_resource` 的可空唯一字段管理 reservation（第 6.3 节）；Worker 持有按 GPU UUID 命名的 OS 排他锁（Windows 文件字节锁/互斥对象适配，POSIX 文件锁适配）作为启动最后屏障。文件存在不是锁，禁止删除锁文件当作解锁。不为单 GPU 构建通用租约表/TTL 服务。

GPU 模型初始化之前必须取得锁。训练、独立 GPU 推理、GPU flow 生成、实际 GPU 模型探测共享同一槽；CPU evaluate/export 不占 GPU 槽，但采用有界 CPU 任务槽避免 RAM/IO 争抢。第一版 CPU 重任务并发默认 1。

heartbeat 超时仅用于健康诊断，不能因此清空 reserved_resource。释放需 Worker 完成/退出且相关子进程不再占用设备，或进程死亡与树清理得到证实。OS 锁自动释放也不能单独证明子进程已清理。后端进程崩溃不影响 Worker 持锁。Workbench 不能强制约束用户手工运行的其他 CUDA 程序；检测外部占用后显示 external busy/显存不足并等待或重新 preflight，不自动结束其他进程。

## 6. Database Schema：最小集合与分期关系（拟建）

### 6.1 SQLite 策略与表的分期

**已确定设计：Phase 1 七张业务表，不预建未来表/FK。** 本地 SQLite 启用 WAL、每连接 `foreign_keys=ON`、busy timeout；单 FastAPI 进程内写入协调器串行处理短事务，Worker 只写 JSONL/文件。读查询分页，关键状态提交使用 `synchronous=FULL`，metrics 批量提交但不能延迟控制事务。WAL 仍只有一个同时写入者，不将数据库放网络共享盘。[SQLite WAL 文档](https://www.sqlite.org/wal.html)、[外键说明](https://www.sqlite.org/foreignkeys.html)

业务 ID 为 UUID TEXT；时间为 UTC ISO-8601 TEXT；计数/版本为 INTEGER、指标值 REAL、已校验 JSON 为 TEXT。`?` 表示可空，其余 NOT NULL。FK 建索引并默认 ON DELETE RESTRICT；不让数据库删除级联触发文件删除。迁移版本用 `PRAGMA user_version`，无需 Phase 1 再建业务迁移表；迁移代码仍按编号管理。升级前 SQLite backup API 备份与保存文件 manifest，维护窗口执行迁移并 `foreign_key_check`，不复制忽略 WAL 的主文件充当完整备份。

| 阶段 | 新增业务表 | 保留逻辑关系的方式 |
| --- | --- | --- |
| Phase 1 | experiments、runs、tasks、metrics、task_events、artifacts、settings | Run 保存 dataset/model/权重的不可变输入快照；Checkpoint bundle 原子 manifest + pin；单 JSONL 游标/单 GPU reservation 放 tasks |
| Phase 2 | datasets、models、run_datasets、run_artifacts | 将输入快照中可可靠匹配的身份规范化；不能猜测旧版本关联 |
| Phase 3 | evaluations、evaluation_inputs、artifact_dependencies、evaluation_samples | 评估固定样本/多输入、逐样本查询及完整资产依赖保护 |
| 延后，非默认必建 | resource_leases、ingest_cursors | 只有多资源配额或多事件流/分片确有需求时拆表；单 GPU/单事件流无需通用租约框架 |

### 6.2 Phase 1 最小七表

| 表 | 字段（PK/FK/唯一约束） | 规则与职责 |
| --- | --- | --- |
| `experiments` | `id TEXT PK`；`name/description/tags_json TEXT`；`created_at/updated_at TEXT`；`archived_at TEXT?` | 预建 Default 分组；名字可重复；Phase 1 无完整实验比较页也必须保留此实体 |
| `runs` | `id TEXT PK`；`experiment_id TEXT FK experiments`；`parent_run_id TEXT? FK runs`；`resume_artifact_id TEXT? FK artifacts`；`kind/status TEXT`；`model_name/pipeline_type TEXT`；`input_config_json/resolved_config_json/provenance_json/input_snapshot_json TEXT`；`schema_hash/config_digest/source_revision TEXT`；`environment_json/summary_json TEXT`；`pipeline_run_id/run_dir TEXT? UNIQUE`（分别唯一）；`created_at TEXT`；`started_at/finished_at/archived_at TEXT?` | Phase 1 kind=train；后续增加 predict/evaluate/export。status 为 Task 投影；提交后输入不可变。**不建 model_id FK**；模型与数据身份来自冻结快照 |
| `tasks` | `id TEXT PK`；`run_id TEXT? UNIQUE FK runs`；`kind/state/phase/health TEXT`；`priority/version INTEGER`；`payload_json/preflight_report_json TEXT`；`idempotency_key TEXT UNIQUE`；`request_hash TEXT`；`attempt_nonce TEXT? UNIQUE`；`worker_pid INTEGER?`；`process_create_time/executable/cwd/launch_digest TEXT?`；`host_boot_id TEXT?`；`worker_identity_json TEXT`；`reserved_resource TEXT? UNIQUE`；`event_generation TEXT`；`ingest_byte_offset/last_source_seq INTEGER`；`stop_request_id/stop_mode/stop_requested_at/stop_seen_at/stop_ack_at TEXT?`；`exit_code INTEGER?`；`execution_outcome TEXT?`；`error_json TEXT?`；`created_at/updated_at TEXT`；`queued_at/started_at/heartbeat_at/finished_at TEXT?` | 九种 state CHECK；P1 kind=train/asset_prepare（后续扩展），asset_prepare 无 Run；表单 preflight 是有界 CPU helper，训练 preflight 是该 train Task 的状态；version 用 CAS；未保留执行槽时 reserved_resource=NULL；心跳超时不释放占用 |
| `task_events` | `id INTEGER PK AUTOINCREMENT`；`task_id TEXT FK tasks`；`producer_id TEXT`；`source_seq INTEGER`；`type/payload_json/created_at TEXT`；UNIQUE `(producer_id,source_seq)` | DB id 为持久重放游标；Worker producer=attempt nonce；后端状态事件 producer 可用 task_id+state、source_seq=已提交 task version，重启不重置。文本日志/每秒资源样本不全部入库 |
| `metrics` | `id INTEGER PK`；`run_id TEXT FK runs`；`event_id INTEGER FK task_events`；`series_key/name/split/axis/aggregation TEXT`；`axis_value INTEGER`；`epoch/global_step INTEGER?`；`value REAL?`；`value_status TEXT`；`observed_at TEXT`；UNIQUE `(event_id,series_key)` | axis=optimizer_step/epoch/summary，后续扩展 sample；summary axis_value=0；value_status=VALID/UNAVAILABLE/NONFINITE。**无 evaluation_id FK**；用所属 Run 关联后期评估，无需重复 producer/source_seq |
| `artifacts` | `id TEXT PK`；`run_id TEXT? FK runs`；`task_id TEXT? FK tasks`；`kind/logical_name/version/path/media_type TEXT`；`size_bytes INTEGER`；`sha256 TEXT?`；`metadata_json/bundle_manifest_json TEXT`；`status TEXT`；`pinned INTEGER`；`created_at TEXT`；`committed_at/deleted_at TEXT?`；UNIQUE `(path,version)` | run_id 是产出 Run，外部输入登记可为空；kind=config/log/checkpoint/pretrained/result 等。status=WRITING/COMMITTED/CORRUPT/MISSING/DELETED；**无 dataset_id/model_id FK**，暂不开放通用硬删除 |
| `settings` | `key TEXT PK`；`value_json TEXT`；`version INTEGER`；`updated_at TEXT` | 解释器、允许根目录、最近路径、日志限额与采样；不存 OS 锁，不以 settings 取代 Run 输入快照。Presets 是文件，不新增表 |

`runs.input_snapshot_json` 的最小结构包含 model_name/pipeline_type/architecture 配置、primary/secondary manifest 原始路径与副本/hash、data_root、列映射、filter、权重 artifact IDs/hash/用途、preset_id/version/hash 和来源。JSON 只是 Phase 1 冻结记录，不假装具有数据库 FK；因此 Phase 1 不允许通用资产硬删除/跨 Run GC。权重变更创建新 artifact，不原位替换。

各表 JSON 默认 `{}` 或 `[]`；执行前未知时间/身份字段用 null，不伪造数据。未运行的 CREATED Run 可编辑草稿，submit 冻结并记录 digest；旧历史导入属于 Phase 3，无法取得的版本显示 unknown，不从当下环境补成“原始信息”。

### 6.3 Phase 1 约束、循环依赖与事务边界

**GPU reservation：**`tasks.reserved_resource` 唯一且可空，GPU 值为 `gpu:<UUID>`，CPU 重任务值为 `cpu:heavy`；尚未保留执行槽则为 NULL。在 `BEGIN IMMEDIATE` 内确认任务状态/version、写入 reservation 与 nonce，提交后才 spawn。唯一索引防重复保留，Worker OS 锁再兜底；资源请求在 payload，与实际 reservation 分开。reservation 不随状态或 TTL 自动清除，必须确认 Worker/子进程退出。Phase 1 preflight CPU helpers 有界串行；CPU 训练/asset_prepare 通过同字段的 cpu:heavy 单槽约束，不占 GPU，也不为此实现通用资源池。

**JSONL 游标：**每 attempt 一个追加、不轮转的 events.jsonl，`tasks.event_generation/ingest_byte_offset/last_source_seq` 维护导入位置；非指标状态事件不覆盖该 Worker source_seq。stdout/stderr 的游标由文件 generation+offset 提供，浏览器重连按需重读，数据库无需保存每个客户端的读取位置。文件增长按事件采样频率限制，活跃文件不截断；达到磁盘限额要报告错误而非静默删事件。多分片以后才拆 ingest_cursors。

**外键环：**`runs.resume_artifact_id → artifacts.run_id → runs` 是可满足的 schema 环，不需要延迟建空引用：先有源 Run，之后产出 COMMITTED Checkpoint，最后创建引用它的新恢复 Run。创建时核对 checkpoint 来源与 parent_run_id，不允许自引用或指向后代形成血缘环。恢复到外部 checkpoint 时 parent 可空，明确标外部来源。所有旧引用必须真实存在；不关 foreign_keys 绕过校验。

| 事务 | 同一次提交的内容 | 事务外工作 |
| --- | --- | --- |
| 创建/提交 | Run、Task、输入引用快照、配置 digest；状态 CAS、Run 状态投影与 task_events | YAML/manifest 文件预写原子快照；失败文件由后续对账清理 |
| 调度 | QUEUED 校验、reserved_resource、attempt nonce/launch intent | spawn、握手、等待、文件控制 |
| 状态推进 | `WHERE state/version` 更新 Task、更新 Run、写状态事件 | OS 身份/存活检查先取得证据；短事务内核对 nonce/version 未变 |
| 事件导入 | 去重插入 task_events、metrics/artifacts 投影、Worker JSONL 游标推进 | 解析完整行/哈希；提交后才 WS fanout |
| 恢复 | 创建新的 Run/Task、绑定已经 COMMITTED 且 pinned 的 checkpoint、保存来源关系 | 先在 Pipeline 清理目录外制作/核验完整 bundle，不在事务内复制大文件 |
| 文件提交 | 文件完成后才注册 COMMITTED，失败记录可重试 | 写临时路径→校验→原子 manifest；文件与 DB 不能跨介质原子提交，靠对账补偿 |

建议 Phase 1 索引：`tasks(state,priority,queued_at,id)`、`runs(experiment_id,created_at)`、`metrics(run_id,series_key,axis_value,id)`、`task_events(task_id,id)`、`artifacts(run_id,kind,status)`，以及各 FK 索引。metrics 的 run_id 必须与 event 对应 Task 的 run_id 相同，由写入器在事务中校验；避免方便查询的冗余字段出现交叉 Run 归属。

### 6.4 Phase 2 / Phase 3 扩展表与迁移

| 阶段/表 | 字段与约束 | 迁移/保留语义 |
| --- | --- | --- |
| P2 `datasets` | `id TEXT PK`；family_id/version/name、source_manifest_path/snapshot_path/data_root、manifest_sha256/version_fingerprint、column_mapping/filter/stats/fingerprint JSON、status、时间；UNIQUE(family_id,version) | 一行一个冻结版本；status=REGISTERED/VALIDATING/READY/INVALID/MISSING。版本包含解释上下文，不仅 CSV 字节 |
| P2 `models` | `id TEXT PK`；registry_name/catalog_revision/display_name/pipeline_type、default_config/capabilities/dependency_report JSON、status、时间；UNIQUE(registry_name,catalog_revision) | catalog 快照，DECLARED/AVAILABLE/UNAVAILABLE/UNVERIFIED 是证据状态；不替代 Python Registry，也不把每个权重变成新模型名 |
| P2 `run_datasets` | run_id FK runs、dataset_id FK datasets、role、settings_json；PK(run_id,role) | primary/secondary/inference/evaluation；旧 Run 只在指纹/上下文确定匹配时回填，历史快照不删 |
| P2 `run_artifacts` | run_id FK runs、artifact_id FK artifacts、role；PK 三列 | pretrained/auxiliary/input_checkpoint 等输入引用保护；producing run 仍在 artifacts.run_id |
| P3 `evaluations` | id PK、run_id UNIQUE FK runs、dataset_id FK datasets、split/mode/status、protocol_json/protocol_hash/sample_set_hash/summary_json、report_artifact_id 可空 FK artifacts、时间 | mode=instance/binary；status 随 Task 同事务投影；report 是之后产生的输出，初始可空 |
| P3 `evaluation_inputs` | evaluation_id FK evaluations、input_key、prediction_artifact_id FK artifacts、source_run_id 可空 FK runs；PK(evaluation_id,input_key) | 多模型预测输入；外部 prediction 无 Run 也必须登记 manifest artifact |
| P3 `artifact_dependencies` | artifact_id FK artifacts、depends_on_id FK artifacts、role；PK 三列 | 规范化 LoRA/base/best/导出 bundle 引用；同事务拒绝环；不从未知的历史路径猜依赖 |
| P3 `evaluation_samples` | evaluation_id/input_key/sample_id 复合 PK；前两列复合 FK evaluation_inputs；sample_ordinal、included、exclusion_reason?、metrics_json、source/prediction reference JSON | **决定增加**，供逐样本分页、坏例筛选/排序、多输入对齐；sample_id 来自固定数据版本的原始行身份，不使用 basename 或 UI 排序下标 |

Phase 2 才为 `runs` 增加可空 `model_id FK models`，为 `artifacts` 增加可空 `dataset_id/model_id` FK；不在 Phase 1 指向尚不存在的表。无法匹配的历史记录保持 null 和原始 snapshot，后续查询要兼容。Phase 3 metrics 通过 run_id 关联 evaluations.run_id，无需另加重复 evaluation_id；如实测查询需求需要它，须加归属一致性约束。

`evaluation_samples` 是 samples.csv 与固定样本 manifest 的可重建投影，不取代原始结果。`included=false`、缺失置信度与 NaN 需保留原因，不变成零分；原始样本索引和各模型输入一一对齐。先按页面实际使用的少量指标建立查询投影/索引，不一开始为所有指标创建列或通用 EAV 表。批量导入完成后才把 evaluation 标完成，重导入按复合 PK 幂等。

### 6.5 删除保护、保留与一致性

Phase 1 允许归档 Run，允许清理可重建 preview/cache（若存在），**不开放通用 artifact 硬删除或自动跨 Run GC**。活跃任务文件不清理。用于恢复的 checkpoint 在受控清理目录之外形成不可变 bundle 并 pin；LoRA adapter/base/best 的成员路径/hash 写入经过校验的 bundle manifest，不能只引用会被覆盖的 best 文件。对不能封装为可靠恢复输入的格式，应阻止 full resume 并标明原因。

已有 Pipeline 周期清理只影响其原始 checkpoint 目录；索引标 MISSING/retained=false，pin 副本不受影响。Phase 2 用 run_artifacts 补足输入引用；Phase 3 加 artifact_dependencies/evaluation_inputs 后，Phase 4 才开放完整资产删除/保留管理：逐一检查反向引用、active/pinned 状态、返回 409 与阻塞清单，默认不删除外部登记文件。

长期保存 Run/Task/配置/epoch 与结果摘要；step/raw log/资源采样有显式限额政策但不截断运行中的事件文件。文件写入和 DB 不构成分布式事务：COMMITTED manifest 是完整性证据；DB 缺登记则对账导入，DB 有记录而文件被外部删改则标 MISSING/CORRUPT。扫描/hash/模型加载不得占用 SQLite 写事务。

## 7. REST API 与 WebSocket 设计（全部拟建）

### 7.1 通用协议

REST 前缀 `/api/v1`，JSON UTF-8。分页返回 `{items,next_cursor}`，禁止默认返回全部日志/样本；列表筛选参数白名单化。创建返回 201；异步提交返回 202 与 task_id；状态冲突/过期版本 409；请求校验 422；不存在 404；游标过期 410。状态读写含 `version`，修改操作用 `If-Match` 或 expected_version。schema_hash 与任务 version 是不同概念。

错误统一为 `{code,message,request_id,details:[{path,code,message,related_paths}]}`；执行 traceback 记录到任务 artifact，API 摘要提供可定位错误，不将原始 HTML/日志注入页面。所有启动类 POST 支持 `Idempotency-Key`。控制操作返回“已请求”及可观察的任务状态，不同步等待训练结束。

不接受 arbitrary shell command、Python import path 或通配文件删除。单用户仍检查 Host/Origin、严格限定开发 CORS 和 WebSocket Origin；本地会话用于写操作，避免其他网页借 loopback 启动任务。外部权重用 `torch.load(weights_only=False)` 的现有路径会执行反序列化逻辑，因此只允许用户明确登记的可信本地权重；扩展名检查不能形成安全沙箱。

### 7.2 模块 API

表内路径省略 `/api/v1`；`{id}` 为所属实体 ID。Phase 1 仅上线对应基础路径，其余随阶段加入。

Phase 1 API 边界：配置/Presets/Diff/Preflight、无状态模型目录/manifest 选择、Task 控制、基础 Run/Experiment 分组、metrics/logs/events、checkpoint 查询/pin/resume、权重本地登记及 Settings。Dataset/Model CRUD 与 probe 属 Phase 2；历史导入/Comparison/Evaluation 属 Phase 3；独立 Prediction/Viewer/Export/通用删除属 Phase 4。表中完整接口清单不是 Phase 1 待办清单。

| 模块 | Method / 路径 | 请求与返回/语义 |
| --- | --- | --- |
| 系统 | `GET /health`、`GET /overview` | ready/reconciling、DB/worker 协议版本、队列/近期 Run/资源摘要；health 不初始化模型 |
| 配置 | `GET /configurations/schema?model=&mode=` | schema/ui_schema/defaults/hash/revision |
| 配置 | `POST /configurations/resolve` | `{model,mode,input_yaml?,supplied?,overrides,schema_hash}`，input_yaml/supplied 互斥；返回 resolved/provenance/digest/errors/warnings |
| 配置 | `POST /configurations/validate` | 同样的输入 + dataset/weight 引用；权威静态校验；耗时 preflight 通过 Task 提交 |
| 配置 | `POST /configurations/export` | 下载 YAML/提交记录，不写回用户输入文件；仍需包含 overrides/provenance |
| 配置（P1） | `GET/POST /configurations/presets`、`GET /configurations/presets/{id}?version=` | 列出/保存副本/读取单一 YAML 模板与 metadata，返回内容 hash；不可混入业务 YAML 的 UI 元数据；无数据库 presets 表 |
| 配置（P1） | `POST /configurations/diff` | `{before,after,mode:authored或resolved,schema_hash}`，返回按 path 的值/来源/派生差异；模板与历史快照须标明比较基线 |
| 配置（P1） | `POST /configurations/preflight` | 当前配置+输入选择；返回 Static 与 Resource/Environment 报告、检查范围、时刻、digest、未验证项；不构造模型，不运行 smoke |
| 基础选择（P1） | `GET /catalog/models`、`GET /catalog/models/{name}` | 直接包装 Registry/defaults/声明能力；name=cellpose/unet，不依赖 models 表；Pipeline 由相等约束确定 |
| 基础选择（P1） | `POST /dataset-selections/resolve` | `{primary_csv,secondary_csv?,data_root,column_mapping,filter}` → 清单与解释上下文指纹、基本计数/错误；返回 selection descriptor，无 datasets CRUD/持久 dataset_id |
| Task | `POST /tasks`、`GET /tasks`、`GET /tasks/{id}` | 创建 CREATED；P1 TRAIN 含 experiment_id/model_name/config/dataset_selection/resume_artifact_id，不需要未来 model_id/dataset_ids。P2 再支持实体 ID 引用并冻结快照；列表按 state/kind/run_id |
| Task | `PATCH /tasks/{id}` | 仅 CREATED 可改草稿配置/priority，带 version；已提交载荷不可改 |
| Task | `POST /tasks/{id}/submit` | CREATED → PREFLIGHT，202；自动进入 QUEUED/RUNNING，无另一个绕过校验的 start API |
| Task | `POST /tasks/{id}/cancel` | `{mode,save_checkpoint,expected_version}`；mode 为 boundary 或 force；队列取消立即或待 ready Worker 退出；运行中写 stop request。返回 capabilities，未有协作停止时 boundary 请求 409 |
| Task | `POST /tasks/{id}/retry` | 返回新 task/run，显式引用旧任务；训练从头 retry 与 checkpoint resume 分开，不自动推断 |
| Task | `GET /tasks/{id}/logs?stream=&cursor=&limit_bytes=` | `{text,generation,next_cursor,eof}`；按字节游标+UTF-8 边界解码，单次限额 |
| Task | `GET /tasks/{id}/events?after_id=&limit=` | 状态/指标/产物事件分页重放，支持离线后补齐 |
| Dataset | `GET /datasets`、`POST /datasets`、`GET /datasets/{id}` | 注册允许根目录内的 CSV/data_root/列映射为新版本；返回指纹与状态 |
| Dataset | `POST /datasets/{id}/validate`、`GET /datasets/{id}/statistics` | 校验返回 Task；统计响应注明采样/全量、唯一行/repeat/sampler 区别 |
| Dataset | `POST /datasets/scan`、`POST /datasets/{id}/conversions` | scanner 规则、输出 manifest；conversion=mask_to_flows/combine_labels，输出新版本，不改源数据；GPU 需求由后端判断 |
| Dataset | `GET /datasets/{id}/samples?split=&filter=&cursor=` | 元数据、稳定 sample_id、可用 preview 类型；sample_id 由 manifest hash+行身份定义，不能用当前排序下标 |
| Dataset | `GET /datasets/{id}/samples/{sample_id}/preview?layer=&channel=` | image/mask/flow 预览；带 shape/dtype/display transform；重型渲染先返回 202 job |
| Model | `GET /models`、`GET /models/{id}`、`GET /models/{id}/capabilities` | catalog/defaults/compatibility/dependency status；不构造 GPU 模型 |
| Model | `POST /models/{id}/probe`、`POST /models/{id}/weights` | 异步依赖/权重检查或登记；下载若支持必须是显式操作及固定来源，不在查询时自动发生 |
| 诊断（P2） | `POST /diagnostics/smoke-tests` | 显式配置+样本选择+测试范围（forward 或含 backward），创建隔离诊断 Task，共用 GPU 锁；结果绑定全部输入/环境指纹，不复用生产 Run 的可变模型状态 |
| Experiment | `GET/POST /experiments`、`GET/PATCH /experiments/{id}` | 分组、备注、标签、归档；无硬删除训练数据 |
| Run | `GET /runs`、`GET /runs/{id}`、`GET /runs/{id}/configuration` | 结果、环境、源码指纹、配置来源、血缘、状态/底层记录差异 |
| Run | `POST /runs/import` | 扫描允许输出根内已有 run.json；导入任务，幂等按 pipeline ID+路径/hash，不重复创建 |
| Run | `POST /runs/{id}/resume` | `{checkpoint_artifact_id,mode,overrides,experiment_id?}`；mode 为 full 或 weights_only；pin/校验后返回新 CREATED Run/Task；再显式 submit |
| Metrics | `GET /runs/{id}/metrics?series=&axis=&from=&to=&max_points=` | 真实轴值、单位、聚合方式、空缺原因；降采样标识与原始点数；不能把未验证点补零 |
| Comparison | `POST /comparisons` | `{run_ids,evaluation_ids,metrics,alignment}` → 配置 diff、曲线、协议可比性说明；纯查询，不生成新训练 |
| Evaluation | `POST /evaluations`、`GET /evaluations`、`GET /evaluations/{id}` | 输入 dataset version、prediction artifact IDs、mode/split/阈值；创建 evaluation Run/Task，响应 201，随后 submit |
| Evaluation | `GET /evaluations/{id}/samples`、`POST /evaluations/{id}/render` | 逐样本指标/坏例分页；图表由 CPU 子进程生成，返回 Task |
| Inference | `POST /predictions`、`GET /predictions/{run_id}` | 显式 checkpoint+配置+images 或 dataset；创建 predict Run/Task；辅助模型模式通过后端 capability 选择，不能交给拒绝 ensemble 的 CLI |
| Viewer | `GET /predictions/{run_id}/samples`、`GET /predictions/{run_id}/samples/{sample_id}/layers` | 统一 manifest 与图层 descriptor，缺 raw/flow 时明确 unavailable |
| Artifact | `GET /artifacts`、`GET /artifacts/{id}`、`GET /artifacts/{id}/download` | 按 run/kind/status 检索；受控下载，支持大文件流；不将路径当 URL 参数 |
| Artifact | `POST /artifacts/import`、`POST /artifacts/{id}/pin` | P1 限可信本地权重/Checkpoint 登记与不可变 bundle；大文件复制/hash 返回无 Run 的 asset_prepare Task。外部预测集合导入在 P3 |
| Artifact（P4） | `DELETE /artifacts/{id}` | 完整反向引用保护之后才开放；P1 不提供通用硬删除，active/pinned/被引用返回 409；外部登记默认仅移除登记 |
| Artifact | `GET /artifacts/{id}/preview`、`GET /artifacts/{id}/tiles/{level}/{x}/{y}` | 浏览器格式/瓦片；缓存 key 包含 hash+渲染参数，避免旧 mask 覆盖新版本 |
| Export | `POST /exports` | `{checkpoint_artifact_id,model_config,export_options}` 创建 CPU export Run/Task；不假定支持 LoRA 合并或完整 Predictor 导出 |
| Resource | `GET /resources`、`GET /resources/history?task_id=` | 可用槽/外部占用、CPU/RAM/磁盘/GPU 摘要，明确采样时间、unknown；history 读有界采样文件 |
| Settings | `GET/PATCH /settings` | 解释器、根目录、保留策略、资源采样；改变只影响之后任务，活跃任务快照不变；本地密钥不回显 |

### 7.3 WebSocket 与可靠事件

端点 `/api/v1/ws/events`。订阅请求 `{op:"subscribe",task_ids:[...],run_ids:[...],after_event_id:123}`；响应先给 snapshot/watermark，再按序补放持久事件，随后实时流。握手开始先固定重放 high watermark，对期间新事件缓冲，避免“先读快照再订阅”丢事件。

事件 envelope 示例（示例 ID，不是已有事件）：

```json
{
  "schema_version": 1,
  "event_id": 124,
  "type": "metric.batch",
  "task_id": "task-uuid",
  "run_id": "run-uuid",
  "timestamp": "2026-12-11T04:00:00Z",
  "payload": {
    "epoch_index": 4,
    "global_step": 80,
    "metrics": [{"name": "loss", "split": "train", "axis": "epoch", "value": 0.12}]
  }
}
```

| 事件 | 载荷关键字段 | 持久化/消费方式 |
| --- | --- | --- |
| `task.state_changed` | old/new/version/reason/phase | DB 事务事件；前端按 version 更新/失效 Query |
| `task.progress` | epoch_index、batch/step、total、phase | 标清 optimizer step 与 batch；从新 observer 采样，不能虚构 ETA |
| `task.health_changed` | heartbeat_age、identity_status、reason | 健康与业务状态分开；状态变化持久化 |
| `task.stop_requested` / `task.stop_seen` / `task.stop_acknowledged` | request_id、mode、checkpoint artifact | 分别为请求已接受、Worker 已看到、已在安全点应用；最终还须进程树退出，不能凭 received/ack 直接宣称 CANCELLED |
| `run.created` / `run.bound` | run_id、pipeline_run_id、config_digest | 后者绑定实际目录；不能重复分配 Run |
| `metric.batch` | 指标点及真实坐标/聚合语义 | 去重入库后推送；包括 train/val/推理指标，缺失不插零 |
| `artifact.committed` / `artifact.unavailable` | artifact_id、kind、version、hash/reason | 只有完整提交产物才提供恢复/下载按钮 |
| `evaluation.completed` | evaluation_id、report_id、protocol_hash | 结果核验与 task 终态事务之后发出 |
| `log.available` | stream/generation/end_offset | 轻量通知可合并；内容由 logs REST 游标拉取，原始日志不是 DB event payload |
| `resource.sample` | sampled_at、cpu/ram/gpu/disk、availability | 临时实时采样，允许合并丢弃；`event_id=null, ephemeral=true`，不混入持久游标 |
| `stream.gap` / `resync_required` | earliest_available_event_id、reason | 游标过期/日志轮转/协议变化时显式要求 REST 快照与历史补取 |

可靠性规则：

1. Worker 单 writer 追加 JSONL，带 attempt nonce 与单调 source_seq；只导入完整换行记录，半行留到下一次，不因暂时 JSON 不完整使训练失败。损坏中间记录隔离并记 gap，不能静默跳过假装完整。
2. 将 events、metrics、artifact 索引和 ingest cursor 在一个 SQLite 事务提交。崩溃后重复读取依靠 UNIQUE 去重；恢复出的 task_events.id 是稳定重放 ID。投递语义为至少一次，不声称端到端 exactly-once。
3. 持久化在前、WS 推送在后。慢客户端使用有界队列，资源/日志提示合并；持久状态事件不能静默丢失，队列溢出断开并提示从 event cursor 重连。
4. 浏览器指数退避重连，从最后确认 event_id 补放。心跳/ping 与训练心跳独立；断网期间 Worker 继续写文件，API 重启后继续导入。
5. 文件事件按短周期 flush；Checkpoint committed/最终结果使用更强落盘确认。磁盘写满不能保证继续可靠训练：Worker 报告 telemetry/storage error，尝试安全边界退出；UI 标监控中断，不伪造仍持续更新。
6. 设计目标：正常本地负载下状态/已产生指标在 2 秒内可见，后台停机期间由文件积压恢复。该时延是待验收目标，不是当前代码已实现的性能。

FastAPI 支持 WebSocket，但官方内存连接管理示例不提供跨重启重放；本文的 SQLite/file replay 必须自行实现。[FastAPI WebSocket 文档](https://fastapi.tiangolo.com/advanced/websockets/)

## 8. 前端页面、路由与核心组件

所有页面共用 AppShell、任务状态/连接状态、Query provider、全局错误边界。URL 存可分享的筛选/排序/选择，RHF 存配置编辑状态，Zustand 仅存短期 UI 状态。任务控制可用性由后端 `allowed_actions/capabilities` 返回，前端不能仅根据按钮是否显示判断操作合法。

| 页面 | 路由（拟建） | 核心组件/用户操作 | 状态与 API 依赖 | 首次阶段 |
| --- | --- | --- | --- | --- |
| 1. Overview | `/` | QueueSummary、ActiveTaskCard、RecentRuns、ResourceCards | Query overview/resources/tasks；WS 状态变化触发更新 | 1 |
| 2. Training Tasks | `/training/tasks` | TaskTable、StatusFilter、QueuePosition、Submit/Cancel/RetryActions | URL filters；GET tasks、submit/cancel/retry；任务操作后等待权威状态 | 1 |
| 3. Training Configuration | `/training/new`、`/training/tasks/:taskId/config` | ModelDatasetSelector、SchemaForm、PresetPicker/Save、YamlImport/Export、Authored/ResolvedDiff、PreflightPanel、ResumeOptions | RHF 草稿；schema/resolve/diff/presets/preflight、catalog/models、dataset-selections/resolve、POST/PATCH tasks、submit；草稿带 schema_hash | 1 |
| 4. Training Monitor | `/training/tasks/:taskId` | ProgressHeader、Loss/LRChart、ResourceChart、LogViewer、CheckpointTimeline、StopPanel | Query task/run/metrics/logs/artifacts；WS 增量；清楚显示 stop requested/ack/exit | 1 |
| 5. Datasets | `/datasets`、`/datasets/:datasetId` | DatasetTable、RegisterManifest、ScanWizard、SplitStatistics、SampleGrid、ImageMaskFlowPreview、ConversionJob | Query datasets/statistics/samples；分页与 filters 在 URL；Phase 1 只在训练表单内选择 CSV、校验与保存快照，无此完整管理页 | 2 |
| 6. Models | `/models`、`/models/:modelId` | CatalogCards、CapabilityMatrix、DependencyStatus、WeightTable、ProbeResults、SmokeTestAction | Query models/capabilities/artifacts；显式 probe/smoke/weight 操作；P1 在训练表单提供 Registry 选择与本地权重字段 | 2 |
| 7. Experiments | `/experiments`、`/experiments/:experimentId`、`/runs/:runId` | ExperimentList、RunTable、ConfigProvenance、EnvironmentPanel、Lineage | Query experiments/runs/configuration/artifacts；备注 mutation；Phase 1 已保存基础 Run 元数据 | 3（基础 1） |
| 8. Evaluation | `/evaluations`、`/evaluations/:evaluationId` | EvaluationBuilder、ProtocolSummary、MetricTable、BadCaseGrid、RenderStatus | Query evaluations/samples/datasets/artifacts；创建 evaluate Run/Task 再 submit | 3 |
| 9. Experiment Comparison | `/compare?run=...&run=...` | RunPicker、ConfigDiff、AlignedCurves、MetricMatrix、ComparabilityNotice | CompareSelection 仅 UI；POST comparisons；epoch/optimizer_step/wall-time 轴显式选择，不把恢复前后点重复计数 | 3 |
| 10. Prediction Viewer | `/predictions`、`/predictions/:runId`、`/predictions/:runId/samples/:sampleId` | PredictionForm、SampleNavigator、SynchronizedViewports、LayerControls、PixelInspector、ScaleLegend | predictions manifest/layers、artifact previews/tiles；dataset/sample 选中状态进 URL，视口/透明度为 UI 状态 | 4 |
| 11. Checkpoints / Artifacts | `/artifacts`、`/artifacts/:artifactId` | ArtifactTable、BundleInspector、Download/Pin/Resume/Export、RetentionPreview | Query artifacts/dependencies；resume/exports/import/pin/delete；Phase 1 提供 checkpoint 列表、pin 和恢复 | 4（基础 1） |
| 12. Settings | `/settings` | RuntimeSelector、AllowedRoots、ResourcePolicy、RetentionPolicy、Diagnostics | Query settings/health；PATCH settings 带 version；不显示为训练超参数表单 | 1，后续扩展 |

### 8.1 Training Configuration 具体组织

由后端 ui_schema 声明分区：数据/预处理、模型、优化器/梯度累积、精度/compile/LoRA、scheduler、validation/early stopping、Checkpoint/恢复、日志/可视化、训练后推理、执行资源。每个字段显示默认/显式/派生来源。模型变更时先服务端重新解析并展示不兼容字段 diff，不携带旧模型未知字段直接提交。

Phase 1 表单必须覆盖当前有效 Schema 的所有字段，可用“高级参数”通用编辑器呈现尚无专用控件的字段，不能只做 epochs/LR/batch_size 然后宣称覆盖 Pipeline。提交预览同时列出 managed 输出目录、数据版本、真实设备、配置 digest、Checkpoint 是否开启及可恢复性。

表单错误聚焦到字段并列出关联字段。上传 YAML 是解析文本，不直接在服务器任意目录保存；“保存模板”“导出执行快照”“查看差异”“执行 Preflight”是独立操作，导出的 YAML 与最终快照可对照。页面刷新后以 CREATED task 或带版本草稿恢复，不复活已运行任务的编辑态。Resource/Environment 报告展示检查时间与 unknown，Runtime Smoke Test 不出现在 Phase 1 的必经向导中。

### 8.2 Monitor 与 Comparison 的指标语义

图表序列 key 包含 name/split/axis/aggregation；训练 loss 与验证 loss 分开，多个 optimizer group 的 LR 分开。新 observer 在每 epoch 记录实际 train loss 汇总，验证未运行就留下缺口；不能用已有日志中的默认 0 画连续曲线。当前最终 `epochs_trained` 是基于 epoch 计数，恢复 Run 不能据此直接计算“本次新增轮数”，应结合 start_epoch 与事件统计。

比较要求固定 dataset version、sample_set_hash、split、评估模式、阈值、min_pixels、指标定义/实现版本和 aggregation。不同协议允许并列展示但标不可直接排名；不能把 binary 指标与 instance 指标、macro 与 micro、mask-only 与含 confidence AP 混排。旧 Run 缺字段时显示 unknown，不能自动视为相同。

### 8.3 图像查看契约

服务端 descriptor 包含原始 shape/dtype、轴与通道含义、像素间距（无元数据则仅像素单位）、显示归一化范围、坐标变换、可用图层和 artifact hash。原图/GT/预测保持相同原始坐标系，缩放只影响显示；原始 instance ID 保留 uint32 等实际类型，不通过 RGB 颜色反推 ID。

Phase 2 原图/Mask/Flow 缩略图先覆盖 2D；Phase 4 根据尺寸按需生成瓦片，OpenSeadragon 同步 viewport。查看器的阈值/颜色变更仅是显示变更，若要产生新预测或评估需创建新任务并记录参数。Cellpose raw flow/cellprob 未保存时图层禁用并说明缺失；UNet 强度图不得标注为实例分割 mask。W&B 的现有训练验证图不能直接当作本地已落盘预览。

## 9. 五阶段开发路线

本轮完成的是 Phase 0 设计文档的 Revision 2 复核。下述代码改动、运行测试和验证均为后续计划，不是本轮已执行操作。各阶段只在前一阶段的依赖及发布门槛满足后推进；阶段按能力划分，不以创建空目录或按钮数量算完成。

### Phase 0 — Architecture & Integration

| 项目 | 内容 |
| --- | --- |
| 功能范围 | 确认能力矩阵、调用链、状态机、配置/事件/进程协议、DB/API、任务目录规范及最小扩展边界；确定 Windows 首发运行环境 |
| 代码改动范围 | **本轮仅 `docs/WORKBENCH_ARCHITECTURE.md`**。后续进入实施前可在独立测试 fixture 中验证 subprocess/Job Object/锁/握手，不修改业务算法；不以本轮设计授权自动开始实施 |
| 模块依赖 | 当前 `src/utils/config.py`、`run_record.py`、Registry、BasePipeline、CheckpointManager、四入口和测试契约 |
| 验收标准 | 每个已存在能力有真实路径/符号证据；NEW/EXTEND/UNVERIFIED 区分；确认没有把历史工厂、空预览或安全暂停算已有；生命周期与 API/DB 字段一致 |
| 测试方案 | 本轮只做文档链接/符号/变更范围静态检查；实施准备期用无训练的 fake Worker 验证 API 宿主退出后 Worker 存活、PID 重用保护、Job 子进程清理、OS 锁和 start 握手的故障窗口 |
| 风险与门槛 | Windows 宿主 Job 约束可能影响独立进程；未完成验证前不接受“关闭 Web 训练继续”的运行承诺。文档完成不等于该验证已通过 |

### Phase 1 — Training Workspace

| 项目 | 内容 |
| --- | --- |
| 功能范围 | 下方 12 项训练闭环；轻量 Overview/Settings、全字段 Schema、YAML Presets、输入/有效值 Diff、Static 与 Resource/Environment Preflight、进程内 Supervisor、实时指标/日志、边界停止、Checkpoint pin/恢复、完整结果 |
| 代码改动范围 | 新建 `workbench/` 与 `frontend/`，只做七张业务表迁移。Schema Provider/Exporter/UI Metadata 是小型配置包，非新服务。受控扩展 config 共享规格/错误、run_record 原子记录、BasePipeline observer/stop、CheckpointManager 原子提交；训练后推理增加最小取消观察点。共享现有训练编排，不重写优化器步骤、loss、验证顺序或数据增强 |
| 模块依赖 | Phase 0 Windows 进程验证；Configuration/Task/Supervisor/Metrics/基础 Artifact/资源检查；现有 Registry/CSV/Pipeline。不依赖 datasets/models/evaluations 表或完整管理页 |
| 验收标准 | 12 项全部可通过 UI 完成并有证据；刷新/WS 断线/API 重启不重复执行；同 GPU 两请求只执行一个；无 W&B 仍有曲线；取消区分 request/seen/ack/exit；恢复创建新 Run，旧 Run 不变 |
| 测试方案 | fake Worker 故障矩阵、SQLite 事务/幂等、七表 FK/迁移、Schema 与 CLI 等价、Preset 往返与 Diff；后续获准实施时运行临时 CPU train→安全停止→resume 与实际 GPU 验收、浏览器闭环及原回归。开发验收中的 GPU 冒烟不等于第一版提供 Runtime Smoke Test 产品功能 |
| 风险与门槛 | 原回调时序不足以安全停止；不得用 epoch callback 抛异常蒙混验收。完整停机/恢复和每 epoch 指标需新增契约；必需产物写失败不能显示 COMPLETED。默认未开 Checkpoint 时清楚显示不可保证恢复 |

Phase 1 内顺序：先 fake Worker 的状态/持久化/资源锁闭环，再配置 Schema，随后接真实 Pipeline 和事件/停止，最后页面整合。不要先做完整 UI 再补进程正确性。

#### Phase 1 发布清单：12 项功能与验收

| 项目 | 第一版必须交付的可观察行为 |
| --- | --- |
| 1. 选择现有模型和 Pipeline | Registry 提供实际两模型，自动对应同名 Pipeline；architecture/backbone 可配置，不出现虚构兼容组合 |
| 2. 选择 Dataset | 选择现有主/辅 CSV 与 data_root/列映射，显示有效训练集/原始行/唯一图像数，Run 保存快照及解释上下文，无需完整管理页 |
| 3. 编辑完整有效训练配置 | 后端 Schema 覆盖全部现有合法字段，未专门设计控件的复杂字段有通用编辑器；最终仍由 Python 验证；不同模式/模型字段不被前端偷偷丢弃 |
| 4. 导入或保存 YAML 模板 | 单 YAML/Preset 输入、保存副本、导出；原文件不覆盖；导入→编辑→保存→再次解析具有等价 authored 语义 |
| 5. 查看解析和差异 | 可查看完整 resolved、来源、managed/derived 值及相对模板/上次提交的 authored/resolved diff；Schema 变化不得沿用过期解析 |
| 6. 执行 Preflight | Static 与 Resource/Environment 报告清楚列出失败、警告、未验证、输入 hash/检查时间；错误阻止 submit，GPU 暂忙进入排队；不声称已 smoke 通过 |
| 7. 创建并启动任务 | CREATED→PREFLIGHT→QUEUED→RUNNING，独立进程执行；重复提交幂等、单 GPU 互斥、启动窗口崩溃不重复训练 |
| 8. 实时 Metrics/Logs | 无 W&B 仍收到 JSONL 标量、文本日志；图表保留真实坐标/缺口，WS 断线后历史补偿无重复点 |
| 9. 请求安全停止 | 显示请求/已见/应用/退出不同状态；Checkpoint 开启时在一致性边界提交可恢复 bundle；不能用 force 冒充安全停止；初始化/训练后推理语义见 5.6 |
| 10. 查看 Checkpoint | 展示 epoch、指标、COMMITTED/MISSING/CORRUPT、bundle 完整性；恢复用的 pin 副本不受训练目录周期清理影响 |
| 11. 创建恢复 Run | full/weights-only 明确区分、冲突拦截、parent 与 artifact 可追溯；新 Task/Run 与输出目录，原记录不覆盖 |
| 12. 查看完整结果 | 终态有配置/环境/数据指纹、训练结果、日志、有效 artifacts、退出/错误证据；训练后推理若开启，其阶段结果也计入完成；报告失败不能显示成功 |

明确不作为 Phase 1 发布前提：图像缩放/overlay 查看器、Dataset CRUD/扫描转换、模型下载/生命周期平台、Runtime Smoke Test 按钮、跨实验比较、评估、独立推理和 ONNX。必须保留现有 `inference.run_after_train` 配置及训练任务内结果；推迟独立推理产品页不能把这项既有训练行为静默关闭。

### Phase 2 — Dataset & Model Management

| 项目 | 内容 |
| --- | --- |
| 功能范围 | CSV 版本化登记/扫描/列映射、统计/样本预览、Image/Mask/Flow、数据校验与转换任务、模型 capability/依赖检查、预训练权重来源/hash/探测、显式可选 Runtime Smoke Test |
| 代码改动范围 | 增加 datasets/models/run_datasets/run_artifacts 及迁移；Dataset/Model 模块、smoke adapter、样本/预览索引；封装 `tools/`；补 DataManager 只读接口或通过 adapter 消除空接口使用；渲染提取保留原契约 |
| 模块依赖 | Phase 1 Task/Worker/Artifact/Schema；GPU flow 转换共用同一资源锁；数据与权重版本作为 Run 输入关系 |
| 验收标准 | 列表不构建模型或 DataLoader；版本含 manifest 与解释上下文；唯一图像数与 repeat/sampler 数不混淆；缺失/尺寸/标签格式错误可定位原始行；raw 与增强预览区分；查看模型不下载；smoke 只在显式请求时运行，隔离输入/模型状态并共用 GPU 锁 |
| 测试方案 | 临时 CSV 的自定义列、主/辅混合、绝对/相对 Windows 路径、中文路径、空 split、同名文件、repeat/filter、flow 维度与原始实例 GT；预览像素/坐标检查；无可选 backbone 环境目录可读；GPU 转换与训练互斥 |
| 风险与门槛 | 旧路径拼接与列名硬编码；全量扫描/图像解码占 IO/RAM；模型构造可能隐式下载。统计后台执行、分页/缓存有界、转换输出新版本，禁止覆盖源数据 |

### Phase 3 — Experiment & Evaluation

| 项目 | 内容 |
| --- | --- |
| 功能范围 | Experiment 分组/标签/备注、历史 Run 导入、配置与环境 diff、训练曲线对比；导入已有预测集合、固定样本评估、逐样本指标/坏例、离线图表 |
| 代码改动范围 | 增加 evaluations/evaluation_inputs/artifact_dependencies/evaluation_samples 及迁移；新增 Experiment/Evaluation/Comparison 页面；包装 evaluate/metrics/独立 render；固定 sample manifest 与可重建样本索引，不重写指标定义 |
| 模块依赖 | Phase 1 Run/Metrics/Artifact，Phase 2 dataset 版本；已有 TIFF 预测可导入，因此不依赖 Phase 4 才能开始评估 |
| 验收标准 | 相同固定样本和协议的多 Run 可比较；缺失预测/GT 或 basename 冲突拒绝评估；阈值/聚合/版本差异可见；历史缺失信息标 unknown；mask-only 评估不伪造 confidence AP；报告与 Task/Run/artifact 可互相追溯 |
| 测试方案 | 复用 `test_evaluator_uses_same_csv_samples_for_all_models` 等契约；人工小 mask 验证 binary/instance 计数；不一致协议禁止排名；恢复 Run 曲线不重复；重复导入不生成重复记录；绘图进程不导入 torch |
| 风险与门槛 | 相同列名不等于相同指标含义；旧 Run 不一定有逐 epoch 数据；图表 OpenMP 冲突。保留原始报告/协议，不能强行补齐未知历史，保持绘图独立进程 |

### Phase 4 — Artifact & Inference

| 项目 | 内容 |
| --- | --- |
| 功能范围 | 独立推理、辅助模型 capability 路径、统一 prediction manifest、交互查看器/瓦片、可选 raw/flow/cellprob 保存、本地验证图、资产索引/引用保护/清理、CPU ONNX 导出与校验 |
| 代码改动范围 | 新增 Inference/Export adapters 和 Viewer/Artifact 页面；扩展 `Predictor.predict_loader` 统一逐样本 manifest、可选原始输出；必要时包装纯 overlay/flow 渲染；封装导出脚本并记录导出环境/输入输出契约。LoRA merge-export 若实施需单独能力与测试，不在 UI 默认打开 |
| 模块依赖 | Phase 1 GPU/CPU 调度与 pin；Phase 2 preview/权重目录；Phase 3 协议评估；OpenSeadragon 瓦片服务 |
| 验收标准 | 每个预测与原图/Checkpoint/配置/数据版本绑定；原图、GT、预测空间一致；uint32 实例 ID 无损；不存在的 flow/raw 图层明确不可用；推理与训练互斥；下载/删除遵守引用保护；ONNX 标明只包含 forward、已验证形状/数值范围 |
| 测试方案 | image-only CSV、全图奇数尺寸 tiling、重复 basename 拒绝、uint32 TIFF round-trip、辅助模型实际连接、瓦片拼接坐标与显示对齐；ONNX Runtime 与 PyTorch 在列明形状/精度容差下比较；LoRA 仅对已验证流程放行 |
| 风险与门槛 | 大图/多图层占磁盘、金字塔生成耗时；不同模型 raw 输出语义不同；声明 dynamic axes 不等于动态形状有效。缓存限额/显式保存 raw；保留原始数据；未通过的组合在 capability 返回 unsupported/unverified |

## 10. 风险、验收标准与测试边界

### 10.1 风险清单

| 优先级 | 风险与代码依据 | 设计控制/验收证据 |
| --- | --- | --- |
| P0 | PID 重用、后端重启重复启动、提前释放 GPU；当前无进程管理 | nonce+create_time+boot ID、start 握手、DB reservation+OS 锁；逐故障窗口验证 |
| P0 | 直接写 Checkpoint/JSON，强停导致半文件；best/adapter 覆盖 | 原子 bundle commit、hash、完成事件、pin；故障注入后半文件不进入恢复选项 |
| P0 | 现有 `Exception` 捕获不足，`train_single_model` 返回失败字典 | Worker 独立结果协议、退出与结果对账；模拟返回 error、SystemExit、KeyboardInterrupt、OOM、kill |
| P0 | 伪暂停、在现有 epoch callback 中停止导致状态不一致 | 不提供 pause；新增 epoch 提交边界 stop；保存/恢复与未中断基线对照 |
| P1 | Schema 与 CLI 规则分叉，默认值推断漏掉约束 | 共享 Python 字段规格/语义验证；CLI、API、表单提交 resolved_config 对等测试 |
| P1 | `get_sample_data` 空实现、`get_dataset_info` 缺失，路径/列名不同 | 不将方法名当能力证明；adapter/正式接口加契约测试，覆盖数据读取与返回路径一致性 |
| P1 | W&B 关闭后无本地结构化指标，文本 0 值误导 | 独立 event sink；epoch 与验证频率测试；缺失显示 gap，scalar loss 不来自文本解析 |
| P1 | 真正 GPU/LoRA/backbone/ONNX 能力未验证 | capability 区分声明、依赖检测、实测状态；每种组合独立运行证据，不跨模型推广结论 |
| P1 | Checkpoint 反序列化、任意路径、loopback 被其他页面调用 | 可信本地资产登记、root 校验与 symlink/junction 解析、Host/Origin/session；不接受 shell/import path |
| P1 | SQLite 与文件双写、磁盘满、事件重复/丢失 | 原子 manifest、游标事务、重放去重、限额与故障报告；磁盘满不虚假成功 |
| P1 | 数据集/源码/权重在排队或运行中变化，hash 不可还原 | 固化 manifest/配置/输入权重，启动前复核；记录变更/复现等级，严格场景用源码快照 |
| P1 | 评估集合与指标协议不一致 | dataset/sample/protocol hash、固定样本匹配、指标定义显式呈现；不同比较协议不自动排名 |
| P2 | 大图、日志、指标全量加载拖慢 Web | 分页、虚拟列表、限额、CPU 后台渲染、后端降采样；资源未知不伪造 0 |
| P2 | Windows 与 Linux 生命周期不同、绘图 runtime 冲突 | Windows 首发实测；其他平台显式支持矩阵；保留 `evaluate → render` 的独立进程 |
| P2 | 旧 CI/文档被误当验证结果 | [.gitlab-ci.yml](../.gitlab-ci.yml) 仍引用当前不存在的 `tests/generate_test_docs.py`；配置存在不代表 CI 成功。实施期修 CI 单独列改动，当前不修改 |

### 10.2 Phase 1 必须通过的故障与验收矩阵

下列是后续可执行验收计划，本轮不运行。进程管理多数用 fake Worker 即可，不需要真实 GPU 才能验证。

| 场景 | 必须观察到的结果 |
| --- | --- |
| 同时两次 submit / 请求超时后重试 | 同幂等键一个 Task；不同任务同 GPU 仅一项获执行权 |
| launch intent 提交后、spawn 前崩溃 | 对账确定未执行后才继续；不得留下永久不可见队列项 |
| spawn 后、PID 入库前 API 崩溃 | 能用 nonce 找到 ready Worker；不得重复启动 |
| RUNNING 事务后、start 文件前 API 崩溃 | 同一 nonce 补授权，最多执行一次 |
| 训练中刷新/关页/断 WS | Worker 不受影响；重连补齐事件与当前快照，无重复曲线点 |
| 训练中重启 API | 进程 PID/create_time 不变，日志继续，队列第二项不占 GPU |
| Worker 心跳线程停止但训练进程活着 | health 异常；保留 GPU 槽，不自动重跑或错误宣称 INTERRUPTED |
| Worker 消失且 PID 被复用 | 不终止新 PID 进程；旧任务按证据 INTERRUPTED/FAILED |
| boundary stop 与 checkpoint 保存竞争 | 只在提交边界确认取消；完整 bundle 能恢复；损坏/半 bundle 不可选 |
| force stop 有 DataLoader/绘图子进程 | 整个属于该任务的进程树退出；无未知子进程占 GPU 后才释放槽 |
| stop 与自然完成并发 | 最终结果单一且符合 ack/结束顺序；无 COMPLETED→CANCELLED 回写 |
| Checkpoint 保存时磁盘满/进程被杀 | 已有版本仍可用，新版本不登记 COMMITTED；任务明确失败/中断 |
| 没有有效 val、validation.frequency > 1、callback frequency > 1 | loss 曲线无假零；best/early stopping 可用性正确；每点 epoch 正确 |
| 禁用 W&B / W&B 初始化失败 | 训练与本地日志/metrics 持续，不影响任务管理 |
| 从第 k 轮 Checkpoint full resume / weights_only | full 从 k+1，恢复已有状态；weights_only 从新优化过程开始；新 Run 与旧 Run 血缘明确 |
| 改 optimizer/scheduler 后请求 full resume | preflight 拒绝并定位冲突；不偷偷退化为 weights-only |
| 事件写入半行、重复导入、后端提交后推送前崩溃 | 半行待续、唯一键去重、WS 重放不丢已提交持久事件 |
| 删除已被恢复/评估引用的资产 | 409 和引用清单；原 Run 结果仍能读取 |

### 10.3 测试层次与质量门槛

1. **静态契约与单元测试**：状态转换表、配置来源/nullable/override、Schema 导出、错误路径、哈希与路径策略、metrics 坐标/空缺语义、删除引用约束。
2. **进程集成测试**：临时目录和 fake Worker 模拟心跳、stdout、事件、退出；真实 OS 锁/Job/子进程在 Windows 执行，覆盖 API 重启与 PID 核验。mock 不能替代 OS 生命周期验收。
3. **Pipeline 集成测试**：后续获准实施时运行现有 `tests/run_tests.py`，增加微型 CPU train/resume 与新 observer/stop 边界；运行临时路径，不下载真实大模型、不访问 W&B。原回归通过不等于新控制面通过。
4. **真实环境验收**：选择实际用户使用的模型/数据/GPU 跑最小流程，验证 AMP/LoRA/Checkpoint 恢复等被产品声明支持的组合；未验证的组合保持 UNVERIFIED。
5. **Frontend/API 端到端**：配置导入→resolve diff→submit→monitor→stop→resume；断线补放、错误字段定位、列表筛选、文件下载与大日志流。有状态操作验证后端结果，不只截 UI 图。
6. **性能与资源**：在记录 CPU/GPU/RAM/数据规模的基准机上测量。目标：一般列表/状态请求 p95 < 300ms，已产生事件到 UI p95 < 2s；一小时日志/metrics 监控内存不随总记录无限增长；慢页面消费不使训练等待 WebSocket。分别测 observer 开/关开销并记录，不在未测时宣称零开销。

版本发布须同时具备功能、故障恢复和来源追溯证据。Phase 1 的阻断项是进程独立、资源互斥、状态可信、配置一致和可验证恢复；Phase 2–4 的扩展页面不能补偿这些基础项未完成。

### 10.4 尚未解决的技术风险与决策验证门槛

这些是未完成的技术验证，不是本轮已发现运行故障；不得以“设计已确定”取代验证。

| 未决项 | 当前边界/待验证内容 | 最迟解决点 |
| --- | --- | --- |
| Windows Worker 自持 Job | 真实启动宿主的 Job/breakaway、隐藏启动、句柄继承、API 强制退出、DataLoader spawn 清理尚未验证；失败时重新评估 ADR-01，而非默认开第二套 Supervisor | Phase 0 实施准备，真实训练接入前 |
| 停止一致性 | observer/stop token/取消 outcome 当前不存在；需证明 epoch 保存后的 optimizer/scheduler/RNG/scaler 状态可恢复，且训练后推理可在安全点退出 | Phase 1 发布前，强停不替代 |
| LoRA/最佳引用 pin | 现有 adapter/base/best 多文件资产如何冻结与校验仍需实际模型验证；不支持的 bundle 标明并阻止 full resume，不得把路径存在等同恢复成功 | Phase 1 对该组合声明支持之前 |
| FieldSpec 迁移等价性 | 目前 nullable/list/动态 mapping/交叉语义分散；`csv.filter_config`、`evaluation.prediction_dirs` 等不能统一禁止动态键，未校验的列表元素不能只在前端收紧 | Phase 1 Schema/CLI 合同测试 |
| Preflight 覆盖边界 | 不做真实 forward 的静态检查无法排除算子/显存/硬件失败；真实构建在 RUNNING.initializing 报错，Phase 2 smoke 增强但不保证全程训练 | Phase 1 界面语义先明确，后续按需增强 |
| JSONL/盘满与吞吐 | 单流不轮转能简化游标，但长任务磁盘体积、flush 时延、断电尾部丢失与失败报告需要故障注入/负载实测 | Phase 1 发布前 |
| 后续实体回填 | Phase 1 JSON 快照迁移到 Dataset/Model FK 时，旧文件变动或解释上下文缺失不能自动匹配；缺失保持 null/unknown，不改原快照 | Phase 2/3 迁移前 |
| evaluation_samples 规模 | 已确定 Phase 3 需要稳定样本索引；哪些常用指标需要物化/索引由实际规模和查询计划决定，不预建宽表 | Phase 3 样本页验收前 |

### 10.5 本轮交付核对

Revision 2 保留有效能力映射与三层架构，新增 ADR、Worker 两方案比较/最终决策、Phase 1 七表与分期 FK、Schema 模块边界、Presets/Diff、分层 Preflight、基础 Dataset/Model 选择、12 项第一版发布清单及未决风险。源码事实来自静态检查；已确定设计、拟建功能和尚未验证方案均不表述为已实现。

本轮只原位更新 `docs/WORKBENCH_ARCHITECTURE.md`，不修改其他项目文件。没有训练/推理/导出结果，没有依赖安装或服务启动，也没有把历史测试结果写成本轮验证结论。

## 11. Phase 1 详细实施计划（规划，未执行）

### 11.1 目标、交付边界与任务使用方式

本计划落实 Revision 2 的 ADR 与第 9 节 12 项训练闭环，不重做架构选择。开发采用 **Windows 生命周期验证 → fake Worker 控制面 → 配置与输入 → Pipeline 最小扩展 → 恢复链路 → UI → 故障/实际环境验收** 的顺序。Windows Gate 未通过时，不进入业务接入或创建完整前后端项目。

本节中的“新建”“修改”“测试”均指未来实施动作；本轮只更新本文档。任务初始状态全部为 **PLANNED**，验收证据全部为 **NOT RUN**。不因本文列出命令、文件或测试用例而将其视为已实现/通过，也不自动开始下一轮开发。

文件标记：**[新]** 尚不存在、计划新增；**[改]** 已有文件的受控修改；**[复用]** 只调用现有接口、默认不改。下文相对路径均以仓库根为基准，新文件名是具体实施建议，不要求预先生成空目录/抽象层。每个任务建议对应一个可独立审阅的变更集；规模过大可按子任务拆分，但必须满足依赖与 Gate。

Phase 1 固定约束：

- 单 FastAPI 进程内 Task Supervisor、独立 Worker、SQLite 单写入协调器；API 离线期间不派发新任务，已有训练继续。
- 七张业务表；Task reservation 和单 JSONL 导入游标内联，不增加 datasets/models/evaluations/presets/resource_leases 等表。
- 模型/数据采用现有 Registry 与 CSV 选择；完整有效配置、YAML Presets/Diff、两类必需 Preflight 均不可删减。
- 安全停止、Checkpoint 原子提交/pin 和新恢复 Run 是第一版必需；不做暂停、完整资产删除或自动跨 Run GC。
- 保留现有训练后推理行为；不做独立推理页面、图像查看器、实验性能比较、评估或 ONNX。
- 用户可触发的 Runtime Smoke Test 延后 Phase 2；本计划最后的开发验收可执行临时 CPU/实际 GPU 测试，二者不是同一产品功能。

### 11.2 开发顺序、依赖与里程碑

| 顺序/任务 | 交付 | 硬依赖 | 里程碑 |
| --- | --- | --- | --- |
| P1-00 | Windows Worker 生命周期可行性验证及证据 | Revision 2 ADR-01 | **G0**：未通过不得继续实现控制面 |
| P1-01 | 最小应用、协议、路径/会话边界与独立测试入口 | P1-00 | 建立实现与测试基线 |
| P1-02 | 七表、状态事务、幂等与 reservation | P1-01 | 持久化基础 |
| P1-03 | 正式 Worker/Windows adapter、文件握手与结果协议 | P1-01、P1-02 | 无训练的进程执行器 |
| P1-04 | Task Supervisor、调度、取消请求、重启对账 | P1-02、P1-03 | 无训练的状态闭环 |
| P1-05 | JSONL 导入、metrics/logs、REST 重放及 WS | P1-02、P1-04 | **G1**：fake Worker 控制面闭环 |
| P1-06 | 共享 FieldSpec/Schema 与 CLI 等价性 | G1 | 配置规则唯一源 |
| P1-07 | Configuration Service、Presets、Diff、配置 API | P1-06、P1-01 | 可导入/编辑/解析/保存的配置协议 |
| P1-08 | 基础模型/CSV 选择、输入快照、Static/Environment Preflight | P1-07、P1-02、P1-04 | **G2**：配置到可排队任务闭环 |
| P1-09 | 独立于 W&B 的 Pipeline 标量事件 | G2、P1-05 | 真实训练观察点 |
| P1-10 | 原子 Checkpoint/Run 记录、bundle pin 与 asset_prepare | G2、P1-03、P1-05；完成事件接入依赖 P1-09 | 可确认完整性的恢复输入 |
| P1-11 | epoch/初始化/训练后推理安全停止及取消 outcome | P1-09、P1-10 | 一致性边界停止 |
| P1-12 | 共享训练编排、真实训练 Worker、完整结果收尾 | P1-08、P1-09、P1-10、P1-11 | 可受控的真实训练 |
| P1-13 | full/weights-only 恢复 Run 与基础结果 API | P1-10、P1-12 | **G3**：后端 train→stop→resume 闭环 |
| P1-14 | 前端基础布局、动态训练配置与提交页 | G2、P1-01；真实联调依赖 G3 | 前端配置闭环 |
| P1-15 | Task/Monitor/Checkpoint/结果页与基础 Settings | P1-05、P1-13、P1-14 | **G4**：UI 的 12 项训练闭环 |
| P1-16 | 故障注入、CLI 回归、实际环境与负载验收 | G4 | **G5**：发布候选验收 |
| P1-17 | 启停/迁移/恢复手册、安装与发布收口 | P1-16 | Phase 1 交付 |

```mermaid
flowchart LR
    W[P1-00 Windows Gate G0] --> F[P1-01 至 05 fake Worker Gate G1]
    F --> C[P1-06 至 08 配置与 Preflight Gate G2]
    C --> E[P1-09 事件]
    C --> A[P1-10 Checkpoint 与 pin]
    E --> S[P1-11 安全停止]
    A --> S
    S --> R[P1-12 至 13 真实训练与恢复 Gate G3]
    C --> UI[P1-14 配置 UI]
    R --> MON[P1-15 任务与监控 UI Gate G4]
    UI --> MON
    MON --> QA[P1-16 验收 Gate G5]
    QA --> DOC[P1-17 发布收口]
```

顺序表是单人默认开发顺序。通过 G2 后，P1-09 与 P1-10 的原子保存/pin 主体可分别准备；P1-10 的 checkpoint committed 事件接入必须等待 P1-09 的 execution_hooks 契约，对 `base_pipeline.py` 的变更串行合入。P1-14 可依据已冻结 API 契约使用 fixture 并行开发，不算真实训练联调完成。不得通过 UI mock 截图或目录存在绕过 G3/G4。

### 11.3 P1-00：Windows Worker 生命周期前置验证（G0）

**目的：**先证明当前 Windows 宿主能满足“API 进程退出，Worker 继续；Worker 退出，任务子进程可被清理；不能误控其他 PID”。这是一项实施前的独立技术验证，不需要 FastAPI、模型、CUDA 运算或训练数据。

**未来文件：**[新] `workbench_tests/fixtures/fake_worker.py`、`workbench_tests/fixtures/fake_child.py`、`workbench_tests/test_windows_lifecycle.py`、`workbench_tests/windows_probe.py`；[新] `docs/WORKBENCH_WINDOWS_LIFECYCLE_VALIDATION.md` 记录未来实测。优先使用标准库/Windows API 做最小探针，不先搭完整应用；验证后将必要逻辑迁入正式 OS adapter，测试 fixture 继续保留。以上文件本轮均不创建。

**操作分解：**

1. 记录目标 Windows、Python/解释器、实际启动宿主、父进程 Job 归属/句柄继承策略；分别使用普通终端和计划发布的启动方式。不只在测试 runner 的特殊环境里验证。
2. fake Worker 定时写 identity/heartbeat/JSONL，创建一个 Python spawn 子进程和一个孙进程；不 import torch、不下载模型、不运行训练。
3. 验证隐藏启动、stdout/stderr 直接文件重定向、独立存活、进程创建时间读取，以及任务 nonce 与固定参数文件绑定。
4. 验证 Worker 自持 Job Object、kill-on-close、子进程不可逃逸、关键句柄不泄漏到 spawn 子进程；不要把 API 作为唯一 Job 句柄持有者。
5. 验证 Worker 持有的真实 OS 排他锁；两个 fake Worker 使用同一个模拟 GPU resource key，后者不能执行，API 退出不释放前者锁。
6. 对每个情形保存 PID/create_time、父子关系、时间线、文件事件、退出/存活证据；fixture 清理只作用于本测试实际创建并核验的进程。

| 验证情形 | 必须观察到的结果 |
| --- | --- |
| 正常关闭/强制结束模拟 API 父进程 | Worker 心跳与追加事件继续，PID/create_time 不变，子进程仍属于正确任务 |
| 启动新模拟 API、读取旧 identity/result | 能核验/观察旧 Worker，不重新启动训练；不能恢复旧 Popen handle 时明确使用文件/OS 证据 |
| 强制结束 Worker | Job 中测试子孙进程被清理；锁释放与进程树清理分别核验，不只检查根 PID |
| 伪造旧 identity 指向另一个测试进程 PID | create_time/nonce 不匹配时拒绝控制；不等待真实系统自然 PID 重用来覆盖这一条件 |
| 第二个 Worker 竞争相同资源 | 不进入执行段；父 API 消失后仍不能抢占活着的第一个 Worker |
| 子进程继承句柄/宿主嵌套 Job/隐藏启动 | 证明实际组合可行，不能只依据文档宣称支持；无法做到时给出可复现失败 |
| 长 stdout/stderr、中文/空格任务路径 | 无 PIPE 背压阻塞；日志完整可读；任务定位不依赖 shell 拼接 |

**G0 验收：**在真实计划使用的 Windows 启动环境中，每个必需场景至少重复三次无泄漏/误控，记录成功与失败样本及环境；存活/锁/清理用观测和有界超时确认，不以固定 sleep 后猜测成功。报告明确尚未覆盖的宿主场景。G0 只证明 OS 方案，不证明 CUDA/DataLoader/真实模型已可用；这些在 P1-16 补验。

**失败出口：**停止后续实现，提交 ADR-01 修订建议，比较独立 Supervisor 的实际启动/句柄策略；不同时实现两套，不把“重启 API 会杀训练”改为可接受。P1-00 的通过结论需要未来实测，本轮仍是 NOT RUN。

### 11.4 P1-01 至 P1-05：先完成不含训练的控制面

#### P1-01 最小应用与契约

- **文件：**[新] `workbench/__init__.py`、`workbench/__main__.py`（单进程启动入口）、`workbench/app.py`、`workbench/contracts.py`、`workbench/paths.py`；[新] `tests/run_workbench_tests.py`、`workbench_tests/test_contracts.py`；[改] `setup.py` 仅新增可选 workbench extras；[复用] 现有 Pipeline 模块，不在应用启动时导入模型。
- **实现：**冻结 task/run DTO、九状态、event envelope、identity/launch/result/control 文件版本；提供 health、loopback Host/Origin/session 边界与错误外壳。Workspace 路径以规范化绝对路径验证，禁止任意 shell/import path。先启动最小应用，不建立全阶段空路由。
- **测试：**DTO 非法输入、未知协议版本、路径穿越/junction、错误 Origin/会话、带空格路径；检查 health/Schema 目录路径不创建模型或 CUDA context。只为后续实施选择兼容依赖并锁定，不在本轮安装。
- **验收：**Python 包可独立导入，`health` 清楚显示 initializing/ready/reconciling；模型依赖缺失不阻止管理层启动；CLI 不因安装后端 extras 改变默认行为。
- **测试入口边界：**WorkBench 测试放根目录 `workbench_tests/`，由独立 runner 显式 discover；已有 `tests/run_tests.py` 仍只运行现有 Pipeline 套件，避免普通 CLI 环境被迫安装 Web 依赖。

#### P1-02 七表与任务事务

- **依赖/文件：**P1-01；[新] `workbench/db.py`、`workbench/migrations/001_phase1.sql`、`workbench/repository.py`、`workbench/task_state.py`、`workbench_tests/test_persistence.py`。
- **实现：**严格按第 6.2 节七表建库；每连接 FK/WAL/busy_timeout；单写入协调器；状态 CAS、Run 状态投影、task_events 同事务；Idempotency-Key/request_hash；`reserved_resource` 唯一约束与 JSONL 游标字段。生成 Default Experiment，禁止未来实体 FK 与通用硬删除。
- **测试：**同键同载荷/不同载荷、两个资源竞争、错误状态/version、事务中断回滚、外键失败、Run→artifact→恢复 Run 插入顺序、SQLite backup/迁移/foreign_key_check；并行读写不能把 CAS 冲突变成重复启动。
- **验收：**只有七张业务表；重复请求没有重复 Run/Task；任务/Run/event 不出现部分状态提交；资源释放只能经明确动作，非 TTL/终态触发器自动释放。

#### P1-03 Worker 与 Windows adapter

- **依赖/文件：**P1-01/02、G0；[新] `workbench/processes/windows.py`、`workbench/processes/identity.py`、`workbench/processes/locks.py`、`workbench/worker.py`、`workbench/worker_io.py`、`workbench_tests/test_worker_protocol.py`；复用 P1-00 fake Worker fixture。
- **实现：**固定 Python/cwd + argv 数组；准备 launch→spawn→ready→start 握手，nonce 校验；CPU:heavy 与 GPU 资源分开；Worker 自持 OS 锁/Job，写原子 identity/heartbeat/control ack/result；stdout/stderr 文件重定向。Worker 没有 SQLite 连接，不依赖 WebSocket 消费。
- **测试：**协议版本/nonce 错误、未授权 ready 超时、两次 start、API 消失、CPU Worker 不取 GPU 锁；检查结果在必要 flush/子进程清理之后才提交，带 final_source_seq/cleanup_complete。
- **验收：**fake Worker 未收到合法 start 不进入执行段；结束后文件证据与 OS 存活一致；句柄策略与 G0 一致；不用模型训练验证进程正确性。fake executor 由测试 harness 注入，不向产品 API 开放任意命令/可执行文件选项。

#### P1-04 Task Supervisor 与重启对账

- **依赖/文件：**P1-02/03；[新] `workbench/tasks.py`、`workbench/supervisor.py`、`workbench/reconcile.py`、`workbench/api/tasks.py`、`workbench_tests/test_supervisor.py`。
- **实现：**进程内单 Supervisor + singleton OS 锁、稳定队列排序、原子 reservation、启动 handshake；created/submit/queued cancel/运行 stop request；startup 先 reconcile 后 dispatch。API 停止不 cancel Worker；重启依据身份/result/完整事件重关联。训练与 asset_prepare 用同一状态机制，后者无 Run。
- **测试：**launch intent 后/spawn 后/PID 入库前/RUNNING 提交后/start 文件前崩溃；等待期间取消与启动竞争；活进程心跳陈旧；身份未知/PID 重用；重复后端启动；Worker 有 result/无 result/非零退出；FINALIZING 重入。
- **验收：**同 nonce 最多一次进入执行段；无法证明进程已退出时不重新派发占用资源；API 重启已有 Worker 继续、队列不重复；run.json=completed 不能独立决定 Task 成功。

#### P1-05 事件、Metrics、Logs 与 WS

- **依赖/文件：**P1-02/04；[新] `workbench/events.py`、`workbench/metrics.py`、`workbench/logs.py`、`workbench/api/events.py`、`workbench/api/metrics.py`、`workbench_tests/test_event_replay.py`。
- **实现：**单不轮转 JSONL 的完整行导入；event、metrics/artifact 投影与 tasks 游标同事务；历史游标 REST、WS watermark/replay/live 顺序；文本日志字节游标/UTF-8 边界；有界客户端队列、慢消费者补偿；资源样本是可合并 ephemeral 通知。
- **测试：**半行/损坏中间行、重复事件、DB commit 前/后崩溃、慢 WS、重放期间新事件、日志中文截断、过期 cursor、无 W&B；fake Worker 连续产生已知序列并核对最终完整性。
- **验收/G1：**单后端+fake Worker 可创建/排队/启动/取消/结束/重启重连；持久事件不静默丢失、指标不重复，Web 消费速度不阻塞 Worker。G1 仍无真实训练接入。

### 11.5 P1-06 至 P1-08：配置、输入与 Preflight

#### P1-06 共享字段规格与 Schema

- **依赖/文件：**G1；[新] `src/utils/config_spec.py`；[改] `src/utils/config.py`、`tests/test_configuration.py`；[复用] `src/utils/defaults.py`；[新] `workbench/configuration/schema.py`、`workbench/configuration/ui_metadata.py`、`workbench_tests/test_schema_contract.py`。
- **实现：**`config_spec.py` 提供不依赖 workbench 的 FieldSpec/Provider；迁移一类已有 nullable/type/range/enum 规则即删除旧重复声明。Exporter 机械生成 Schema，UI metadata 仅展示；复杂 mapping/交叉语义继续调用 config.py。保留 resolve_config 签名、别名/警告、ResolvedConfig 来源和 ValueError 兼容。
- **测试：**对同一模型/模式/YAML/overrides 比较迁移前后的 resolved/异常语义；覆盖 null/false/0/空列表、科学计数、重复 YAML/父子 override、差分 LR、scheduler、data_root、predict/export 模式规则及恢复冲突。Schema 字段路径与默认树/动态 mapping 对齐。
- **验收：**CLI/API 共用同一字段规格；前端没有另一份训练参数 min/max/enum/default；默认值不因迁移变化，不给此前未限制的字段偷偷加仅前端限制。defaults.py 默认不改。

#### P1-07 Configuration Service、Presets 与 Diff

- **依赖/文件：**P1-06/01；[新] `workbench/configuration/service.py`、`workbench/configuration/presets.py`、`workbench/configuration/diff.py`、`workbench/api/configurations.py`、`workbench_tests/test_configuration_service.py`。
- **实现：**resolve/validate/export/schema API、字段级/表单级错误、schema/config digest 与来源；文件型 YAML Presets+metadata 原子保存副本；authored/resolved Diff；模型变化显示不兼容字段而非静默丢弃。明确手动“解析”动作与短 CPU helper，不每次按键启动进程。
- **测试：**Preset 导入→修改→保存→导入语义等价；别名/null/数组差异；不添加第四配置层；不固化自动设备/托管输出/旧恢复路径；Schema 过期 409；历史 resolved 对比不重新套当前 defaults；文件保存失败不覆盖旧模板。
- **验收：**所有有效配置可解析并保存模板，来源可追溯；输入 Diff 与有效值 Diff 含义不同且可验证；保存配置元数据不污染 Pipeline YAML。

#### P1-08 基础选择、快照与两类 Preflight

- **依赖/文件：**P1-07/02/04；[新] `workbench/catalog.py`、`workbench/dataset_selection.py`、`workbench/preflight.py`、`workbench/environment_probe.py`、`workbench/api/selections.py`、`workbench_tests/test_preflight.py`；[复用] `ModelRegistry.list_models/get_model_info`、`config.py`、`tools/validate_dataset.py` 可复用函数，禁止用构造 Pipeline 实现选择列表。
- **实现：**模型同名 Pipeline 选择；主/辅 CSV、data_root/列映射/filter；保存 manifest 字节/指纹及解析上下文，保持快照搬移后路径语义。Static 检查实际过滤后训练集、必要 label/flow 声明、输出冲突；环境检查解释器/依赖/设备/磁盘与可信本地权重。报告含 scope/time/fingerprints/errors/warnings/unverified，submit 和 dispatch 重检。
- **测试：**空 train/val、未知 filter 列、缺 target、绝对/相对/中文 Windows 路径、主辅 CSV、重复行/同 basename、清单与 data_root 变化、权限/磁盘不足、CUDA/包查询失败、GPU 暂忙；模拟 helper 超时。断言不构造模型、不下载/运行 forward。
- **验收/G2：**可选择输入→完整配置→Preset/Diff→Preflight→创建冻结任务并排队；唯一图像数、CSV 行数、估计/实际采样数不混淆。GPU 忙是等待原因，设备不存在是错误；通过 preflight 不宣称真实训练已验证。真实权重 shape/forward 问题仍在初始化报告。

### 11.6 P1-09 至 P1-13：真实 Pipeline 的最小接入

#### P1-09 本地训练事件观察点

- **依赖/文件：**G2、P1-05；[新] `src/training/execution_hooks.py`（空操作 event sink/控制契约）；[改] `src/pipeline/base_pipeline.py`；[复用] `UnetPipeline/CellposePipeline` 现有计算与 W&B 回调；[新] `tests/test_execution_hooks.py`。
- **实现：**在现有循环实际计算处发出 step/epoch/phase 标量事件，包含真实 optimizer global_step、epoch_index、训练汇总、仅实际执行的验证值、各参数组 LR 和实际工作量。事件在 W&B 回调之外，默认不开启时行为与现有 CLI 相同。不把 tensor、图像或模型放入事件，不为监控再次跑 forward。
- **测试：**临时 CPU 小模型、accumulation_steps>1、validation.frequency/epoch_frequency>1、空 val、启用/禁用 W&B；验证观察器开关不改变优化步数/权重结果，曲线不补假零、轴不把 batch 当 optimizer step。
- **验收：**Worker 只需提供 sink 即能获取结构化标量；旧 callback 顺序与训练算法不变；事件经 P1-05 可查询重放，训练不等待 Web 请求。写盘失败须显式上报，不静默伪造监控连续性。

#### P1-10 Checkpoint 原子提交、pin 与资产准备

- **依赖/文件：**G2、P1-03/05；checkpoint committed 事件接入另依赖 P1-09。[改] `src/training/checkpoint_manager.py`、`src/utils/run_record.py`；[新] `workbench/artifacts.py`、`workbench/adapters/asset_prepare.py`、`workbench/api/artifacts.py`、`tests/test_checkpoint_commit.py`、`workbench_tests/test_artifact_pin.py`；[复用] `weight_loading.py`、现有 checkpoint 格式/加载接口。
- **实现：**单文件临时写/原子替换、LoRA 多文件版本目录+完成 manifest、checkpoint committed 事件；日志/快照与 final result 的写入职责分开。保留现有 CLI 加载和 best/周期文件使用契约，避免更改文件命名后破坏 find_best/find_latest。基础本地可信权重登记和不可变 bundle pin 由 CPU asset_prepare Task 执行，不建通用依赖图。
- **测试：**写入中断/磁盘满、best 覆盖、LoRA 缺 adapter/base、周期清理、跨盘复制（先完成本地副本再提交）、pin 时源版本变化、路径重定位、原始加载回归；pin 应校验前后 hash，不能在可变 best 文件写入过程中得到混合副本。
- **验收：**只有完整 manifest 对应版本可登记 COMMITTED；半产物不可恢复；pin 置于 Pipeline 清理范围外，包含所需 adapter/base/best 引用；已有加载与恢复测试不退化。未验证真实 LoRA 组合标 UNVERIFIED，不能用 mock 结果承诺支持。

#### P1-11 安全停止与取消 outcome

- **依赖/文件：**P1-09/10；[改] `src/training/execution_hooks.py`、`src/pipeline/base_pipeline.py`、`src/inference/predictor.py`、`src/utils/run_record.py`；[新] `tests/test_safe_stop.py`；后续 P1-12 外层编排同步使用 outcome。
- **实现：**初始化前后安全点；epoch 完成验证/scheduler/early stopping 状态后检查请求，若要求保存则在一致性状态上额外提交 Checkpoint，不依赖周期保存恰好到期。保存成功才应用 cancellation/ack，跳过未开始的训练后推理；已进入推理则在样本/批次边界停止并保留部分结果清单。finally 清理覆盖取消，不用异常穿过现有 epoch callback 冒充成功保存。
- **测试：**请求发生于初始化/梯度累积中/验证中/Checkpoint 写入/训练后推理；checkpoint disabled、save_checkpoint=false、保存失败、自然完成与取消竞争；force 只有 OS 终止证据、不伪造安全 ack。
- **测试层次：**本任务先使用现有 Checkpoint 加载接口完成 CPU 停止/恢复契约测试，不依赖尚未开发的 P1-13 恢复 Run API；后者负责管理层血缘与端到端集成，避免循环依赖。
- **验收：**requested/seen/ack/exit 四时点可区分；开启 Checkpoint 的保存后停止能以确定的 epoch/optimizer/RNG 状态恢复；未开启时明确不新增恢复点；不可响应的 CUDA/IO 阻塞显示等待安全点，不承诺即时暂停。无停止请求时损失、优化顺序和原 CLI 结果契约保持一致。

#### P1-12 共享训练编排与真实 Worker

- **依赖/文件：**P1-08/09/10/11；[新] `src/training/runner.py`、`workbench/adapters/training.py`；[改] `train_models.py` 仅委托公共编排并保留 CLI/返回值契约，`workbench/worker.py` 增加真实 train 分派；[新] `tests/test_training_runner.py`、`workbench_tests/test_training_adapter.py`。
- **实现：**抽取一次共享 resolve/create_run/logging/model/Pipeline/setup/train/results 编排，不建立 Worker 专属训练循环；使用同一 ResolvedConfig 并设置 pipeline.run_dir，发出 run.bound，绑定实际目录。托管输出隔离，原始输入/override/managed diff 均保留。正确处理旧 train_single_model 的 error 字典及 BaseException/退出证据，tracker/handler/loader 清理不丢失。
- **测试：**同配置 CLI 与 Worker 有效值/模型设置/训练步数一致；只创建一个 Pipeline Run；解析/模型构造/训练/报告写盘/清理各点失败；run_after_train 成功/失败；底层 completed 但最终收尾失败时不成功。
- **验收：**真实训练进程从 submit 到 FINALIZING/终态有完整证据，API 不导入/持有模型，API 重启不重训；Worker 先落盘/核验/清理，再写带 final_source_seq/cleanup_complete 的结果，终态还需 OS 退出证明。

#### P1-13 恢复 Run 与结果查询

- **依赖/文件：**P1-10/12；[新] `workbench/resume.py`、`workbench/runs.py`、`workbench/api/runs.py`、`workbench/api/experiments.py`、`workbench_tests/test_resume_run.py`；[复用] `validate_resume_config`、`_load_pending_checkpoint`、`_restore_training_state` 及现有恢复测试。
- **实现：**指定 artifact→完整性/pin→full 或 weights-only 参数→preflight→新 CREATED Run/Task；记录 parent/resume artifact，不覆盖旧输出、不自动换成 latest。full 的优化器/scheduler/LoRA 冲突与目标 epochs 检查集中服务端；基础 Experiment 分组/归档、Run 配置/环境/结果/错误/产物 API 同步完善。
- **测试：**旧 Run 不可变、选定较旧 checkpoint 不被替换、重复请求、缺 optimizer/scheduler/RNG、LoRA bundle 缺失、搬移路径、派生 scheduler.max_epochs 冲突、weights-only 从新优化过程开始；baseline 与 stop/resume 在可控 CPU 条件下比较步数/状态/结果。
- **验收/G3：**后端可完成真实 train→保存后停止→用户选定 Checkpoint→新 Run full resume→完整结果；CLI 回归不受 GUI 接入影响。旧/不完整 checkpoint 只能明确降为有限能力或拒绝 full resume，不静默改成 weights-only。

### 11.7 P1-14 至 P1-15：用户可操作的训练工作区

#### P1-14 前端基础与动态配置页

- **依赖/文件：**G2、P1-01；真实提交联调依赖 G3。[新] `frontend/package.json`、锁文件、Vite/TypeScript 配置、`frontend/src/app/{router,providers,AppShell}.tsx`、`frontend/src/api/{client,events,types}.ts`、`frontend/src/features/configuration/{TrainingConfigurationPage,SchemaForm,PresetPanel,ConfigurationDiff,PreflightPanel}.tsx`。`{...}` 表示实施时具体的同级文件，不是字面文件名。
- **实现：**React/TS/Vite + 既定 UI/路由/Query/RHF；API DTO 从契约产生或校验，Zod 仅协议外壳。字段按后端 Schema/UI metadata 动态生成；模型/主辅 CSV/本地权重选择、继承/null/高级对象、YAML 导入保存、两个 Diff、preflight、创建/submit。配置草稿带 schema_hash，不把已提交 Run 当可编辑草稿。
- **测试：**组件/契约测试覆盖全部 schema 类型、动态 mapping/union、数组/null/false/0、隐藏字段保留、模型切换、字段错误定位、dirty 状态、刷新恢复和 stale schema；后端 fixture 只验证组件，不代替真实链路。
- **验收：**12 项中的 1–7 可从 UI 完成；前端没有复制 Python 的模型约束；解析与保存模板是不同动作；提交前可看最终配置与托管目录来源。前端构建、类型检查和配置页面测试通过。

#### P1-15 Task、Monitor、Checkpoint、结果及基础设置

- **依赖/文件：**P1-05/13/14；[新] `frontend/src/features/tasks/TrainingTasksPage.tsx`、`frontend/src/features/monitor/TrainingMonitorPage.tsx`、`frontend/src/features/artifacts/CheckpointPanel.tsx`、`frontend/src/features/runs/RunResultPage.tsx`、`frontend/src/features/overview/OverviewPage.tsx`、`frontend/src/features/settings/SettingsPage.tsx`、`frontend/src/components/{LogViewer,MetricChart,TaskStatus}.tsx`；[新] `workbench/resources.py`、`workbench/api/settings.py`、`workbench/api/resources.py`、对应 Workbench 测试。
- **实现：**列表/队列/submit/cancel/retry、步骤与阶段、实时曲线/有界日志、资源快照、Checkpoint 列表/pin/resume、Run 完整结果、Default/用户 Experiment 基础选择；Settings 只管理解释器/允许根目录/限额，变更只作用于后续任务。Query 为服务端状态唯一缓存，Zustand 仅 UI 状态；allowed_actions 来自后端。
- **测试：**WS 断线重连/去重、未知资源值、无 val 缺口、日志自动滚动与手动暂停滚动（不等于暂停训练）、慢页面、有界内存、重复点击幂等、stop 四时点、指定 checkpoint 恢复、失败/中断结果完整展示。
- **验收/G4：**12 项全部可在 Web UI 操作。关页/刷新/API 离线不显示为训练已停止；没有进程暂停按钮；只有确认提交/核验的 checkpoint 可恢复。完整实验管理/对比、Viewer、ONNX 不因已有路由规划被提前建设。

### 11.8 P1-16 至 P1-17：验收与交付

#### P1-16 集成、故障与真实环境验收（G5）

- **依赖/文件：**G4；[新] `workbench_tests/test_training_workspace.py`、`workbench_tests/test_fault_injection.py`、`frontend/e2e/training-workspace.spec.ts`、前端组件/浏览器测试配置；[改] `tests/README.md` 只记录真实执行结果；[复用] `tests/run_tests.py`、`tests/test_configuration.py`、`tests/test_audit_regressions.py`、`tests/test_pipeline_contracts.py`。
- **执行层次：**先 fake Worker 全故障矩阵，再临时 CPU 真训练/stop/resume，再用户实际采用且明确声明支持的 GPU/模型组合。真正 FastAPI lifespan 重启必须重验 G0 行为，不能只依靠模拟父进程；DataLoader spawn 与 Windows Job、AMP/LoRA 等在相应实际组合补验。
- **故障覆盖：**第 10.2 节全部场景，以及 stop 请求已入库但控制文件未写、文件已 committed 但未入库、final result 已写但进程未退出、CPU 与 GPU 错误抢槽、引用 pin 时源 best 改写。失败后可观察到任务/Run/文件一致状态，不能靠手工改库恢复测试结论。
- **性能验证：**记录硬件/数据量/事件速率；一般状态/列表 p95 <300ms、已产生事件到 UI p95 <2s；连续一小时日志/指标监控有界缓存，客户端变慢不阻塞训练；对照 sink 开/关的吞吐/内存，记录实测开销，超出可接受范围先定位而非承诺“零开销”。
- **验收/G5：**12 项需求和每个 P0 故障都有 PASS 证据；CLI 原回归无退化；实际使用组合的训练/安全停止/恢复通过。不支持/未测试组合保持 UNVERIFIED 并禁止误宣称完整恢复。GPU 验收数据缺失时状态为 BLOCKED/NOT RUN，不能以 CPU 或 mock 通过代替。

#### P1-17 启停、迁移与发布收口

- **依赖/文件：**P1-16；[新] `docs/WORKBENCH_PHASE1_OPERATIONS.md`；[复用/必要时小改] P1-01 已建立并用于验收的 `workbench/__main__.py`；[改] `README.md`、`setup.py`、必要的 `.gitlab-ci.yml`，仅使此次交付的安装/测试/文档步骤可执行；不借机重做整套 CI。
- **实现：**单实例启动与关闭、正确解释器、前端构建产物托管/开发代理、禁止生产 autoreload、多实例报错；SQLite backup/迁移/恢复、数据目录容量、API 离线语义、stop 与 force 差异、Checkpoint pin/恢复指引。修正当前 CI 对缺失 `tests/generate_test_docs.py` 的引用时单独可审查提交。
- **测试：**干净安装环境按手册启动、创建/完成最小验证任务、重启后恢复查询、备份还原/迁移版本拒绝；确认关闭管理层不会隐式取消 Worker。打包包含必要迁移/Schema 元数据且不将运行时数据库、数据集、权重或秘钥打入包。最终安装包/启动方式若改变宿主、路径、flags 或依赖，必须重验 G0 生命周期关键用例与 G5 最小 train/stop/resume 闭环，再允许发布。
- **验收：**操作文档可复现安装/启动/关闭/恢复；支持环境与 NOT VERIFIED 项写清；所有发布检查有证据，仓库只包含明确范围的交付文件。未来版本需要独立 Supervisor 或新增数据表时按 ADR 重新评估。

### 11.9 文件变更边界与验收证据

#### 既有业务文件的允许改动面（未来实施）

| 已有文件 | 对应任务 | 允许改动 | 保持不变的核心契约 |
| --- | --- | --- | --- |
| [config.py](../src/utils/config.py) | P1-06 | 共享 FieldSpec、结构化错误适配 | CLI/YAML 优先级、别名、派生值、路径和恢复语义 |
| [defaults.py](../src/utils/defaults.py) | P1-06/07 复用 | 默认无需修改；规则迁移不夹带默认值变更 | 默认值仍为唯一来源 |
| [base_pipeline.py](../src/pipeline/base_pipeline.py) | P1-09/11 | 空操作默认 observer、提交边界 stop、取消 outcome | 优化循环、loss、梯度累积、验证/调度器顺序 |
| [checkpoint_manager.py](../src/training/checkpoint_manager.py) | P1-10 | 原子提交、bundle/完成信息、pin 配合 | 既有权重/恢复状态含义、兼容加载及保留策略 |
| [run_record.py](../src/utils/run_record.py) | P1-10/11 | 原子记录、取消/失败状态证据 | 原始输入、resolved、Git 元数据追溯 |
| [predictor.py](../src/inference/predictor.py) | P1-11 | 训练后推理安全点、部分结果收尾 | 预测算法/tiling/阈值与默认独立预测行为 |
| [train_models.py](../train_models.py) | P1-12 | 委托共享 runner、注入可选执行 hook | CLI flags、失败返回/退出约定，旧调用保持可用 |
| Registry/模型/loss/CSV transform/评估/ONNX 实现 | 全期复用 | 默认不改；发现必要缺陷另记问题与授权范围 | 不随 Web 层接入重构算法或增加新框架 |

每个变更集附：任务 ID、依赖 Gate、改动文件、测试命令与结果、未验证项、兼容性影响、失败回滚方式。Schema/observer/Checkpoint/runner 分开审阅，不一次混改再只跑一个大集成测试。

未来证据统一写入工作数据/CI artifact 目录（不提交大日志/临时图像/权重），按 `phase1/<task-id>/<case-id>` 分组，至少包含环境/commit、输入配置 digest、expected/observed、nonce/PID/create_time（若适用）、事件尾序号、状态转移/退出/清理证据、PASS/FAIL/NOT RUN。文档仅引用摘要与可定位报告。测试中产生真实 CPU/GPU 优化步骤的用例必须标出，不能称为纯静态校验。

#### 12 项产品要求到任务/测试的追踪

| 产品要求 | 主要实现任务 | 必需验收证据 |
| --- | --- | --- |
| 1. 模型/Pipeline 选择 | 06、08、14 | Registry 两模型、对应 Pipeline、非法组合服务端拒绝 |
| 2. Dataset 选择 | 08、14 | 主/辅 manifest/data_root/过滤语义与冻结快照一致 |
| 3. 完整配置编辑 | 06、07、14 | Schema 字段覆盖与 CLI resolved 等价、动态字段不丢失 |
| 4. 导入/保存 YAML | 07、14 | Preset 往返、原文件不覆盖、无额外配置层 |
| 5. 解析与 Diff | 07、14 | authored/resolved/来源及派生变化可核对 |
| 6. Preflight | 08、14 | Static+Environment 报告、超时/未验证/忙等待语义 |
| 7. 创建并启动 Task | 02、03、04、12、15 | G0/G1、幂等、握手故障、GPU/CPU reservation |
| 8. 实时 Metrics/Logs | 05、09、15 | 无 W&B、曲线真实坐标、WS 补偿、慢消费者不阻塞 |
| 9. 安全停止 | 10、11、12、15 | 一致性保存、四时点、训练后推理、force 不冒充安全停止 |
| 10. Checkpoint 查看 | 10、15 | COMMITTED/损坏/缺失状态、pin 对抗周期清理 |
| 11. 新恢复 Run | 10、13、15 | 指定 bundle、full/weights-only、旧 Run 不变、兼容性失败 |
| 12. 完整结果 | 12、13、15 | finalization 证据、环境/输入/配置/产物/错误可追溯 |

所有条目最终由 P1-16 通过真实 Web 闭环重验，P1-17 固化可复现操作方法。发布顺序不可跳过 G0、G1、G2、G3、G4、G5；任何 Gate 失败先定位修复，不能用削减已承诺的 Phase 1 十二项功能来使清单表面通过。

### 11.10 本轮规划交付状态

只追加本节与文首导航，未创建所列代码/测试/验收报告文件，未安装依赖、启动训练/服务或执行 Gate。Windows 生命周期验证是**下一轮实施首先应做的任务 P1-00**，不是本轮已经通过的结论。
