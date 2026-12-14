# P1-11：安全停止与取消 outcome

验证日期：2026-12-11。依据 [Phase 1 实施计划 §11.6](WORKBENCH_ARCHITECTURE.md#p1-11-安全停止与取消-outcome)。

## 1. 本轮范围和实现状态

本轮实现 Pipeline 的协作停止边界、停止 Checkpoint、训练后推理的部分结果收尾和本地 Run 取消结果。使用临时目录中的 CPU 合成数据执行真实优化步骤、保存、恢复和预测；W&B 使用内存替身。另使用受控 CPU DataLoader 子进程验证清理。没有运行用户数据/GPU 训练、下载模型、安装依赖或启动监听服务。

| 状态 | 内容 |
| --- | --- |
| 已有实现，继续复用 | P1-09 本地标量事件和优化步观察；P1-10 Checkpoint 完整版本提交；既有 `load_checkpoint` / `_restore_training_state`；P1-03/04 的 Worker 控制文件、退出证据和 Task 状态机 |
| 本轮已实现并验证 | 可选 `ExecutionControl`、初始化/epoch/推理安全点、额外停止 Checkpoint、本地 `StopReceipt`、`cancelled` outcome、部分预测 manifest、异常路径资源清理 |
| 已确定的边界 | 不在梯度累积中断开训练；不向 epoch callback 抛取消异常；force 仍由外层 OS 控制；不提供进程内暂停 |
| 后续拟建 | P1-12 将真实训练 runner 和这些接口连接到 Worker；P1-13 恢复 Run API、管理层血缘及查询 |
| 尚未验证 | CUDA/AMP/compile、真实 PEFT/LoRA、真实大模型/数据集的停止与恢复；新接口经正式 Worker 的训练→停止→退出闭环 |

生产训练 gate 保持关闭：`BackgroundPreflight.execution_enabled=False`，health 中 `training_execution=false`，已开放应用 stage 仍是 `P1-10`。本轮未添加 API、数据库迁移、前端或训练 Worker 分派，没有进入 P1-12。

## 2. 文件与调用关系

| 文件 | 本轮改动 |
| --- | --- |
| [execution_hooks.py](../src/training/execution_hooks.py) | `StopRequest`、`StopReceipt`、`ExecutionControl`；`TrackedLoader`、`close_iterator`、`close_loaders`；区分 loop_finished / loop_cancelled |
| [base_pipeline.py](../src/pipeline/base_pipeline.py) | `set_execution_control`、`_poll_stop`、`_stop_at_boundary`、`_save_boundary_checkpoint`、`_cancelled_result`、`_cleanup_execution`；在现有流程接入安全点和 finally 清理 |
| [predictor.py](../src/inference/predictor.py) | `predict_loader(..., stop_requested=None)`；样本/批次边界轮询、部分结果 manifest、原子 metrics 写入和迭代器清理；预测/tiling 算法保持原样 |
| [run_record.py](../src/utils/run_record.py) | `finish_run(..., outcome=None, stop=None)` 支持取消证据；后续无参完成调用不能覆盖 cancelled/failed，后续实际异常可将 cancelled 改为 failed |
| [preflight_helper.py](../workbench/preflight_helper.py) | 将 Predictor 加入代码 revision 指纹，使已有 Preflight 能识别本轮推理控制代码变化；没有打开执行能力 |
| [test_safe_stop.py](../tests/test_safe_stop.py) | 新增停止、故障、恢复和真实 CPU loader 子进程测试 |
| 本文 | 实现范围、协议边界、实测证据和未验证项 |

调用关系为：外层设置本地 control → `BasePipeline.train` → `_train_impl` → 安全点 → `CheckpointManager.save_checkpoint` → P1-10 完整 bundle → `stop_receipt.json` → control 应用收据 → finally 清理 → `finish_run` → 返回取消结果。当前 CLI 不注入 control，正常返回仍为既有结果字典。

`ExecutionControl` 只依赖标准库，不导入 Workbench。请求源必须是可信本地 callable，返回 `StopRequest` 或 `None`；不能操作优化器/RNG，不能等待 Web 请求。事件 sink 可与既有观察器共用本地持久化入口，写入失败向外传播。

## 3. 请求、确认和终态的区别

`StopRequest` 包含 canonical UUID `request_id`、带时区的 `requested_at`、布尔值 `save_checkpoint` 和仅允许 `boundary` 的 `mode`。首次观察后锁定请求；源暂时返回 None 不撤销它，替换或改变请求会失败。`force` 不进入此接口。

| 时点 | 当前证据 | 含义 |
| --- | --- | --- |
| requested | 请求的 `requested_at`；外层已有 control 文件负责真实请求持久化 | 请求已存在，不表示 Pipeline 已看到 |
| seen | control 的 `seen_at`；`task.progress` 的 `stop_seen` stage | Pipeline 已观察到请求，仍可能在完成整个 epoch |
| Pipeline applied | `StopReceipt.applied_at`、`stop_receipt.json`、`task.progress` 的 `stop_applied` stage | 已达到一致性边界，必要 Checkpoint 已成功提交；尚不能证明清理或进程退出 |
| Worker acknowledged | 本轮不产生；P1-12 连接既有 Worker acknowledgement 协议 | 外层核对 Pipeline 结果和清理后，才可产生正式控制文件确认及 `task.stop_acknowledged` |
| exit / Task terminal | 既有 OS/Job 身份与退出核验，真实训练集成尚未接入 | Worker 结果及退出/清理证据共同决定 Task 终态；本地收据不能直接把 Task 改为 CANCELLED |

因此不能把本轮 `stop_applied` progress 当作 Worker ack。先写收据、再写本地 progress，后续仍可能因事件写入、tracker/loader 清理或 Run 写盘失败而整体失败；仅有收据的 Run 不代表成功取消。P1-12 必须消费成功返回的 outcome 和最终清理证据，不能只扫描收据文件判断终态。

取消返回保留已有训练统计，并增加：

```text
outcome = "cancelled"
completion_reason = "boundary_stop"
stop = {request_id, requested_at, seen_at, applied_at, boundary,
        save_checkpoint, checkpoint_status,
        checkpoint_path, checkpoint_artifact_id}
partial_inference = {split: report, ...}  # 仅已进入的推理 split
```

`run.json.status` 使用既有本地小写状态，取消成功写 `cancelled`；并不是直接写 SQLite Task/Run 的大写状态。出现真实异常写 `failed`，保留异常传播。没有 stop 的成功结果不增加新 outcome 字段，保持 CLI 结果契约。

## 4. 安全边界及保存规则

| 请求到达位置 | 本轮行为 |
| --- | --- |
| `setup_model` 前 | 先观察请求，已请求时跳过 device/optimizer 初始化；`train()` 生成未开始训练的取消收据 |
| `setup_model` 后、`train` 初始化前后 | 初始化操作返回后检查；未完成 epoch 时标记 `not_started`，不制造 epoch -1 的恢复点 |
| 训练 batch / 梯度累积中 | 只观察，不退出 batch 或累积窗口；继续完成本 epoch |
| 验证 / scheduler / epoch callback / 周期 Checkpoint 中 | 等操作返回，并完成本 epoch 验证、scheduler、早停计数与周期保存后应用停止 |
| 完整 epoch 末或下个 epoch 开始前 | 根据请求额外保存；不依赖 `save_frequency` 或 `save_last_epoch` 到期 |
| 训练结束、尚未推理 | 应用停止后跳过未开始的训练后推理；取消路径不调用成功完成回调 |
| 推理初始化 | 权重/辅助模型初始化前后检查；正在执行的加载本身不可抢占 |
| 推理过程 | 在取 batch 前后、写每个样本前及 split 之间检查；单次 tiled forward 和样本写入/指标处理完成后才退出 |

停止检查位于早停**状态更新后**、执行早停 break 前；同一安全点已有请求时取消优先，即使是最后一个 epoch 或同时达到早停条件。统计仍忠实保留 early_stopping.triggered。没有请求时原早停行为不变。

| checkpoint_status | 条件与含义 |
| --- | --- |
| `saved` | 已有完整 epoch、请求保存、Checkpoint 已启用；额外提交成功，或推理阶段引用预先提交的训练边界版本；收据同时带不可变版本入口路径和 artifact UUID |
| `not_requested` | `save_checkpoint=false`；不为该请求新增保存，但既有周期版本仍可存在 |
| `checkpoint_disabled` | 已完成 epoch，但配置关闭 Checkpoint；允许协作停止，明确本请求没有新增恢复点，不声称保存成功 |
| `not_started` | 尚无本次调用完成的 epoch；不新增恢复点；恢复输入若存在仍是原输入，不能冒充本次新产物 |

保存使用既有 `_capture_training_state`，包含优化器、scheduler、scaler（若有）、global_step、最佳指标/早停耐心值、histories 以及 Python/NumPy/Torch/loader RNG。`checkpoint_path` 指向 P1-10 的不可变 bundle 入口，不指向后续可能覆盖的根目录别名。

Checkpoint 提交或本地收据写入失败时不应用 cancellation。写入过程中收到请求，先让正在写的版本完整提交，再在 epoch 安全点额外保存；测试验证了两个独立完整版本。`saved` 的语义不会由“开始保存”或半写文件替代。

### 4.1 训练后推理的训练状态保护

推理可装载 best/显式权重，并可消费 RNG。如果此时直接用当前模型加训练优化器保存，会产生不一致的恢复文件。

因此，在启用 control、`inference.run_after_train=true` 且 Checkpoint 可用时，进入训练完成回调/推理之前额外保存最后完整训练边界。后续推理停止引用该版本，不重新序列化推理模型。测试加载了与训练模型明显不同的显式推理权重，确认停止收据中的模型仍等于训练结束权重。

这一保护会增加一次 Checkpoint IO，即使最终没有停止请求；默认不设置 control 的 CLI 不增加该保存。未启用 Checkpoint 时推理仍可停止，收据明确无新恢复点。没有完成任何新 epoch 的恢复调用也不会制造训练边界版本。

### 4.2 完成竞争与清理

无训练后推理时，在最后一次 `before_training_completion` 检查后封闭 control；有推理时，在 `after_inference` 检查后封闭。封闭后才到达的请求不能追溯把完成结果变成取消。外层 P1-12 应使用既有 too_late 语义，不能补造 ack。完成回调/最终清理若失败，仍是失败。

`train` 的 finally 覆盖正常、取消、普通异常和 `KeyboardInterrupt`。清理尝试关闭活动及缓存 loader 迭代器、退出 training mode、结束仍存活的 tracker run、移除 optimizer hook。清理失败使 Run 失败；若同时有原始异常，保留原始异常并附加清理错误。

`TrackedLoader` 不改批次、不改 sampler/seed，不在正常 epoch 之间关闭持久化 worker；只保留未耗尽迭代器供最终清理。针对 PyTorch 没有公共 close API 的限制，`close_iterator` / `close_loaders` 隔离使用 `_shutdown_workers`。对 `SeededDataLoader` 保留原包装器迭代语义，并识别其底层持久化 loader。该清理不是 Windows Job 退出证明。

## 5. 部分预测结果

仅传入 `stop_requested` 的 `Predictor.predict_loader` 创建 `predictions_manifest.json`；默认独立预测不新增该 manifest 或改变原 report 字段。

manifest 原子写入，包含 `schema_version=1`、`status`（running/completed/cancelled/failed）、`samples`、`predictions_saved` 和 entries。每项记录执行顺序 index、原始 image_path、实际输出相对文件名及 saved 布尔值。只有 `save_prediction` 返回后才登记完整文件；`save_results=false` 时 path=null、saved=false。

文件保存和指标处理分开计数：若保存后指标失败，`predictions_saved` 可能大于已完成指标处理的 `samples`，不补假值。写盘/指标异常保留 failed manifest 并传播错误，未完成文件不列为成功预测。最终 `metrics.json` 也原子发布。取消时只展示已完成样本和已进入 split；不执行后续 split，不把部分结果当完整评估。

manifest 记录的是本次推理中的样本身份和输出，不建立 Phase 2 Dataset Version/跨 Run 全局样本身份。

## 6. 验证结果与复现

环境：Windows 11 build 26100；Python 3.13.5（Anaconda）；PyTorch 2.7.1+cu128。测试明确使用 CPU，并未以安装了 CUDA 版 PyTorch 代表 GPU 验收。

| 测试组 | 本轮结果 | 覆盖 |
| --- | --- | --- |
| `tests/test_safe_stop.py` | **27/27 通过**，14.808 秒；补充终态不可覆盖断言后，相关 1 项重跑通过，1.450 秒 | 初始化、累积、验证/scheduler、Checkpoint 写入、额外保存、disabled/no-save、写盘/事件/清理失败、自然完成/最后 epoch/早停竞争、推理部分结果、真实 CPU 子进程清理、stop/resume 等价 |
| `tests/test_checkpoint_commit.py` | **11/11 通过**，1.886 秒 | 版本完整性、原子性、best 关联、旧格式及 LoRA 结构替身回归 |
| `tests/test_execution_hooks.py` | **14/14 通过**，5.467 秒 | 原观察器等价性、优化步计数、无 W&B 路径、事件持久化及保存事件顺序 |
| `tests/test_configuration.py` | **22/22 通过**，3.062 秒 | 配置/CLI 回归，CPU 合成数据训练和下一 Run 恢复；测试中的导出使用替身 |
| `tests/test_pipeline_contracts.py` | **24/24 通过**，7.420 秒 | 两类 Pipeline/模型边界、Predictor/CLI、原输出合同、真实 CPU CSV spawn；不是全模型训练验收 |
| `tests/run_workbench_tests.py` | **453/453 通过**，102.423 秒，0 失败/错误/跳过 | 既有协议、Task、事件补偿、Schema/配置、Preflight、资产 Worker；不包含真实训练 Worker |

本轮去重共 **551 项通过**（27 + 11 + 14 + 22 + 24 + 453；专项重跑不重复计数）。最终进程检查未发现残留的 Workbench 测试 Worker 或 multiprocessing spawn 子进程。`git diff --check` 通过；架构文档与 `src/utils/defaults.py` 的 SHA-256 与本轮开始时一致。

停止/恢复专项采用有随机输入、Dropout、Adam、指数 LR、梯度累积及不整除尾 batch 的微型 UNet Pipeline。先连续训练 3 个 epoch，再比较第 2 个完整 epoch 停止后从 bundle 恢复第 3 个 epoch：结果字典、模型权重、优化器状态、scheduler 状态、global_step 和 Python/NumPy/Torch/loader RNG 精确一致。该等价性实测限定 CPU、num_workers=0，不扩展宣称多 worker/CUDA 可复现。

无请求对照覆盖 UNet 与 Cellpose 两条现有 Pipeline，并比较权重、优化器、结果、RNG、forward 次数和完成回调。真实 DataLoader 子进程用例覆盖持久化 worker 的取消清理，以及非持久化训练异常/预测写盘异常；捕获异常时保留 traceback，仍核验进程已退出。

最初新测试使用 `patch.dict(sys.modules)` 模拟 W&B，恢复时连带移除了 PyTorch 延迟加载模块，导致 native namespace 重复注册；已改为仅替换/恢复 wandb 条目。上述通过结果均来自修正后的运行，没有隐藏跳过或依赖安装。

仓库根目录 PowerShell 复现：

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_safe_stop.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_checkpoint_commit.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_execution_hooks.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_configuration.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_pipeline_contracts.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

## 7. 验收边界与后续风险

1. 已实现的安全停止等待完整 epoch 或当前推理操作返回。长验证、阻塞 CUDA/IO、模型构造、第三方 tracker 或 loader shutdown 不能保证即时响应；上层应展示等待安全点，强制停止仍需 OS/Job 证据。
2. setter 只能在 Pipeline 构造后注入 control，不能中断构造器和外部 Model Factory；P1-12 runner 必须在这些初始化步骤前后设置检查，并在失败时负责外部资源清理。
3. **P1-12 的明确协议待办：**当前 `WorkerContext.apply_stop` 对 `save_checkpoint=true` 强制要求 checkpoint artifact（除执行前取消）。本轮 `checkpoint_disabled` / `not_started` 是显式的 Pipeline 语义，尚未接到该方法。后续需定义受验证的无新增恢复点确认路径并补合同测试；不能伪造 artifact、把请求偷偷改为 save=false，或直接把会抛 `ExecutionCancelled` 的方法注入 epoch callback。
4. P1-12 还必须验证 receipt 的请求/attempt 归属、Checkpoint 登记、最终事件序号、清理结果和进程退出，并处理 applied 前后故障及 too_late 竞争。本轮 progress 和 run.json 不能替代它们。G3 的端到端验收仍在 P1-13。
5. PyTorch 私有 shutdown hook 已在当前 Windows/PyTorch 环境验证；升级需重验。自定义 loader、底层 IO 阻塞和 traceback 持有包装器内部对象的极端失败不能仅靠 Python 清理保证，正式 Worker 仍必须确认整个 Job 清空才报告 cleanup_complete。
6. 实际 CUDA AMP 溢出/GradScaler、compile、LoRA、辅助模型及大数据集组合的停止/恢复保持 UNVERIFIED。现有 LoRA 文件结构替身测试不能替代真实训练恢复。
7. 训练后推理保护会增加一次完整版本保存；P1-10 不可变版本尚无 GC。逐样本原子更新预测 manifest 的 IO/列表规模也需要真实数据量测，当前未作吞吐承诺。
8. 文件系统原子发布并不代表本地用户无法改写文件；恢复端仍应重新验证 bundle。进程强制终止留下的半预测文件不会被本轮当作完整记录，但自动清理/孤儿产物治理属于后续工作。

P1-11 的 Pipeline 层实施与上述验收完成。下一任务为 **P1-12：共享训练编排与真实 Worker**，本轮未开始。其协议接入待办不等于 P1-11 已提供生产训练停止闭环。

本轮不改架构计划与训练配置规则。回退范围限于本文列出的 P1-11 改动；已有 P1-09/10 代码及未提交工作应保留，不能用整文件回退覆盖前序阶段。control 是可选接口，当前生产训练执行 gate 继续关闭。
