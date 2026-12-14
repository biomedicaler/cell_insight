# P1-12：共享训练编排与真实 Worker

验证日期：2026-12-14。依据 [Phase 1 计划](WORKBENCH_ARCHITECTURE.md#p1-12-共享训练编排与真实-worker)，承接 [P1-11](WORKBENCH_P1_11_IMPLEMENTATION.md)。

## 1. 范围与实现状态

本轮将 CLI 编排抽取到共享 Python runner，并在独立 Windows Worker 中接入真实训练分派、P1-09 事件、P1-10 Checkpoint 和 P1-11 停止结果。训练仍使用现有 `BasePipeline` / UNet / Cellpose 算法与训练循环。

| 状态 | 内容 |
| --- | --- |
| 已有实现，继续复用 | 九状态 Task、SQLite/JSONL、Supervisor/Worker 启动握手、资源锁、Job 清理、PID 身份与退出核验；配置唯一权威来源；静态 Preflight/冻结输入；Pipeline 事件/停止/Checkpoint |
| 本轮实现 | `src.training.runner.run_training`；固定的 training Worker adapter；Run 唯一绑定；托管目录与有效配置差异；已确认停止向正式 ack/result 转换；失败收尾；Windows 长路径 IO 支持 |
| 已启用 | 通过已有训练输入准备/创建/submit API 调用固定训练 Worker；health stage=P1-12、就绪时 `training_execution=true` |
| 后续拟建 | P1-13 full/weights-only 恢复 Run API、血缘和基础结果查询；P1-14/15 Web UI；完整 G3/G5 验收 |
| 尚未验证 | GPU、CUDA AMP/compile、真实 LoRA/辅助模型/全部 Cellpose 配置的 Worker 停止与恢复；不以 CPU 或替身结果代替这些组合 |

所有本轮训练使用临时 CPU 合成数据。Windows 集成既有微型模型故障 harness，也有未经模型替换的生产 Worker + classic UNet + CPU DataLoader 子进程测试；HTTP 使用进程内 TestClient，无监听服务。未运行用户数据/GPU 训练、安装依赖、下载模型或进入 P1-13。

## 2. 改动文件与职责

| 文件 | 职责 |
| --- | --- |
| [runner.py](../src/training/runner.py)（新） | 接收一个 `ResolvedConfig`；create_run、日志、Pipeline/model/setup/train、清理、结果和终态记录；传播失败 |
| [train_models.py](../train_models.py) | 保留 CLI flags、aliases、三层配置解析、快捷参数和错误字典；将执行委托共享 runner |
| [training.py](../workbench/adapters/training.py)（新） | 核对冻结输入、代码 revision、资源身份；准备托管配置；连接 control/sink；核验取消收据/Checkpoint 后确认停止 |
| [worker.py](../workbench/worker.py) | train 固定分派、`bind_run`、`apply_pipeline_stop`；失败/取消仍保留绑定；最终清理/结果写入失败同步标记本地 Run 失败 |
| [contracts.py](../workbench/contracts.py)、[reconcile.py](../workbench/reconcile.py) | 可选的结构化 `ControlAck.checkpoint_status`；无新 Checkpoint 例外必须有匹配收据及配置依据 |
| [preflight.py](../workbench/preflight.py)、[app.py](../workbench/app.py) | 开启固定训练执行 gate、更新 health 能力；恢复仍由 Preflight 拒绝 |
| [environment_probe.py](../workbench/environment_probe.py) | 显式推理权重也要求信任与 hash；辅助模型按 setup 实际可能加载的条件检查 |
| [preflight_helper.py](../workbench/preflight_helper.py) | 将新增 runner/adapter/路径与控制代码纳入输入有效性指纹 |
| [local_paths.py](../src/utils/local_paths.py)（新） | 仅在内部 IO 边界使用 Win32 长路径拼写；序列化路径保持普通形式 |
| [atomic_files.py](../src/utils/atomic_files.py)、[run_record.py](../src/utils/run_record.py)、[checkpoint_manager.py](../src/training/checkpoint_manager.py)、[checkpoint_bundle.py](../src/training/checkpoint_bundle.py) | Run/版本文件的长路径创建、原子写入、读取与验证 |
| [predictor.py](../src/inference/predictor.py)、[base_pipeline.py](../src/pipeline/base_pipeline.py)、[events.py](../workbench/events.py) | 推理输出/加载、已提交 artifact 核验的长路径 IO；本轮未改变训练或预测数学算法 |
| [test_training_runner.py](../tests/test_training_runner.py)（新） | 共享编排、CLI 等价性、初始化/结果/日志/推理失败与清理测试 |
| [test_training_adapter.py](../workbench_tests/test_training_adapter.py)、[training_worker.py](../workbench_tests/fixtures/training_worker.py)（新） | 固定 CPU harness、生产 Worker、停止/重启/故障/冻结输入等集成验证；harness 不由产品 API 选择 |
| [run_workbench_tests.py](../tests/run_workbench_tests.py) 及既有断言 | 纳入新的明确 CPU 训练测试；更新阶段/能力断言；历史关闭 gate 测试显式注入关闭状态；固定 CLI 拒绝缺少冻结输入；启动授权前取消的 ack/event 一致 |
| [test_audit_regressions.py](../tests/test_audit_regressions.py) | 更新旧 best 恢复路径断言以匹配 P1-10 不可变 bundle，仍检查搬移后准确权重、最佳指标和后续恢复引用 |

没有增加训练配置规则、数据库表、前端或第二套训练循环。架构计划与 defaults 保持原样。

## 3. 共享 runner 与 CLI 兼容

`train_single_model` 仍按 defaults < YAML < 显式 CLI overrides 调用权威 resolver；将返回的同一个 `ResolvedConfig` 交给 runner。runner 再验证该对象，保留对象身份与 provenance，不重新合并配置。Worker 从冻结请求重新调用同一权威解析路径，核对结果/digest 后构建承载同一有效值和 provenance 的 `ResolvedConfig`。

共享调用链：

```text
CLI 参数解析 ───────────────┐
                           ├─ run_training(ResolvedConfig)
Worker 冻结输入/托管路径 ───┘    ├─ create_run（一次）/绑定/保存输入与差异
                                ├─ logging / Pipeline / model / setup_model
                                ├─ Pipeline.train（已有训练、推理与停止安全点）
                                ├─ loader / tracker / 本次日志 handler 清理
                                └─ training_results.json / finish_run
```

runner 在模型构造前、后续 setup/train 边界观察停止，初始化前取消不会制造 Checkpoint。外部 Model Factory 的单次调用不可抢占；返回后由 P1-11 边界处理。

正常返回保留 `model_name/run_dir/training_time/config/results/timestamp`；CLI 的普通错误继续返回 `error/success=false/run_dir`，命令主入口继续以非零退出。runner 对实际异常和 BaseException 先尝试记录失败，再传播。旧式失败字典不会被包装为成功训练报告。

日志清理只移除本次新增的 root handler，恢复原日志级别和既有 handler；flush 失败后仍尝试 close，任一失败可使最终结果失败。Pipeline 已写 completed 并不代表 runner 收尾成功：training_results 写入或后续清理失败仍把本地 Run 改为 failed。实际训练的 `training_time` 继续计量 `Pipeline.train` 耗时，不把模型构造和外层清理计入该字段。

## 4. 冻结输入、托管路径和权重

adapter 在进入模型构造前核对 preparation、submission、权威解析结果、代码 revision 和 launch 的资源声明。CPU 任务不能持有 GPU 槽；CUDA 任务在持锁的 Worker 内核对实际设备 UUID，防止设备编号变化后使用另一张卡。API 进程不导入或持有模型。

执行配置的变化限于可审计的运行管理：

- `csv.csv_path` / `secondary_csv` 指向已核验 hash 的冻结 CSV；保留原 `data_root`、过滤、重复、采样等解释规则，不把相对图片路径改为相对 snapshot 目录。
- 每次 attempt 在自身目录内的 `pipeline_runs/<pipeline_run_id>` 创建唯一 Run。Checkpoint、logs、predictions、evaluation/export 输出由 create_run 分配到该 Run 内，不写用户配置指定的外部训练输出目录。
- 明确信任的初始化/推理权重复制到 attempt 私有文件；复制中和复制后以既有内容 hash 核对，后续模型加载该副本。复制阶段不反序列化权重。保存源身份、原字段及托管变更，不改变训练参数。
- `execution_input.json` 保存原 input_config、provenance、input_snapshot、submitted_resolved_config、managed_diff、输入和最终有效配置 digest，以及 Task/Run/attempt 身份。原 YAML 输入、CLI overrides 与托管修改分开记录。

`run.bound.config_digest` 表示提交时配置 digest；`execution_input.effective_config_digest` 表示加入本次托管路径后的执行值。数据库里原始 resolved 配置不被路径分配悄悄改写。

冻结 CSV 不等于复制原始图像数据。既有 Preflight 会在 submit/dispatch 重检样本观察，长任务执行期间用户仍可修改原始文件；完整 Dataset Version 管理仍是后续阶段。可信权重副本也不等于反序列化安全扫描或模型兼容保证。

## 5. 停止确认与最终结果

adapter 将 `WorkerContext.poll_controls` 的 boundary 请求映射为 P1-11 `StopRequest`，将 Pipeline 标量事件写入本地 JSONL。Pipeline 的 stop_seen/stop_applied progress 不直接改变 Task 终态。

正式确认必须在 runner 成功返回且清理、`training_results.json`、本地 Run 结果均完成后发生：

1. 核对返回 receipt、内存 control.applied 与 `stop_receipt.json` 相同。
2. saved 状态核对本次执行确实发过 `artifact.committed`、manifest hash/成员完整性、版本 UUID 和入口路径，不能引用其他 Run 或可变根别名。
3. `apply_pipeline_stop` 再核对 request_id、requested_at、保存选项和状态条件，然后写控制 ack 与 `task.stop_acknowledged`。此处才抛 `ExecutionCancelled` 返回 Worker 外层；训练循环/epoch callback 不接触这一异常。
4. Worker 停止 heartbeat，完成 Job 子进程清理，flush/fsync JSONL 和日志，最后写带 `final_source_seq/cleanup_complete` 的结果。
5. Supervisor 等待身份匹配的根进程退出、Job 清空和最终事件投影，再提交 CANCELLED/COMPLETED/FAILED/INTERRUPTED 并释放资源。ack 或 result 文件单独存在都不是退出证明。

`ControlAck` 增加可选 `checkpoint_status`，旧证据缺省 None 仍可读取；新 status 仅允许在 applied boundary stop 中出现，saved 必须有 artifact ID，其他状态不能有该 ID。

| 情况 | 确认依据 |
| --- | --- |
| `saved` | 完整 bundle 与本次 committed 事件；checkpoint_artifact_id 非空 |
| `not_requested` | 原请求 save_checkpoint=false；不承诺新恢复点 |
| `checkpoint_disabled` | 原冻结配置确实关闭 Checkpoint，且匹配的 Pipeline receipt 明确无新恢复点 |
| `not_started` | runner/Pipeline 初始化边界，尚无完成 epoch；收据无新产物 |

Reconciler 不从 reason 文本推断例外。对于已开始执行、save_checkpoint=true 却无 artifact 的情况，仅接受后两种结构化状态，并从本 attempt 已绑定目录读取有界收据、核对请求/保存语义/空产物；disabled 还核对冻结配置，not_started 限定初始化边界。缺失或错配证据仍失败。

取消和失败保留 pipeline_run_id/run_dir。Worker 最后 Job/heartbeat/flush 失败会覆盖本地 completed/cancelled 为 failed；result 发布失败尽力记录本地失败，返回非零，不能生成成功替代文件。没有完整结果时由既有中断/失败证据规则判定。

自然完成后才送达的停止仍是 too_late，不追溯取消已完成执行。测试等待控制文件实际投递后再释放训练边界；仅等待数据库“请求已记录”不能证明 Worker 已收到请求。

## 6. Windows 长路径

真实 Worker 联调暴露：`tasks/<UUID>/attempts/<UUID>/pipeline_runs/<Run>/checkpoints/checkpoint_versions/<UUID>` 会超过 Windows MAX_PATH，原子临时文件名进一步增加长度。这不是模型训练失败，也不能用缩短测试目录隐藏。

新增 `io_path` 在内部文件访问时对长本地路径使用 Win32 扩展形式，`plain_path` 用于返回普通形式。Run、原子写入、日志、Checkpoint bundle、推理输出与 artifact 完整性核验使用此机制。没有改 Windows 注册表、系统长路径策略或外部路径授权规则；UNC/device/junction 输入仍由原 `WorkspacePaths` / `local_path` 拒绝。

本轮验证包含中文和空格路径，以及超过 MAX_PATH 的实际 Checkpoint/报告。内部辅助函数不是新的用户路径授权接口；第三方 PEFT 等库对长路径的完整支持仍未验证。

## 7. 测试结果

最终通过 **603 项不重复测试**：Workbench 完整入口 466 项，独立 runner/Pipeline 回归 137 项。未计入早期失败运行，也未将尚未执行的 GPU 组合记为通过。

| 测试组 | 状态 | 关键范围 |
| --- | --- | --- |
| `tests/test_training_runner.py` | 15 项通过，4.744 秒 | CLI/runner 有效配置对象和 CPU 权重/结果等价；单 Run；模型构造/setup、训练 BaseException、旧错误字典、结果写盘、日志初始化/flush、推理失败；flush 失败仍 close；正常推理 |
| `workbench_tests/test_training_adapter.py` | 12 项通过，包含在下方 466 项中 | 真实 Windows Worker；正常完成、后端重启后同 PID/attempt、保存后取消、无 Checkpoint 例外、too_late、故障与最终清理、输入/权重校验、原生模型生产 HTTP 路径 |
| `tests/test_safe_stop.py` | 27 项通过，18.433 秒 | P1-11 停止/恢复、推理部分结果及 DataLoader 清理回归 |
| `tests/test_checkpoint_commit.py` | 11 项通过，1.762 秒 | 完整版本保存、搬移、旧格式、best 与 LoRA 文件结构替身 |
| `tests/test_audit_regressions.py` | 24 项通过，2.538 秒 | CLI 构建边界、加载、best/RNG/恢复回归；更新的是 P1-10 旧根别名断言，不放松内容校验 |
| `tests/test_configuration.py` | 22 项通过，3.622 秒 | 现有 CLI 配置解析和兼容规则 |
| `tests/test_execution_hooks.py` | 14 项通过，6.127 秒 | 训练事件、指标与执行 hook |
| `tests/test_pipeline_contracts.py` | 24 项通过，7.528 秒 | Pipeline/推理契约 |
| `tests/run_workbench_tests.py` | 466 项通过，302.543 秒 | 协议、状态、SQLite、API、事件、Schema、Preflight、资产及训练适配器；不重复累计上面的 adapter 用例 |

复现入口（仓库根目录，已存在的 Python 环境）：

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_training_runner.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s workbench_tests -p test_training_adapter.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

Workbench 测试入口现在会执行明确的 CPU 合成数据训练；不再宣称全部测试“无训练”。真实生产 Worker 用例不替换 ModelRegistry 或模型；故障 harness 只在测试 launcher 内注入微型模型、受控等待和故障，不向 API 暴露 mode/module/argv。

复核过程中更新了已失效的 P1-03“训练执行器未接入”断言：现在核验生产 CLI 对缺少冻结输入的请求失败、未绑定 Run、未创建训练目录。首次完整回归的这一旧断言失败不计为通过；修正后重新执行完整入口。

后端重启用例同时使用 CPU DataLoader 子进程，验证恢复管理后的 Worker PID/attempt 不变、未重复训练、保存后取消、Checkpoint 已登记、Job 清空及资源释放。新后端未持有原始进程句柄时，退出码允许未知；终态依据匹配进程身份已退出和完整 Job 退出证据，不能伪造退出码。

收尾检查：`git diff --check` 通过；未发现遗留的本轮 Worker、DataLoader spawn 或 Workbench 测试进程。`WORKBENCH_ARCHITECTURE.md` 与 `defaults.py` 的 SHA-256 和本轮开始时一致；前序阶段的未提交改动保持保留。

一个早期长路径失败用例留下 `%TEMP%\ci training adapter pb1gefcp`。自动审批拒绝了该目录的递归清理，仅返回 `blocked by policy`，未给出更具体原因；目录保留，未绕过审批执行删除。

## 8. 验收边界与剩余风险

- 新训练执行仍要求已准备且未变化的输入、静态/环境 Preflight、资源互斥和 Worker start 握手。API 重启不重新执行已启动 attempt，真实训练仍在独立进程。
- 停止继续等待完整 epoch 或当前推理边界；阻塞 CUDA/IO/第三方库无法保证即时响应。没有进程内暂停。
- 恢复 Run、Artifact 血缘/API 和 G3 仍属 P1-13；当前 Preflight/adapter 明确拒绝托管 resume，不把已有 CLI 恢复等同于 Web 恢复闭环。
- 真正 GPU、LoRA、compile、Cellpose 实际训练与推理组合保持 UNVERIFIED。生产 health 的能力标志表示固定执行路径可用，不表示所有组合完成 G5 验收。
- 普通可信权重复制支持单文件；带外部 adapter/base 关联的复杂权重仍需完整 bundle/模型能力验证。错误会传播为失败，不承诺自动补全或下载。
- Checkpoint 不可变版本仍无 GC；预训练副本、最后训练边界保护和逐样本 manifest 增加 IO/空间，长训练需容量评估。
- 原始 Pipeline report 可带历史数值表达；后续结果 API 必须按受控 JSON/非有限值策略读取，不能绕过已有事件指标的 value_status 规则。
- 文件系统及 SQLite 不是跨资源原子事务；本轮遵循先落盘/验证/投影、再确认退出的既有规则。磁盘满可能连失败记录也无法写入，日志、缺失最终结果及 OS 退出证据共同支撑判定。

本轮不修改架构计划或 defaults，不提交 Git commit，不开始 P1-13。回退应只撤销本轮文件增量，保留前序阶段的未提交实现。
