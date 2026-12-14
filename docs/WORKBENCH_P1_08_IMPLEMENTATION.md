# P1-08：基础输入选择、快照与 Preflight

日期：2026-12-11。依据：[Phase 1 实施顺序 §11.5](WORKBENCH_ARCHITECTURE.md#115-p1-06-至-p1-08配置输入与-preflight)、[P1-07 配置服务](WORKBENCH_P1_07_IMPLEMENTATION.md)。

本轮实现本地模型目录、CSV 选择检查、不可变输入准备包，以及 Static / Resource & Environment Preflight。配置合法性仍由现有 Python resolver 判定。本轮未修改 `src/`、默认参数、训练循环、CLI 或数据库结构，未安装依赖，未创建前端或监听服务器，未运行训练、forward 或模型权重反序列化。

**状态：P1-08 已实现，完整 Workbench 回归 439 / 439 通过。** G2 的后端“配置→准备快照→创建 Task→重检→排队”已通过真实隐藏 CPU helper 和进程内 ASGI 验证。`training_preflight=true`，`training_execution=false`。生产任务排队后显示 `TRAINING_EXECUTOR_UNAVAILABLE`，本阶段不启动占位 Worker。P1-09 尚未开始。

## 1. 文件与调用关系

| 文件 | 本轮职责 |
| --- | --- |
| [catalog.py](../workbench/catalog.py) | 投影 `ModelRegistry.list_models/list_pipelines/get_model_info`；不导入模型实现或构造 Pipeline |
| [dataset_selection.py](../workbench/dataset_selection.py) | CSV 字节/结构/过滤/实际使用路径检查、版本与样本身份、唯一图像和采样计数 |
| [input_files.py](../workbench/input_files.py) | 有界本地 regular file 读取、SHA-256、读前后身份核验、路径策略 |
| [environment_probe.py](../workbench/environment_probe.py) | 解释器、依赖、CPU/CUDA、RAM、输出磁盘与权限、本地可信权重检查 |
| [preflight_helper.py](../workbench/preflight_helper.py) | 固定短 helper、配置解析与静态/环境检查、源码指纹和超时 |
| [input_snapshots.py](../workbench/input_snapshots.py) | 不可变 CSV 原始字节和解释上下文准备包、完整性检查 |
| [preflight.py](../workbench/preflight.py) | 表单检查、准备包生成、冻结 Submission 重建、异步重检适配器 |
| [api/selections.py](../workbench/api/selections.py) | 选择、Preflight、准备包及创建任务的 HTTP 外壳 |
| [supervisor.py](../workbench/supervisor.py) | 后台 Preflight 轮询、submit / dispatch 重检、执行器门禁 |
| [app.py](../workbench/app.py)、[tasks.py](../workbench/tasks.py)、[api/tasks.py](../workbench/api/tasks.py) | 默认 opt-in 应用接线、P1-08 能力声明、任务 Preflight 报告查询 |
| [test_preflight.py](../workbench_tests/test_preflight.py)、[run_workbench_tests.py](../tests/run_workbench_tests.py) | 本阶段测试与独立回归入口；既有应用测试同步阶段/门禁断言 |

主要调用关系：

```mermaid
flowchart LR
    A[配置 / YAML / Preset] --> B[P1-07 Schema 和单一输入边界]
    B --> C[固定隐藏 Preflight helper]
    C --> D[原 Python resolve_config]
    D --> E[CSV 静态检查 + 环境观察]
    E --> F[准备包：原始 CSV + record.json]
    F --> G[服务器构造 TrainSubmission]
    G --> H[CREATED]
    H --> I[PREFLIGHT：后台重新检查]
    I --> J[QUEUED：再次检查输入与资源]
    J --> K[等待训练执行器]
```

基础目录声明模型同名 Pipeline 和默认标签类型，`runtime_verified=false`；它不是完整 Model CRUD 或权重生命周期服务。`ConfigSpecProvider` 没有声明的动态扩展模型不会被当成 Web 可配置模型。

## 2. Dataset 检查与统计语义

现有依据为 `src/dataloader/csv_dataset.py:create_dataset/create_dataloader/CSVDataset._resolve_path/SubsamplingEpochSampler` 和 `src/dataloader/csv_data_manager.py:CSVDataManager._init_dataloaders`。

- 使用 pandas 读取 CSV，与现有 loader 的类型推断及 filter 比较方式一致；先检查重复表头、`split`、所选 image / target 列。标准 image 列复用 `tools/validate_dataset.py:validate_csv_structure`，但该函数只有基础 image / 非空检查，不能替代其它检查。
- 主/辅 CSV 都要求过滤后有 train。未知 filter 列明确报错；这是 Web Preflight 的输入检查，原 CLI 忽略未知列的行为未修改。主 CSV 没有 val 时警告，保留现有跳过验证的行为。
- 主 CSV 检查 train / val / test；辅 CSV 按实际混合训练路径只使用 train。其它 split 警告为忽略。记录 `csv_rows`、`filtered_rows`、`used_rows`、`split_rows`，不混淆含义。
- 目标声明支持 mask、flow / flow_labels；Cellpose + CSV 的训练需要 flow 声明，因为当前 `CellposePipeline.compute_loss` 要求 flow，而 mask 模式的 CSVDataset 不提供它。检查所选 target 路径和实际会读取的 `cellprob_mask_path`；非 target 的 `mask_path` 只是 metadata，不额外要求其文件存在。
- 相对图像/目标路径相对于 resolver 最终 `data_root`，不相对于 CSV 文件目录。未显式提供 data_root 时仍采用当前项目根语义。绝对路径保留原含义；中文及空格路径已验证。UNC、设备路径、drive-relative 路径和 junction / reparse 穿透不受支持。
- 唯一图像数按规范本地路径统计，不按 basename；重复行有不同样本 ID。样本身份为 `SHA256(version_fingerprint + 原始零基行号)`，版本包含 manifest 字节摘要、原路径、主/辅角色与解析上下文。它是本阶段冻结选择身份，不宣称 Phase 3 的跨版本样本身份已实现。
- 单 CSV 有 cell_type / sample_weight 时，使用真实 `SubsamplingEpochSampler.__len__` 计算预期每 epoch 计数，不迭代 sampler 或读取图像 tensor。普通采样与混合采样按当前 loader 的计数公式投影；repeat 和 epoch_samples 的适用范围明确。混合模式忽略 epoch_samples 时警告。`actual_samples_observed=null`，不把预期计数当作真实执行结果。

每份 manifest 限制为 4 MiB / 10,000 行，返回最多 20 个样本路径预览；预览不包含图片。所有使用行检查文件类型、可读性、大小/mtime/文件身份并生成汇总摘要；不解码图像/flow，不计算全部图像内容 hash。相同大小且恢复 mtime 的原位修改不一定被发现，报告不宣称数据集内容不可变。

## 3. 环境与权重边界

环境观察发生在短 helper 中，Web 进程不导入 torch 做采样。报告包含解释器路径/版本、所需包存在性与可查询的 distribution 版本，按模型骨干、LoRA、W&B 开关增加相应依赖。可导入模块不等于其所有运行期可选依赖或 ABI 已验证，缺失 distribution 版本明确记为未验证。

CPU 检查不进行 CUDA 查询；CUDA 检查可见性、索引、实际设备 UUID、名称和当前可用显存，并探测既有 Windows ResourceLock。设备不存在或查询失败是错误；Workbench GPU 锁被占用是 `GPU_BUSY` 等待原因，可以排队。显存使用只是当前观察，不足以归因外部进程或估计训练峰值。发现 abandoned mutex 时要求 `GPU_RECONCILIATION_REQUIRED`，不把它解释为进程树已退出。

RAM 使用 Windows `GlobalMemoryStatusEx`；查询不可用返回 null + 未验证项。输出检查寻找最近存在的父目录，检查可用空间，并用唯一临时文件实际验证写入/fsync 权限；不创建训练输出目录、不覆盖已有文件。64 MiB 是最低操作余量，不是模型训练磁盘需求估算。已有非目录目标，或显式 checkpoint / logging / 训练后推理目录非空，均阻止通过。

本地权重必须是用户显式声明可信的绝对路径，通过 `trusted_weight_paths` 提交；它是本地信任声明，不是恶意模型检测。检查 regular file、可读性和完整 SHA-256，**不调用 torch.load，不构造模型，不下载**。仅提供 `cpsam` 等名称时要求选择已经准备好的本地文件，不自动解析或下载缓存。单权重最多 8 GiB，仍受 helper 总时限约束。权重 shape、adapter/base 组合与模型兼容性留在 `unverified`。

恢复路径即使文件存在也返回 `RESUME_REQUIRES_PIN`：P1-10 的 pin 与 P1-13 的恢复 Run 尚未实现，不能借普通任务创建绕过。没有提供进程内暂停或 Runtime Smoke Test。

## 4. 快照、指纹和持久化

```text
<workspace>/inputs/<preparation_id>/
  primary.csv
  secondary.csv       # 可选
  record.json
```

检查通过后，保存 CSV **原始字节**及其 SHA-256、原始路径、data_root、列映射、filter、repeat/mix_ratio、版本、统计、采样说明、配置输入/最终值/来源、环境报告和权重证据。YAML / Preset 仍只有一个 authored 输入层。`record.json` 同时保存自身内容摘要；训练配置内没有混入 UI/快照 metadata。

先写同父目录 `.pending-<UUID>`，文件 exclusive create、flush/fsync，最后一次目录 rename 发布。未发布目录不能通过 UUID 读取接口访问；失败或崩溃可能留下 pending 目录，本阶段没有自动清理或硬删除。读取重新验证记录摘要及两个 CSV 文件的摘要与大小。没有新增数据库表；Run 的 `input_snapshot_json` 保存准备包 ID、指纹及 manifest/权重证据，完整表单环境观察留在准备包；`runs.environment_json` 的真实执行环境由后续 Worker 接入填充。

复制 manifest 不改写配置的 source CSV 路径或 data_root。当前 submit / dispatch 重检源文件仍需存在且与快照一致；变化后需要重新准备并创建任务。未来执行器若改用冻结 CSV，必须显式保留当前记录的原 data_root/绝对路径语义，不能把准备包目录当数据根。

`fingerprint` 包含 resolved config digest、manifest 字节和解释上下文/样本观察摘要、权重 hash、解释器/包版本/资源 UUID、Schema hash、Preflight 源码 revision；时间、空闲内存/磁盘和 GPU 忙等待状态不参与稳定身份。每次报告仍有独立 checked_at。源码 revision 覆盖 P1-07 配置边界、本阶段模块及所依赖的 Registry、Dataset、Pipeline、模型声明与验证工具文件；它不是完整训练代码归档。

## 5. Task 接线与重检

`POST /training-inputs/{id}/tasks` 只接受 experiment_id、priority；由服务器从准备包构造 TrainSubmission，复用既有 Task / Run / Experiment 创建事务与 Idempotency-Key。第一次返回 201，同一输入重试返回 200；不同输入复用 key 返回 409。

旧 `/tasks` 草稿入口保留兼容性，但提交时必须能匹配真实准备包。客户端提供的 resolved_config、resource、digest、provenance 或“已通过”声明都不能绕过服务器重建比对。没有准备包的旧草稿会产生明确失败报告，不进入 Worker。

生产 submit 返回 202 + `PREFLIGHT`，Supervisor 在最多两个后台检查中轮询结果；没有事务跨越 helper、CSV、权重或设备 IO。检查期间取消仍能立即进入既有取消路径；过期检查结果不会覆盖 CANCELLED。通过后原有 `complete_preflight` 事务提交报告、QUEUED 与 Run 投影，失败则 FAILED。

dispatch 使用不同检查键，重新观察输入；重启不复用进程内缓存。QUEUED 输入改变后回到 PREFLIGHT 并记录失败。暂时 helper 容量不足保持等待，不当作配置错误。等待队列检查结果最多缓存 5 秒，避免重复扫描文件；它不是资源 reservation 或永久通行证。

生产 `BackgroundPreflight.execution_enabled=false`。完成调度检查后仅报告 GPU 等待或 `TRAINING_EXECUTOR_UNAVAILABLE`，不 reserve/spawn 训练进程。既有固定 fake Worker 测试仍使用内部测试适配器。本阶段不开放真实调度，也不替代后续 Worker 启动前对输入、权重 pin、OS 互斥及 abandoned Job 的最后核验。

## 6. 实际 API

所有接口继承本地 session、Host / Origin、readiness 和 no-store 边界。动态表单仍读取 Python Schema；本轮没有前端项目。

| API | 行为 |
| --- | --- |
| `GET /api/v1/catalog/models` | Registry 声明与同名 Pipeline，运行状态未验证 |
| `POST /api/v1/dataset-selections/resolve` | MVP 复用完整显式 Preflight；返回数据集结果和环境报告，不保存 |
| `POST /api/v1/configurations/preflight` | 一次完整配置的静态与环境检查，不保存 |
| `POST /api/v1/training-inputs` | 同样检查，仅通过时保存新不可变准备包并返回 preparation_id |
| `GET /api/v1/training-inputs/{id}` | 校验后的冻结配置/数据/环境报告，不返回 CSV base64 |
| `POST /api/v1/training-inputs/{id}/tasks` | 服务器构造冻结任务草稿；要求 Idempotency-Key |
| `POST /api/v1/tasks/{id}/submit` | 既有接口，启动后台重检，返回 PREFLIGHT |
| `GET /api/v1/tasks/{id}/preflight` | 持久报告、当前状态及等待原因 |

Preflight 请求外壳为 `{configuration: <P1-07 ConfigurationInput>, trusted_weight_paths: []}`，只接受 train 模式。报告含 passed、checked_at、scope、errors/warnings/unverified、wait_reasons，成功时带 fingerprints。正常接收的检查失败和超时以 `passed=false` 报告，HTTP 200 不表示通过；超时返回 CHECK_INCOMPLETE，不保存快照。错误请求、过期 Schema 和 IO 故障分别由既有安全错误外壳返回。

helper 固定当前 Python 的 `-B -m workbench.preflight_helper`，Windows `CREATE_NO_WINDOW`，父端默认 20 秒超时并回收直接子进程，helper 有 45 秒 watchdog；不会启动模型子进程或下载工具。请求最多 1 MiB、响应最多 24 MiB，准备记录读取最多 4 MiB。stdout/stderr 由 subprocess.run 捕获后检查，限额不是 OS 级内存沙箱；watchdog 也不替代训练 Worker 的 Job 生命周期契约。

## 7. 验证与验收

目标测试涵盖：Registry 惰性、真实 loader 过滤计数对照、空 train/val、未知 filter、缺目标/重复头/null 路径、Cellpose flow、主辅 CSV、重复行/同 basename、中文空格/相对/绝对路径、上下文与文件变化、快照损坏与发布失败、权重信任、磁盘/权限/依赖/CUDA 查询失败、GPU 忙、helper 超时/容量/代码 revision、异步取消、重启重检及 HTTP 幂等。

真实 CPU helper 与真实应用 G2 集成测试已执行；HTTP 使用进程内 TestClient，没有监听端口。GPU 可见性/显存通过受控 torch stub 验证，GPU 忙使用真实 Windows mutex；未运行真实 CUDA probe、模型加载或 forward。完整回归同时保留既有隐藏 fake Worker 验证，不重跑 G0 的可见终端矩阵。

| 验证集合 | 结果 |
| --- | --- |
| 本轮 `test_preflight.py` | 35 / 35 PASS，全部纳入最终完整回归 |
| 完整 Workbench 独立回归 | **439 / 439 PASS，99.621 秒；0 failures / errors / skipped** |
| 源码/报告检查 | `git diff --check` 通过；47 份 Workbench Python / 新测试 / 报告完成语法、末尾空白或本地链接检查 |
| 进程收尾 | 配置 helper、Preflight helper、Workbench Worker 与测试 fixture 遗留 Python 进程计数为 0 |

最终回归命令：

```powershell
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

默认值文件 SHA-256 保持 `42EE49D6F4620263623D7BC46ADE1087B39B054027E364537EC5052EEC428C2B`；架构文档保持 `5B0607D449B89D51C3F94042826DED32B2D169B38041BDA50939A066C93B1CCD`。本轮保留此前尚未提交的工作，不回写架构和历史阶段报告。现有模型、Pipeline、DataLoader、training 与 CLI 文件差异检查没有新增改动。

## 8. 已知边界与后续任务

- **已有实现：**P1-01～07 原有契约、SQLite、Worker 控制与配置能力继续复用；本轮实现选择、冻结、两类 Preflight 和 G2 后端排队。
- **已确定门禁：**真实执行器未接入，所有生产队列保持不执行；不得把队列可创建当作训练可完成。P1-09/10/11/12 分别处理事件、Checkpoint、安全停止和训练编排，P1-13 再处理恢复 Run。
- **尚未验证：**真实 GPU UUID/驱动查询路径、全部可选骨干依赖的运行期加载、权重 shape/LoRA bundle、图像维度/flow 内容及训练峰值内存。
- **已知限制：**本地文件可能在检查后变化；样本观察不是内容 hash；5 秒队列缓存不构成锁。启用真实执行前必须复核最后启动边界，并将 abandoned mutex 的不确定性与持久化 Job/reservation 证据关联，不能靠下一次探测“空闲”自行解除。
- **延后功能：**完整 Dataset/Model 管理、样本查看器、通用资产登记/pin、模板/数据历史 UI、Runtime Smoke Test。当前没有来源目录自动扫描、任意目录浏览或 Dataset Version 表。
- **存储维护：**准备包不提供删除/GC，pending 故障目录需后续明确管理；文件 fsync + rename 不宣称覆盖所有断电情形。保持原始数据路径和快照的双重证据，避免以可移植副本为名改变训练输入含义。
