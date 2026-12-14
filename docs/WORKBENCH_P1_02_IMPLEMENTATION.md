# P1-02：七表与任务事务

日期：2026-12-11。依据：[架构 P1-02 / §6](WORKBENCH_ARCHITECTURE.md)，前置：[P1-01 实现记录](WORKBENCH_P1_01_IMPLEMENTATION.md)。

**范围：内部 SQLite 持久化基础。** 本轮新增七表、显式初始化与备份、状态转换约束及 Repository 事务。没有进入 P1-03，没有正式 Worker、任务调度或新的 HTTP API；没有安装依赖、启动监听服务或训练。数据库测试仅使用临时 workspace。

**状态：P1-02 已实现；独立 Workbench 套件 104 / 104 通过，0 failures / 0 errors / 0 skipped。**

## 1. 文件与依赖

| 文件 | 已实现职责 |
| --- | --- |
| [db.py](../workbench/db.py) | 显式初始化、版本检查、连接配置、写入协调器、只读快照、原子事务、SQLite 在线备份 |
| [001_phase1.sql](../workbench/migrations/001_phase1.sql) | 七张业务表、FK / CHECK / UNIQUE、队列与查询索引 |
| [task_state.py](../workbench/task_state.py) | 九状态的 14 条合法边；拒绝同态转换、终态重启及暂停 |
| [repository.py](../workbench/repository.py) | 创建幂等、Task / Run / event 原子状态提交、reservation、身份关联与显式释放、恢复血缘、artifact 元数据、metric 归属检查 |
| [contracts.py](../workbench/contracts.py) | 在持久化事件枚举中补充 `task.resource_reserved`、`task.resource_released`；Worker JSONL 类型不变 |
| [setup.py](../setup.py) | 将 `workbench/migrations/*.sql` 纳入包数据；默认训练依赖不变 |
| [run_workbench_tests.py](../tests/run_workbench_tests.py) | 显式增加状态、数据库和事务测试；继续隔离 Pipeline 和 G0 探针 |

Repository 依赖 P1-01 协议与路径策略；Database 使用标准库 SQLite，不导入 Pipeline 或模型。构造 `Database(workspace)` 不创建文件，只有显式 `initialize()` 创建 workspace 与 `workbench.sqlite3`。连接缺失数据库时拒绝操作，不隐式建库。

**应用接入尚未实施。** `app.py` / CLI 的行为保持 P1-01：lifespan 只读校验路径，health 仍说明 P1-01 管理基础与尚未接入的能力。没有因新增数据库模块而自动初始化产品数据库或创建任务。

## 2. 七表与迁移

| 表 | 关键约束与用途 |
| --- | --- |
| experiments | UUID 主键；首次迁移创建固定 ID 的 `Default` Experiment |
| runs | experiment / parent Run / resume artifact 外键；不可变输入快照；Task 状态投影；Pipeline ID 与目录成对绑定 |
| tasks | train 绑定唯一 Run；asset_prepare 无 Run；唯一幂等键、version、attempt nonce、可空唯一 reservation、Worker 身份与 JSONL 游标预留字段 |
| task_events | 全局自增重放 ID；Task 外键；`UNIQUE(producer_id, source_seq)`；事件 payload 为 JSON object |
| metrics | Run / event 外键；`UNIQUE(event_id, series_key)`；真实轴值和 VALID / UNAVAILABLE / NONFINITE，缺失或非有限值用 null 表达 |
| artifacts | Run / Task 可空外键；`UNIQUE(path, version)`；状态、checksum、pin、manifest 元数据 |
| settings | key 主键、JSON value、version 与更新时间；本轮只建表，未提供设置管理 API |

除 SQLite 自建的 `sqlite_sequence`，只有七张业务表。所有外键删除规则为 RESTRICT，没有未来 Dataset / Model / Evaluation 外键，没有额外资源租约表、游标表或通用硬删除接口。

每条连接启用 `foreign_keys=ON` 和 busy timeout（默认 5000 ms）；数据库使用 WAL，写连接 `synchronous=FULL`。同进程按规范化 DB 路径共享 RLock；每次写入使用独立连接和 `BEGIN IMMEDIATE`，SQLite 负责跨连接写入互斥。读连接 `mode=ro`、`query_only=ON`，显式读事务提供一致快照。连接不跨线程共享，嵌套写事务拒绝；事务中不执行模型、网络、子进程或大文件操作。

迁移逐条执行完整 SQL，并与 Default Experiment、`user_version=1` 在同一事务提交；不使用会隐式结束既有事务的 `executescript()`。只有空 v0 或精确匹配本迁移的 v1 可用；未知非空 v0、未来版本、同版本但结构漂移均拒绝认领或修改。数据库及 `-wal/-shm/-journal` 路径均复核 workspace 写入策略。

已有空 v0 升级前生成 SQLite 在线备份；新库失败不留下半套表或错误版本。v1 重复初始化只验证，不重建。**跨进程同时初始化不是保证成功的入口**：发生竞争时后到者可安全失败，首版仍采用单后端初始化。

`backup(relative_destination)` 使用 `sqlite3.Connection.backup()`，包含已提交 WAL 页；输出独立数据库快照和 SHA-256 / 文件大小 / 版本 manifest。拒绝覆盖现有文件或占用活动 DB / sidecar 名称。备份采用 DELETE journal，不能直接被宣称为可原地替换的活动库；恢复操作和后续版本迁移尚未实施。

## 3. 事务与并发语义

### 创建与幂等

`create_train(TrainSubmission, idempotency_key=...)` 在同一事务创建 Run、Task、首条 CREATED 状态事件。请求 hash 由后端根据任务种类和已验证的输入生成，JSON key 排序，包含资源、优先级、配置快照及恢复来源；不含自动生成 ID 和时间。

同键同载荷返回原 Task / Run 的当前状态并标记 `replayed=True`，不新增记录；同键不同载荷冲突，不能遗留孤 Run。`create_asset_prepare()` 复用相同幂等机制，但没有 Run。训练配置有效性仍由后续 Python Configuration / Preflight Service 判断，`TrainSubmission` 仅约束快照结构。

### 状态与事件

`transition()` 检查合法状态边、期望 state / version、attempt nonce；Task 更新使用 `WHERE id/state/version`，与 Run 状态投影和 `task.state_changed` 事件原子提交。写事件失败会回滚前面的 Task / Run 更新。

后端事件使用 `<task_id>:state` producer，source_seq 对应提交后的 Task version。状态、reservation 和身份更新均增加 version。后端事件不推进 Worker 的 `last_source_seq/ingest_byte_offset`；全局 `task_events.id` 用于分页，不能与 Worker source_seq 混用。

`transition()` 是**可信内部服务的持久化操作**。它不判断训练是否真实成功、取消是否已被确认、产物是否完整。P1-04 / P1-05 后续服务必须在选择终态前校验 result / outcome、停止确认、最终事件与必需产物；QUEUED → RUNNING 还需校验 OS lock 并持久 start 授权。本轮的 reason 文本不充当这些证据，没有公开 HTTP 端点可直接设置状态。

### Reservation 与退出

`reserve()` 仅接收尚未保留资源的 QUEUED 任务，用冻结的 ResourceRequest 推导 `cpu:heavy` 或 `gpu:<UUID>`，与 nonce、launch digest、event generation 和事件一起提交。相同资源同时竞争只有一个成功；CPU 与 GPU 槽位区分。数据库 reservation 不是已实现的 Windows OS lock。

`record_identity()` 只允许给已保留资源的 QUEUED attempt 绑定一次身份，匹配 Task / Run / nonce / launch digest，持久化 PID、精确 FILETIME、解释器、cwd 及 boot 信息。本轮使用虚构测试身份；真实 OS 查询在 P1-03 / P1-04 实施。

`ReleaseEvidence` 是可信调用方核验后的内部证据，不是可由客户端提交的请求。`exited` 必须提供匹配 nonce / PID / FILETIME 且根进程与完整子进程树均已退出；`never_spawned` 表示启动路径已经确证没有创建进程，且数据库不能有身份或 Worker 导入记录。**仅缺少 PID / identity 文件不构成 never_spawned 证明。**

已保留资源的 QUEUED 任务只有凭上述证据才能 FAILED / CANCELLED。ready 但尚未授权执行的 Worker 确认退出后可以直接 CANCELLED，不制造 RUNNING。RUNNING → FINALIZING 要求匹配的进程树退出证据。

所有状态转换都保留 reservation；必须显式 `release_resource()` 才释放。没有 TTL、终态触发器或心跳过期自动释放。已执行 attempt 的身份保留用于审计；确证 never_spawned 的释放允许清空 launch intent 后重新 Preflight，但历史 reservation 事件仍保护 nonce 不被复用。进程处于未知状态时不得用此分支解锁。

## 4. 恢复血缘与投影边界

- 插入顺序为源 Run → COMMITTED 且 pinned 的 checkpoint → 新恢复 Run / Task；checkpoint 来源必须匹配 `parent_run_id`。旧 Run 不复活，没有修改血缘的接口，新 ID 只指向既有记录。
- 外部 checkpoint 允许 parent 为空，但 artifact 元数据必须明确 `source_kind=external` 与非空 `source_ref`。这只记录来源；实际导入、复制、checksum / bundle 校验和兼容性预检在 P1-10 / P1-13 完成。
- `register_artifact()` 是内部元数据登记，检查 Task / Run 归属及受控相对路径。保存规范化相对 POSIX 路径；Windows 下规范化大小写，阻止分隔符或大小写别名绕过同版本唯一约束。它不创建或验证 checkpoint 文件，不把测试元数据称为真实可恢复产物。
- `insert_metric(connection, MetricRecord)` 必须处于调用方写事务，校验 event 类型为 metric.batch 且属于同一 Run；不自行 commit。P1-05 importer 将事件、metric 投影和 JSONL 游标一起提交。本轮没有读取 JSONL 或实现 WS 补偿。
- `list_events()` 只提供内部按持久 ID 递增分页，limit 1–1000。没有新增 REST / WebSocket 接口。

## 5. 验收与测试记录

独立测试命令（不启动服务或训练）：

```powershell
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

2026-12-11 在现有 Windows 11 / Python 3.13.5 / `cellspace_wsy` 环境执行，最终 **104 tests，0 failures，0 errors，0 skipped**，测试框架记录用时 7.490 秒。

| 测试文件 | 数量 |
| --- | --- |
| [test_contracts.py](../workbench_tests/test_contracts.py) | 22 |
| [test_paths.py](../workbench_tests/test_paths.py) | 13 |
| [test_app.py](../workbench_tests/test_app.py) | 15；扩展无模型依赖隔离检查至显式建库和元数据任务创建，核验 SQL 包数据声明 |
| [test_task_state.py](../workbench_tests/test_task_state.py) | 7；含 81 组状态组合 |
| [test_db.py](../workbench_tests/test_db.py) | 19 |
| [test_persistence.py](../workbench_tests/test_persistence.py) | 28；包含 barrier 同时争抢 GPU 及 CPU 独立互斥 |

| 验收项 | 验证方式 |
| --- | --- |
| 精确七表与真实引用 | schema / Default / version / foreign_key_check；Run → artifact → 新 Run 顺序；删除受保护记录失败 |
| 创建幂等与原子性 | 同键同载荷、不同载荷、两连接竞争；后置事件失败注入，Run / Task / event 全部回滚 |
| 状态并发一致 | 81 组状态矩阵、错 state / version / nonce、同时 CAS 仅一方成功；Task / Run / event 一致 |
| 资源不重复占用 | 相同 GPU 和 CPU 槽位竞争；终态保留 reservation；错误身份或不完整退出证据不能释放 |
| 读写与迁移安全 | WAL 快照不阻塞独立 writer；部分 DDL 失败回滚；未知版本 / 结构拒绝；在线备份包含 WAL |
| 恢复 / metric 归属 | checkpoint 提交与 pin、父 Run 匹配；跨 Run metric 拒绝；路径别名不能重复登记 |
| 原边界回归 | P1-01 ASGI / session / 路径 / 无模型依赖回归；SQL 包数据声明；独立 runner 不加载 Pipeline / G0 |

测试仅使用临时数据库、元数据与虚构进程身份，不证明 Windows 进程实际退出或 checkpoint 可恢复。G0 生命周期探针沿用原报告，本轮不重新运行。没有运行含真实优化训练的原 Pipeline 测试。

`git diff --check` 通过。架构文件 SHA-256 与本轮起点一致；G0 `host_g0_5fe5cfe56c3749f9be22b7f8953e24fe/environment.json` 中记录的 8 个探针脚本 hash 全部匹配。未修改 `src/`、既有训练/推理/评估入口、旧 Pipeline 测试入口或 G0 脚本。

首次数据库测试发现测试连接未显式 close，已修正；自动审批随后拒绝清理该次遗留的 4 个系统 Temp 目录，仅返回 `blocked by policy`，这些目录保留。后续测试通过上下文管理正常关闭并清理。

## 6. 已知边界与下一项

本轮不宣称 G1 或完整 Phase 1 完成。下一项为 **P1-03：正式 Worker 与 Windows adapter**，须沿用 G0 已验证的发布启动契约，实现 OS 资源锁、Job、身份核验和 launch / ready / start 文件握手，并继续用 fake executor 验证。

需要后续解决：产物原子发布与 pin；结果/取消语义及 execution_outcome 写入；JSONL 导入和游标原子推进；真实资源锁与重启对账；可靠的数据库恢复流程；配置编辑/提交、Preflight 与任务 HTTP 接入。路径检查不提供抵御同用户恶意并发替换 junction 的完整句柄级沙箱，沿用 P1-01 的限制。
