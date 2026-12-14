# P1-05：事件导入、Metrics、Logs 与 WebSocket

日期：2026-12-11。依据：[架构 P1-05 / G1](WORKBENCH_ARCHITECTURE.md)、[P1-04 控制面](WORKBENCH_P1_04_IMPLEMENTATION.md)、[P1-03 Worker 协议](WORKBENCH_P1_03_IMPLEMENTATION.md)。

**本轮实现本地监控与事件补偿，使用独立 fake Worker 验证 G1 控制面闭环。** 未修改训练算法或循环，未安装依赖，未启动真实训练或 TCP 服务，未进入 P1-06。ASGI / WebSocket 测试在进程内运行；Windows 集成使用固定、隐藏、有时限的测试 Worker。

**状态：P1-05 已实现，fake Worker G1 控制面验收通过。完整 Workbench 套件 298 / 298 通过，0 failures / 0 errors / 0 skipped，用时 80.080 秒。** 该结论不包含真实训练接入或发布环境网络服务验收。

## 1. 实现与文件

| 文件 | 已实现责任 |
| --- | --- |
| [events.py](../workbench/events.py) | JSONL 有界增量读取、事件校验、Metrics / Run / 小型 Artifact 投影、事务游标与持久 gap |
| [metrics.py](../workbench/metrics.py)、[api/metrics.py](../workbench/api/metrics.py) | 按 Run / series / axis / 范围查询原始指标，明确分页语义 |
| [logs.py](../workbench/logs.py)、[api/logs.py](../workbench/api/logs.py) | 固定 stdout / stderr 文件、有界字节读取、UTF-8 边界和 generation / gap |
| [streams.py](../workbench/streams.py) | SQLite 快照、全局事件游标、历史与实时衔接、连接队列和短期单次 ticket |
| [api/events.py](../workbench/api/events.py) | 历史 REST、快照、ticket 签发和 WebSocket 订阅 |
| [supervisor.py](../workbench/supervisor.py)、[reconcile.py](../workbench/reconcile.py) | 将增量导入接入对账；分批排空最终事件；gap 后仍允许停止；最终绑定一致性检查 |
| [repository.py](../workbench/repository.py) | 保留已验证 Run 绑定的最终化选项；结果原始证据仍进入 finalization decision |
| [app.py](../workbench/app.py)、[security.py](../workbench/security.py)、[__main__.py](../workbench/__main__.py) | 显式启用监控路由、就绪门禁、严格本地 WS 握手和固定 Uvicorn WS 配置 |
| [setup.py](../setup.py) | Workbench 可选依赖声明包含固定版本 websockets；本轮没有执行安装 |
| [test_event_replay.py](../workbench_tests/test_event_replay.py)、[test_metrics_logs.py](../workbench_tests/test_metrics_logs.py) | 导入原子性、坏事件与文件边界、指标分页、日志与 HTTP |
| [test_event_stream.py](../workbench_tests/test_event_stream.py) | 事件查询、ticket、握手、watermark / replay / live、慢消费者与断线 |
| [test_event_integration.py](../workbench_tests/test_event_integration.py)、[telemetry_worker.py](../workbench_tests/fixtures/telemetry_worker.py) | 真实 Windows fake Worker 与 ASGI / SQLite / WS 组合验证 |
| [protocol_worker.py](../workbench_tests/fixtures/protocol_worker.py)、[run_workbench_tests.py](../tests/run_workbench_tests.py) | 旧 fake fixture 补齐 Run 目录 / run.bound 事件；独立套件纳入本轮测试 |

沿用既有七张业务表与 schema version，不引入 Redis、Celery、消息代理或新调度进程。导入身份和 gap 使用 tasks 既有游标列与 payload；Worker 仍只写文件，不连接 SQLite。

## 2. 启用与生命周期

默认 foundation 仍只做只读路径校验；只有 `enable_task_management=True` / `--enable-task-management` 才注册 Task 与监控路由。构造 Supervisor、Database、EventImporter、EventReader、MetricsService、LogsService 与 ticket store 不初始化数据库或创建运行目录。

lifespan 在线程中执行 Supervisor.start / close，仍先取得 singleton、初始化和对账，再进入 ready。关闭 API 只停止控制与调度，不取消 Worker。Metrics、Logs 与事件查询使用独立只读 SQLite 连接，并检查 Supervisor 是否 ready；读取不进入 actor 命令队列。WS 数据库轮询通过线程执行，不在 ASGI event loop 内做 SQLite I/O。

启用后的 health stage 为 `P1-05`，`websocket_events` 随 ready 状态变化。真实配置、训练 Preflight 和训练执行能力仍为 false：默认 submit 返回 `PREFLIGHT_UNAVAILABLE`，草稿不因此排队；fake preflight / launcher / executor 只能由测试代码注入，HTTP 和 CLI 不提供任意执行器选择。

CLI 保持 loopback、单 Uvicorn worker、无 reload、关闭代理头与 access log。启用监控时选择 `websockets-sansio`，WS 入站消息限制为 16 KiB；未启用时仍为 `ws="none"`。本机测试通过 `uvicorn.Config.load()` 核验了实际 WS 引擎可导入、选型正确且不创建 workspace。**本轮验证了应用与入口配置，没有启动该网络监听入口或绑定 socket。**

## 3. JSONL 导入与原子投影

Worker 在 `tasks/<task_id>/attempts/<attempt_nonce>/events.jsonl` 记录版本、Task / Run / nonce、source_seq、时间、类型和 payload。后端只接受当前 attempt，检查 launch、任务归属和文件身份，不将替换文件当作同一事件来源继续消费。

`EventImporter.import_task()` 每次最多处理 128 条事件、2 MiB JSONL 和 2,048 个指标点；单行最多 1 MiB。活 Worker 的未换行尾部保留到下一轮，最终退出后的半行则记录 gap。解析阶段拒绝错误 scope / version、重复 JSON key、非有限数、非法事件序号及不符合投影规格的内容。

导入顺序如下：

1. 读取已持久的 attempt / event_generation、ingest_byte_offset、last_source_seq 与文件身份，按完整行形成有界候选批次。
2. 在写事务外解析、检查目录与小型文件、计算需要的 SHA-256；已入库的相同事件重放不重新校验后来可能缺失的 Artifact 文件。
3. 进入短写事务，再核对 attempt / generation / cursor 未改变；读取当前 payload，保留文件读取期间其他事务新增的停止控制等内容。
4. 以 `producer_id = task_id + ":" + attempt_nonce` 和 source_seq 去重。已存在且内容相同的事件不重复投影；相同序号不同内容产生冲突 gap。
5. 同一事务提交 task_events、Metrics / Run / Artifact 投影、文件游标、source_seq 和 gap 元数据。事务中途失败整体回滚；提交后响应丢失可幂等重试。

无效中间行只允许其前面的有效部分提交，不跳过错误继续导入后续记录。gap 保存在 `tasks.payload_json.ingest_gap`，包含 code、offset、expected_source_seq；恢复为可完整读取的来源后，清除 gap 与推进游标同事务发生。没有公开编辑坏事件或重置游标的 API。

单次 `metric.batch` 最多 256 点、同批 series_key 唯一。series 的 name / split / axis / aggregation 在同一 Run 内固定；坐标为 SQLite signed int64 范围内的非负整数。`VALID` 必须是有限值，`UNAVAILABLE` / `NONFINITE` 必须保存为 null；不把缺失值补 0。observed_at 缺省取 Worker 事件时间，可信 run_id / event_id 由后端补入。

## 4. Run、Artifact 与最终收尾

`run.bound` 必须指向当前 attempt 内已经存在的目录，经过路径与 reparse 校验；配置 digest 若提供则必须一致。Run 的 pipeline_run_id / run_dir 一旦绑定不可替换，也不能占用另一 Run 的绑定。

小型 `artifact.committed` 验证当前 attempt 内的普通文件、大小、SHA-256 及读取前后的身份 / 修改时间；只登记校验一致的文件。artifact.unavailable 只能更新所属 Task / Run 的既有产物。登记为 COMMITTED 不等于 checkpoint bundle 已验证：**本轮不接受非空 bundle_manifest，不设置 pinned，不提供 Artifact 下载或恢复 Run 功能。**

为限制 actor 文件工作量，**单个待校验 Artifact 上限为 16 MiB，每批累计 hash 字节预算也为 16 MiB**。大于单文件上限的事件明确形成 gap；批次总预算用尽后留待下一批。该限制用于当前小型报告文件，不是大 Checkpoint 支持。大模型权重、Checkpoint bundle 和独立有界校验执行路径属于 P1-10 后续工作。

Supervisor 对生产路径使用增量导入，不再每轮从头扫描全部历史。根进程及完整 Job 退出仍是最终收尾的必要证据；result.json、日志末行或事件游标均不能代替进程退出证明。

- 已退出但仍有有效事件 backlog 时分批导入，暂不提交终态或释放 reservation；RUNNING 已进入 FINALIZING 的任务继续排空。
- 排空后，已导入 last_source_seq 必须等于 result.final_source_seq。完整 JSONL 的序号比结果声明多或少均持久记录 `final_sequence_mismatch`，最终 FAILED。
- 导入 gap / 未完成事件使任务 FAILED，保留底层 execution_outcome 与 finalization decision；例如 fake Worker 已确认 boundary 停止，但监控事件损坏，状态为 FAILED、execution_outcome 为 cancelled。
- 有 gap 的 QUEUED Worker 不再取得新的 start 授权；已运行任务仍发布停止控制并可执行经身份核验的 force 请求，不让监控失败阻断停止。
- result 声明的 Run 绑定必须与已验证投影一致。缺少 run.bound 或绑定冲突时为 `FINAL_RUN_BINDING_INVALID`；Supervisor 以 `bind_result=False` 最终化，不从 result 新增或覆盖数据库绑定。原始 result 留在 decision 中，可追溯冲突原因。
- 终态提交后，只有完整进程树退出证据才允许释放 reservation；最终化异常不能伪造释放或取消确认。

Repository 的可信内部调用仍保留默认 result 绑定能力，供既有调用契约使用；生产 Supervisor 已显式关闭该回填路径。真实 Pipeline 将来需在 Run 创建后发出符合目录策略的 run.bound，不能仅在最终 result 声明目录。

## 5. HTTP 查询契约

所有新增 HTTP 路由沿用 `X-Workbench-Session`、loopback peer、Host / Origin 校验与固定安全错误外壳。未 ready 返回 503；不存在的 Task / Run 返回 404；参数错误不回显原生异常或原始路径。

| 方法 / 路径 | 查询与返回 |
| --- | --- |
| GET `/api/v1/events/snapshot` | 可重复 task_id / run_id、after_event_id；返回 TaskDTO 快照、high_watermark、retention_floor、ingest_gaps |
| GET `/api/v1/events` | 同一筛选，limit 1–500；items、next_after_event_id、high_watermark、has_more、ingest_gaps |
| GET `/api/v1/tasks/{task_id}/events` | 单 Task 历史事件，after_event_id + limit |
| POST `/api/v1/ws/tickets` | HTTP 会话认证后签发一次性 ticket，201 返回 ticket / expires_in / protocol |
| GET `/api/v1/runs/{run_id}/metrics` | series_key、axis、from、to、after_id、max_points 1–2000；返回原始分页 |
| GET `/api/v1/tasks/{task_id}/logs` | stream=stdout 或 stderr、generation、offset、max_bytes 4–262144；返回文本与字节游标 |

### 5.1 事件 cursor

事件 event_id 来自已提交 SQLite task_events，是**全局递增游标**，不是 Worker source_seq，也不是某个筛选结果的局部序号。Task / Run 筛选按 OR 组合；某些全局 ID 不在当前筛选中是正常情况。每类筛选最多 100 个 ID，快照最多 500 个 Task，超出范围明确拒绝。

历史分页只处理当前快照 high_watermark 以内的记录；无更多匹配项时，next_after_event_id 可直接前进到该 watermark。客户端应使用返回游标，不用列表长度推导下页位置。cursor 超前或落在已不可用的历史前缀内，返回 409 `CURSOR_AHEAD` / `CURSOR_EXPIRED`；0 表示重新读取当前可用历史。

本轮未实现事件清理或 retention job。floor 检查和 sqlite_sequence watermark 处理支持识别未来可能发生的前缀清理，不代表已提供历史删除能力。

### 5.2 原始 Metrics 分页

Metrics 使用指标表自身的 `id` / after_id，**不能与 event_id 混用**。按插入 ID 稳定排序，保留迟到记录、重复坐标及真实 axis_value；区间筛选必须显式给出 axis，不把 epoch 和 optimizer_step 混为一种坐标。

返回 points、next_cursor、has_more、raw_count、sampled=false、ordering="id" 和 watermark。raw_count 是当前读取快照内符合筛选的全部点数，包含前页；每次响应仍是有界分页，sampled=false 不表示已经返回整条曲线。没有降采样、插值、重新计算或图表功能。

### 5.3 Logs 字节游标

日志 API 只能读当前 Task attempt 的固定 stdout.log / stderr.log，不接受任意文件路径，不把日志内容存 SQLite。尚未启动或文件尚不存在时返回 available=false 的空结果，不为读取创建目录或文件。

generation 结合 Task、attempt nonce、stream 和已打开文件句柄的身份生成；追加不会改变它。offset / next_offset / end_offset 都是字节位置，非 Unicode 字符数。非零 offset 必须带 generation。

UTF-8 完整字符跨 chunk 时不丢失或重复；未完整的尾部保留在原字节位置，pending_utf8=true。活日志等待追加，终态日志的损坏尾部可按替换字符读取；replacement_characters 明示解码替换数量，合法文本中的 U+FFFD 不算错误。pending_utf8 时可能 has_more=true 但游标不前进，客户端须等待追加，避免忙轮询。

旧 generation、offset 越过 EOF、offset 落在 continuation byte、文件轮换或可观察截断都返回显式 gap、当前 generation / end_offset 和 restart_offset=0，且不混入重置后的文本。客户端必须处理 gap；同 inode 截短时 generation 可以不变，不能只比较 token。

**限制：同一 inode 在两次请求之间截断后重新增长到旧 offset 之外，单靠当前文件身份不能可靠识别。** 当前契约要求活日志只追加，不支持原地改写。路径每次检查并拒绝 junction / reparse，但这些文件协议不是对同用户恶意并发文件替换的完整沙箱。

## 6. WebSocket 认证、补偿与背压

浏览器先通过受会话认证的 HTTP POST 取得 ticket，再连接 `/api/v1/ws/events`，提交恰好两个 subprotocol：`cell-insight.v1` 与 `ticket.<ticket>`。服务器只协商返回 `cell-insight.v1`，不回传 ticket。

ticket 默认有效 30 秒、容量 256、只可消费一次，存于 API 进程内存；重启后需重新签发。WS 必须是 loopback peer、合法 Host、明确允许的 Origin，拒绝重复相关头、未知协议、Cookie、URL query 以及 WS 上的长期 session header。非浏览器仅附自定义 session header 不能绕过 ticket 握手。

连接建立后 5 秒内提交一条不超过 16 KiB 的显式订阅，例如：

```json
{"op":"subscribe","task_ids":["00000000-0000-4000-8000-000000000002"],"after_event_id":0}
```

该 UUID 仅示例；实际必须是存在的 Task。每条连接只接受一次订阅，重新筛选应重新连接。传输顺序为：

1. 同一 SQLite 读取快照产生 Task 状态及 high_watermark=W。
2. 发送 snapshot；已有持久 gap 另发 ephemeral `stream.gap`。
3. 重放 `(after_event_id, W]` 中符合筛选的持久事件，随后发送 `replay_complete`，携带 W。
4. 快照后的新提交从 W 之后进入每连接队列，重放完成后发送；gap 新出现、变化或清除也会通知，清除 payload 为 `{ "cleared": true }`。

没有依赖易丢失的内存事件总线；重连依据客户端最后确认的持久游标从 SQLite 补偿。ephemeral 通知的 event_id=null，不能推进持久 cursor。客户端可持久保存已收到的 event_id，收到 replay_complete 时更新为其 watermark。

默认每连接队列容量 256、数据库页大小 100、轮询间隔 0.1 秒、单次发送上限 2 秒。队列满或发送超时会尝试通知 `resync_required` 并关闭连接，客户端用最后已收到的持久游标重新订阅；不声称丢弃事件后仍保持连续。断线、actor 不可用和重复订阅会结束连接并清理后台任务，慢浏览器不回压 Worker 的文件写入。

`resource.sample` / `log.available` 仅有可选 ephemeral provider 扩展点及合并策略，**本轮应用未接入实际资源采样器或日志变更通知源**。不产生虚构 GPU / CPU 样本。当前日志客户端应通过 REST generation / offset 轮询。

## 7. 测试覆盖与最终记录

独立入口如下；fake Worker 不运行 Pipeline，也不打开 TCP 监听：

```powershell
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

2026-12-11，在现有 Windows / Python 3.13.5 / `cellspace_wsy` 环境完成最终回归：**298 tests，0 failures，0 errors，0 skipped，用时 80.080 秒**。独立 runner 包含 18 个测试模块：P1-04 的 14 个模块加本轮 4 个模块。旧集合新增 1 项 WS 引擎加载测试后为 226 项，本轮新增模块合计 72 项。

| 测试集合 | 已有测试内容 | 最终结果 |
| --- | --- | --- |
| P1-01 至 P1-04 回归 | 协议、数据库、路径、Worker、Task API、生命周期及原生退出证据；更新 stage / WS 入口断言，新增无 socket 的引擎加载测试 | 226 / 226 PASS |
| test_event_replay.py | 坏行/半行、事务前后失败、同序号冲突、重复投影、并发控制 payload、final_seq、绑定和有界 Artifact | 29 / 29 PASS |
| test_metrics_logs.py | 原始分页、坐标/null/status、跨 Run 隔离、中文/emoji、半 UTF-8、轮换/截断与真实 Windows junction | 16 / 16 PASS |
| test_event_stream.py | REST 全局 cursor、ticket、严格握手、watermark 衔接、慢消费者、断线、live gap 和 ephemeral | 23 / 23 PASS |
| test_event_integration.py | 4 项；其中一项含 4 个结果证据异常模式的 subtest，另有确定性 backlog 收尾检查 | 4 / 4 PASS |

G1 组合测试已实现以下可核对流程：

- fake Worker 按 3 个 wave 生成 18 个指标点，optimizer_step 为 4 至 36，每步两条系列，包含一个 UNAVAILABLE/null；输出中文日志、一个小型报告 Artifact 和 280 条最终进度事件。
- 关闭首个 API / Supervisor 后，核验同一 Worker 仍存活并在离线期间写第二个 wave；重启重新关联原 attempt，导入离线内容，通过 WS 从旧游标补偿，再接收实时尾部。最终核对没有重复 Worker、事件 ID 有序唯一、指标与预期一致、final_source_seq / 文件字节游标一致、reservation 释放。
- 注入中间损坏事件后，确认 gap 和 blocked 健康状态；继续发 boundary 停止，核对已确认取消仍可完成控制收尾，并以 FAILED / cancelled 保留监控失败和底层停止结果。
- `final_ahead` / `final_behind` 验证结果游标不匹配落持久 gap；`wrong_binding` / `missing_binding` 验证结果不能覆盖或补造已验证 Run 绑定。异常任务最终 FAILED、释放 reservation，actor 继续运行。
- 将导入限制为每批 8 条，确定性观察进入 FINALIZING 时仍有 reservation、已导入序号小于最终序号；继续排空后才 COMPLETED，最终 source_seq 和字节游标覆盖全部文件。

fixture 仅通过固定测试 launcher 注入，拒绝其他模式。G1 WebSocket 组合测试接收有 12 秒 deadline，避免仅限制消息数量却永久等待。该 deadline helper 使用当前固定 Starlette TestClient 的内部接收通道，升级测试依赖时需要复核。

`git diff --check` 与 `git diff --exit-code -- src` 通过；收尾时只读 CIM 核查本仓库 fixture Python 遗留进程数为 0。架构文档 SHA-256 仍为 `5B0607D449B89D51C3F94042826DED32B2D169B38041BDA50939A066C93B1CCD`，G0 环境记录对应的 8 个探针脚本 hash 全部保持不变。上述脚本完整性检查不等于重新运行可见终端 G0 矩阵。

## 8. 已知限制与后续任务

- **历史迁移：**P1-04 已终态且已释放 reservation 的旧任务不会自动进入本轮对账扫描；其 JSONL 不会自动补录 Metrics / Worker 事件。尚未实现历史 backfill 或迁移工具，旧任务监控为空不能解释为“训练没有输出”。
- **真实训练：**未实现共享配置 Schema、Dataset / Model 选择、Preflight、训练 hooks、Checkpoint 恢复或 UI。下一项按架构为 P1-06；本轮 fake G1 不能代替真实 Pipeline 验收。
- **Artifact：**仅验证小型单文件索引；大 Checkpoint、bundle、pin、下载、完整结果浏览与恢复 Run 属于后续。16 MiB 单文件与批次预算不构成磁盘 I/O 的硬实时保证。
- **数据保留：**未实现日志/事件轮转、retention、历史清理、归档或数据库容量管理；事件文件须保持当前 attempt 的追加协议。
- **运行环境：**G1 使用现有 Windows 环境的隐藏进程和进程内 ASGI，未验证实际浏览器经 Uvicorn 的网络 WS 握手、代理或正式安装包启动。没有进行长期压力、断电、OS 重启或磁盘故障验收。
- **Windows G0：**已验证范围仍以[生命周期验证报告](WORKBENCH_WINDOWS_LIFECYCLE_VALIDATION.md)为准，即经典 PowerShell 5.1 与已选 one-shot launcher 路径；本轮没有扩大为 Windows Terminal 全配置、服务管理器、任务计划程序或最终发布包装的认证，也没有重跑完整可见窗口矩阵。
- **进程控制：**沿用精确 PID / 创建身份、Job 与资源 mutex 证据；歧义仍阻塞资源，尚无人工解除界面。事件补偿不改变停止、恢复 Run 与真正进程内暂停的区别，没有提供暂停接口。
- **资源与日志通知：**实际 Resource Monitor、resource.sample 与 log.available provider 尚未接入；扩展点存在不代表产品已经提供实时资源监控。

本报告记录 P1-05 当前实现与验收证据，不回写或替换 P1-01 至 P1-04 的历史报告，也不改变架构文档中的后续阶段范围。

官方 API 参考已核查：[Starlette WebSockets](https://starlette.dev/websockets/) 提供 accept / subprotocol、收发和关闭契约；[FastAPI WebSockets](https://fastapi.tiangolo.com/advanced/websockets/) 说明路由、消息处理与断线处理。这些资料是接口设计依据，不是本机网络监听、浏览器握手或发布启动方式的验收证据。
