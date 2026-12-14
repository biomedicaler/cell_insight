# P1-04：Task Supervisor 与重启对账

日期：2026-12-11。依据：[架构 P1-04 / §5](WORKBENCH_ARCHITECTURE.md)、[P1-02 持久化](WORKBENCH_P1_02_IMPLEMENTATION.md)、[P1-03 Worker](WORKBENCH_P1_03_IMPLEMENTATION.md)。

**本轮实现控制面调度、任务 API 与进程恢复，仍只用 fake Worker 验证执行。** 未修改训练代码、安装依赖、运行训练或启动 TCP 服务。没有进入 P1-05；JSONL 只做最终完整性检查，不导入 SQLite Metrics、不提供 WS。

**状态：P1-04 已实现；完整 Workbench 套件 225 / 225 通过，0 failures / 0 errors / 0 skipped。**

## 1. 实现与文件

| 文件 | 责任 |
| --- | --- |
| [supervisor.py](../workbench/supervisor.py) | 单线程 actor、单实例锁、稳定队列、spawn / start、控制投递、恢复与收尾 |
| [reconcile.py](../workbench/reconcile.py) | 只读证据检查；区分 unlaunched / live / exited / blocked，给出终态建议和资源释放证据 |
| [tasks.py](../workbench/tasks.py)、[api/tasks.py](../workbench/api/tasks.py) | TaskService、严格请求类型、最小 REST 路由与安全错误映射 |
| [repository.py](../workbench/repository.py) | 扩展 Preflight、spawn / start intent、停止历史、身份、健康及最终化原子事务 |
| [processes/locks.py](../workbench/processes/locks.py) | 按规范 workspace 标识的 Supervisor singleton mutex |
| [processes/windows.py](../workbench/processes/windows.py) | 仅根进程已退出后，短暂查询精确命名 Job 的完整退出情况 |
| [processes/identity.py](../workbench/processes/identity.py) | 从原始 Popen 句柄捕获 PID / FILETIME；快速退出仍保留原始创建证据 |
| [app.py](../workbench/app.py)、[__main__.py](../workbench/__main__.py) | 显式启用 Task 管理；ASGI 生命周期连接 actor；动态就绪状态 |
| [paths.py](../workbench/paths.py) | 修复 Windows 解析 SQLite sidecar 时出现的 extended local-drive 拼写，不放宽原始路径准入 |
| 五个新增测试文件 | test_task_repository、test_reconcile、test_tasks_api、test_task_app、test_supervisor |

七张业务表与 schema version 保持不变，新增控制元数据使用既有 tasks 字段及 payload。`src/`、既有训练/推理/评估入口、旧 Pipeline 测试入口和 G0 八个探针脚本不变。未新增 Redis / Celery / 分布式组件。

## 2. 应用启用与产品边界

`AppSettings.enable_task_management` 默认 false，原 foundation 启动继续只读校验 workspace。显式启用后，lifespan 在线程中执行 Supervisor.start / close，初始化 SQLite，取得 singleton 并先对账，再允许调度与请求。

以后手动启用的命令如下；**本轮未执行该监听命令**：

```powershell
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m workbench `
  --workspace 'C:\Users\CellS\AppData\Local\CellInsightWorkbench' `
  --enable-task-management
```

启用时 health 的 stage 为 P1-04，actor 不在 ready / 已退出时返回 503。能力字段区分 database / task_management / worker_protocol 与尚未接入的 training_execution / training_preflight / websocket_events。默认未启用时仍返回 P1-01 基础能力，不隐式建库。

**真实训练 Preflight 尚待 P1-08。** 默认 POST submit 返回 503 `PREFLIGHT_UNAVAILABLE`，草稿保持 CREATED，不接受客户端提供“passed”来绕过校验。fake preflight / executor / launcher / 故障注入仅是 Python 内部测试依赖，CLI 和 HTTP 不开放这些参数。P1-03 的产品执行器仍为 `EXECUTOR_UNAVAILABLE`。

## 3. 调度与事务顺序

Supervisor 专用线程同时拥有 Windows singleton mutex 和所有调度决策。HTTP 使用有界命令队列（256），同步路由在 FastAPI 线程池等待 actor，不阻塞 ASGI event loop；SQLite 事务内不等待进程或文件操作。命令等待超时并不保证操作未提交，客户端应复用幂等请求身份并查询状态。

singleton 按规范化 workspace 路径生成，当前 Windows 会话内同 workspace 只有一个 actor。锁的获得/释放在同一线程；第二实例在初始化/调度前拒绝。Worker 另持资源 mutex，不依赖 Supervisor 线程或 Web 服务。

稳定队列按 priority DESC、queued_at/created_at、Task ID 排序。每轮先取有序 ID 快照，避免更新状态造成 OFFSET 跳项，也避免一页被占用的 GPU 请求遮挡之后的 CPU 请求。reservation 的 CPU / GPU 键仍由不可变请求推导并受唯一索引保护。

启动顺序：

1. CREATED 提交进入 PREFLIGHT；内部校验器的报告与 QUEUED / FAILED 状态、Run 投影及事件原子提交。校验器缺失不修改草稿。
2. 派发前重新验证 fingerprint。输入变化返回 PREFLIGHT，需重新 submit；已预留但尚未 spawn 时先明确释放未使用的 reservation。ready 后、start 前仍需 fingerprint 一致，否则不授权执行。
3. `reserve()` 在同一事务保存 nonce、reservation、launch digest 和完整 `payload.prepared_launch`。随后准备不可变 submission / launch 文件。
4. **`begin_spawn()` 先提交 `payload.spawn_intent`，然后才 Popen。** 当前固定 launcher 明确 CreateProcess 失败时可记录 never_spawned；重启后只有 intent 无身份属于歧义，不能据此重 spawn。
5. 从原始 Popen 句柄取得创建身份并持久登记；Worker ready 后再核验 identity、nonce、digest、资源与路径，升级为 ready 身份。快速退出不能退化成裸 PID 记录。
6. `authorize_start()` 将 RUNNING、Run 投影、稳定 start_control 和事件一起提交；提交后才投递控制文件。恢复只补发同一授权，不生成第二次执行。

health 仅在健康/阶段/原因变化时增加 version 并写事件，不把每个心跳序号变成数据库状态写入。心跳旧而 OS 身份匹配时显示 unresponsive，保持占用；未知身份显示 blocked。

## 4. 重启与退出证据

| 恢复窗口 / 观察 | 已实现行为 |
| --- | --- |
| reserve 提交后，尚无 spawn_intent | 先核验没有矛盾的 Worker 证据、重查 fingerprint；可沿原 nonce 准备并启动 |
| spawn_intent 已提交，无 PID / worker.claim / ready identity | blocked，保持 reservation，不猜测从未启动、不再次 Popen |
| spawn 后、PID 入库前 | 通过匹配持久 launch 的 Worker claim / identity 接回精确身份；不重新启动 |
| 已持久 RUNNING、start 文件尚未发布 | 重放同一个 start_control；Worker execution.claim 防重复执行 |
| API / Supervisor 正常关闭或中断 | 不取消 Worker、不等待训练完成；新实例从文件和 OS 重新关联 |
| 身份未知、访问失败、文件矛盾或 Job 退出不明 | blocked，保留 reservation；不误杀或释放 GPU |
| PID 已被另一进程占用 | 不控制新进程；继续核验旧 attempt 的精确 Job 退出情况 |
| 根进程已退出但有残留 Job 成员 | 不释放资源、不认定最终完成 |
| FINALIZING 提交后中断 | 重做结果校验与终态事务；原 backend 观测到的 exit_code 已在 begin_finalizing 持久化 |
| 终态提交后、释放前中断 | 只补做有证据的资源释放，不复活任务或重复执行 |

Job 查询只在根进程精确身份已 EXITED / MISMATCH 后进行，按 Task + nonce 打开命名 Job 并立即关闭查询句柄。Job 不存在或无成员才可构成完整退出证据；access denied / 未知不是退出。API 不长期持有活 Worker Job 句柄，以免改变 kill-on-close 行为。[Microsoft Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects)

最终结果必须匹配 Task / Run / nonce，并核对完整 JSONL 从 1 到 final_source_seq 的每行、范围和结尾换行；缺行、半行、重复序号、错误 scope 或超出结果游标都不能 COMPLETED。这里只检查文件，不导入/推进 P1-05 的 SQLite Worker 游标。

无结果时：原 backend 有原始 Popen 退出码则 FAILED；重启后已授权执行、无可信退出码则 INTERRUPTED。QUEUED 未授权执行时消失属于启动失败 FAILED。成功/取消结果与已知非零退出码矛盾时 FAILED，保留底层 execution_outcome 和最终化错误。

持久终态、Run 绑定/summary、execution_outcome、exit_code、错误与事件同事务提交；资源释放始终是独立显式步骤。损坏 ack 可以阻止取消成功，但不能阻止已经确证完整树退出的任务收口为 FAILED。`run.json=completed` 或只有 result 文件，均不足以判断完成。

## 5. 取消与停止

- CREATED / PREFLIGHT / 无 attempt 的 QUEUED 取消不启动 Worker。
- 已预留但确证未 spawn 的 QUEUED 收到取消或停止，直接 CANCELLED 后释放 reservation。
- ready / RUNNING 的 boundary 请求先持久完整 ControlFile，再投递；同 request_id 同内容重发幂等，不同内容冲突。记录 seen 和 applied 的独立时间，不在请求刚收到时就标终态。
- boundary 可升级 force，保留旧请求与 ack 历史。旧 boundary 的 applied / cancelled result 晚到时仍可核验，不能因当前 mode=force 丢失原证据。
- force 先核验可信登记与当前进程身份，再终止根进程；只有实际成功终止后才记录 force_termination receipt。不伪造 Worker 的安全边界 ack，仍需等完整 Job 退出。只有请求、没有执行 receipt，不能推导强停成功。
- 对刚发布 result、尚未自然退出的 Worker 留 2 秒收尾窗口，避免立即强停制造结果/退出码矛盾；超出窗口仍需按明确 force 请求和核验身份控制。

start 授权不等于执行器已进入。保存停止是否需要 checkpoint，按执行 claim 和实际 applied ack 核验，不从 RUNNING 或 start_control 单独推断。真实 Pipeline 保存边界、Checkpoint 可恢复性与产物核验仍待 P1-10 至 P1-13；本轮只验证 fake 协议语义。

## 6. REST API

所有 Task 路由仅在显式启用时注册，沿用 loopback peer、Host / Origin 和 `X-Workbench-Session` 边界。没有 pause 接口、任意脚本/可执行路径或“Preflight 通过”请求字段。

| 方法 / 路径 | 请求 / 返回 |
| --- | --- |
| POST `/api/v1/tasks` | TrainSubmission + 唯一 `Idempotency-Key`；创建返回 201 `{task,run,replayed}`，相同请求重放 200 |
| GET `/api/v1/tasks` | 可重复 state、limit 1–500、offset；返回分页 items |
| GET `/api/v1/tasks/{id}` | TaskDTO，含 version、状态、健康及停止时间 |
| POST `/api/v1/tasks/{id}/submit` | expected_version；已接内部 Preflight 才排队，默认明确 503 |
| POST `/api/v1/tasks/{id}/cancel` | expected_version + request_id；202 表示已接受当前取消路径，不代表活进程立即退出 |
| POST `/api/v1/tasks/{id}/stop` | expected_version + request_id + mode + save_checkpoint；force 不得承诺保存 |

错误使用固定安全消息：404 TASK_NOT_FOUND、409 版本/幂等/状态冲突、503 Supervisor/Preflight 不可用；不向 HTTP 回显原生异常、输入内容或路径。asset_prepare 已使用相同内部 actor / 状态机制，但没有在本轮开放通用资产执行端点。

## 7. 测试与修复记录

独立验证入口（包括隐藏 fake Worker，不监听 TCP、不训练）：

```powershell
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

2026-12-11，在现有 Windows 11 / Python 3.13.5 / `cellspace_wsy` 环境完成最终回归：**225 tests，0 failures，0 errors，0 skipped，用时 49.517 秒**。

| 测试集合 | 数量与结果 |
| --- | --- |
| P1-01 至 P1-03 九文件回归，含新增两项路径检查 | 153 / 153 PASS |
| [test_task_repository.py](../workbench_tests/test_task_repository.py) | 15 / 15 PASS |
| [test_reconcile.py](../workbench_tests/test_reconcile.py) | 25 / 25 PASS |
| [test_tasks_api.py](../workbench_tests/test_tasks_api.py) | 11 / 11 PASS |
| [test_task_app.py](../workbench_tests/test_task_app.py) | 7 / 7 PASS |
| [test_supervisor.py](../workbench_tests/test_supervisor.py) | 14 / 14 PASS，包含真实 actor / fake Worker 与确定性退出竞态 |

`git diff --check` 通过。架构文档 SHA-256 保持 `5B0607D449B89D51C3F94042826DED32B2D169B38041BDA50939A066C93B1CCD`；G0 `host_g0_5fe5cfe56c3749f9be22b7f8953e24fe/environment.json` 所列 8 个脚本 hash 全部匹配。所有本轮测试创建并登记的进程均在测试收尾核验退出，临时目录正常清理。

新增覆盖：Repository 原子意图/停止历史/最终化回滚，25 项只读对账与原生身份/Job 边界，Task API 会话/请求拒绝，应用生命周期，以及真实 actor + fake Worker 的完整状态链。Supervisor 集成包含 after_reserve / after_spawn / after_running / after_finalizing 四个中断恢复点、模糊 before_spawn 保留占用、单实例、队列顺序、停止、API 关闭后接回和无结果退出；同 nonce 只 spawn / 执行一次。

真实 ASGI 组合测试使用默认 Supervisor、临时 SQLite 与 native singleton：创建草稿成功、submit 明确 503、状态保持 CREATED、health 反映 P1-04，退出时关闭 actor。应用测试使用 TestClient，不打开 TCP 监听；fake 执行器通过固定测试 launcher 注入，不通过 HTTP 选择。

集成暴露并修复了 Windows 路径问题：SQLite `-wal/-shm` 并发创建/删除时，`Path.resolve()` 可能返回 OS 生成的 `\\?\C:\...`，甚至正在删除文件的 `C:\$Extend\$Deleted\...` 名称。读解析只规范化 OS 生成的本地 drive 前缀；写路径则在规范 root、合法相对组件以及全部祖先/叶节点 reparse 拒绝检查后，直接使用预期路径，不再对正在替换/删除的叶节点做冗余最终句柄解析。原始设备路径、UNC、外部 junction 仍拒绝，两个回归测试覆盖这些边界，没有吞掉 PathPolicyError 或放行 NTFS 删除目录。

完整回归还暴露退出采样竞态：最初 `Popen.poll()` 为 None，后续 OS / Job 检查时进程已经退出。Supervisor 现在在拥有原始句柄时重新采样并重新判断，不把本实例可取得的退出码当作“重启后未知”。确定性测试在两次观察之间结束自建 Worker，验证初步 INTERRUPTED 建议最终改为带退出码 91 的 FAILED。

## 8. 尚未完成的能力

- 下一项是 **P1-05：事件、Metrics、Logs 与 WebSocket**；本轮不代表 G1 完成。
- 真实训练配置、Static/Environment Preflight、模型/Dataset 选择、Checkpoint bundle 核验与训练执行器尚未接入，成功 fake result 不代表真实训练/产物验收。
- 启动歧义会阻塞资源，而非自动猜测恢复；还没有面向用户的人工审计/解除界面。无 reservation 的 PREFLIGHT 中断后保留原状态，调用 submit 重新校验，不在启动时假定已通过。
- 最终事件完整性检查按文件流读取，内存按行有界，但超长历史会占用 actor 时间；P1-05 的增量导入/游标与最终化分段是后续工作。
- 本轮故障窗口使用停止控制 actor 模拟 backend 中断、保留真实 Worker 继续运行；不是断电、OS 重启或磁盘损坏验收。命名锁范围仍限当前 Windows 会话，Job / mutex / 数据库 reservation 不构成跨系统原子提交。
- G0 八个探针保持不变，完整可见终端矩阵本轮未重跑；正式发布包装、真实 DataLoader / CUDA 和长时间运行仍需 P1-16 / P1-17 验证。
