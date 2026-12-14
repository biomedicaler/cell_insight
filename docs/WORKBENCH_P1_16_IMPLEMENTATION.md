# P1-16：故障注入、真实进程、回归与负载验收

日期：2026-12-14（Asia/Shanghai）。依据 [Phase 1 计划 §11.8](WORKBENCH_ARCHITECTURE.md#118-p1-16-至-p1-17验收与交付)。

**P1-16 初次执行状态（历史记录）：当时本地验证及缺陷修复已完成；实际 Cellpose 数据、权重未提供，G5 为 BLOCKED，真实 GPU 组合为 NOT RUN。**

**后续更新（同日）：**用户已补齐数据和权重；Cellpose SAM ViT-L、BF16 + LoRA、batch size 1 的实际 GPU 训练 / API 重启 / 停止 / pin / full 与 weights-only 恢复通过。见 [G5 GPU 补验报告](WORKBENCH_G5_CELLPOSE_VALIDATION.md)。下文保留初次执行的证据边界；不得把 CPU / fake 结果改称 GPU 结果。

初次执行时，用户明确后续实际验收以 Cellpose Pipeline 为准，数据尚未存储在本机，权重待补充。CPU 合成数据、fake Worker、替代小网络均不作为实际 Cellpose backbone / GPU / AMP / LoRA 兼容性证据。

## 1. 范围与环境

- Windows 11 `10.0.26100`；Intel Core i7-14700F，20 核 / 28 逻辑处理器；RAM 16,920,178,688 bytes。
- 本机可见 RTX 4060 Ti，8,188 MiB，驱动 610.88；仅查询硬件信息，未执行真实 GPU 训练。
- `cellspace_wsy`：Python 3.13.5、PyTorch 2.7.1+cu128、FastAPI 0.118.2、Uvicorn 0.37.0、psutil 5.9.0；Node 24.24.0、Playwright 1.66.0。
- HEAD：`2f8bfe0da3a33822cdc14b82b9cf0083b6ebe1b9`，工作目录包含前序阶段未提交改动，不能把 HEAD 当作本轮完整实现的提交号。
- 证据保存于被忽略的 `frontend/.local/p116-*`。包含测试日志、环境、PID / Windows FILETIME、nonce、源事件与 Task / Run / 清理结果，不提交大日志、权重、会话密钥或 WS ticket。
- 未改 `src/` 训练算法、训练循环或训练 CLI；未安装依赖。`setup.py` 仅在既有 `workbench-test` extra 声明测试所需的 `psutil>=5.9`，运行时 extra 不变。

## 2. 新增验证与本轮修复

| 文件 | 内容 |
|---|---|
| `workbench_tests/fixtures/acceptance_server.py` | 真实 TCP / Uvicorn / FastAPI lifespan；固定 fake 执行器注入；事务后 `os._exit(73)`；内存证据；不增加产品 API |
| `workbench_tests/fixtures/acceptance_worker.py` | 有界日志与指标负载、独占执行标记、结果先于退出、慢客户端用突发事件；不导入模型 / CUDA |
| `workbench_tests/test_fault_injection.py` | 实际 API 正常 / 强制退出、四个持久启动边界、stop 入库未落控制文件、结果文件不等于进程退出、真实慢 WS、checkpoint 提交中被杀 |
| `workbench_tests/fixtures/checkpoint_crash.py` | 实际 CPU 序列化进程在权重写完、manifest 未提交时被精确终止；不是训练任务 |
| `workbench_tests/test_training_workspace.py` | 正式 CPU classic UNet Worker、真实 persistent DataLoader spawn、force stop 后 Job 退出与 reservation 释放 |
| `workbench_tests/benchmark_observer.py` | Cellpose 训练循环 + 合成数据 / 小 Conv2d，observer / JSONL sink 开关的交替独立进程吞吐及 RSS 对照 |
| `frontend/e2e/training-workspace.spec.ts` | 显式选择时长的真实浏览器监控；HTTP / DOM 延迟、GC 后 heap、曲线 / 日志 / 事件保留上限、持续产出检查 |
| `workbench_tests/cleanup_acceptance.py` | API 退出后独占接管测试工作区做结果对账；禁止启动新 Worker，不以 PID 单独杀进程 |
| `workbench/worker_io.py` | 对已校验协议路径使用内部 Win32 长路径拼写；返回 / 持久化路径仍为普通路径；复用不可变 JSON 字段规格的 validator |
| `workbench/supervisor.py`、`workbench/tasks.py` | Task 只读查询走受 readiness gate 保护的独立 SQLite WAL 读快照；变更仍进入单一 actor |
| `workbench_tests/test_worker_io.py`、`test_supervisor.py` | 长 control / ack 往返及不可覆盖发布；对账阻塞时读可用、写等待、关闭后拒绝读取 |
| `workbench_tests/test_training_adapter.py` | 终态等待同时检查 reservation 已释放，不假设终态与资源释放是同一事务 |
| `frontend/e2e/configuration.spec.ts`、`workspace.spec.ts` | 对已有完成 / 停止 / 恢复用例采用相同的终态加资源释放等待条件；不减少断言 |
| `tests/test_execution_hooks.py` | W&B 初始化抛错后仍完成本地 Cellpose 合成训练与 metrics；不访问外部服务 |
| `tests/run_workbench_tests.py`、`tests/README.md` | 纳入新增集成测试；记录真实运行结果与 opt-in 负载命令 |

### 2.1 Windows 长路径缺陷

第一轮深目录真实 API 测试失败：control 路径达到 265 字符，临时写入 / hard-link 发布无法完成，任务出现 `RECONCILE_ERROR`，Worker 最终 `START_TIMEOUT`。错误证据保留于 `p116-evidence/process-faults.log` 及相应 `p116-fault-*` 目录。缩短夹具目录能验证生命周期，但不构成缺陷修复。

最终修复覆盖协议原子写入、不可覆盖 hard-link、JSON 读取、control 扫描及 JSONL 打开。只对经过 `WorkspacePaths` 检查的内部 IO 转换拼写；没有放宽 UNC、device、junction、目录逃逸或 nonce 身份规则，没有修改 Windows 注册表。

新增深目录单元测试及真实 stop 重启测试保留超过 MAX_PATH 的 control / ack 文件，确认幂等重读、不覆盖既有内容以及停止确认正常。**不是对所有第三方库任意长路径的承诺。**

### 2.2 状态读取排队缺陷

首轮长时诊断在约 10 分钟时停止：HTTP 列表 / 状态 p95 约 828 ms，超过 300 ms；同一库直接只读查询 p95 约 21 ms。`TaskService` 原先把读取也排入 Supervisor，每次读请求等待文件 / 进程对账，页面持续刷新加重等待。

修复把 `get_task`、`list_tasks`、`preflight_report` 改为独立只读连接；读取前后检查 Supervisor 就绪状态。所有写请求仍使用 actor、CAS 与幂等键。并发回归实际阻塞对账，证明读取能返回，取消写请求仍等待；关闭后读取仍被拒绝。

修复后 60 秒真实浏览器检查：HTTP p95 **81.72 ms**，源事件到 DOM p95 **607 ms**。短测不是一小时通过证据。首轮诊断未达到一小时、未标 PASS；其 Worker 已完成并经 Supervisor 接管释放 reservation，证据为 `p116-soak-1797221395636-5359a8/diagnostic-cleanup.json`。

只读查询也暴露了旧测试的等待竞态：`finalize` 与 `release_resource` 本来是分别提交的事务，读取现在能观察到“已终态、reservation 仍待释放”的短暂快照。首次最终回归出现 7 个断言失败及 4 个后续清理连带错误（`workbench-final.log`），断言均过早要求资源为 `None`。修正测试为同时等待终态和资源释放；没有删除资源释放断言，也没有用延长固定 sleep 掩盖问题。产品仍只有核验 Worker / Job 退出后才能释放资源。

### 2.3 每事件重复编译 JSON Schema

observer 初测中，极小 CPU 网络的 300 epochs 中位耗时从关闭 sink 的 0.827 s 增至开启 sink 的 3.655 s。独立 cProfile 诊断发现 2554 次 `TypeAdapter(JSONObject)` 构造累计约 5.16 s；剖析耗时本身不能作为吞吐数据。

修复将不可变递归 JSON 规格的 validator 在模块中编译一次，供规范序列化、协议读取和 submission 校验复用。有限数、嵌套深度、字段类型与规范字节规则不变。修复后 70 项协议 / 事件重放回归通过，并重新测量 observer 开销，见 §5；没有声称零开销。

一小时用例启动时已包含长路径与只读查询修复，随后才加入 validator 复用。运行中的 API / Worker 没有热重载，长时证据对应原先较贵的序列化实现；后者另有协议回归、完整 CPU 回归和短时性能对照。报告不把修改后的源码冒充为运行中进程已经加载的版本。

## 3. 故障矩阵与证据边界

| 场景 | 可执行证据 | 当前结论 / 边界 |
|---|---|---|
| 幂等 submit、同 GPU 单 reservation、CPU / GPU 分槽 | `test_task_repository.py`、`test_persistence.py`、`test_worker_protocol.py` | PASS；真实 OS 锁用测试 resource UUID，不代表执行 CUDA |
| reserve / spawn / RUNNING / FINALIZING 持久边界崩溃 | `ProcessFaultTests.test_process_crashes_recover_each_durable_launch_boundary` | PASS；真实 API 进程退出，同一 attempt、一次 spawn，无手改 DB |
| 普通 lifespan 关闭、API 强制退出，队列第二项等待 | `test_actual_lifespan_and_forced_api_restart_preserve_worker_and_queue` | PASS；Worker PID / FILETIME / nonce 不变；离线继续产生 JSONL |
| ambiguous spawn intent | `test_supervisor.py` | PASS；证据不足保持 blocked、保留资源，不盲目补启动 |
| 断 WS / 离线补偿 / 已提交后未推送 | `test_event_integration.py`、`test_event_stream.py`、既有 `workspace.spec.ts` | PASS；Python 回归与本轮真实浏览器离线 / 重连闭环均通过 |
| 心跳失活但进程仍在、PID 复用 / 身份未知 | `test_reconcile.py`、`test_supervisor.py`、`test_processes.py` | PASS；不释放活 Worker 槽，不控制复用 PID；不声称强制获得一次真实 PID 复用 |
| stop 已入库而 control 未落盘 | `test_stop_committed_before_control_is_replayed_after_real_process_crash` | PASS；重启补发相同 request_id，收到边界 ack 后 CANCELLED |
| result 文件已写但进程未退出 | `test_result_on_disk_does_not_release_live_worker_reservation` | PASS；非终态、资源保留、下一项不能启动 |
| 安全停止与保存、自然完成竞态 | `tests/test_safe_stop.py`、`test_training_adapter.py` | PASS；请求 / seen / applied / 退出分离，无进程内暂停 |
| force stop 的子孙进程 / DataLoader | `test_worker_protocol.py`、`test_training_workspace.py` | PASS；真实 Job 与 CPU DataLoader；force 无安全边界 ack |
| checkpoint 写入失败、提交中杀进程 | `tests/test_checkpoint_commit.py`、`CheckpointProcessFaultTests` | PASS；旧 best 仍可校验 / 加载，未提交目录不产生新 manifest；盘满采用 IO 故障注入，不填满用户磁盘 |
| 文件 COMMITTED、事件写入失败 / DB 尚未导入 | `test_artifact_pin.py`、`test_event_replay.py` | PASS；未登记文件仅为残留证据，不冒充可恢复资产 |
| pin 过程中来源变化 / best 变化 | `test_artifact_pin.py`、`tests/test_checkpoint_commit.py` | PASS；拷贝后核验与版本绑定；真实 PEFT 组合仍 UNVERIFIED |
| 无 val、validation / callback 不同频率、非有限数 | `tests/test_execution_hooks.py`、`test_metrics_logs.py` | PASS；空缺不补零，epoch / step 保持各自语义 |
| W&B 禁用 / 初始化异常 | `tests/test_execution_hooks.py` | PASS；模拟 `wandb.init` 抛错，仍得到两个 epoch 的本地训练 / metrics，tracker 已禁用，hooks 已清理；不访问真实 W&B 服务 |
| full / weights_only 与不兼容 optimizer / scheduler | `test_resume_run.py`、`tests/test_safe_stop.py` | CPU PASS；full 保留训练状态，weights_only 重启优化；真实 Cellpose / GPU 待验 |
| 半行 / 重复事件 / 提交后崩溃 | `test_event_replay.py`、`test_event_integration.py` | PASS；尾行等待、唯一键去重、重放无重复 metrics |
| 删除引用保护 | `test_db.py::test_resume_insertion_order_and_restrict_delete` | DB FK RESTRICT PASS；Phase 1 未开放删除 API，不宣称已提供 HTTP DELETE 409 / 引用列表功能 |
| 真实慢 WS 客户端 | `test_real_slow_socket_does_not_block_local_worker_events` | PASS；一帧客户端队列停止消费 6 秒，本地 JSONL 继续增长；有界服务端队列 / 超时另由 `test_event_stream.py` 验证 |

## 4. 实际执行记录

| 执行 | 结果 | 证据 |
|---|---|---|
| 初始 fake 控制面 / 故障集合 | 99 / 99 PASS，64.395 s | `p116-evidence/fake-faults.log` |
| 深路径与真实 API 故障专项 | 24 / 24 PASS，73.957 s | `p116-evidence/long-path-faults.log` |
| checkpoint 提交前实际杀进程 | 1 / 1 PASS，9.638 s | `p116-evidence/checkpoint-kill2.log` |
| Task 读写并发 / API / lifespan 回归 | 34 / 34 PASS，33.513 s | `p116-evidence/read-snapshots.log` |
| 首轮完整 Workbench | 494 / 494 PASS，933.322 s；最终版本结果另列于下方 | `p116-evidence/workbench-full.log` |
| 原 CLI / Pipeline 最终回归 | 138 / 138 PASS，69.959 s，无跳过 | `p116-evidence/cli-final.log` |
| TypeScript / 前端组件 / build | 类型检查 PASS，36 / 36 PASS，build PASS；原有大 chunk 警告保留 | `p116-evidence/frontend-unit.log`、`frontend-build.log` |
| JSON validator 复用后协议 / 重放回归 | 70 / 70 PASS，8.749 s | `p116-evidence/json-validator.log` |
| 修复等待竞态后最终 Workbench | **498 / 498 PASS，1019.698 s，无跳过** | `p116-evidence/workbench-verified.log` |
| 完整回归后补强长路径停止文件证据 | 1 / 1 PASS，5.582 s；以协议读回断言发布前缺失 / 重启后存在，避免普通 `Path.exists` 的长路径假阴性；产品代码未再变化 | `p116-evidence/stop-long-path-final.log` |
| 修复后 3600 秒浏览器负载 | **PASS，3600.019 s**；退出 / 资源释放及记录一致性通过 | `p116-evidence/soak-hour-final.log`、`p116-soak-1797222258968-4f0a56/soak-report.json` |
| observer 三模式对照 | 18 个独立进程全部结束，最终权重 SHA256 一致；开销见 §5 | `p116-observer-69128f5c/report.json` |
| 本轮原有 6 项浏览器闭环复跑 | **6 / 6 PASS，2.3 min**；真实 CPU Worker、安全停止、pin、full / weights_only、结果、Settings 全流程 | `p116-evidence/browser-final.log` |
| 用户实际 Cellpose 数据 / 权重 / GPU | **NOT RUN，G5 BLOCKED** | 用户本轮明确暂缺数据、权重待定 |

上述集合存在重复测试，不把数量相加作为唯一用例总量。初始夹具调试失败（导航丢失内存会话、等待展开 DOM、测试 import 拼写）与产品缺陷分开记录；前者修正后重跑，不能把失败日志删掉只保留绿色结论。

最终六项浏览器用例证据目录为 `frontend/.local/p115-1797225893636-afbe23/`（复用既有夹具命名前缀）。`p116-postcheck.json` 确认 7 个 Task 全部终态且 reservation 已释放：4 COMPLETED、2 CANCELLED、1 预期的 Preflight FAILED；登记的 5 个正式 Worker 全部退出，SQLite 完整性 / 外键检查通过。API 正常退出，测试端口 5173 / 18765 最终均无监听。

### 4.1 十二项产品要求的验收落点

下表对应本轮六项浏览器用例，运行结果以 §4 执行记录为准。浏览器真实训练使用临时 TIFF / CSV 和 CPU classic UNet；Cellpose 在 UI 中验证 Registry / Pipeline 选择，不据此声称真实 Cellpose 训练通过。

| 要求 | 浏览器 / 后端证据 |
|---|---|
| 选择模型与 Pipeline | `configuration.spec.ts` 切换 Cellpose / UNet、读取已注册 Pipeline、保留各自草稿；服务端非法组合测试 |
| 选择 Dataset | 导入实际临时 CSV / data_root 配置并预检；缺失路径、CSV 冻结后变化与允许根目录拒绝测试 |
| 完整有效训练配置 | Python Schema 动态字段、过期 Schema 阻止解析、结构化字段错误、resolved 回读 |
| YAML 模板 | 文件导入、下载导出、保存 preset、重载 preset 替换 authored 输入、刷新后保留 |
| 解析与 Diff | authored / resolved 的 seed 差异、来源和派生值；后端完整配置回归 |
| Preflight | 静态与资源预检成功、数据不全、提交前输入改变失败、服务不可用反馈 |
| 创建并启动 Task | 创建响应丢失后以同一幂等键重试，只产生一个 Task；真正提交 CPU Worker |
| Metrics 与 Logs | 真正 Worker 的指标 / stdout、浏览器离线后重连、持久事件补偿、独立一小时负载 |
| 请求安全停止 | UI 请求、边界 ack、CANCELLED、资源释放；force / 初始化 / 自然完成竞态由 Python 集成覆盖 |
| 查看 Checkpoint | 结果页读取 COMMITTED 资产，固定版本 pin Task 实际完成，服务端允许动作 |
| 创建恢复 Run | UI 从 pin 分别创建 full / weights_only；新 Run 与父 Run / 指定 artifact 关联，实际 CPU 执行完成 |
| 完整执行结果 | 取消 outcome、恢复 epoch 计数、无状态冲突、Settings 不改历史策略快照、Experiment 分组和任务筛选 |

真实 GPU 数据链、AMP / LoRA 与目标 Cellpose 权重依旧缺验；上述落点不替代 G5 对实际使用组合的要求。

## 5. 性能测量方法与最终结果

### 5.1 一小时真实浏览器监控：PASS

证据目录：`frontend/.local/p116-soak-1797222258968-4f0a56/`，开始于本地时间 2026-12-14 12:24，13:24 完成。`soak-report.json` 保存逐次 UI / HTTP / DOM 测量；`postcheck.json` 保存事后只读核对；`memory.jsonl` 保存 API / Worker RSS。

| 指标 | 实测 | 判定 |
|---|---:|---|
| 页面持续监控 | 3600.019 s，355 组页面采样 | 达到实际一小时 |
| 列表 / Task HTTP p95 | **24.514 ms**，710 次请求 | < 300 ms |
| 源事件到 DOM 首次显示 p95 | **592 ms**，3210 个延迟样本 | < 2000 ms |
| GC 后 heap 稳态中位数增长 | **302,472 bytes（约 0.29 MiB）** | < 64 MiB 检测门槛 |
| 浏览器错误 | 0 | PASS |
| 页面保留数据 | 日志最多 200000 字符、事件最多 100 条；两个指标序列各最多 2500 点 | 保留上限成立，原始记录继续增长 |
| fake Worker 实际速率 | 8.9175 批 / s，每批两个指标 | 目标约 10 批 / s；报告实测速率 |
| 最终源记录 / DB | 32123 个 metric batch、64246 个 metrics | 源 JSONL 与 DB 数量一致；source_seq 连续 |
| 持久日志 / 事件文件 | stdout 32,304,632 bytes；JSONL 21,516,556 bytes | 数据留在文件中，不全量驻留页面 |
| API RSS | 67,768,320～107,175,936 bytes；稳态中位数增长 784,384 bytes | 记录实际范围，不宣称所有场景无泄漏 |
| fake Worker RSS | 35,848,192～39,264,256 bytes | 记录实际范围 |
| SQLite | integrity_check=`ok`，foreign_key_check 无错误 | PASS |
| 收尾 | Task COMPLETED、reservation 为 null、登记 Worker 为 exited、API 正常退出 | `terminal-task.json`、`cleanup.json` |

事后按登记的 PID / FILETIME / executable 核对本轮 58 个 fake Worker attempt，全部为 `exited`；记录于 `p116-evidence/process-inventory-final.json`。检查只读，不按 PID 名称批量终止进程。真正 DataLoader 进程树清理由单独 CPU 集成测试覆盖。

### 5.2 测量方法与 observer 对照

- 负载：固定 fake Worker 每轮产生一个含两个 epoch 指标的 `metric.batch` 和约 1 KB stdout，目标 10 轮 / s，实际速率从计数 / 单调时钟计算。
- HTTP：同机真实 TCP GET `/tasks?limit=50`、`/tasks/{id}`，每轮分别计时；不以直接 SQLite 查询替代 API 延迟。
- 事件：Worker 写入源 timestamp，导入后保持该 timestamp；浏览器打开最近持久事件的 JSON DOM，MutationObserver 记录新事件首次渲染时间，每十个事件采一个延迟。不是仅测 WS 接收回调。
- 内存：每十秒读取 Chromium GC 后 heap 和 API / Worker RSS；校验日志 ≤ 200000 字符、事件 ≤ 100、曲线 ≤ 5000 点；持续检查 Task RUNNING 与原始点增长。heap 稳态前后中位数增长门槛 64 MiB 是本轮检测阈值，不能证明所有场景绝无泄漏。
- 负载测试期间运行其他明确记录的回归；没有把并行 CPU 验证误当为同一 GPU 训练。测试 resource UUID 与实际 GPU UUID 分离；真实 CPU Worker 测试始终串行，避免全局 `cpu:heavy` 锁相互干扰。
- observer：同一 CellposePipeline 训练循环、固定合成样本 / 1×1 Conv2d、CPU 单线程；先预热，再开 / 关 sink 交替顺序，各五次、每次 300 epochs，以独立进程隔离 RSS；补充三模式各六次、枚举顺序并仅将基准子进程固定到逻辑 CPU 0，复现修复前每次构造 validator 的开销。对比最终权重 SHA256。测得开销仅适用于这个极小计算量、高观察频率的夹具，不外推真实 Cellpose 模型或 CUDA。

observer 三模式结果（`p116-observer-69128f5c/report.json`）：

| 模式 | 300 epochs 中位耗时 | 相对关闭 sink | 最大 RSS 增量 |
|---|---:|---:|---:|
| 关闭 sink | 1.4031 s | 基线 | 1,343,488 bytes |
| 开启 sink，复用 validator | 2.2028 s | +57.00% | 1,957,888 bytes |
| 开启 sink，每次重新编译（测试夹具复现） | 4.6335 s | +230.24% | 2,220,032 bytes |

三组各六次、共 18 次的最终权重完全一致；每次开启 sink 产生 2554 条事件、约 1.97 MB JSONL。该对照期间仍有其他 CPU 回归，固定 affinity 不意味着独占 CPU；不同批次的开销比例有明显波动（另一次五对样本为 +27.83%），因此报告保留分布和原始样本，不选择最低比例作为承诺。已经定位并消除重复 schema 编译；真实目标 GPU 的可接受开销仍须在用户组合上测量。

## 6. 复现

在项目根目录使用现有 `cellspace_wsy` 环境：

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_tests.py
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B workbench_tests/benchmark_observer.py --epochs 300 --repetitions 5
# 三模式定位对照（仅测试子进程固定 affinity）
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B workbench_tests/benchmark_observer.py --epochs 300 --repetitions 6 --cpu 0 --include-uncached
```

在 `frontend` 目录，先确认测试端口 5173 / 18765 空闲，串行运行：

```powershell
$env:WORKBENCH_TEST_PYTHON = 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe'
$env:P116_SOAK_SECONDS = '3600'
node node_modules/@playwright/test/cli.js test e2e/training-workspace.spec.ts --reporter=line
Remove-Item Env:P116_SOAK_SECONDS
node node_modules/@playwright/test/cli.js test e2e/configuration.spec.ts e2e/events-wire.spec.ts e2e/workspace.spec.ts --reporter=line
```

未设置 `P116_SOAK_SECONDS` 时，长时用例明确 skip；短于 3600 秒的成功只有 smoke 含义。普通浏览器回归不自动耗时一小时。测试仅关闭自身 API，并以 UUID / FILETIME 检查自身 Worker；不按进程名批量终止。

## 7. G5 余项与下一次输入

1. 实际 Cellpose 配置：需真实 CSV、data_root、离线 flow / mask 路径及采用的 backbone / 权重；用户已选择后续补充，不再次要求本轮提供。
2. 在实际组合上补 train → boundary stop → pin → full / weights_only，以及计划声明支持的 AMP / bfloat16 / LoRA；未测组合保持 UNVERIFIED，不退化恢复语义。
3. CPU 小网络吞吐不等于目标 GPU 开销；真实模型未确定前不能承诺性能或 full 恢复兼容。validator 复用已独立回归；一小时运行进程的序列化版本差异见 §2.3，不把两份证据混为同一次执行。
4. 仅本机 NTFS 与当前 Python / Uvicorn / Chromium 组合有证据；第三方 PEFT 长路径、真实断电恢复、磁盘硬件故障仍未验证。

P1-16 的测试设施、三项控制面修复和本地验收记录已可审阅；CLI、Workbench、前端组件、六项浏览器闭环及一小时监控均通过。G5 的完成仍受上述实际 Cellpose 输入和 GPU 验收约束，未进入 P1-17 安装、发布或运维收口。
