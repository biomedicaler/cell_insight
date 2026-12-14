# P1-15：任务、监控、Checkpoint / 结果与基础 Settings

日期：2026-12-14（Asia/Shanghai）。依据 [Phase 1 计划 §11.7](WORKBENCH_ARCHITECTURE.md#117-p1-14-至-p1-15用户可操作的训练工作区)。

**状态：P1-15 已实现，G4 的十二项操作在本机 Web UI / 真实 CPU Worker 范围内通过。未进入 P1-16 或 P1-17，不代表发布候选 G5 验收完成。**

本轮修改 Workbench 管理层、前端、验证代码与文档；没有修改 `src/` 内训练算法、训练循环或 CLI 训练入口。延续已有 Task / Run / Experiment、SQLite、独立 Worker、JSONL、Windows Job / 进程身份与全局资源互斥。没有增加调度服务、数据库迁移、完整实验管理、Viewer 或 ONNX。

## 1. 已实现的页面

| 路由 | 主要能力 | 数据来源 |
|---|---|---|
| `/overview` | 最近 Run、资源观察、创建基础 Experiment 分组 | `/runs`、`/resources`、`/experiments` |
| `/training/new` | 保留 P1-14 完整动态配置、YAML / Preset / Diff / Preflight；增加监控入口，提交许可读取后端 | 现有 Configuration / Selections API、Task DTO |
| `/training/tasks` | 分页、状态筛选、等待队列、优先级、提交、取消、停止、从头重试 | `/tasks`；沿用服务端优先级与排队时间排序 |
| `/training/tasks/:taskId` | Task state / phase / health、停止三阶段证据、Metrics、Logs、资源、Preflight / 等待原因、持久事件 | Task / Events / Metrics / Logs API、一次性 ticket WebSocket |
| `/runs/:runId` | outcome / 退出码、epoch / 最终指标、错误、缺失与非有限值标记、来源 Run、冻结配置、环境、完整结果、Checkpoint / pin / resume | Run detail 的 `{run,task,error}`、`/results`、`/configuration`、Artifacts API |
| `/settings` | 训练解释器、训练输入根目录、预检超时、Manifest 行数限额、版本冲突提示 | 新增 Settings API；规格来自 Python `RuntimePolicy` |

所有任务按钮均以服务端 `allowed_actions` 为准。前端不根据状态字符串重新维护一套操作许可表；真正的状态转换、CAS 与进程核验仍在后端。终态训练任务的“从头重试”创建新的 Run / Task；它与 checkpoint 恢复使用不同入口。

关键前端文件：

- `frontend/src/features/{tasks,monitor,artifacts,runs,overview,settings}/`。
- `frontend/src/components/{TaskActions,TaskStatus,LogViewer,MetricChart,ResourcePanel,JsonEvidence,ApiFailure}.tsx`。
- `frontend/src/api/{workspace,events,durable,client}.ts`、`src/app/{router,AppShell}.tsx`。
- `frontend/vite.config.ts` 同时为开发和 preview 配置 WebSocket 代理；保留原始 Origin，由后端验证。

## 2. 实时状态、操作与恢复语义

### 2.1 WebSocket 与历史补偿

`useTaskEvents()` 先取 REST 快照，再申请一次性 ticket；使用 `cell-insight.v1` 与 `ticket.<opaque>` 子协议连接。URL 不包含会话或票据；密钥仍只保存在页面内存。

初次进入从快照 high watermark 订阅，Metrics / Logs 分别补读自身历史。断线重连使用已接收持久事件的全局 cursor，并获取新 ticket。WebSocket snapshot 不提前确认 replay；接收 `replay_complete` 后才推进到其 watermark。持久事件按 ID 去重；临时通知不推进 cursor。`stream.gap` / `resync_required` 明确展示缺口并触发重新同步。

浏览器 `offline` 事件立即关闭当前事件连接、保留最后状态；`online` 后重连。关闭页面不发送 stop。后端不可用、浏览器离线或事件缺口都不会被显示成训练停止。REST 轮询作为查询通道持续读取权威状态，WebSocket 负责通知和恢复。

### 2.2 有界显示

| 内容 | 当前限制 / 行为 |
|---|---|
| 持久事件 | 最近 100 条；Query 缓存；合并刷新通知，避免每条消息触发一次完整刷新 |
| Metrics | 每页最多请求 1000 点；每个 run / axis / 范围查询最多保留 5000 点；分页补读与 ID 去重 |
| 坐标和缺口 | epoch / optimizer_step / summary 分开；按后端实际 `axis_value` 绘图；无 val、UNAVAILABLE、NONFINITE 不补零、不跨缺口连线 |
| 指标选择 | 名称选项由实际返回指标产生；有 loss 时默认显示 loss，也可选择其他名称或全部指标 |
| Logs | 每次 65536 字节；按 generation / byte offset 补读；每个 stdout / stderr 缓存最多 200000 字符 |
| 日志视口 | 向上滚动或点击“暂停自动滚动”解除跟随，数据读取和训练继续；generation 变化明确告警并重读 |
| 缓存回收 | 不活动的事件 / 指标 / 日志查询 60 秒后回收；不会在 Zustand 中复制服务端状态 |
| 结构化证据 | 展开后才渲染 JSON；完整结果沿用后端既有大小与复杂度限制 |

增加锁定的 `echarts@6.1.0`，按需引入折线、坐标、图例、缩放与 Canvas renderer；监控页使用路由懒加载。没有用 UI 插值修补缺失训练数据。

### 2.3 停止与幂等

- 安全停止弹窗明确说明“请求 ≠ 收到 ≠ 安全边界确认 ≠ 进程退出”；可选择尝试保存 checkpoint。
- force 使用单独弹窗，说明进度丢失风险，不声称会生成新 checkpoint。FINALIZING 不提供 stop，页面不提供进程内暂停。
- 操作先读取新版本。若后端明确返回 `TASK_VERSION_CONFLICT`，最多额外重读并重试两次，仍使用原 request ID / stop 选项，且必须仍获服务端许可。
- 网络错误、无效响应等结果未知情形不改写请求。Task 操作、pin / resume 创建保存原请求和幂等键到本地存储，支持跨刷新重放；不保存 session token。
- 明确拒绝的创建参数允许修改后重新请求。重新打开待确认的 resume 对话框会恢复原 mode / overrides，避免更换参数却沿用原幂等键。

### 2.4 Checkpoint 与结果

Run 产物列表可包含源 Run 关联的 pin。后端只为 COMMITTED、受支持 bundle 提供 pin / resume 动作提示；这表示提交时已核验，**不是 GET 时重新校验文件完整性**。实际 pin / resume / dispatch 仍走已有版本、摘要、来源、兼容性核验。

页面先创建并显式提交 pin 的 CPU task；pin 完成后，可从指定 pin 创建 full 或 weights-only Run，再显式提交。没有自动选择“最新 checkpoint”，也没有复用旧 Run 的输出目录。full 的优化器、调度器与剩余 epoch 条件由 Python 预检判定；覆盖表单只检查 JSON 传输格式，不复制这些训练规则。

## 3. 后端增量与 Settings 边界

| 文件 / 模块 | 增量 |
|---|---|
| `workbench/contracts.py` | Task DTO 根据权威状态、attempt、stop 请求生成 `allowed_actions` |
| `workbench/retry.py`、`api/retries.py`、`repository.py` | 终态训练任务重新使用父 Run 的 canonical authored 输入，去除 checkpoint 加载，执行新预检，创建新 Run / Task 并保存 parent lineage；创建幂等 |
| `workbench/settings.py`、`api/settings.py` | `RuntimePolicy`、版本 CAS、固定 Python 版本探针、路径规范化、既有 settings 表读写 |
| `workbench/preflight.py`、`preflight_helper.py`、`dataset_selection.py` | 准备输入时冻结 execution policy；原始 CSV / 样本 / 本地权重的根目录限制，Manifest 行限额和 helper 超时 |
| `workbench/supervisor.py` | Settings 写入仍经过单写者 actor；训练 launch 使用输入快照中的解释器 |
| `workbench/resources.py`、`api/resources.py` | 单线程、最多一个进行中的资源探针、两秒缓存；可用 RAM、工作区磁盘、GPU 观察、SQLite reservation |
| `workbench/artifacts.py`、`api/artifacts.py` | 产物 `allowed_actions`；按 Run 查询时可显式包含源产物的 pin |
| `workbench/security.py` | 规范化单个 WebSocket 协议请求头，兼容本机 Uvicorn SansIO 的未拆分 subprotocol；维持严格授权边界 |
| `workbench/app.py` | 装配服务和资源采样清理，不改变 Worker 独立生命周期 |

新增 / 扩展的 HTTP 契约：

| API | 语义 |
|---|---|
| `GET /api/v1/settings` | 当前版本、values、Python JSON Schema、控制解释器、作用范围 |
| `PATCH /api/v1/settings` | `{expected_version,values}`；成功递增版本；过期 409；无效解释器 / 路径 / 限额 422 |
| `GET /api/v1/resources` | 有时间戳的 RAM / disk / GPU 观察与 reservations；不可得用 null / unavailable，后台刷新不阻塞 actor |
| `POST /api/v1/tasks/{id}/retry` | `{expected_version}` + Idempotency-Key；新建 201、原请求重放 200；冲突或预检失败不创建新 Run |
| `GET /api/v1/artifacts?run_id=…&include_pins=true` | 有界分页，包含本 Run 产物及其关联 pin；其他 Run 的 pin 不混入 |

这些端点继续要求本机会话鉴权和 Supervisor readiness。没有新增表；Settings 使用 Phase 1 已有 `settings` 表，写入经过短事务和 actor。解释器探针、资源探针、CSV 检查不在 SQLite 写事务中执行。

**Settings 生效点是后续的预检准备输入，不是 Worker 启动瞬间。** policy 的版本和值存入 preparation，并经 `TrainSubmission.input_snapshot` 冻结；submit / dispatch 使用同一旧策略。即使尚未启动，已有 preparation 也不受新设置影响；重新预检、从头重试或恢复 Run 会读取新设置。pin 属于已有 asset CPU 执行链，继续使用控制解释器。

解释器保存仅运行固定 Python 版本探针；依赖、数据和设备仍在后续 Preflight 检查。允许根目录为空时沿用现有本地路径规则；设置后约束训练预检的外部 CSV、原始样本和本地权重，不对托管输出施加输入限制，也不宣称建立 OS 文件沙箱。没有创建第二套训练配置规则。

## 4. 实际联调发现与修复

1. **真实 WebSocket 与 TestClient 差异。** 本机 Uvicorn 0.37.0 SansIO 将 `Sec-WebSocket-Protocol` 的一个逗号分隔请求头作为一个 ASGI list 元素，造成浏览器票据握手被拒绝。边界层现在从单个、限长请求头拆分后验证，保持恰好两个许可协议、单次 ticket、Origin、Host、loopback，以及禁止 cookie / URL 凭证 / session header / 重复请求头的检查。直连和 Vite 代理两条浏览器连接均已验证，没有靠放宽授权解决问题。
2. **浏览器离线不必立即触发 WebSocket close。** 新增 `offline` / `online` 处理，避免仍显示 live；连接恢复后补偿持久 cursor。
3. **Run detail 是包裹响应。** 结果页读取真实 `{run,task,error}` 契约，补充组件测试，避免误把响应作为裸 Run。
4. **快速 phase 更新与 stop CAS 竞争。** 对明确版本拒绝进行有界重读，保留原请求身份；未知响应仍只重放原请求。
5. **验证夹具。** Windows YAML CRLF 在构造 checkpoint 用例时显式规范化，并断言最终配置确实启用 checkpoint；小规模 Select 关闭虚拟选项，真实浏览器可访问两种恢复模式。

参考：[Uvicorn 对应上游问题与修复说明](https://github.com/Kludex/uvicorn/discussions/3018)、[Vite WebSocket proxy / Origin 边界](https://v8.vite.dev/config/server-options)、[ECharts 模块引入](https://echarts.apache.org/handbook/en/basics/import/)、[NVIDIA SMI 查询接口](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。本机问题判定以实际安装源码、脱敏握手记录和浏览器测试为依据，没有升级 Python 依赖。

## 5. 验证结果与 G4

环境：Windows、Python 3.13.5、FastAPI 0.118.2、Pydantic 2.11.7、Uvicorn 0.37.0、Torch 2.7.1+cu128；Node 24.24.0、pnpm 11.25.0。训练验证只使用隔离目录中的 32×32 合成 TIFF / CSV、classic UNet、CPU、`num_workers=0`，W&B 关闭。没有读取用户实际训练数据或执行 GPU 训练。资源面板仅进行只读 GPU 观察。

| 检查 | 实际结果 |
|---|---|
| `python -B tests/run_workbench_tests.py` | 首轮 488 项，487 通过、1 失败；原因是同时启动了浏览器 CPU 验证，竞争全局 `cpu:heavy` 锁，Worker 正确返回 RESOURCE_BUSY；不是未披露的全绿运行 |
| 单独复验 `test_resume_run.ResumeRunTests.test_unpinned_wrong_parent_and_changed_pin_are_rejected` | 与浏览器串行运行后通过，43.871 秒；旧 checkpoint / 错 parent / 改变 pin 的拒绝行为保持有效 |
| `test_event_stream` + `test_workspace_ui_api` | 33 项通过，包含新增的 SansIO header 回归、重复头/协议拒绝、9 项 Settings / retry / roots / resource / artifact API 测试 |
| `pnpm test` | 最终 6 个文件、36 项通过；含游标补偿 / 去重、浏览器离线、固定 stop 请求重放、CAS 竞争、缺失 val、缓存上限、手动滚动 / generation 变化、未知资源、INTERRUPTED 结果 |
| Playwright | 分批验证 6 个不同浏览器用例均通过：P1-14 配置 3 项、真实 WS wire 1 项、P1-15 workspace 2 项；workspace 最终一轮 2/2，通过耗时约 2.1 分钟 |
| `pnpm build` | TypeScript + Vite production build 通过；监控懒加载。仍有大于 500 kB 的 chunk 提示，见下述限制 |
| `export_contract_fixtures.py --check` | 通过，Schema fixture 与真实 Python exporter 一致 |
| 退出清理 | 最终闭环的 4 个真实 Worker 均按 PID + FILETIME + executable 核验为 exited，`cleanup_complete=true`；reservation 为 0；测试后端和 Vite 已关闭 |

**后端真实 Worker 套件和浏览器 Worker 套件必须串行运行。** Windows 资源锁跨工作区生效，创建不同临时目录不能绕过 CPU / GPU 互斥。测试 teardown 对所属残留任务请求安全边界停止、等待终态后关闭服务；不按 PID 猜测或清理用户进程。

| Phase 1 十二项用户操作 | 验证入口 |
|---|---|
| 1. 选择现有模型 / Pipeline | P1-14 浏览器模型切换与注册信息 |
| 2. 选择 Dataset | 实际合成 CSV / data root 导入与预检 |
| 3. 编辑完整有效配置 | 动态 Schema、字段修改、完整解析与 Python 错误回显 |
| 4. 导入 / 保存 YAML 模板 | 文件导入、Preset 保存 / 读回、YAML 导出 |
| 5. 解析与差异 | Resolved 与两种 Diff，草稿跨刷新保持 |
| 6. Preflight | 真实 Static / Environment helper；缺失输入拒绝，不把未执行项宣称为运行时通过 |
| 7. 创建并启动 | 浏览器创建、丢响应同键重放、显式 submit、真实独立 CPU Worker |
| 8. 实时 Metrics / Logs | 真实事件握手、曲线、日志、离线 / 重连；组件验证有界与缺口语义 |
| 9. 请求安全停止 | 浏览器请求，持久 request / seen / ack，最终 CANCELLED，进程退出和资源释放 |
| 10. 查看 Checkpoint | 原 Run COMMITTED 产物、显式 pin CPU 任务完成 |
| 11. 创建恢复 Run | 从同一指定 pin 分别创建 full 与 weights-only；核验 parent / artifact ID，实际执行完成 |
| 12. 完整执行结果 | 成功和取消结果、epoch / 指标、错误 / 缺失证据；真实预检失败结果及 INTERRUPTED 组件夹具 |

停止四时点的底层保证仍由现有 Worker / TrainingAdapter / Resume 回归覆盖，包括授权前、初始化、训练边界和迟到 stop；UI 根据后端许可展示，不声称每个极短竞态都由浏览器手工命中过。故障注入和长时负载矩阵留给 P1-16。

### 可追溯的本机闭环证据

两项 workspace 用例完整通过的证据保存在忽略目录 `frontend/.local/p115-1797219597896-f0e483/`，不提交合成数据或模型权重：

- 原 Task `6bb9e01b-de1a-443c-9a16-f8b8cbf7e36b` / Run `36e60b37-b25a-4a9a-be56-139df44d8b81`：运行 13 个 epoch 后安全停止；状态 CANCELLED、outcome cancelled；ack `2026-12-14T03:40:29.912283Z`。
- 源 checkpoint `b7a4c1c6-1287-4abb-b5d6-84750a660cfd`，选定 pin `094ac57c-00ad-4cd7-b7f7-9ede2779c2e7`。
- full Task `eaf920e9-8112-4900-b4a4-d7be04186e8a`：新 Run，完成到总 epoch 14。
- weights-only Task `6e37ef6a-605b-4bb7-89be-f981f69e4776`：新 Run，从头计数，完成 1 epoch。
- Settings 保存到版本 1，原 Run 仍保存版本 0；真实创建用户 Experiment 分组与任务筛选通过。
- `p115-browser-evidence.json`、`cleanup-check.json`、`terminal-tasks.json`、`ws-boundary.jsonl`；握手证据只记录头名称和协议长度，不记录 ticket / session。
- 已查看 `monitor-desktop.png`、`monitor-mobile.png`、`results-desktop.png`；窄屏 390 px 无横向页面溢出。另保存任务列表与失败结果截图。

随后加宽状态筛选框，并补充筛选 URL 和加载完成的断言；真实主闭环再次单项通过（约 1.5 分钟）。该次任务列表截图和退出核验另存于 `frontend/.local/p115-1797220041270-540ea1/`；4 个 Worker 均 exited、cleanup_complete 为 true、reservation 为 0。

测试和操作命令见 [frontend/README.md](../frontend/README.md)。新增后端用例已加入 `tests/run_workbench_tests.py`。

## 6. 尚未完成的验证 / 限制

- G4 真实训练覆盖本机 classic UNet CPU；Cellpose、SAM / LoRA、GPU、不同 Python 环境切换后的完整训练矩阵仍需后续实际环境验收。保存解释器成功不等同于其训练依赖可用。
- 指标 / 日志 / 事件缓存有明确上限，但没有以本轮小数据闭环替代长时、高事件率、数百万点、后台标签页的负载验收。超出可见上限的原始数据仍保留在后端，可用范围查询 / 原文件查看。
- 构建产物主 JS 约 1.30 MB、监控懒加载 JS 约 566 kB（gzip 分别约 411 / 192 kB），仍收到 Vite chunk 大小提示；不据此声称首屏性能已完成发布优化。
- `nvidia-smi` 依赖驱动环境，字段可能 N/A / unavailable；界面显示未知，不把观察值当作 GPU 调度许可。GPU 历史采样未入库。
- Settings 不是 OS 沙箱；原始数据在训练期间被外部修改的风险沿用既有 Pipeline 边界。没有实现删除策略、存储配额执行或模型生命周期管理。
- 生产发布入口、全部故障矩阵和 G5 未执行；保留 P1-16 / P1-17 的原顺序。
