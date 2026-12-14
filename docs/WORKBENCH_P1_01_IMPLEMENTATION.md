# P1-01：最小应用、协议与本地边界

日期：2026-12-11。依据：[架构 §11.4](WORKBENCH_ARCHITECTURE.md)；前置 [G0 首发启动契约验证](WORKBENCH_WINDOWS_LIFECYCLE_VALIDATION.md)。

**状态：P1-01 已实现，50 / 50 测试通过，无跳过。** 本轮止于最小 FastAPI 应用、管理协议、路径与本地访问边界。没有进入 P1-02，没有数据库、调度器、正式 Worker、训练配置服务或前端；没有安装依赖、启动监听服务或执行训练。

## 1. 实现范围

| 文件 | 实际职责 |
| --- | --- |
| [workbench/__init__.py](../workbench/__init__.py) | 可独立导入的包，无启动和模型导入副作用 |
| [workbench/__main__.py](../workbench/__main__.py) | 显式单进程、loopback-only 启动入口；`--help` 不要求 Web 或模型依赖 |
| [workbench/app.py](../workbench/app.py) | `create_app(AppSettings)` 工厂、lifespan、健康检查、协议 Schema、统一错误外壳 |
| [workbench/security.py](../workbench/security.py) | 原始 Host / Origin / peer / session 校验、窄 CORS 策略；P1-01 关闭全部 WebSocket 握手 |
| [workbench/contracts.py](../workbench/contracts.py) | Task / Run DTO、九状态、事件、Worker 文件协议 v1、错误类型；不执行状态转换 |
| [workbench/paths.py](../workbench/paths.py) | 显式绝对 workspace、受控相对资源路径、真实路径归属与 junction / symlink 边界 |
| [setup.py](../setup.py) | 仅新增 `workbench` / `workbench-test` 可选依赖组；原默认依赖与 CLI 入口不变 |
| [tests/run_workbench_tests.py](../tests/run_workbench_tests.py) | 独立测试入口，仅加载本期三个测试文件，不运行 Pipeline 或 G0 真实窗口探针 |

既有 `src/`、训练/推理/评估 CLI、`tests/run_tests.py`、G0 探针和架构文件均保持不变。没有创建全阶段空 API 路由。

## 2. 当前可用接口

| 接口 | 行为 |
| --- | --- |
| `GET /api/v1/health`、`HEAD /api/v1/health` | 无需会话，但仍要求合法 loopback peer / Host / Origin。返回 `initializing` / `ready` / `reconciling`；ready 为 200，另外两种为 503 |
| `GET /api/v1/protocols/schema` | 要求本地会话；从 Python 协议模型导出 JSON Schema，返回 `schema_version=1` |

`ready` **只表示 P1-01 基础应用可用**。健康响应包含 `stage=P1-01`，并明确 `database/task_management/worker_execution/training_configuration/websocket_events=false`。`reconciling` 是可表达的内部就绪状态，本轮没有实现恢复对账程序。

协议 Schema 描述 Task / Run / 事件 / 文件格式，**不是训练参数 Schema**。`/api/v1/configurations/schema` 当前为 404；没有复制现有 `config.py` / `defaults.py` 的训练规则。默认 Swagger / OpenAPI HTTP 页面关闭，当前没有 UI。

所有错误使用 `{code,message,request_id,details}`；request_id 由服务端生成并写入 `X-Request-ID`。请求校验不回显输入值或校验上下文；500 不暴露异常文本、traceback、路径或会话密钥。错误响应同样应用允许来源的 CORS 和 `Cache-Control: no-store`。

## 3. 协议 v1 边界

| 类型 | 已落实的不变量 |
| --- | --- |
| `TaskDTO` / `RunDTO` | UUID 字符串、UTC 时间、严格计数/布尔、九状态；train 必须关联 Run，asset_prepare 不关联 Run；Run 不能自为父；Pipeline Run ID / 目录一起绑定 |
| `ResourceRequest` | CPU 使用 `cpu:heavy`，GPU 请求需要规范化 UUID，reservation 必须对应请求；终态不自动清空资源占用 |
| `EventEnvelope` | SQLite event_id 仅用于持久重放；ephemeral 通知不冒充持久游标；run / metric 事件必须有关联 Run |
| `WorkerEvent` | attempt nonce + source_seq，与数据库 event_id 分离；payload 仅允许有限 JSON 值，不接受 tensor / 任意对象 / NaN / Infinity |
| `LaunchFile` / `IdentityFile` / `HeartbeatFile` | 显式 v1、任务/Run/nonce、解释器与创建时间证据、独立心跳序号；FILETIME 用精确十进制字符串，避免浮点丢精度 |
| `ControlFile` / `ControlAck` | 仅 start / stop；区分 seen / applied / rejected / too_late；force 不承诺保存 Checkpoint、不伪造安全停止 ack；没有 pause |
| `ResultFile` | success / 已确认取消需要 cleanup_complete；成功训练必须绑定 Pipeline Run / 目录；asset_prepare 不得绑定 Pipeline Run；取消必须关联已应用停止请求 |

所有模型拒绝未知字段和未知版本。API DTO 可由服务端构造默认 v1；**所有 Worker 磁盘文件和 JSONL 必须显式提供 `schema_version=1`**，无版本载荷不会被默认为合法 Worker 协议。当前协议没有自由 `shell/argv/module/env` 字段。

Launch / identity 中的绝对路径字段仅做词法校验，是未来后端内部构造的数据，当前没有接收它们并执行的 HTTP 接口。实际执行前的路径归属、可信解释器、身份比对及资源占用要由后续服务再次核验。

跨记录外键、CAS 状态转换、资源释放、重复执行防护、结果与 OS 退出证据合并均未实现。本期 DTO 验证不能证明任务已经安全停止、Checkpoint 已提交或进程已退出。

## 4. 本地访问与路径策略

- 启动入口固定 `127.0.0.1`、`workers=1`、`reload=False`、`proxy_headers=False`。不提供任意 host、reload 或 workers 参数；不相信转发头决定真实来源。
- ASGI 边界额外核验 peer 为 loopback；Host 必须唯一且精确匹配当前端口的 `127.0.0.1` / `localhost`。拒绝重复 Host、错误端口、尾点别名、userinfo 和拼接 authority。
- 出现 Origin 时必须匹配本实例来源或显式配置的开发来源。拒绝 `null`、通配、任意外部来源、重复值、路径及控制字符。携带正确会话也不能绕过错误 Origin。
- 除只读 health 外，HTTP 请求均需 `X-Workbench-Session`。token 每次启动随机生成，以常量时间比较；不使用 cookie，不建立无认证 token 发放端点，不在 health / schema / 错误中回显。
- 开发 CORS 只允许精确来源、固定方法及必要 headers；预检通过不等于实际请求获得会话授权。不启用凭据型 CORS。
- 当前 Uvicorn 设置 `ws="none"`，ASGI 层也关闭所有 WS 握手（1008）。P1-05 需另接浏览器可用的握手认证及事件补偿；不能把自定义 HTTP header 宣称为已完成浏览器 WS 认证。
- workspace 必须是显式本地绝对路径，可尚不存在。配置、应用创建、lifespan 都只校验，不创建目录或数据库。初始化 `ready` 不代表已经验证数据库、磁盘写入权限或资源容量。
- 资源路径拒绝绝对路径、盘符/UNC/device 注入、`..`、Windows ADS、保留设备名和尾点/尾空格；真实 resolve 后按路径组件检查归属。外部 junction 拒绝；读可接受解析后仍在 workspace 内的链接，写路径拒绝全部 symlink / junction 中转。

路径检查返回 Path，不持有防篡改文件句柄。它不提供对同用户恶意并发修改文件系统的完整沙箱保证；后续文件操作仍需临用前复核。外部 Dataset / 权重允许根管理属于后续服务，不由当前 workspace helper 隐式放行。

## 5. 可选依赖与运行方法

本次使用已有环境，**未安装或升级依赖**。新增可选组固定了实际验证的直接依赖及关键框架组合：

| extra | 固定版本 |
| --- | --- |
| `workbench` | FastAPI 0.118.2、Starlette 0.48.0、Pydantic 2.11.7、Uvicorn 0.37.0、AnyIO 4.11.0 |
| `workbench-test` | HTTPX 0.28.1；与 `workbench` 配合使用 |

这不是完整操作系统 / Python / CUDA 环境锁，也不声明这些版本为最新版本。仅导入 `workbench` 和查看帮助不需要这些可选包；创建 FastAPI 应用需要 workbench 依赖。根项目原来的 `install_requires` 仍含训练依赖，独立导入能力不等于本轮已把分发包拆成独立的轻量安装包。

运行帮助（不会启动服务）：

```powershell
$wbPython = 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe'
& $wbPython -B -m workbench --help
```

以后手动运行基础应用的命令如下；**本轮未执行此监听命令**：

```powershell
& $wbPython -B -m workbench --workspace 'C:\Users\CellS\AppData\Local\CellInsightWorkbench' --port 8765
```

首次启动会在本地控制台显示临时 `X-Workbench-Session`，用于受保护的协议查询。也可通过 `CELL_INSIGHT_WORKBENCH_SESSION` 提供 32–128 字符 URL-safe token；外部提供的 token 不会再次打印。token 不写入 URL、workspace 或配置文件；重启时自动生成的会话会变化。前端会话引导流程未实现。

需要开发来源时显式传入 `--dev-origin http://localhost:5173`，不会因此创建 Vite 项目。此命令是 P1-01 管理应用入口，不是已经实现的 G0 产品发布 bootstrap；正式启动器与 Worker 还要按 G0 契约接入并回归。

## 6. 验收与测试记录

独立入口：

```powershell
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

2026-12-11 在 Windows 11 / Python 3.13.5 的现有 `cellspace_wsy` 环境执行，最终 **50 tests，0 failures，0 errors，0 skipped**。

| 测试文件 | 数量 | 可观察行为 |
| --- | --- | --- |
| [test_contracts.py](../workbench_tests/test_contracts.py) | 22 | JSON 往返、非法字段/版本/类型、Task / Run 归属、资源约束、序号分离、停止/结果完整性、无模型导入 |
| [test_paths.py](../workbench_tests/test_paths.py) | 13 | 中文空格、穿越/ADS/device、相似前缀目录、真实 Windows `mklink /J` 内外链接、后置链接变化、外部 sentinel 不变 |
| [test_app.py](../workbench_tests/test_app.py) | 15 | ASGI lifespan 和三态 health / HEAD、Schema/session、Host / Origin / peer、重复 headers、窄 CORS、401/404/405/422/500 外壳、WS 拒绝、CLI 固定参数、依赖隔离与 packaging 边界 |

隔离子进程通过 import finder 主动拒绝 `torch/src/numpy/pandas/cv2/wandb/matplotlib/scipy/timm/transformers`，仍能创建应用并查询 health / 协议 Schema。另一子进程同时阻断 FastAPI / Uvicorn / Pydantic，仍能导入包和显示 CLI 帮助。

应用请求通过进程内 ASGI TestClient 和真实 lifespan 执行，没有监听 TCP 端口；CLI 的 `uvicorn.run` 调用通过 mock 验证固定单进程参数，没有启动服务。Junction 测试只在临时目录创建链接，先精确移除链接本身，再清理核验过的临时根，不递归删除链接目标。

本轮没有运行原 Pipeline 全套测试：它包含真实 CPU 优化/训练步骤，且训练实现未改变。`setup.py` 的默认依赖、旧测试 discovery 和包发现通过独立测试核验；原 G0 脚本逐文件哈希保持不变，未重复打开终端或运行生命周期矩阵。

审查修正了两处实际细节并复跑全部 50 项：拒绝 `urlsplit` 会忽略的前导 C0 控制字符 / DEL；为健康检查明确注册 HEAD，避免边界允许但路由返回 405。

## 7. 下一项边界

按原计划，下一项是 **P1-02：七表与任务事务**。本轮没有创建 SQLite 数据库、迁移、repository、状态转换引擎或任务路由。P1-01 不代表 G1 或完整 Phase 1 已完成。
