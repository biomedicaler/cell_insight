# P1-14：前端基础与动态训练配置工作区

日期：2026-12-14（Asia/Shanghai）。依据 [Workbench Architecture §11.7](WORKBENCH_ARCHITECTURE.md) 中 P1-14 的范围执行。

## 1. 交付结论与范围

**已实现** React + TypeScript + Vite 本地配置工作区，路由 `/training/new`（可带 `?model=unet`）。用户可以选择注册模型及 Pipeline、填写主辅 CSV / 原始数据根目录 / 权重路径，编辑配置，导入或保存 YAML 模板，查看 Python 解析结果与两类 Diff，执行 Preflight，创建 Task / Run 并提交给现有独立 Worker。

**已验证** Windows 上真实浏览器 → Vite 本地代理 → FastAPI → Supervisor → production Worker → classic UNet CPU 训练 → 结果 API 的链路。创建响应丢失后重试，没有产生重复 Task；刷新后恢复同一创建身份，并通过 API 重新取得状态。

**本轮改动** 仅新增 `frontend/` 和本报告。未修改 `workbench/`、`src/`、CLI、现有测试或架构文档；之前阶段的未提交改动保留。训练算法和循环继续使用 P1-12 / P1-13 的已有实现。

**未进入 P1-15**。没有完整任务列表、Metrics / Logs 监控页、Checkpoint / resume UI、完整结果页或 Settings 页面；当前任务状态小卡片只服务于创建／提交确认。后端已有的 JSONL、WebSocket、停止、恢复和结果能力保持原状，不能将其视为本轮已完成相应 UI。

## 2. 文件与模块依赖

| 文件 / 模块 | 本轮职责 | 依赖的已有实现 |
|---|---|---|
| `frontend/package.json`、`pnpm-lock.yaml`、`pnpm-workspace.yaml` | 锁定依赖、开发／构建／测试命令 | Node.js、pnpm |
| `frontend/vite.config.ts`、`tsconfig.json`、`index.html` | loopback 服务、API 代理、TS 与测试配置 | 现有 FastAPI 本地安全边界 |
| `frontend/src/app/{providers,router,AppShell}.tsx`、`ui.ts` | 布局、路由、Query、主题、内存会话与 UI 状态 | `/catalog/models`、后端会话密钥 |
| `frontend/src/api/{client,types}.ts` | 相对 API 请求、结构化错误、Zod 响应校验 | `workbench/api/`、`workbench/contracts.py` |
| `TrainingConfigurationPage.tsx` | 模型切换、草稿、解析、导入导出、预检、创建／提交 | P1-05、P1-07、P1-08、P1-12 |
| `SchemaForm.tsx`、`draft.ts` | Schema 遍历、RHF 控件、来源模式、模型草稿持久化 | `configuration/schema.py`、`ui_metadata.py` |
| `PresetPanel.tsx` | 不可变模板保存、分页浏览、加载 | `configuration/service.py`、`presets.py` |
| `ConfigurationDiff.tsx` | authored / resolved Diff、显式比较基线 | `configuration/diff.py` 与 service |
| `PreflightPanel.tsx` | Manifest、计数、环境、错误／警告／未验证项 | `preflight.py`、`dataset_selection.py`、`environment_probe.py` |
| `frontend/src/**/*.test.*`、`src/test/fixtures/` | 协议、配置语义与组件回归 | 真实 Python Schema exporter |
| `frontend/tools/export_contract_fixtures.py` | 生成 fixture，`--check` 检查与 Python 的漂移 | `export_schema()` |
| `frontend/tools/e2e_backend.py`、`e2e/`、`playwright.config.ts` | 隔离合成数据、真实 HTTP / 浏览器测试及收尾 | 现有 `create_app()`，无假 API / fake Worker |
| [frontend/README.md](../frontend/README.md) | Windows 启动、使用语义与验证命令 | 本报告及现有 CLI |

没有为了占位新增空的事件客户端，也没有安装 ECharts / OpenSeadragon 等后续页面依赖。

## 3. Schema、表单与配置边界

### 3.1 唯一规则来源

运行时通过 `GET /api/v1/configurations/schema` 获取 `json_schema`、`ui_schema`、`schema_hash` 和代码版本。所有字段、enum、可空性、分组、标签及高级项标记来自该响应。Zod 校验响应协议外壳；前端没有自己的训练字段目录、默认配置、模型兼容规则或训练范围校验器。

封闭 object 递归展开；数组、开放 mapping、多类型 union 和 `widget=json` 字段使用 JSON 编辑器。父字段的高级标记向子字段传播。两份完整模型 Schema fixture 仅供测试，生产页面不导入它们。

RHF 设置 `shouldUnregister:false`，切换分组、搜索或隐藏高级字段保留覆盖值。该行为依据 [RHF useForm 文档](https://react-hook-form.com/docs/useform)；已用组件测试核验。注册过程出现的临时 undefined 项会在表单边界去除，不能抹去显式 false / 0 / null。

### 3.2 来源与草稿

| 表单状态 | 发给 Python 的内容 |
|---|---|
| 继承 YAML / 默认值 | 不发该字段的 override；保留 YAML 中已有值 |
| 显式 null | 发 `path: null` |
| 设置值 | 发解析后的有限 JSON 值；字符串直接保留文字 |

默认值只作注释和参考，不批量写入 authored。YAML 原文和覆盖分开保存；Python 负责变量展开、别名、合并、类型和跨字段约束。导入文件替换源文本并清空覆盖；手动编辑源文本保留覆盖。保存 Preset／导出模板由后端规范化，并显示省略路径及警告。

草稿按模型存于 localStorage，包含原始 YAML、覆盖、Schema hash 和可信权重路径。选中模型保存在路由 query 中，因此刷新后仍能打开对应模型草稿。会话密钥只在内存，既不进 URL，也不进 localStorage / Vite 构建变量。

过期 Schema 明示阻止解析／创建；用户采用新 Schema 后重新解析和预检。旧字段和未知源字段不会静默消失。大型整数等无法精确通过 JavaScript JSON 传输的值提示使用 YAML 源文本，避免静默舍入。

### 3.3 解析、Diff 与失效规则

- “解析配置”调用 `/configurations/resolve`，与保存模板分开；展示最终配置、字段来源、错误 JSON Pointer 与警告。
- authored / resolved Diff 均调用后端 `/configurations/diff`。基线由用户显式设置或取当前模型初始源输入；不在浏览器重做 Python merge。
- 修改有效输入、可信路径或 Schema hash 后，旧解析／预检结果不可用于创建。结果与请求时的草稿指纹绑定。
- 单纯挂载新的“继承”控件不属于输入修改，不会使 Preflight 失效。

## 4. Preflight、创建与提交

1. 解析通过后，显式调用 `/training-inputs`。只有服务端 `report.passed` 且存在 `preparation_id`，才可创建。
2. Manifest 显示版本指纹与主辅角色；唯一图像数和预计每轮采样数分别展示。明确标识这是计数检查，没有迭代数据集或执行 Runtime Smoke Test。
3. 本地权重路径需要显式信任；环境报告分别显示 errors、warnings、unverified 和资源等待原因。没有将静态成功等同于模型构造或显存峰值验证。
4. 选择已有 Experiment，向 `/training-inputs/{id}/tasks` 发创建请求。**发送前**将 preparation、Experiment 和幂等键写入本地创建记录；存储失败则不发送。网络结果未知时保留同一身份供显式重试。
5. 创建后编辑锁定。刷新只读取 Task，不自动提交；“提交并启动”先取最新 Task version，再调用 `/tasks/{id}/submit`。已离开 CREATED 的任务只显示服务器状态，避免再次启动。
6. “复制输入到新草稿”是新输入，不修改原 Run。已有创建记录也不能被跨模型模板加载静默覆盖。
7. 页面在创建前说明输出由 Worker 托管，实际路径启动时分配，并保存在执行输入差异中；不把解析阶段的用户目录标为最终 Run 路径。

Task / Run / Experiment 关系、资源互斥、生命周期及算法均沿用已有后端；页面不管理 PID、不直接拉起 Python、不提供进程内暂停。

## 5. 本地安全与 Windows 联调修正

- Vite dev / preview 均绑定 `127.0.0.1:5173`；代理只接受 `127.0.0.1` / `localhost` 的 HTTP(S) origin。真实 API 继续校验 Host、Origin、会话密钥。
- fetch 使用固定 `/api/v1` 前缀，密钥只在 header，禁用重定向与 cookie 携带。API 失败显示后端 code / request ID，不自动重试有副作用的请求。
- **本轮发现并处理的 Windows 问题：**测试工作区位于前端 `.local/` 内时，真实 Preset 发布两次出现 `os.rename(stage, destination)` 的 `WinError 5`；直接调用同一 service 可成功，测试日志保留了异常位置。将 `.local`、`test-results`、`playwright-report` 排除出 Vite watcher 后，完整链路连续两轮通过，额外模板回读测试也通过。后端原子发布逻辑未改；没有绕过 rename 或忽略失败。
- 该结果支持对开发监听范围的修正，不能证明所有外部文件占用都已消除。用户运行工作区应放在前端源码树外；外部程序持续占用仍可能返回可见 I/O 错误。

## 6. 测试与实测证据

环境：Windows、Python `cellspace_wsy` 既有训练环境、Node.js **24.24.0**、pnpm **11.25.0**、Chromium **160.0.8195.19**。前端安装使用锁文件；浏览器下载到 Playwright 缓存。Node 版本满足 [Vite 的 Node 要求](https://vite.dev/guide/)。

### 6.1 检查结果

| 检查 | 结果 / 范围 |
|---|---|
| `pnpm build` | 通过，包含 `tsc --noEmit` 与生产构建 |
| `pnpm test` | **25 项通过**，3 个测试文件 |
| Schema fixture `--check` | 通过；unet / cellpose 与当前 Python exporter 一致 |
| 真实浏览器主链路 + 错误链路 | **2 项通过**，最后整组 35.6s；此前修正 watcher 后另一次整组也通过 |
| 真实 Preset 加载／刷新 | **1 项通过**，独立定向运行；另外验证 390px 下四个配置标签完整可见 |
| 截图检查 | 桌面 1440px、窄屏 390px；窄屏无整页横向溢出，配置与预检纵向排列 |
| 收尾 | 所属 CPU Task 已退出；测试后端与 Vite 关闭，5173 / 18765 无残留监听 |

共 **28 项不同测试**，重复执行不重复计数。本轮没有改后端或训练代码，因此没有重复运行 P1-13 的整套后端训练回归。

组件／契约测试覆盖：真实 Schema 类型、mapping / union / array、null / false / 0 / 空字符串、继承含义、YAML 变量与未知字段保留、隐藏字段、高级标记传播、服务端字段错误、模型草稿隔离、刷新、旧 hash、非有限／不安全数值、未完成的预检、凭据传输边界、模糊 POST 失败不自动重试，以及 RHF reset 临时注册项。

浏览器使用真实 API 验证：YAML 文件导入、表单覆盖、模型切换、dirty、刷新重新认证、Schema 过期、模板保存／读取／导出、两种 Diff、预检、创建、刷新恢复创建记录、提交、结果，以及无效字段、丢失 CSV、无效会话。创建响应丢失通过 `route.fetch()` 先执行真实后端创建，再中断该次浏览器响应；重试仍使用同一幂等键，并断言后端只有一个 Task。没有用 mock 返回值证明训练成功。

### 6.2 最后一次完整 CPU 链路

证据目录：`frontend/.local/p114-1797217137601-449bb7/`（被 Git 忽略，保留供本机检查）。

| 项目 | 实测值 |
|---|---|
| Task | `a5b75369-d459-481a-875c-84ee87b7cab7` |
| Run | `458786d5-cd0f-4679-a936-7033a5a9cb05` |
| 状态 | `COMPLETED`，healthy，reserved_resource 为 null |
| 模型／资源 | classic UNet / CPU，1 epoch，batch 2，num_workers 0 |
| 数据 | 临时生成 32×32 TIFF，2 train + 1 val；唯一图像 3，每轮采样估计 2 |
| 配置证据 | 结果 API 返回实际 `seed=0`、`device=cpu`、`epochs_trained=1`，status_disagreement 为 false |
| 其他 | Checkpoint、W&B 关闭；未使用用户数据或 GPU |

目录中的 `browser-task.json`、`browser-results.json`、`terminal-tasks.json`、`desktop.png`、`mobile.png` 和空异常日志对应本次实测。运行时 SQLite、JSONL、结果文件来自已有 Worker。截图只证明界面展示；任务结果与收尾由 API／进程退出单独核验。

架构文档 SHA-256 仍为 `5B0607D449B89D51C3F94042826DED32B2D169B38041BDA50939A066C93B1CCD`；`src/utils/defaults.py` 仍为 `42EE49D6F4620263623D7BC46ADE1087B39B054027E364537EC5052EEC428C2B`。

## 7. 验收映射与剩余边界

| Phase 1 能力 | P1-14 结果 |
|---|---|
| 1. 选择已有模型 / Pipeline | 已实现；注册声明来自后端，Pipeline 配置由 Schema 编辑和校验 |
| 2. 选择 Dataset | 已实现路径型主辅 CSV / root 选择、Manifest 与计数；不是完整 Dataset 管理 |
| 3. 编辑完整有效配置 | 已实现 Schema 全字段 / 高级 JSON / 原始 YAML，Python 最终校验 |
| 4. 导入或保存 YAML 模板 | 已实现文件导入、规范化导出、Preset 保存和加载 |
| 5. 查看解析与差异 | 已实现完整解析、来源、authored / resolved Diff |
| 6. 执行 Preflight | 已实现静态／资源环境检查及显式未验证项 |
| 7. 创建并启动任务 | 已实现，并通过真实 Windows CPU Worker 联调 |
| 8–12. 监控、停止、Checkpoint、恢复、完整结果页面 | **拟建于 P1-15**；不能据本轮 API 联调宣称 G4 通过 |

尚未验证／后续风险：

1. 本轮真实执行只覆盖 classic UNet CPU。Cellpose、GPU、AMP、LoRA、真实大数据与 DataLoader spawn 的 UI 组合验收仍属于后续实际环境验证；静态 Schema 可编辑不等于这些组合已验证。
2. 构建成功但有单块体积警告：JS 约 **1,014.58 kB**、gzip **324.75 kB**。后续增加监控等页面时需评估按路由拆分；尚未给出 p95 性能、长时间内存或大 Diff 渲染达标结论。
3. 本地草稿存储上限／浏览器隐私设置会影响刷新恢复；页面显示保存失败，创建请求身份落盘失败时阻止发送。多标签同时编辑同一模型尚无跨标签冲突协议，应避免同时修改。
4. API 重启会换会话密钥，页面需重新连接；开发服务与正式 Windows 发布启动方式不是同一交付物。正式发布和环境封装仍待 P1-17。
5. 外部文件锁、杀毒或索引程序引起的目录占用仍需故障验收；本轮只处理了 Vite 自身监听运行目录这一已复现的开发环境问题。

后续任务仍是架构计划中的 **P1-15**，本轮不实施。
