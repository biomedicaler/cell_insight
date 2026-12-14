# Cell Insight Training Workbench · Phase 1

本目录提供 Phase 1 训练工作区：配置、任务与队列、实时监控、Checkpoint / 恢复、执行结果和基础 Settings。训练规则来自 Python Schema，任务由现有后端和独立 Worker 执行。

## 本地运行

需要 Node.js ≥ 22.12（本轮使用 24.24.0）、pnpm 11.25.0，以及已安装 Workbench 依赖的 Python 训练环境。

从仓库根目录启动后端，使用单独的 Workbench 工作区：

```powershell
python -B -m workbench --workspace C:\cell-insight-workspace --enable-task-management --dev-origin http://127.0.0.1:5173
```

在另一个终端进入 `frontend`：

```powershell
pnpm install --frozen-lockfile
pnpm dev
```

若当前机器没有把 pnpm 加入 PATH，本轮使用 Codex 已有的 Node / pnpm（没有全局安装 npm）：

```powershell
$workbenchPnpmCli = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\node\node_modules\pnpm\bin\pnpm.cjs'
node $workbenchPnpmCli install --frozen-lockfile
node $workbenchPnpmCli dev
```

打开 `http://127.0.0.1:5173/training/new`，点击“连接后端”，粘贴 Python 终端的 `X-Workbench-Session`。密钥只在页面内存中保存。刷新需重新输入；不会自动创建或提交任务。

如后端更换端口，前端启动前设置 `$env:WORKBENCH_API_TARGET='http://127.0.0.1:其他端口'`。只接受 loopback origin；不要把密钥写进 Vite 环境变量。后端 `--dev-origin` 必须与实际浏览器 origin 一致。

开发服务与 `pnpm build` / `pnpm preview` 默认仅绑定 `127.0.0.1`。本地候选包由项目根目录的 `python -B tools/build_workbench_release.py --output <新目录>` 构建，包含已构建 UI。安装后使用 `python -B -m workbench --workspace <绝对工作区> --enable-task-management --serve-ui` 在同一个 FastAPI 端口托管 UI / REST / WS，运行时不需要 Node 或 Vite。

源码中的 `frontend/dist` 可通过 `--serve-ui --ui-dir <绝对 dist 路径>` 显式托管。入口不会自动回退到开发服务器；缺失构建产物直接拒绝启动。Windows 解释器限制、离线备份还原、迁移和候选包验证见[操作手册](../docs/WORKBENCH_PHASE1_OPERATIONS.md)。实际 Cellpose GPU 验收仍待数据与权重。

## 配置语义

- 表单“继承 YAML / 默认值”表示不发送字段覆盖；YAML 原文内的值仍有效。删除 YAML 中的键才能恢复该键的 Python 默认值。
- “显式 null”与 false、0、空字符串、缺省分别保存。数组、开放 mapping 和多类型字段使用 JSON 编辑器。
- 表单不执行训练规则校验；JSON 语法及可精确传输数值检查属于传输边界。需要保留精确 Python 数值表示或超出 JavaScript 安全整数范围的值时，使用 YAML 原文。
- 原始 YAML 的注释、别名、变量与未识别字段保留，交给后端解析。动态表单编辑的是覆盖值；字段默认值只作参考。
- 导入 YAML 会替换源文本并重置表单覆盖；手动编辑源文本保留已有覆盖。保存 Preset / 导出模板由后端产生规范化 YAML，不承诺保留原文注释。
- 各模型的草稿独立保存到此浏览器。切换分组或隐藏高级项不会丢字段。Schema 过期需显式采用当前版本，重新解析和预检。
- Preflight 不代表模型执行验证；界面列出未验证项。创建任务会冻结输入，随后显式“提交并启动”。输出目录由 Worker 分配并记录差异。
- 网络错误时重试同一创建请求，保留同一 preparation / 幂等键。刷新后通过 API 获取任务状态；复制到新草稿不会取消已有任务。

## 检查

```powershell
pnpm typecheck
pnpm test
pnpm build
# 使用真实 Python exporter 更新组件 Schema fixture（从仓库根执行）
python -B frontend/tools/export_contract_fixtures.py
python -B frontend/tools/export_contract_fixtures.py --check
```

真实 HTTP / 浏览器集成测试，从 `frontend` 执行：

```powershell
pnpm exec playwright install chromium
$env:WORKBENCH_TEST_PYTHON='C:\path\to\training-env\python.exe'
pnpm test:e2e
# 已安装候选包的同源前端验证（无 Vite）：
$env:P117_INSTALL_DIR='C:\path\to\fresh-pip-target'
pnpm exec playwright test --config playwright.release.config.ts
```

测试占用本机 `5173` 和 `18765`，拒绝复用现有 Vite 服务；生成 `.local/p115-*` 下独立的合成 32×32 TIFF / CSV / 工作区。配置用例执行 **CPU、classic UNet、1 epoch、num_workers=0**；监控用例执行 CPU 安全停止、Checkpoint pin、full 与 weights-only 恢复。W&B 关闭，不引用用户真实数据。测试结束会对所属未完成任务请求边界停止，再等待退出，关闭测试后端；证据保留在忽略目录中。若出现 `cleanup-incomplete.txt`，保持测试服务用于恢复，不能把其视为成功清理。

**真实 Worker 的后端回归与浏览器套件必须串行运行**：即使使用不同工作区，Windows `cpu:heavy` / GPU 资源锁也跨工作区互斥。`pnpm exec playwright test workspace.spec.ts` 可单独执行 P1-15 闭环。

## 页面操作

| 路由 | 能力 |
|---|---|
| `/overview` | 最近 Run、资源观察、创建基础 Experiment 分组 |
| `/training/new` | 后端 Schema 动态配置、YAML / Preset、Diff、Preflight、创建任务 |
| `/training/tasks` | 分页、状态筛选、等待队列、提交、取消、从头重试 |
| `/training/tasks/:taskId` | 状态 / phase / health、停止证据、实时指标和日志、资源、事件缺口 |
| `/runs/:runId` | 执行 outcome、错误、环境与冻结配置、完整结果、Checkpoint pin / resume |
| `/settings` | Python 解释器、输入根目录、预检超时和 Manifest 行限额 |

- 停止请求、Worker 收到请求、安全边界确认、进程退出分别显示。强制停止需要单独确认。FINALIZING 不提供停止按钮；不存在进程内暂停。
- “暂停自动滚动”仅控制日志视口；手动向上滚动也会解除跟随，读取和训练继续。
- WebSocket 使用一次性 ticket 子协议；每次重连重新取 ticket，从已接收持久游标补偿。REST 分页负责 Metrics / Logs 历史，缺口明确提示。页面保留 100 条事件、每个指标查询 5000 点、每个日志流 200000 字符；离开后缓存在 60 秒内回收。
- 先固定指定 COMMITTED Checkpoint，显式提交 pin 的 CPU 任务，再从该 pin 新建 full / weights-only Run。覆盖用 dotted path JSON，兼容性由 Python 预检；修改总 epochs 时仍须保留 full 所需的优化器／调度器兼容性。
- 创建结果未知时保留原请求和幂等键重试；重新打开恢复对话框会恢复待确认的参数。明确的校验拒绝后可改参。
- Settings 按版本保存，在后续 **预检准备输入时** 冻结。已准备、排队及运行的任务不跟随新值；从头重试和恢复会执行新的预检。输入根目录约束外部 CSV、原始样本及本地权重，不是 OS 文件沙箱。

## 代码边界

| 目录 | 职责 |
|---|---|
| `src/app` | 布局、路由、Query provider、仅 UI 的 Zustand 状态 |
| `src/api` | 同源请求、错误封装、Zod 响应协议校验；不定义训练参数规则 |
| `src/features/configuration` | Schema 表单、模型草稿、模板、Diff、Preflight、创建与提交 |
| `src/test/fixtures` | 从真实 Python exporter 生成的测试输入；运行时不使用 |
| `tools` / `e2e` | Fixture 再生与隔离的真实 CPU 集成验证 |

本地 API 的服务端状态由 TanStack Query 查询／mutation 管理；Zustand 不持有 Task 或 Run。指标、日志和事件均使用有界 Query 缓存，页面动作许可来自后端 `allowed_actions`。

Windows 下 Vite watcher 必须排除 `.local`、`test-results` 和 `playwright-report`。本轮真实联调曾在 watcher 监视的临时目录中复现模板目录原子重命名 `WinError 5`；排除运行产物目录后复验。用户运行工作区应放在前端源码目录外。
