# Phase 1 Workbench：Windows 启停、备份还原与本地候选包

更新：2026-12-14。对应 P1-17 及后续 G5 补验。**数据与权重已补齐，Cellpose SAM ViT-L、BF16 + LoRA、batch size 1 的真实 GPU 最小闭环 PASS。** 支持范围限定于已测组合；FP16 AMP、全参数训练和其他 backbone 仍未验证。证据见 [GPU 验证报告](WORKBENCH_G5_CELLPOSE_VALIDATION.md)、[P1-16](WORKBENCH_P1_16_IMPLEMENTATION.md) 和 [P1-17](WORKBENCH_P1_17_IMPLEMENTATION.md)。

## 1. 支持的运行方式

- Windows 11、单用户、单机、单 GPU；NTFS 本地绝对工作区路径。不要使用 UNC、映射到远程的共享盘、junction 或符号链接。
- 使用训练环境的**直接 Python 可执行文件**。当前验证环境为 Conda `cellspace_wsy`，Python 3.13.5、PyTorch 2.7.1+cu128；Web 依赖版本在 `setup.py` 的 `workbench` extra 中。
- 本机 Windows `venv` redirector 的 `sys.executable` 与实际进程映像不同，正式入口会拒绝启用 Task Manager。不要绕过身份检查；改用直接的 Conda Python。其他解释器发行版尚未验证。
- 正式入口是单进程 `python -B -m workbench`，仅监听 `127.0.0.1`。不支持 `--reload`、多 Uvicorn workers、远程 Host 或生产反向代理。浏览器用同源构建产物；开发时才使用 Vite。
- 当前版本是**本地候选交付**，未上传 PyPI 或部署到外部服务。新宿主、解释器、Windows Service、计划任务、打包 exe 或 launch flags 需要重新验证 Worker 生命周期。

## 2. 构建和安装

依赖准备属于显式操作。先确认 `python` / `node` / `pnpm` 指向预期环境；不要在运行中的 API 或 Worker 下原地升级代码。

从源码构建（项目根目录）：

```powershell
$workbenchPython = 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe'
Set-Location frontend
pnpm install --frozen-lockfile
pnpm build
Set-Location ..
& $workbenchPython -B tools/build_workbench_release.py --output C:\CellInsight\releases\candidate-001
```

Node ≥22.12、pnpm 11.25.0；本轮验证 Node 24.24.0。已有依赖时无需重新安装。构建脚本不安装依赖、不联网，在临时目录按允许列表构建 wheel，输出 `cellinsight-0.2.0-py3-none-any.whl` 与文件清单 / SHA256 JSON；目标文件已存在时拒绝覆盖。候选编号目录用于区分当前同一项目版本的本地构建，不将同版本不同内容上传包仓库。

wheel 包含 `src`、`tools`、`workbench` 的运行代码、原 CLI 模块、两份模型模板、迁移 SQL、Python FieldSpec / UI Metadata、前端 `index.html` 和 assets。不会带入测试工作区、数据库、训练数据、Checkpoint、测试夹具、node_modules、源码映射或会话密钥。**源码直接 `pip install .` 不自动构建或打包前端**；完整 UI 候选包使用上述构建入口。

在准备好的直接 Conda Python 环境中安装候选包：

```powershell
& $workbenchPython -m pip install 'C:\CellInsight\releases\candidate-001\cellinsight-0.2.0-py3-none-any.whl[workbench]'
& $workbenchPython -m pip check
```

PyTorch CUDA 版本、实际 backbone 依赖、预训练权重须依据实际训练组合准备；构建脚本不会下载它们。离线且依赖已经核对齐全时可使用 `--no-deps --no-index`。每次安装记录 wheel 的 SHA256、解释器、依赖版本和支持范围。

本轮采用全新 `pip --target` 应用目录、复用当前 Conda 环境依赖进行隔离安装验证，全部运行模块来自候选包并在源码目录之外启动。**这不等于重新下载并安装所有训练依赖的全新系统验收**。

## 3. 启动、连接和关闭

用户工作区放在源码 / 前端目录之外；下例为新工作区：

```powershell
& $workbenchPython -B -m workbench --workspace C:\CellInsight\workspace --enable-task-management --serve-ui
```

打开 `http://127.0.0.1:8765/`，点击“连接后端”，输入启动终端显示的 `Local X-Workbench-Session`。密钥只在当前页面内存中保存，刷新后需重新连接。不要把密钥放进 URL、前端构建变量、共享截图或常驻脚本。

若设置 `CELL_INSIGHT_WORKBENCH_SESSION`，启动器使用该环境值并不打印密钥；值必须为 32–128 位 URL-safe 字符。环境变量由操作者管理，本应用不会将其写入配置。API 重启后新建的 WS ticket 必须重新获取；历史事件由持久游标补偿。

- 同一工作区只允许一个 Supervisor。第二个管理实例启动失败并以非零码退出；不要通过修改 PID 文件或清空数据库绕过互斥。
- 端口占用时改用 `--port 8877`，在相同端口打开 UI；不要结束未知的占用进程。
- 缺失构建产物时 `--serve-ui` 启动失败。源码运行可显式传 `--ui-dir C:\path\cell_insight\frontend\dist`；只指向可信构建目录，不指向工作区或数据目录。
- 关闭管理层：在启动终端按 **Ctrl+C**。关闭页面或 API **不会取消 Worker**；它继续持有资源锁并写日志 / JSONL / Checkpoint。API 关闭后不会继续分发新任务，重启同一工作区后先核验旧进程身份，再对账状态。
- 同一解释器、同一候选代码重新执行启动命令即可接管。不要在活 Worker 期间修改解释器、移动工作区或更新包。

仅查看公开健康状态：

```powershell
Invoke-RestMethod http://127.0.0.1:8765/api/v1/health
```

READY 仅表示管理服务就绪，不表示数据已就绪或目标 GPU / 模型已经验收。日志和页面中的 `phase` / `health` 与 Task 终态需要分开理解。

## 4. 停止、取消、Checkpoint 与恢复

1. CREATED / PREFLIGHT / QUEUED 使用“取消”。请求带版本与 request_id；结果未知时重试同一请求，避免重复创建。
2. RUNNING 使用“请求安全停止”。依次观察请求入库、Worker 收到、安全边界确认、进程退出；请求成功不等于已经停止。保存 Checkpoint 时需要等待提交和确认完成。
3. 停止长时间无回应时可显式升级为 force。force 不承诺安全 Checkpoint，不产生安全边界 ack；Job 清理与进程退出确认后才释放资源。不存在进程内暂停。
4. FINALIZING 不提供停止按钮。即使文件已有 result，也必须等待 Worker / Job 退出和对账；仅看 result 文件不能释放 GPU。
5. 在结果页选择 **COMMITTED** Checkpoint，固定其版本，显式提交 pin Task 并等待完成。不可使用正在写入、未登记、缺失或损坏的文件来冒充可恢复资产。
6. 从指定 pin 创建**新 Run**：full 恢复 optimizer / scheduler / RNG 等训练状态，需要兼容配置和剩余 epochs；weights-only 只加载权重并重置训练计数。旧 Run 保留。兼容性失败应修正配置，不自动降级为另一种恢复模式。

实际 `cpsam` / SAM ViT-L、BF16 + LoRA 已通过训练 → 边界停止 → pin → full / weights-only。若准备在 full 恢复时调整总 epochs，应在初始配置中显式固定需保持一致的 scheduler 参数；本次验收固定 `lr_scheduler.config.max_epochs=50`。隐式派生参数变化会被兼容性预检拒绝，不能自动降级或手工改库规避。选取 Run 停止记录对应的 checkpoint，不假定资产列表第一项就是停止时保存的版本。

## 5. 工作区与容量

SQLite 保存业务实体、状态、事件索引、metrics、资产引用、settings；文件系统保存输入快照、JSONL、stdout / stderr、Run 输出、Checkpoint 和 pin。两者必须作为一组保留。

```powershell
& $workbenchPython -B -m workbench inspect --workspace C:\CellInsight\workspace
```

该命令只读取当前支持的数据库，显示版本、各状态任务数量和磁盘可用空间。日志 / JSONL 不因页面只保留最近数据而自动删除；Checkpoint 和 pin 也会占用磁盘。备份需要额外空间，预检不能保证整个训练期间磁盘永不耗尽。Phase 1 没有自动清理、轮转或删除资产 API，不手工删除仍被 Run / 恢复链引用的文件。

## 6. 备份：关闭 API 且所有任务已收尾

先在 UI 停止 / 完成正在执行的任务，取消其余非终态任务，等待 reservation 释放，再关闭 API。离线命令持有同一个工作区 Singleton Lock，并检查数据库终态 / reservation、完整性和全部登记 Worker 身份。API 已关但 Worker 仍在时也会拒绝备份；无法核验身份时不猜测已退出。

```powershell
& $workbenchPython -B -m workbench backup --workspace C:\CellInsight\workspace --destination D:\CellInsightBackups\snapshot-001
```

目标必须是工作区之外、尚不存在的本地目录。备份通过 SQLite backup API 包含已提交 WAL 数据，以 DELETE journal 独立快照保存数据库，并复制工作区内文件；最后写 `manifest.json`，包含原根目录、Schema 版本、逐文件尺寸和 SHA256。

不复制 SQLite 临时 sidecar、`database_backups/` 历史数据库快照，亦不复制工作区之外的原始图像、CSV、权重或其他输出。**这些外部输入需另外备份并保留原路径。** 哈希是完整性校验，不是数字签名；只还原可信本地备份。备份过程失败会保留不完整目标作为证据；没有有效 manifest 的目录不能还原。不会自动删除原工作区或残留目录。

内部 `Database.backup()` 仍提供数据库单体在线快照，但它不包含 JSONL / Checkpoint，不能独自替代整工作区恢复。

## 7. 还原与迁移

还原仅支持**原绝对工作区路径**。启动文件和 Run 记录包含绝对路径，因此本期没有通用工作区搬迁能力。

关闭 API，确认所有 Worker 已退出，保留旧工作区到同一受控父目录下的新名称。操作者应先核对下面两个绝对路径，再执行移动；不要覆盖旧副本：

```powershell
Get-Item -LiteralPath C:\CellInsight\workspace
Test-Path -LiteralPath C:\CellInsight\workspace-before-restore
Move-Item -LiteralPath C:\CellInsight\workspace -Destination C:\CellInsight\workspace-before-restore
& $workbenchPython -B -m workbench restore --workspace C:\CellInsight\workspace --source D:\CellInsightBackups\snapshot-001
& $workbenchPython -B -m workbench inspect --workspace C:\CellInsight\workspace
```

`Test-Path` 必须为 False，且旧副本路径应位于你明确选择的工作区父目录。还原命令本身**不移动、不删除、不覆盖**旧工作区；目标已存在即拒绝。先复制到新的同级 `.restore-*` 暂存目录，校验全部哈希和 Schema，启用 WAL，检查任务及进程身份，最后发布为原路径。失败时目标保持不存在，暂存目录保留诊断；旧副本与备份不变。

重新启动同一候选版本，核对 Run、Task、指标、日志、pin 与结果，并保留旧副本直到核对完成。不会自动提交或重新训练已结束任务。

显式初始化 / 迁移检查：

```powershell
& $workbenchPython -B -m workbench migrate --workspace C:\CellInsight\workspace
```

当前只支持新库 / 空 v0 → 精确 v1，以及精确 v1 的重复检查。已有空 v0 会先保存迁移前数据库快照；DDL 与版本更新在事务内执行。未知更高版本、非空无版本库、缺表 / 缺索引 / 多出结构均拒绝，**不修改 `user_version` 强行绕过，不提供自动 downgrade**。升级前先整工作区备份；未来版本迁移路径须另行实现和验收。

## 8. 开发模式与验证命令

开发代理沿用显式 loopback origin，正式运行无需 Node / Vite：

```powershell
& $workbenchPython -B -m workbench --workspace C:\CellInsight\dev-workspace --enable-task-management --dev-origin http://127.0.0.1:5173
# 另一个终端：
Set-Location frontend
pnpm dev
```

后端端口变化时显式设置 `WORKBENCH_API_TARGET`，不将会话密钥放入前端环境。开发工作区放在源码之外。

源码边界 / 恢复回归：

```powershell
& $workbenchPython -B -m unittest workbench_tests.test_release workbench_tests.test_app workbench_tests.test_db -v
& $workbenchPython -B tests/run_workbench_tests.py
```

安装目录验证（`--install` 指向 `pip --target` 安装的全新候选目录）：

```powershell
& $workbenchPython -B workbench_tests/release_probe.py --install C:\CellInsight\candidate-installed --report C:\CellInsight\evidence\installed.json
Set-Location frontend
$env:P117_INSTALL_DIR = 'C:\CellInsight\candidate-installed'
$env:WORKBENCH_TEST_PYTHON = $workbenchPython
pnpm exec playwright test --config playwright.release.config.ts
```

前一项执行临时合成图像的 CPU classic UNet，覆盖正式 CLI 的 API 强制退出 / 重启、排队互斥、PID 身份错配、DataLoader Job 清理、安全停止、pin、full / weights-only 和备份还原。后一项验证包内前端、深链接、同源 WS 与鉴权，不执行训练。CPU Worker 套件必须串行，不与其他使用 `cpu:heavy` 的测试同时运行；测试只控制自己创建且核验身份的进程。

后续真实 Cellpose GPU 最小闭环已补验，声明范围及尚未验证项见 GPU 报告；不能扩展为任意精度、模型或性能保证。未运行远程 GitLab CI，未做外部发布；`.gitlab-ci.yml` 仅修正现有测试入口参数和不存在的文档生成脚本引用。
