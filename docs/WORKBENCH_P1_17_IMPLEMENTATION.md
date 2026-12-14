# P1-17：启停、迁移与本地候选包收口

日期：2026-12-14（Asia/Shanghai）。操作入口见 [Phase 1 操作手册](WORKBENCH_PHASE1_OPERATIONS.md)。

**本轮本地交付收口已完成。** 用户明确要求先推进 P1-17，实际 Cellpose GPU 验收等数据 / 权重补齐后进行。因此本轮不以原计划的 G5 前置依赖阻止这项已授权工作，也不把 G5 改成 PASS。**G5 仍为 BLOCKED / NOT RUN；候选包尚不包含真实 Cellpose GPU / AMP / LoRA 的验收声明。**

**后续补验更新（同日）：**上述为 P1-17 收口时的历史状态。用户随后补齐数据 / 权重，使用本报告同一 SHA256 的已安装候选包，通过 Cellpose SAM ViT-L、BF16 + LoRA、batch size 1 的真实 GPU 最小闭环。详见 [G5 GPU 补验报告](WORKBENCH_G5_CELLPOSE_VALIDATION.md)，包括首轮配置失败和未验证范围；候选包没有重建，本文原 CPU 证据保持原义。

## 1. 实际改动

| 文件 | 已实现 |
|---|---|
| `workbench/__main__.py` | 保留 `python -m workbench`、单进程 loopback 和禁止 reload；更新过期说明；`--serve-ui` / `--ui-dir`；显式维护命令分派；Windows redirector 解释器拒绝 |
| `workbench/frontend.py` | 只托管已构建 index / assets 与已知页面深链接，不映射工作区；CSP、nosniff、API 不做 SPA fallback |
| `workbench/app.py`、`security.py` | 显式启用静态前端；UI 启动资源允许未登录读取，Host / Origin / loopback 仍校验；REST 和 WS 认证保持原规则 |
| `workbench/maintenance.py` | inspect、离线全工作区 backup / restore、显式 migrate；Singleton / 终态 / reservation / 真实进程身份检查；逐文件哈希；不覆盖、不搬迁、不删除 |
| `workbench/db.py` | 更新单体 SQLite backup 的使用边界说明；既有 Schema / 迁移算法不变 |
| `setup.py` | 打包必要静态文件 / 迁移 / 模型模板，保留 Python Schema / UI Metadata；排除测试包；包含原训练 / 推理 / 评估 CLI 模块 |
| `tools/build_workbench_release.py` | 从运行代码允许列表和已构建 UI 建立临时树，离线构建 wheel、检查内容并输出 SHA256 / 文件清单，不打入运行数据 |
| `workbench_tests/test_release.py` | UI 鉴权边界、CLI 解释器检查、恢复往返、拒绝覆盖 / 搬迁 / 活任务 / 活 PID / 损坏 / 未来版本、超过 MAX_PATH 的文件树和不可读目录 |
| `workbench_tests/release_probe.py` | 独立安装目录的正式 CLI / 真实 TCP / CPU Worker 验证，不注入 fake 执行器或从源码导入运行模块 |
| `frontend/playwright.release.config.ts`、`e2e/release.spec.ts` | 无 Vite 的生产 UI、深链接、Python Schema、同源 WS、鉴权与刷新会话边界 |
| `README.md`、`frontend/README.md`、`tests/README.md`、操作手册 | 安装、支持范围、启停、备份还原、迁移、测试及待验事项 |
| `.gitlab-ci.yml` | 去掉当前测试入口不接受的旧参数；将不存在的 `generate_test_docs.py` 调用改为检查 / 归档实际文档。仅修改这一小块，未重写 CI |

本轮未修改 `src/` 的训练算法 / 循环、原训练 CLI 业务代码、任务状态机或数据库表。工作区已有大量前序未提交改动，不能把整个 `git diff` 当作 P1-17 改动。没有上传外部包仓库，也没有执行实际业务数据 / GPU 训练。

## 2. 候选包

- 文件：`frontend/.local/p117-delivery/cellinsight-0.2.0-py3-none-any.whl`
- 尺寸：**972190 bytes**；包含 **138 个成员**。
- SHA256：`970e83b9aa3fcb1e45700ce5adbac4bcce73382b3115ba1e1e6e6b9b366ed521`
- 文件清单：同目录 `cellinsight-0.2.0-py3-none-any.whl.json`。
- 最终安装目录：`C:\Users\CellS\AppData\Local\Temp\cellinsight-p117-delivery`。
- 模块解析核验来自全新安装目录；正式进程从源码目录之外启动。代码包使用 `pip --target --no-deps --no-index` 安装，复用当前 Conda 训练依赖，未修改现有训练环境中的包。

已检查迁移 SQL、两模型 YAML、`config_spec.py`、UI Metadata、配置 / preflight revision 所引用文件和前端资源均在 wheel 中。不存在 `tests/`、`workbench_tests/`、node_modules、数据库、CSV / TIFF、权重、日志或 source map 成员。会话凭据不进入构建输入。

这里验证的是**全新应用安装 + 已验证依赖环境**，不是重新安装完整 CUDA / backbone 依赖的干净系统。真正新机器、其他解释器发行版、打包 exe 和 Windows Service 等宿主仍未验证。

## 3. 执行证据

下列路径以 `frontend/.local/` 为根；批次有重叠，数量不相加作为唯一测试总数。

| 验证 | 结果 | 证据 |
|---|---|---|
| 发布 / 恢复、App、SQLite、Task lifespan、Event Stream、Schema 定向回归 | **94 / 94 PASS，7.955 s** | `p117-unit-final.log` |
| 最终 wheel 的独立安装目录运行发布专项 | **8 / 8 PASS，0.783 s**；包含真实 Windows 锁、CLI 还原和长目录 | `p117-installed-unit.log` |
| TypeScript / 组件测试 / 生产构建 | 类型检查 PASS，**36 / 36 PASS**，build PASS；原有大 chunk 警告仍在 | `p117-frontend-unit.log`、`p117-build.log` |
| 最终 wheel 的生产 UI / 同源 WS | **1 / 1 PASS，4.6 s**，没有 Vite 服务 | `p117-browser-delivery.log`、对应 `p117-ui-*` 的 report / 截图 |
| 正式 CLI、安装目录、真实 CPU 全流程 | **PASS**，6 个 Task 最终为 3 COMPLETED / 3 CANCELLED，全部释放 reservation | `p117-candidate-report.json`、`p117-candidate-probe.log` |
| 最终 wheel 还原上述真实 CPU 工作区并重新查询 API | **PASS**，117 个文件、6 个 Task、原 Run cancelled outcome、无状态冲突、SQLite integrity / FK 正常 | `p117-delivery-restore.json` |
| 安装包 CLI：空 v0 → v1、重复 v1、未来版本拒绝 | **PASS**；产生一次迁移前快照，版本 999 拒绝且 DB 字节未变 | `p117-migration.json` |
| 本机 Windows venv redirector 实际拒绝 | **PASS**；退出码 2，工作区未创建 | `p117-redirector.log` |
| 进程 / 包内容收尾核对 | **11 个登记 Worker 全部 exited**，最终测试端口无监听；wheel 无禁止成员 | `p117-final-inventory.json` |
| 实际 Cellpose GPU / backbone / AMP / LoRA | **NOT RUN / UNVERIFIED** | 等用户补齐数据 / 权重 |
| 远程 GitLab CI、外部发布 | **NOT RUN** | 本轮只做本地候选交付 |

### 正式安装执行流程

使用现有直接 Conda Python、固定 `--enable-task-management --serve-ui`，未更改 Worker 创建 flags、Job Object、资源锁或进程身份规则：

1. 从安装目录启动真实 CLI / Uvicorn，读取 Schema，创建临时 32×32 TIFF / CSV 的 CPU classic UNet 任务，观察真实 persistent DataLoader 子进程。
2. 第二个相同工作区的 API 实例以非零码退出；第二个训练任务排队且不获得 attempt。实际 `cpu:heavy` 锁无法被另一个持有者抢到。
3. 精确终止测试 API，Worker 身份仍匹配，JSONL 继续增长，资源锁仍持有；重启管理层后保持同一 attempt / PID / FILETIME，不重复训练。
4. 伪造 create_time 的身份返回 mismatch，不能控制活 Worker；取消排队任务并对首个任务安全停止，得到边界 ack 和 committed Checkpoint，核验子进程清理与资源释放。
5. 提交 pin，从 pin 分别创建 full / weights-only 新 Run 并实际完成 CPU 优化；验证完整结果无状态冲突。
6. 另起一个 CPU 任务并 force stop，真实 DataLoader 子进程清理，Task CANCELLED、没有安全边界 ack。
7. API 退出后备份 **117 个文件 / 1452551418 bytes**，保留旧副本，再还原到原工作区路径。重新启动 CLI，Task 身份集合不变，旧 Run 结果可查询。

本轮复用原 G0 已验证的普通终端 / 直接 Python 启动宿主和创建 flags，同时对安装目录补测上述生命周期核心流程；没有宣称重新运行全部旧宿主矩阵或验证新 Service 宿主。

### 最终包与 CPU 验收包的版本对应

完整 CPU 流程通过后，对备份目录遍历补上 Windows 长路径和读取错误处理。最终 wheel 与该 CPU 验收 wheel 的逐成员内容比较，**仅 `workbench/maintenance.py` 及 wheel `RECORD` 改变**；Worker / Supervisor / Pipeline / CLI / UI 文件字节一致。

最终包另执行安装目录 8 项发布测试、生产浏览器验证，以及同一份真实 CPU 备份的完整 117 文件还原 / API 结果回查。因此不把先前进程冒充为已加载后来的维护代码，也没有无依据地重跑整套一小时或原 Pipeline 回归。原 498 Workbench / 138 Pipeline 全量基线与一小时负载证据仍见 P1-16。

## 4. 发现并处理的问题

- **Windows venv redirector：**该环境的 `sys.executable` 为 venv 路径，真实进程映像是 Conda Python。它不满足现有严格 Worker 身份规则。入口明确拒绝，支持路径改为直接 Conda Python；没有削弱 FILETIME / executable 核验。新应用安装隔离用独立 target 目录完成。
- **还原 CLI 参数适配：**函数级测试最初传 Path，CLI 传 WorkspacePaths，真实安装还原时暴露差异。已修正并将 CLI 分派加入还原回归。失败时未覆盖原工作区；保留副本 / 备份用于诊断。
- **深目录遍历：**备份现在始终使用内部扩展路径遍历，读取错误必须抛出，禁止跳过不可读子树；还原的存在检查同样使用长路径 IO。已测试目录本身超过 260 字符的往返；遍历明确拒绝 reparse，不修改 Windows 注册表或全局路径规则。
- **夹具错误：**首次排队取消缺少 request_id；首次浏览器清理只等 exitCode 而忽略 signalCode。均为测试夹具错误，补齐后重跑通过。旧报告曾在维护流程前过早写 passed，已拆分 execution_passed / 最终 passed，旧失败记录明确校正为失败并保留日志。

失败日志包括 `p117-installed-probe.log`、`p117-installed-final.log`、`p117-browser.log`、`p117-unit-complete.log`，不删掉失败样本只保留成功报告。

## 5. 运行限制与后续验收

- Schema 仍为 v1，仅支持新库 / 空 v0 初始化及精确 v1 检查。未来迁移需实现明确版本路径；拒绝未知版本、非空无版本库和 Schema 漂移，不提供 downgrade。
- 整工作区备份 / 还原要求 API 关闭、任务全部终态且资源释放、Worker 已退出；不是在线运行中快照。外部数据和权重另外备份。
- 还原只到原绝对路径，不覆盖现有目录。暂存失败目录和旧副本保留；没有自动清理或自动搬迁。
- 生产 UI 仍有已知大 chunk 构建提示；本轮不做界面或依赖升级。
- 具体 Cellpose 数据 / 权重、目标 GPU、AMP / LoRA 等组合补齐后，继续 G5 的实际 train-stop-pin-resume 与性能验收。未验组合保持 UNVERIFIED。

用户现在可以依据操作手册使用已验证本地候选入口；完整 GPU 支持声明须等待后续 G5 证据。P1-17 没有扩展到 Phase 2、分布式调度或完整模型生命周期管理。
