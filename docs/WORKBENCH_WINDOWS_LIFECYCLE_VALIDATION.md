# P1-00：Windows Worker 生命周期验证报告

日期：2026-12-11（Asia/Shanghai）

依据：[Revision 2 架构与 P1-00 计划](WORKBENCH_ARCHITECTURE.md)，§5、§11.3。

范围：仅标准库 fake Worker / Windows API 探针；没有修改业务代码、启动训练或服务，也没有进入 P1-01。

## 1. 结论与 Gate 状态

**最新结论：G0 PASS（限定已选 Windows 首发 OS 启动契约）。** 2026-12-11 补验的最终矩阵 **42 / 42 PASS，0 failures，0 errors**，每组重复三次，耗时 103.144 秒；包括原有 21 个基线场景，以及普通 PowerShell / 拟发布入口的 21 个新宿主场景。15 次真实控制台关闭留有 `CTRL_CLOSE_EVENT=2`，所有测试收尾补杀次数为 0，366 个已登记身份后验核验均已退出。新证据、支持契约和复现方式见 **§10**。

已选支持集为 **Windows PowerShell 5.1 + 显式 Windows Console Host**，以及该宿主发起的**一次性启动入口 → 隐藏单进程 API → 独立 Worker**。普通终端是实际创建的可见窗口，命令由脚本执行；不是仅用隐藏 Python 父进程代替。发布方式以 fake API 等价探针验证 OS 行为，正式 API 和安装包尚未实现。默认 Windows Terminal / ConPTY、其他 IDE、不同账户等不在本次通过范围；若要承诺这些入口，必须扩展宿主测试，不能引用本报告当作通用支持证明。本轮仍停在 P1-00，未进入 P1-01。

§2–§5 保留首轮 21-case 历史证据；原先“G0 宿主覆盖未齐”的结论由本次 §10 补验更新，而不是覆盖或删除原始样本。

| 状态分类 | 本轮含义 |
| --- | --- |
| 已有实现 | 现有训练 Pipeline 保持原样；未用于本轮运行 |
| 已新增并实测 | 首轮五个脚本及本次三个补充脚本；仅测试用途，不是正式 Worker / OS adapter / 产品启动器 |
| 已确定设计、获得局部运行证据 | 进程内 Supervisor + 独立 Worker；Worker 自持 Job 与资源锁；持久身份核验；隐藏启动与 Job 脱离分别处理 |
| 拟建功能 | FastAPI 重启对账、正式握手/控制协议、数据库 reservation、Pipeline 停止与恢复 |
| 尚未验证 | Windows Terminal 默认宿主、正式 FastAPI / 最终包装、真实 DataLoader/CUDA、安全停止；详见 §8、§10.7 |

本报告是新的实测记录。架构文档保留原来的规划时态，本轮未改写其中“NOT RUN”的历史描述。

## 2. 首轮环境与证据定位

| 项目 | 实际记录 |
| --- | --- |
| 操作系统 | Windows 11，`10.0.26100`，64 位 |
| Shell | PowerShell 7.6.9，由 Codex `exec_command` 启动 |
| Python | Anaconda Python 3.13.5，MSC v.1929，AMD64 |
| 解释器 | `C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe` |
| 仓库 HEAD | `2f8bfe0da3a33822cdc14b82b9cf0083b6ebe1b9` |
| runner Job 归属 | `runner_in_job = true`；没有假定 Codex 的外层 Job 配置 |
| 最终轮次 | 2026-12-11 14:53:51–14:54:34，Asia/Shanghai；原始证据使用 UTC |
| ctypes ABI | pointer 8；basic limits 64；IO counters 48；extended limits 144 字节 |
| 第三方依赖 | 无；没有安装任何包，没有导入 `src`、torch 或模型代码 |

最终原始证据目录在仓库外：

```text
C:\Users\CellS\AppData\Local\CellInsightWorkbenchValidation\bae046820c6e4c5baf24c0a2c0b73c7f
```

- [environment.json](C:/Users/CellS/AppData/Local/CellInsightWorkbenchValidation/bae046820c6e4c5baf24c0a2c0b73c7f/environment.json)：环境、flags、runner 身份、全部脚本 SHA-256。
- [summary.json](C:/Users/CellS/AppData/Local/CellInsightWorkbenchValidation/bae046820c6e4c5baf24c0a2c0b73c7f/summary.json)：21 个测试及逐项证据。
- [post_run_audit.json](C:/Users/CellS/AppData/Local/CellInsightWorkbenchValidation/bae046820c6e4c5baf24c0a2c0b73c7f/post_run_audit.json)：脚本哈希匹配、129 个不同已登记进程身份的后验核验、无仍存活的匹配身份、收尾补杀为 0。

这些本机链接用于复核，不作为其他机器可访问的交付物；脚本可重建证据。每个 case 的中文/空格目录中保留 `launch.json`、各进程 identity、heartbeat、JSONL、控制文件、`started.json`、stdout/stderr、`case_result.json` 和 `cleanup.json`。没有把大日志或运行数据写入项目。

最终证据摘要 SHA-256：

| 文件 | SHA-256 |
| --- | --- |
| `summary.json` | `59d74f8557533154851735c66458c674cb6f7def5519629c103d1a6d18c3b90d` |
| `environment.json` | `e11e0a2f71ca21b4621c0c94699e1884bceef122d9db0ac43aaa3c211ace6b26` |

## 3. 新增文件与验证方法

| 文件 | 职责 |
| --- | --- |
| [windows_probe.py](../workbench_tests/windows_probe.py) | 独立测试入口；创建唯一证据目录；fake host / adopter；参数数组启动、日志文件重定向、原子 JSON；不连接业务应用 |
| [windows_native.py](../workbench_tests/windows_native.py) | ctypes 封装 Job、进程创建时间/路径、同句柄核验与终止、有界退出观测 |
| [fake_worker.py](../workbench_tests/fixtures/fake_worker.py) | 自持 Job 和锁，等待 start nonce，生成心跳/JSONL，创建子孙进程、请求 breakaway 负测，响应测试控制文件 |
| [fake_child.py](../workbench_tests/fixtures/fake_child.py) | 普通 Python 子进程、孙进程和 `multiprocessing` spawn 目标 |
| [test_windows_lifecycle.py](../workbench_tests/test_windows_lifecycle.py) | 真实 OS 集成断言、证据汇总和仅限本测试进程的收尾核验 |

测试拓扑：

```mermaid
flowchart TD
    R[Python test runner] --> H[fake host]
    H --> W[fake Worker]
    W --> C[Python child]
    C --> G[Python grandchild]
    W --> S[multiprocessing spawn child]
    W -.持有最后一个不可继承的句柄.-> J[Worker Job: kill on close]
    W -.持有 byte 0 排他锁.-> L[测试专用资源锁文件]
    R --> A[新 adopter: 仅核验旧 Worker]
    R --> K[竞争 Worker: 使用同一个锁文件]
```

Job 中还实际观察到 `conhost.exe` 辅助成员。最终测试记录它们的 PID / 创建时间 / exe，等待它们退出；不对辅助进程做未经归属依据的直接终止。runner 不打开或持有 Worker 的 Job 句柄，避免测试自身延长 Job 生命周期。

### 3.1 三种宿主模式

| 模式 | 创建策略 | 预期与实测 |
| --- | --- | --- |
| `inherited_host` | 保留当前 Codex 外层 Job；fake host 不另建外层 Job；Worker 使用 `CREATE_NO_WINDOW`（`0x08000000`） | 关闭/强制结束 fake host 后 Worker 与三个 Python 子孙继续；这不等于关闭整个 Codex 外层 Job后仍存活 |
| `outer_breakaway` | fake host 自持 kill-on-close 外层 Job，允许 breakaway；Worker 使用 `CREATE_NO_WINDOW | CREATE_BREAKAWAY_FROM_JOB`（`0x09000000`） | Worker 启动时 `inherited_job=false`，随后加入自己的 Job；fake host 退出及外层句柄关闭不杀 Worker |
| `outer_no_escape` | 同样的受控外层 Job，但 Worker 只使用 `CREATE_NO_WINDOW` | Worker 仍继承外层 Job；host 退出后整棵测试树被清理，作为预期的负向对照 |

`CREATE_NO_WINDOW` 处理控制台，`CREATE_BREAKAWAY_FROM_JOB` 处理 Job 归属且受外层 Job 权限限制。本轮没有混用 `DETACHED_PROCESS`、`CREATE_NEW_CONSOLE` 或依赖 `CTRL_BREAK` 停止；这些机制不能互相替代。[Microsoft Process Creation Flags](https://learn.microsoft.com/en-us/windows/win32/procthread/process-creation-flags)

### 3.2 身份、Job 与锁

1. 每个 case 使用新 UUID nonce 和固定 `launch.json`，文件位于本测试新建目录。控制只接受匹配 nonce；start 超时退出，不进入 fake 执行段。
2. OS 身份包含 PID、精确 100ns FILETIME 创建时间字符串、完整解释器路径。`guarded_terminate()` 先比对调用方保留的注册信息及 nonce；`terminate_verified()` 在同一打开的进程句柄上复核身份并终止，避免“核验后再按 PID 打开”竞态。
3. Worker 自己创建不可继承的 Job 句柄，设置 `KILL_ON_JOB_CLOSE`，不允许子进程 breakaway；先把自身加入 Job，再创建子孙。终止根进程时依靠 OS 关闭最后句柄清理成员，没有先手动杀子进程来掩盖 Job 失败。默认子进程 Job 继承和最后句柄关闭的语义见 [Microsoft Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects)。
4. 锁使用预先创建的同一个文件，`seek(0)` 后调用 `msvcrt.locking(fd, LK_NBLCK, 1)`，锁句柄不可继承。文件存在不代表持锁；测试不删除/重建锁文件“解锁”。字节区域从当前文件位置开始，非阻塞竞争失败会抛错，见 [Python msvcrt.locking](https://docs.python.org/3.13/library/msvcrt.html#msvcrt.locking)。
5. 收尾只控制本轮创建并核验的 Python fixture，或 runner 保留原始 OS 句柄的 `Popen`。其他已枚举 Job 成员只做退出观察；没有执行 `taskkill /IM python.exe`、按名称批量结束进程等操作。

nonce 是应用注册约束，不是 Windows 提供的进程属性，也不是针对同用户恶意篡改的安全认证。本轮未实现正式可信注册协议。

## 4. 首轮最终测试矩阵与结果

总计：`2 个正常宿主模式 × 3 个方法 × 3 次 + 1 个负向对照 × 3 次 = 21`。下列计数按子断言统计，会在同一测试中重叠，不能相加当作独立用例数。

| 场景 | 重复/证据数 | 实际通过条件 |
| --- | --- | --- |
| 正常关闭 fake host | 2 模式 × 3 次 | host 退出码 0；Worker PID/create_time 不变；退出后 JSONL/progress 序号至少再增长 3，心跳继续；三个 Python 子孙仍活着 |
| 强制终止 fake host | 2 模式 × 3 次 | 同句柄核验后 `TerminateProcess`；host 退出码 91；其余存活条件相同 |
| 新进程观察旧 Worker | 12 次 | adopter PID 是新进程；持久身份匹配同一活 Worker；`spawned_worker=false` |
| Worker 受控退出 / 强制终止 | 各 6 次 | 根退出；三个 Python 子孙与全部已枚举 Job 成员退出；无收尾补杀 |
| Worker Job 拒绝子进程逃逸 | 15 次 | 子进程请求 `CREATE_BREAKAWAY_FROM_JOB`，得到 Windows error 5；不是只检查配置常量 |
| 身份拒绝 | 12 组 | 错误 nonce、创建时间、另一个测试子进程 PID、错误 exe 均拒绝；PID-only 抛 `ValueError`；被保护进程仍存活 |
| 锁竞争 | 36 次 | 父退出前、父退出后、冻结心跳后分别启动竞争 Worker；实际均为 errno 13，未进入执行段；不是任意 I/O 异常都算通过 |
| 锁释放后重获 | 12 次 | 先分别确认进程树退出，再由新 nonce 的 Worker 获取同一文件锁；文件没有删除 |
| 心跳陈旧 | 12 次 | 冻结心跳，执行序号仍增长，Worker 仍活着，竞争者仍被锁拒绝；不能仅靠心跳 TTL 抢占资源 |
| start 未授权/超时 | 2 模式 × 3 次 | 错误 start nonce；父进程退出；Worker 2.5 秒等待到期；无 `started.json`、无执行事件 |
| 隐藏 Worker / 句柄 | 21 次主 Worker | `GetConsoleWindow() == 0`；Job 句柄 INHERIT 位为 0 |
| 大日志与路径 | 12 次完整闭环 | 每条 stdout/stderr 均 2,097,193 字节，末尾中文标记完整；任务目录含中文/空格，参数数组启动无 shell 拼接 |
| JSONL | 12 次完整闭环 | 事件 seq 从 1 连续增长，nonce 一致；父退出后仍追加 |
| 外层 Job 负向对照 | 3 次 | 未 breakaway 的 Worker 随 host Job 关闭而死亡；此预期结果记 PASS，不是存活成功 |

15 个包含进程树的 case 中，快照记录了 60 个 Python Job 成员、30 个 `conhost.exe` 成员，均核验退出；`vanished_during_snapshot` 均为空。129 个不同已登记身份的最终后验检查也未发现匹配进程仍存活。锁竞争者和 adopter 另由 runner 的 `Popen.wait()` 确认退出。

这里的“受控正常退出”是收到测试文件后调用 `os._exit(0)`，用于验证 OS 句柄释放；不经过 Python `finally` / `atexit`，不等于 Pipeline 安全停止、保存 Checkpoint 或任务终态协议。

### 4.1 一条可复核时间线

最终轮 `test_parent_normal_exit[outer_breakaway,repeat=1]`，以下时间为 UTC：

| 时间 | 证据 |
| --- | --- |
| 06:53:58 | host PID 25904；Worker PID 27856，create_time `134414456388417638`；nonce `16ed94c42d5b435e93e0f07e2fcc5e71`；Worker 启动时未继承外层 Job |
| 06:53:59 | Python child 33672、grandchild 40240、spawn 26968；同一 Job 还含 conhost 32520、15720；breakaway 请求被 error 5 拒绝 |
| 06:53:59 | host 正常退出；Worker progress 从 2 增至 5；三个 Python 子孙仍活着 |
| 06:53:59 | 新 adopter PID 30744 核验旧 Worker 27856，没有新建 Worker |
| 06:54:00 | 父退出后竞争锁失败；冻结心跳序号 10 后 Worker 继续执行且锁仍被持有 |
| 06:54:00 | Worker 收到受控停止请求退出；六个已枚举 Job 成员全部不再存活；新 Worker PID 42132 获得同一资源锁 |

所有 PID 只用于关联历史证据，禁止复制它们作为未来终止命令。

## 5. 诊断中的失败与修正

保留了诊断原始证据，没有把失败轮次覆盖成通过。以下目录都位于 `%LOCALAPPDATA%\CellInsightWorkbenchValidation\`：

| 轮次目录 | 结果 | 说明 |
| --- | --- | --- |
| `6ef67615fb33467ebb01e08a9ad05e37` | 7 tests，12 errors | 已退出进程仍可打开句柄；查询 image path 返回 WinError 31；部分 case 的执行段和 tearDown 分别报错，因此 errors 多于 tests |
| `b27823eabf484be7acc06185a7935b31` | 7 tests，2 errors | 先做零超时 Wait 后，Job 强制清理中的子进程仍可能暂时查询 image path 返回 WinError 5 |
| `550c41d4a7614ae9839eafa22038e893` | 7 / 7 PASS | 同句柄有界等待修正生效 |
| `4ced0574114a4c40891df5f9f38b95d3` | 21 / 21 PASS | 加入主动逃逸拒绝、锁错误类型、错误 exe / PID-only 检查 |
| `d874758d9337477fa9423dfce93f194c` | 21 / 21 PASS | 增加父进程退出后、Worker 停止前的子孙存活断言 |
| `bae046820c6e4c5baf24c0a2c0b73c7f` | **21 / 21 PASS，最终依据** | 增加全部已枚举 Job 成员身份和退出核验，包括实际观察到的 conhost；最终脚本哈希匹配 |

修正后的 `_running_identity()` 先检查进程句柄是否已 signaled；若查询身份过程中进程退出，最多在**同一个句柄**上等待 1000ms，仅 `WAIT_OBJECT_0` 可判退出。超时、无法核验的访问错误仍抛出，不把 error 5/31 自身解释成“已清理”。`is_alive()` 仅将 `OpenProcess` 的 error 87 视为 PID 已消失。控制仍用同句柄复核，未改成固定 sleep 或按裸 PID 终止。

后验检查历史轮次时，一个旧 PID 23592 返回访问拒绝，记录为 unknown 且没有控制动作；该旧轮次自身的退出断言和 `cleanup.json` 已通过。这说明不能用历史 PID 在较晚时刻的查询结果推断原进程存活，也不能把访问拒绝当作死亡。最终轮次的即时清理和后验检查没有这一不确定项。最初两个失败诊断轮次中，分别核验了 29 个和 31 个可读取的历史身份，后验均无匹配进程存活。

## 6. 对 Revision 2 的影响

**保留 ADR-01，暂不引入独立 Supervisor。** 在当前已测试组合中，Worker 自持 Job / 锁满足模拟 API 退出后继续运行的要求；没有证据表明必须增加常驻进程、Redis、Celery 或分布式调度。

正式实现时需要落实以下约束，以下均不是本轮已实现的业务能力：

- 将“隐藏窗口”和“脱离宿主 Job”作为两个独立条件。实际宿主不允许 breakaway 时应给出明确失败，不能退回只设置 `CREATE_NO_WINDOW` 后宣称独立运行。
- API 不应持有 Worker Job 的唯一句柄；Worker 不应让关键句柄被后代无意继承。自持 Job 的创建/加入必须早于创建业务子进程。
- 采用 PID + 精确创建时间 + exe + 应用注册 nonce；拒绝核验不明的进程控制。只有心跳超时不得判定死亡或释放 reservation。
- 保留“资源锁释放”和“整个进程树退出”两个条件。该探针是在确认全部成员退出后测试锁重获，**没有证明内核释放锁与清理全部成员是原子的**。正式 Supervisor 仍需 reservation / 对账阻止清理窗口内提前派发。
- 正式恢复查询可以重新读取持久身份，不依赖旧 `Popen` 对象；本轮 adopter 仅证明核验原语可用，未实现 Task / Run / Experiment 恢复逻辑。
- JSONL、日志直接落盘在父进程退出后可继续工作；事件补偿、SQLite 投影、终态一致性仍属于后续任务。

## 7. 复现方法

从仓库根目录运行，只依赖 Windows 与上述 Python。使用新的输出目录；脚本拒绝覆盖已有目录：

```powershell
$probePython = 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe'
$probeOutput = Join-Path $env:LOCALAPPDATA ('CellInsightWorkbenchValidation\' + [guid]::NewGuid().ToString('N'))
& $probePython -B workbench_tests/windows_probe.py --repeats 3 --output $probeOutput
$LASTEXITCODE
Get-Content -LiteralPath (Join-Path $probeOutput 'summary.json')
```

预期：退出码 0，`tests=21`、`failures=0`、`errors=0`、`success=true`；每个 case 的 `cleanup.json` 均确认登记身份及 Job 成员退出，正常通过时 `actions=[]`。不能只看最后一行 `OK` 而忽略环境、缺测宿主和脚本版本。非 Windows 运行会拒绝执行，不将 skip 当 PASS。

脚本用约 50ms 轮询和有界超时等待证据；fake host 最多运行 45 秒，子进程 40 秒，Worker 在 start 等待结束后 fake 执行段最多 35 秒，防止 runner 中断后无限存活。此上限是测试防护，不是产品超时策略。单次三轮运行约生成 60MiB 测试日志，默认写到仓库外。

以上命令只复现首轮基线；包含普通终端及已选发布方式的完整补验入口见 §10.6。每次另存输出，不修改已有成功样本。

## 8. 未解决风险与尚未验证项

| 项目 | 状态与剩余验证 |
| --- | --- |
| 普通终端与发布宿主 | **已由 §10 补验更新。** 已选经典 PowerShell / 一次性隐藏启动契约通过；默认 Windows Terminal、其他宿主和最终包装变化仍需重跑 |
| 全树隐藏窗口 | 仅主 Worker 的 `GetConsoleWindow()==0` 已断言；实际出现 conhost，但未检查每个子进程 HWND / 可见性。不能声称整个 multiprocessing 树都没有窗口；正式 spawn 接入需补验 |
| 任意运行中新增后代 | 本轮在固定测试树就绪时枚举 Job，并核验这些成员退出；未实现持续 Job 成员追踪或证明真实 Pipeline 后续任意子进程行为 |
| 安全停止与恢复训练 | **NOT RUN。** fake `os._exit(0)` 不验证 Checkpoint、optimizer/scaler 状态、SIGTERM 语义、取消边界、恢复 Run |
| CUDA / GPU UUID / DataLoader | **NOT RUN。** 锁针对测试文件模拟单 GPU key，没有占用 GPU。标准库 multiprocessing spawn 不是 PyTorch DataLoader 兼容性证明 |
| 真正 API 重启与调度对账 | **NOT RUN。** 没有 FastAPI/Uvicorn 服务、SQLite、队列、reservation 或任务状态机；adopter 只核验旧进程 |
| 自然 PID 回收 | 用伪造创建时间/替换 PID 的负测覆盖拒绝路径，未强迫系统自然复用 PID；晚期历史查询保持 fail-closed，不误控 |
| 文件权限与信任 | 本地同用户测试目录；未验证跨账户、管理员切换、杀毒拦截、远程文件系统或正式控制目录 ACL |
| 持久性故障 | 未验证磁盘满、断电、睡眠/注销、机器重启、JSONL 尾行撕裂与损坏恢复；本轮连续 JSONL 不等于断电持久性保证 |

## 9. 首轮改动边界

仅新增上述五个 `workbench_tests` 脚本和本报告。没有创建 `workbench/`、前端项目或 API，没有安装依赖、导入模型、启动训练或服务。原有 `docs/WORKBENCH_ARCHITECTURE.md` 保持不变，其本轮前后 SHA-256 为 `5B0607D449B89D51C3F94042826DED32B2D169B38041BDA50939A066C93B1CCD`；既有受版本控制文件无改动。

首轮完成 fake Worker 实测并保留宿主覆盖缺口；本次补验见下节。两个轮次都未进入后续实施任务。

## 10. G0 补验：普通 PowerShell 与拟发布启动方式

### 10.1 首发启动契约与通过范围

本次将首发 OS 支持契约明确为两个入口，均使用同一解释器、Worker 自持 Job / 锁、参数数组、固定 cwd、日志直落盘。这个选择保留 Revision 2 的单 API + 进程内 Supervisor 方向，没有增加常驻 Supervisor。

| 入口 | 本次实际执行的链路 | 已验证行为 |
| --- | --- | --- |
| 普通 PowerShell 终端 | `system conhost.exe → system powershell.exe 5.1 → 前台 & python fake API → 隐藏 fake Worker` | API 正常退出、API 被强制终止、实际关闭终端窗口后，Worker 与子孙继续并持锁 |
| 拟发布入口 | `同一 PowerShell → 一次性 Python bootstrap → 隐藏 fake API → 隐藏 fake Worker` | 入口返回、入口被强制终止、入口仍在启动窗口时控制台被关闭，均不终止已启动的 API / Worker；随后 API 正常或强制退出也不终止 Worker |

普通终端采用微软的经典 Console Host，是明确的首发兼容性范围，不代表本机默认终端或所有 PowerShell 宿主。PowerShell 是命令行应用，Console Host / Windows Terminal 是其显示和输入宿主，属于不同层。[Microsoft Console / Terminal definitions](https://learn.microsoft.com/en-us/windows/console/definitions)

没有创建正式产品入口。`release-launch` fixture 仅模拟已选发布启动边界，不执行服务或训练；它等待 Worker identity 后有一个**测试专用故障闩锁**，正常路径收到 `release.exit.json` 后返回，便于在同一启动窗口注入强制退出和关窗。产品拟采用“API readiness 后返回”，本轮没有实现产品 readiness 或 API 健康检查，也没有把 fixture 的闩锁作为产品能力。PowerShell 返回后的 `console-wait` 仅代替测试中的空闲提示符，记录关窗事件，不做调度。

### 10.2 宿主、flags 与真实关闭判据

| 项目 | 实测/固定契约 |
| --- | --- |
| OS / Python | Windows 11 `10.0.26100`；Anaconda Python 3.13.5 AMD64；解释器路径同 §2 |
| 普通 Shell | `C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe`，Desktop `5.1.26100.9711` |
| Console Host | `C:\Windows\System32\conhost.exe`；显式启动，没有改系统默认终端或注册表，没有使用 `-ForceV1` |
| Console Host 启动 | `CREATE_NEW_CONSOLE | CREATE_BREAKAWAY_FROM_JOB = 0x01000010`；实际核验 conhost 与 PowerShell 均 `in_job=false`，不是只检查 flags |
| Shell 参数 | `-NoLogo -NoProfile -ExecutionPolicy Bypass -File <测试脚本> -Directory <唯一目录> -Kind terminal/release`；Bypass 仅限本次测试进程，没有持久更改执行策略 |
| 发布 fake API | bootstrap 使用 `CREATE_NO_WINDOW | CREATE_BREAKAWAY_FROM_JOB = 0x09000000`，`stdin=DEVNULL`、stdout/stderr 到文件、`close_fds=True`、`shell=False`；实测无控制台且不属于宿主 Job |
| API → Worker | `selected_launch`：`CREATE_NO_WINDOW`，若 API 已在 Job 则显式请求 breakaway，创建失败不降级；本次 API 已脱离 Job，因此 Worker flags 为 `0x08000000` |
| 可见窗口 | 21 个新宿主 case 均 `visible=true`、class=`ConsoleWindowClass`；记录 HWND、owner 精确身份、附着进程身份、原始启动参数 |
| 窗口 owner | 本机 API 实测返回 PowerShell 本身；以实际 PID/create_time 核验，不假定必须返回 conhost PID。实际 conhost 进程另由原始 Popen 句柄观察退出 |

关闭测试只操作新建且核验归属的专用窗口。关闭前确认附着列表仅包含本 case 的 PowerShell 和记录进程，Worker 不在列表；错误 nonce 不得投递窗口消息。之后对唯一 HWND 发送 `WM_CLOSE`，不广播、不按窗口标题模糊匹配。**以下证据全部成立才算关闭成功：**

1. 附着的 fake API / bootstrap / 提示符记录进程，经 `SetConsoleCtrlHandler` 实际收到 **`CTRL_CLOSE_EVENT=2`**，用预开文件写入匹配 nonce、PID 的事件。
2. PowerShell 与记录进程退出；真实 conhost 的独立 `Popen.wait()` 完成；窗口消失。
3. 外部 runner 观察 Worker 身份不变，事件继续增长，三个 Python 子孙继续运行，竞争 Worker 仍无法获得资源锁。
4. 后续结束 Worker，核验其全部已枚举 Job 成员退出，再测试锁重获；不能用 tearDown 补杀掩盖泄漏。

关闭控制台会向附着进程发送 close 事件。[Microsoft CTRL+CLOSE](https://learn.microsoft.com/en-us/windows/console/ctrl-close-signal) 本轮没有用 `GenerateConsoleCtrlEvent` 伪造 close；该 API 只接受 Ctrl+C / Ctrl+Break，不能生成 Ctrl+Close。[Microsoft GenerateConsoleCtrlEvent](https://learn.microsoft.com/en-us/windows/console/generateconsolectrlevent)

### 10.3 最终矩阵与验收结果

时间：**2026-12-11 15:12:02–15:13:46（Asia/Shanghai）**。`--suite all --repeats 3`，共 **42 tests，0 failures，0 errors，103.144 秒**；脚本运行期间和后验哈希核对均一致。

| 组别 | 每轮场景 | 三轮结果 |
| --- | --- | --- |
| 原有基线 | 两种 fake 宿主各正常退出、强制退出、未授权超时；外层 Job 负向对照 | 21 / 21 PASS |
| 普通 PowerShell | 前台 API 正常退出后 Shell 正常退出 | 3 / 3 PASS |
| 普通 PowerShell | 前台 API 强制终止后 Shell 正常退出 | 3 / 3 PASS |
| 普通 PowerShell | 关闭真实控制台窗口，附着 API 随之退出 | 3 / 3 PASS |
| 拟发布入口 | bootstrap 正常返回 → 关闭发起终端 → API 正常退出 | 3 / 3 PASS |
| 拟发布入口 | bootstrap 正常返回 → 关闭发起终端 → API 强制终止 | 3 / 3 PASS |
| 拟发布入口 | 已就绪 bootstrap 被强制终止 → 关闭发起终端 → API 强制终止 | 3 / 3 PASS |
| 拟发布入口 | bootstrap 闩锁期间直接关闭终端 → API 独立存活 → 强制结束 API | 3 / 3 PASS |

新宿主的每个完整闭环都复用原有错误 PID/create_time/exe/nonce 拒绝、锁竞争、陈旧心跳、adopter 核验、大日志、JSONL、Worker Job 清理和锁重获断言；没有只测“子进程能启动”。

整个 42-case 矩阵的重叠子断言统计：

| 证据 | 数量与实际结果 |
| --- | --- |
| 新宿主实例 | 21；PowerShell 与显式 conhost 均不属于 Codex Job；fake API 不属于宿主 Job |
| 正常退出 Shell | 6；Shell 退出码 0，窗口消失，conhost 退出 |
| 真实关窗 | 15；均记录 event 2；PowerShell 退出码 `3221225786`（`0xC000013A`）；实际 conhost 退出码均为 0 |
| 发布入口独立性 | 12；入口与发起终端退出后，API / Worker / 子孙仍活着且资源锁仍排他 |
| 父退出后继续 / 旧身份观察 / 错误身份拒绝 | 各 33 组；序号继续、身份不变，无额外 Worker 被 adopter 启动 |
| 锁竞争 | 111 次拒绝：父退出前、退出后、心跳冻结时各 33，加发布终端退出后 12；锁释放后 33 次成功重获 |
| Worker Job 成员清理 | 36 棵固定测试树，144 个 Python 与 72 个 conhost 成员均核验退出；含 3 个外层 Job 负向对照 |
| 收尾与后验 | 42 个 case 的补杀动作均为空；366 个不同登记身份后验无匹配存活、无查询不确定项 |

这些计数相互重叠，不可相加成独立测试数。退出码和事件是本机实测结果，不将固定退出码作为其他 Windows 版本的通用承诺。

**G0 验收判断：PASS，限 §10.1 已选首发 OS 启动契约。** 宿主验证这一前置条件已补齐；真实 FastAPI、DataLoader、训练安全停止等仍属于原计划后续验收，不因此视为已经实现。用户本轮明确不进入 P1-01，所以没有启动后续开发。

### 10.4 原始证据与例子

最终目录：

```text
C:\Users\CellS\AppData\Local\CellInsightWorkbenchValidation\host_g0_5fe5cfe56c3749f9be22b7f8953e24fe
```

- [environment.json](C:/Users/CellS/AppData/Local/CellInsightWorkbenchValidation/host_g0_5fe5cfe56c3749f9be22b7f8953e24fe/environment.json)：实际平台、runner Job 状态和全部 8 个 Python / PowerShell 脚本 SHA-256。
- [summary.json](C:/Users/CellS/AppData/Local/CellInsightWorkbenchValidation/host_g0_5fe5cfe56c3749f9be22b7f8953e24fe/summary.json)：42 个 case 的逐项观测。
- [post_run_audit.json](C:/Users/CellS/AppData/Local/CellInsightWorkbenchValidation/host_g0_5fe5cfe56c3749f9be22b7f8953e24fe/post_run_audit.json)：脚本一致性、366 个身份后验与各子断言计数。
- [diagnostic_cleanup_audit.json](C:/Users/CellS/AppData/Local/CellInsightWorkbenchValidation/host_g0_5fe5cfe56c3749f9be22b7f8953e24fe/diagnostic_cleanup_audit.json)：三个本次诊断轮次分别核验 15、7、58 个已记录身份，无匹配存活或查询不确定项。

| 文件 | SHA-256 |
| --- | --- |
| `summary.json` | `00ae26dcc83f6fcd7cd1abd7b7a8153a259acbef57f6f1bc7976f59c24a60e0a` |
| `environment.json` | `b25058532b8021d44469fa468efb5b6c360adbf181d74569b36b23b57c107157` |

每个宿主 case 额外保存 `console.launch.json`（完整参数数组/flags/cwd/conhost 身份）、`powershell.version.json`、`shell.identity.json`、各角色 `*.console.json`、`*.console_events.jsonl`、`release.receipt.json` 和 Shell 返回记录。路径均在仓库外。

两个例子，时间均为 UTC，PID 仅供历史关联：

| case | 实测时间线 |
| --- | --- |
| `test_console_close[terminal,repeat=1]` | 07:12:22 建立 conhost 42844、PowerShell 29000，二者均无 Job；HWND 6359370 为可见经典控制台。07:12:23 fake API 32976 收到 event 2，Shell / conhost / 窗口退出；Worker 事件从 3 增至 6，三个 Python 子孙仍活着。07:12:24 强制结束 Worker 后六个已枚举 Job 成员全部退出 |
| `test_bootstrap_console_close[release,repeat=1]` | 07:12:34 建立 conhost 42176、PowerShell 29716；07:12:35 bootstrap 32860 收到 event 2、发起终端退出；隐藏 API 21712、Worker / 子孙继续且锁仍被占用。随后 API 被强制结束，Worker 事件从 7 增至 10；07:12:36 Worker Job 全部已枚举成员退出 |

### 10.5 本次诊断失败与兼容性决策

失败样本保留在同一父目录，没有覆盖成通过：

| 目录 | 结果 | 解释与处理 |
| --- | --- | --- |
| `host_g0_9fc33ef7b8d94a8ebbcd5798d4418711` | 7 tests，7 failures | 直接启动 PowerShell 时 `in_job=false`，但 HWND class 为 `PseudoConsoleWindow`。探针拒绝把这个句柄当成真实终端窗口；没有对其发送 WM_CLOSE。这是关窗证据不足，不是已证明 Worker 存活失败 |
| `host_g0_0293ec4e27394663935e52b936dfad39` | 7 tests，7 failures | 显式 conhost 后实际为可见 `ConsoleWindowClass`，但初稿误假定 HWND owner PID 必须等于 conhost PID；本机实际返回本次 PowerShell 身份。改为核验 owner 必须精确属于本次已登记 PowerShell 或 conhost，并单独等待真实 conhost 退出 |
| `host_g0_851bcb2d616f47599dacc91c13816e7f` | 7 / 7 PASS，20.441 秒 | 宿主诊断闭环通过，收尾补杀为 0；之后补强 conhost Job 归属、独立退出证据和完整参数记录 |
| `host_g0_5fe5cfe56c3749f9be22b7f8953e24fe` | **42 / 42 PASS，最终依据** | 合并基线和宿主矩阵，全部三次重复，脚本哈希一致 |

`GetConsoleWindow()` 在伪控制台中可能只是消息用途的 HWND，不能当作真实 Windows Terminal 窗口。[Microsoft GetConsoleWindow](https://learn.microsoft.com/en-us/windows/console/getconsolewindow) 因此本次**明确固定经典 Console Host 作为首发支持契约**，没有改系统默认终端，也没有把默认宿主失败“修成”通过。默认 Windows Terminal 保持未验证；将来若产品承诺它，需另做真实独立窗口或 tab 的关闭验收。

宿主创建还加入了测试门禁：Shell 发布自身身份/窗口证据后等待匹配 nonce，runner 核验通过才允许启动 fake API。这样宿主预检查失败时不会同时继续启动待验证的 API。所有进程控制继续限定本测试拥有的身份/句柄。

### 10.6 本轮文件与复现

| 文件 | 本轮改动 |
| --- | --- |
| [windows_host_matrix.py](../workbench_tests/windows_host_matrix.py) | 新增真实宿主矩阵、一次性发布链路 fixture、合并基线入口和哈希绑定 |
| [windows_console.py](../workbench_tests/windows_console.py) | 新增控制台快照、close 事件记录、限定归属的 WM_CLOSE、非直接子进程的保留句柄观察；没有持有 Job 句柄 |
| [powershell_host.ps1](../workbench_tests/fixtures/powershell_host.ps1) | 新增测试专用 Shell fixture；前台调用、发布 bootstrap 调用、测试门禁及提示符等待 |
| [windows_probe.py](../workbench_tests/windows_probe.py) | 仅扩展 fake host 的控制台证据与 `selected_launch` flags 策略；原基线保留 |
| [test_windows_lifecycle.py](../workbench_tests/test_windows_lifecycle.py) | 提取宿主启动 hook 和公共“父退出后继续”断言供新矩阵复用；原 21-case 全量回归通过 |
| 本报告 | 更新 G0 结论，保留首轮证据，追加本次支持契约/结果/风险 |

`windows_native.py`、`fake_worker.py`、`fake_child.py` 本轮没有改动。没有修改 `docs/WORKBENCH_ARCHITECTURE.md`，其 SHA-256 仍为 §9 所列值；既有受版本控制业务文件无改动。

从仓库根目录复现。此命令会依次打开和关闭 **21 个测试专用可见控制台**，不操作已有窗口。Worker 按隐藏 flags 启动；未承诺所有 multiprocessing 后代都没有窗口：

```powershell
$probePython = 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe'
$probeOutput = Join-Path $env:LOCALAPPDATA ('CellInsightWorkbenchValidation\host_g0_' + [guid]::NewGuid().ToString('N'))
& $probePython -B workbench_tests/windows_host_matrix.py --suite all --repeats 3 --output $probeOutput
$LASTEXITCODE
Get-Content -LiteralPath (Join-Path $probeOutput 'summary.json')
```

预期退出码 0、`tests=42`、`failures=0`、`errors=0`、`scripts_unchanged_during_run=true`、`success=true`。如仅诊断新宿主，可用 `--suite hosts --repeats 1` 得到 7 个 case，但该单轮结果不足以独立放行 G0。完整三轮约 103 秒、约 144MiB 日志，默认均保存到仓库外唯一目录。

### 10.7 仍然未覆盖的内容

- **默认 Windows Terminal / ConPTY、PowerShell 7 的普通终端、IDE 内嵌终端、远程/跨账户/提权入口**没有据此获得支持承诺；尤其不能把本次伪 HWND 负测说成 Windows Terminal 已通过。
- 本轮 OS 契约不等于正式发布入口、单实例 API、readiness、数据库对账、网络服务已实现。正式 API 启停需在 P1-16 回归；P1-17 若包装改变宿主、flags、路径或句柄策略，必须重验 G0。
- 真实 DataLoader/CUDA、全树隐藏窗口、安全停止/Checkpoint/恢复、任意运行中新后代、断电持久性和资源锁释放与树清理的原子性仍按 §8 保留，不能由 fake Worker 推导通过。
- 本轮只完成 P1-00 的剩余 OS 宿主验证和报告，没有安装依赖、修改业务代码、创建正式发布项目、启动服务或训练，也没有进入 P1-01。
