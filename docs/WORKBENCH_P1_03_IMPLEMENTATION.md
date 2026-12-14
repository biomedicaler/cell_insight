# P1-03：独立 Worker、Windows adapter 与文件握手

日期：2026-12-11。依据：[架构 P1-03 / §5](WORKBENCH_ARCHITECTURE.md)、[G0 已选 Windows 启动契约](WORKBENCH_WINDOWS_LIFECYCLE_VALIDATION.md)、[P1-02 持久化基础](WORKBENCH_P1_02_IMPLEMENTATION.md)。

**范围：正式 Worker 协议运行时，执行器使用测试注入的 fake callable 验证。** 没有接入 Pipeline、CUDA、真实 Dataset 或训练，没有启动 FastAPI / 前端服务或安装依赖。产品入口的 train / asset_prepare 默认执行器明确返回 `EXECUTOR_UNAVAILABLE`；不把 fake 结果描述为真实训练完成。

**状态：P1-03 已实现；独立 Workbench 套件 151 / 151 通过，0 failures / 0 errors / 0 skipped。**

## 1. 已实现文件与边界

| 文件 | 职责 |
| --- | --- |
| [processes/windows.py](../workbench/processes/windows.py) | 固定 Worker 启动、条件 breakaway、非继承 Job、自身加入 Job、限时子树清理 |
| [processes/identity.py](../workbench/processes/identity.py) | PID + 精确 FILETIME + executable 核验；matched / exited / mismatch / unknown；同句柄核验和终止；与可信 Task / nonce / launch 登记交叉检查 |
| [processes/locks.py](../workbench/processes/locks.py) | Worker 持有的 Windows named mutex，CPU / GPU 独立键、非继承、同线程释放 |
| [processes/__init__.py](../workbench/processes/__init__.py) | 进程平台包，无训练依赖 |
| [worker_io.py](../workbench/worker_io.py) | 路径边界、摘要、原子文件、不可变 claim / control / ack / result、JSONL 单写入器 |
| [worker.py](../workbench/worker.py) | 独立执行入口、ready / start 握手、心跳、控制请求观察、执行器调用和结果收尾 |
| [test_worker_io.py](../workbench_tests/test_worker_io.py) | 原子发布、损坏输入、幂等及冲突、大小限制、序号和 fsync 故障 |
| [test_processes.py](../workbench_tests/test_processes.py) | 原生身份与 mutex、固定启动参数、同句柄控制、Job 清理边界 |
| [test_worker_protocol.py](../workbench_tests/test_worker_protocol.py) | 真实隐藏子进程集成测试，仅注入 fake executor |
| [protocol_worker.py](../workbench_tests/fixtures/protocol_worker.py)、[protocol_host.py](../workbench_tests/fixtures/protocol_host.py) | 固定测试执行器 / 假 API 父进程，有限运行时间和限定身份清理 |
| [run_workbench_tests.py](../tests/run_workbench_tests.py) | 增加上述三个测试文件；不运行 G0 可见终端矩阵或旧 Pipeline 套件 |

`src/`、训练/推理/评估入口、P1-02 数据库及 Repository、P1-01 应用、既有协议 DTO 和原 G0 探针保持不变。没有 Task API、队列、Supervisor、数据库启动对账或 WebSocket 接入。应用 health 仍如实保留 P1-01 已接入能力，不能因为新增 Worker 模块就显示训练管理可用。

## 2. Windows 进程与资源所有权

`launch_worker(launch, workspace)` 固定当前解释器绝对路径、当前安装代码根 cwd 和 `-m workbench.worker`，参数只有 workspace / task-id / attempt-nonce。启动前复核磁盘 launch、submission 摘要和受控路径。stdin 为 DEVNULL，stdout/stderr 直接追加到任务文件；`shell=False`、`close_fds=True`，没有 PIPE 或外部自由 argv / module / env 参数。

沿用 G0：始终 `CREATE_NO_WINDOW`；宿主已在 Job 时加 `CREATE_BREAKAWAY_FROM_JOB`，创建失败不降级重试。独立性依赖实际宿主允许 breakaway；本轮不扩大 G0 对默认 Windows Terminal / ConPTY 等宿主的支持承诺。

Worker 自建唯一的 `Local\CellInsightWorkbench.Worker.<task>.<nonce>` Job，配置 kill-on-close，不允许普通后代 breakaway，句柄不可继承。API 不持有 Job 句柄；Worker 生命周期不依赖 API 存活。Worker 主进程始终保留自身 Job 句柄，不能在返回前关闭它自杀；专用入口完成显式收尾后立即 `os._exit(code)`，由 OS 关闭最后句柄。**`run_worker()` 只能在专用子进程调用，不能在 FastAPI / 测试主进程中调用。** [Microsoft Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects)

正常收尾对 Job 成员循环检查，在同一进程句柄上核验仍属于当前 Job 后才终止；不能用枚举出的裸 PID 杀进程。只有 Job 除自身外完全为空才 `cleanup_complete=true`。首次真实测试发现 conhost 随 Python 子进程结束异步退出，其间可能返回 AccessDenied；已修为继续处理其余成员并限时重新枚举。仍不确定的成员超时后报清理失败，不把拒绝访问当作已退出。

### 资源锁决策

正式锁使用 named mutex，键为 `cpu:heavy` 或 `gpu:<canonical UUID>` 的 SHA-256，位于 Windows `Local` namespace。同一 Windows 会话中，即使使用不同 workspace，同键也互斥；CPU Worker 不申请 GPU mutex。句柄不可继承，拒绝同一进程递归获得同资源，必须由获得 mutex 的线程释放。 [Microsoft CreateMutexW](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-createmutexw)

这替换了 G0 fixture 的测试文件字节锁，因此**G0 报告不是新 mutex 实现的直接验证依据**；本轮另外运行真实多 Worker 竞争、父退出后仍持锁、Worker 强停后的锁重获测试。

`WAIT_ABANDONED` 仅表示之前的锁持有线程已死，ready 事件记录 `abandoned_lock`；它不证明旧 Job 子树已完成退出。即使成功获得 mutex，也必须等待后续 Supervisor 的合法 start 授权。清理失败时 Worker 不显式提前释放锁，由自身退出触发 OS 回收；锁回收与整个 Job 子树退出不是跨资源原子操作。P1-04 必须用 reservation / 对账保护这个窗口。 [Microsoft WaitForSingleObject](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitforsingleobject)

本轮不承诺跨 Windows 会话、跨用户调度或恶意进程沙箱。Job 覆盖正常派生的后代，不覆盖另经 WMI / 外部服务创建的进程。

## 3. 文件布局与启动握手

每个 attempt 使用独占目录，避免不同 nonce 的文件混用：

```text
<workspace>/tasks/<task_id>/attempts/<attempt_nonce>/
  submission.json                 # 先发布输入
  launch.json                     # 最后发布，表示准备完成
  worker.claim                    # 整个 generation 只能有一个 Worker 写入者
  identity.json                   # 已建立 Job、取得资源锁后的 ready 身份
  heartbeat.json                  # 独立线程原子替换
  control/<request_id>.json        # 不可变请求
  ack/<request_id>.<stage>.json     # seen/applied/rejected/too_late 分开保留
  execution.claim                 # 执行器进入前，独占一次性 start 授权记录
  events.jsonl                    # 单 generation，单 writer
  stdout.log / stderr.log
  result.json                     # 收尾后不可变结果
```

相较架构中的 Task 级示意目录，这里增加 attempt 子目录。`control/start.<nonce>.json` 的示意落实为按 request_id 的不可变控制文件；nonce / Task / Run 仍是每条文件的必验字段。这样不覆盖先前请求，并保留 seen / applied 的独立证据。本轮没有改变协议 DTO 字段或增加任意代码选择字段。

执行顺序：

1. 后端准备器独占创建目录，校验 launch 路径、版本和摘要，先写 submission，再发布 launch。部分失败目录保留作证据，不能被下一次 prepare 静默认领。
2. Worker 校验 CLI 身份、固定解释器/cwd、launch 和输入；取得本进程精确身份后独占创建 worker.claim。已有 claim 则非零退出，不能覆盖正在运行 Worker 的 identity / event / result。
3. 在任何未来训练模块导入之前设置运行环境，建立 Job、取得正确资源锁，创建事件流，发布 identity 与 worker.ready，启动独立心跳。此时不构造模型或执行训练。
4. 等待有限时 start。只有同 Task / Run / nonce、合法显式 v1 请求才可通过。先持久 execution.claim，再写 start applied ack，然后调用执行器。同请求重读不重复执行，第二个 start 记为 too_late。
5. 超时、错误协议、资源冲突或执行异常不进入成功状态；已认领 attempt 尽量写 failed result。launch 损坏或 worker.claim 冲突发生于认领前时，只记录 stderr 并非零退出，不写另一个 Worker 的结果。

不能用 worker.claim 或 ready 推导“已经训练”，也不能用 execution.claim 替代 SQLite RUNNING/start 授权事务；P1-04 负责先提交授权再投递文件及崩溃对账。

## 4. 持久化、事件和结果顺序

输入要求显式协议版本，拒绝重复 JSON key、NaN / Infinity、错误 UUID / scope、非法路径与 junction。普通 JSON / 单事件上限 1 MiB，submission 上限 16 MiB；每 attempt 最多 256 个控制请求、目录扫描最多 512 项。超过限额失败，不静默遗漏控制。限额后续可评估，但不能靠活跃期间截断历史解除限制。

`launch_digest` 是规范 JSON 去掉自身 digest 后的 SHA-256；train 的 `config_digest` 是 `submission.resolved_config` 的规范 JSON SHA-256，不是整个 submission 文件 hash，也不重复维护 Python 训练参数规则。这里验证输入身份和结构，真实配置有效性由 P1-06 至 P1-08 实施。

原子发布为同目录随机短临时文件 → flush / fsync → 发布。heartbeat 使用 `os.replace`；claim、控制、ack、identity 和 result 使用 `os.link` 的 no-replace 发布，防止 check-then-replace 竞态。相同不可变 payload 可幂等重读/重发，claim 始终只允许一次。Windows sharing violation 有限重试，失败不报成功。**本轮实际验证本地 NTFS；不可变发布要求 hard-link 支持，不降级成可覆盖写。** 短临时文件名还修复了深层中文/空格 attempt 路径中追加长文件名导致的 MAX_PATH 问题，未宣称任意长路径都受支持。

JSONL 写入锁串行分配 source_seq，从 1 递增；已有 events 文件不由新 Worker 继续追加。写入异常使该 writer 失效，不能在潜在半行后继续。最终关闭事件流时 flush / fsync，并在关闭后读取 final_source_seq，防止遗漏并发最后一个事件。心跳包含独立 heartbeat_seq 与当前 last_source_seq，不占用事件序号。

结果发布顺序为：执行器结束 → 停止心跳 → 确认 Job 子树清理 → 关闭/fsync JSONL 与日志 → 写不可变 result → 释放已安全收尾的资源锁 → OS 退出。任何收尾失败都不能产生 success；result 携带 cleanup_complete、final_source_seq、outcome 和错误摘要。

`result.json` 仍不是 OS 退出证明。根进程核验接口区分 exited / mismatch / unknown；控制接口先将候选文件与可信登记的 Task / Run / nonce / PID / FILETIME / executable / cwd / launch digest 逐项比对，再在同一 OS 句柄上控制。`terminate_worker()` 只报告经过核验的根进程终止，后续服务还需确认完整树退出，不能因此直接释放数据库 reservation。

## 5. 停止与执行器边界

`WorkerContext.poll_controls()` 只观察请求并记录 seen。`apply_stop()` 必须由执行器在其真实一致性边界显式调用，写 applied ack 和事件后退出执行。要求保存却没有已提交 checkpoint ID 时失败，不能伪造保存成功。尚未开始执行时可直接确认边界取消，并明确未创建 checkpoint。

force 请求在 Worker 内记录 rejected，不生成安全边界 applied；真正强停由经过身份核验的 OS controller 完成。执行自然结束早于 stop applied 时记录 too_late。没有 pause / resume-in-process 接口。

本轮 fake executor 的边界停止只验证文件和状态语义，**不是已经支持 Pipeline 安全停止或 Checkpoint 恢复**。当前运行时通过 Python 内部 callable 注入测试执行器；产品 launch、CLI 和 HTTP 均不能选择任意脚本或导入路径。产品默认执行器未实现，会明确失败。

## 6. 验收与测试记录

```powershell
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

2026-12-11，在现有 Windows 11 / Python 3.13.5 / `cellspace_wsy` 环境执行，最终 **151 tests，0 failures，0 errors，0 skipped**，测试框架记录用时 **22.123 秒**。

| 测试集合 | 数量与结果 |
| --- | --- |
| P1-01 / P1-02 既有六个测试文件 | 104 / 104 PASS |
| test_worker_io.py | 18 / 18 PASS |
| test_processes.py | 13 / 13 PASS；包含真实原生身份/mutex与同句柄错误路径 mock |
| test_worker_protocol.py | 16 / 16 PASS；包含真实隐藏 Worker、父进程、子孙进程及固定正式 CLI |

`git diff --check` 通过。架构文档 SHA-256 仍为 `5B0607D449B89D51C3F94042826DED32B2D169B38041BDA50939A066C93B1CCD`；G0 `host_g0_5fe5cfe56c3749f9be22b7f8953e24fe/environment.json` 的 8 个脚本 hash 全部匹配。最终测试完成时所有本轮登记的测试进程均已退出，临时测试目录正常清理。

| 验收项 | 实际验证 |
| --- | --- |
| 未授权不执行 | ready 超时退出，无执行标记；非法版本 / nonce / launch / config digest 无法进入 fake executor |
| 同 attempt 至多一次执行 | request 重发、第二 start、重复 Worker，原 Worker 的身份/结果不被覆盖 |
| 父进程与锁独立 | 假 API 正常/强制退出后，Worker 身份不变、心跳/事件增长，资源仍被占用 |
| Job 正常与异常收尾 | 子/孙/multiprocessing spawn 进程；result 发布前观察其已退出且 Job 仅剩自身；强停 Worker 触发 kill-on-close |
| 资源互斥 | 同随机 GPU UUID 两 Worker 不能同时进入执行段；CPU 使用独立 mutex；强停后锁可重获，无实际 GPU 运算 |
| 安全拒绝错误身份 | 错 FILETIME / executable / nonce 不得控制目标；访问不确定不当成退出 |
| 日志与序号 | 中文、大 stdout/stderr 直接落文件；JSONL 序号完整，final_source_seq 匹配，heartbeat 独立 |
| 停止和异常 | boundary seen/applied/result、force 不伪 ack、无 checkpoint 不假保存；坏执行器返回或吞掉取消异常不能 success |
| 正式入口 | 实际固定 `-m workbench.worker` 启动、合法 start 后报告 EXECUTOR_UNAVAILABLE，无训练执行 |
| 既有边界 | P1-01 / P1-02 回归；fake 结果发布前检查未导入 src / torch / sqlite3；G0 8 个脚本保持原 hash |

进程测试只控制本轮创建并登记精确身份的隐藏进程。复用未修改的 G0 fake_child fixture 构造固定子树，不打开普通终端、不操作用户已有窗口。所有 fake 执行器有有限运行时间；测试收尾核验已登记子孙退出后才清理临时目录。完整 G0 宿主矩阵本轮未重跑。

## 7. 后续风险与下一项

- **下一项 P1-04**：Task Supervisor、singleton、reservation / start 事务、launch 各崩溃窗口及重启对账。本轮没有自动调度和后台启动服务，不代表 G1 完成。
- P1-05 才导入 JSONL / SQLite 游标并提供 REST / WS。Worker 只写文件，不连接 SQLite，不等待浏览器消费。
- 真实 DataLoader / CUDA / 模型、任意长期动态子树、全树隐藏窗口、机器重启/注销/休眠、磁盘满/断电及杀毒软件长期锁文件尚未验证。
- P1-12 接入真实执行器时须保留已创建 Pipeline Run 的绑定供取消/失败结果查询，并确认执行器自身线程/子进程已停止产出。本轮只有 fake 成功返回绑定与协议级取消，不声称真实训练结果完整性。
- 文件检查没有持有防同用户恶意替换的路径句柄；hash 与不可变发布协议不构成权限隔离或环境/源码归档。资源 mutex 不替代数据库 reservation 和完整子树退出证明。
- 支持范围沿用 G0 经典 PowerShell / 已选隐藏发布链路；本轮新 adapter 的 fake 集成在当前 Windows / Codex 启动宿主验证，最终发布包装仍需 P1-16 / P1-17 回归。
