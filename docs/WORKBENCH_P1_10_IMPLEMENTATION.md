# P1-10 Checkpoint 原子提交、pin 与资产准备

日期：2026-12-11（Asia/Shanghai）。依据：[Phase 1 实施计划 §11.6](WORKBENCH_ARCHITECTURE.md#116-p1-09-至-p1-13真实-pipeline-的最小接入)。

本轮实现 Checkpoint 完整版本提交、基础可信权重登记、CPU asset_prepare Task、独立 bundle pin 和资产查询。没有开放真实训练 Worker，没有进入 P1-11 的训练安全停止，也没有实现 P1-13 恢复 Run API。验证使用临时文件、合成 CPU 小模型和隐藏 CPU 资产 Worker；未启动用户数据训练、GPU 训练、监听服务或依赖安装。

## 1. 实现状态与文件

| 状态 | 内容 |
| --- | --- |
| 已有实现并复用 | `CheckpointManager` 保存/加载和 best/latest 查找；`weight_loading.load_model_weights`；P1-03 Windows Worker/Job/CPU mutex；P1-04 Task 状态与退出核验；P1-05 JSONL/SQLite 重放；P1-09 本地 sink |
| 本轮已实现 | 原子文件写入、完整版本 manifest、LoRA adapter + 完整包装模型状态、best 引用快照、checkpoint committed 事件、CPU pin、后台 bundle 校验、资产 API |
| 本轮已验证 | CPU 普通模型保存/加载/恢复；故障注入与并发读；不完整产物拒绝；LoRA 结构替身；真实 Windows CPU Worker 的登记和再次 pin 闭环 |
| 尚未验证 | 真实 PEFT/LoRA 模型组合、CUDA 训练、物理跨盘设备矩阵、硬断电后的介质持久性、大模型规模下的 IO 开销 |
| 后续拟建 | 训练安全停止 P1-11；真实训练 Worker P1-12；恢复 Run 与血缘检查 P1-13；版本归档和垃圾回收属于后续资产管理 |

主要文件：

| 文件 | 职责 |
| --- | --- |
| [src/utils/atomic_files.py](../src/utils/atomic_files.py) | 同目录临时文件、flush/fsync、`os.replace`，失败时保留原目标 |
| [src/training/checkpoint_bundle.py](../src/training/checkpoint_bundle.py) | 无 torch 依赖的 manifest、路径、hash、完整性与 Checkpoint 版本解析 |
| [src/training/checkpoint_manager.py](../src/training/checkpoint_manager.py) | 写完整版本后更新 CLI 文件名；加载校验版本、base / adapter 和 best 引用 |
| [src/utils/run_record.py](../src/utils/run_record.py) | 输入/解析 YAML、Run JSON 采用原子文件发布 |
| [src/training/execution_hooks.py](../src/training/execution_hooks.py)、[src/pipeline/base_pipeline.py](../src/pipeline/base_pipeline.py) | 保存成功返回后发出 `artifact.committed`；保存失败不发出该事件 |
| [workbench/artifacts.py](../workbench/artifacts.py) | AssetInput、静态资产检查、后台验证器、登记/pin 创建与只读元数据查询 |
| [workbench/adapters/asset_prepare.py](../workbench/adapters/asset_prepare.py) | 固定 CPU Worker 适配器，复制/校验/发布，完全不反序列化权重 |
| [workbench/events.py](../workbench/events.py) | 异步 bundle 核验完成后，事务性登记 COMMITTED / pinned 与消费游标 |
| [workbench/api/artifacts.py](../workbench/api/artifacts.py) | 本地 session 边界内的基础资产 API |
| `workbench/worker.py`、`supervisor.py`、`app.py` | 只开放固定 asset_prepare 分派；训练仍关闭；阶段标识更新为 P1-10 |
| `workbench/preflight_helper.py` | Checkpoint / bundle / 原子文件 / Run record 加入训练 Preflight 源码指纹 |
| `tests/test_checkpoint_commit.py`、`workbench_tests/test_artifact_pin.py` | 本轮故障与集成测试；现有事件/阶段断言及 Workbench runner 同步更新 |

未新增数据库表、迁移、模型管理 CRUD、通用依赖图或前端项目。原架构文档和 defaults.py 未改动。

## 2. Checkpoint 发布顺序与目录

```text
<run>/checkpoints/
  best_model.pth                         # 保留原 CLI 文件名，原子替换
  checkpoint_epoch_0001.pth              # 保留原周期文件名
  checkpoint_versions/
    .pending-<version>/                  # 未发布，不能登记为 COMMITTED
    <version>/
      manifest.json                     # 完整性清单
      best_model.pth 或 checkpoint_epoch_0001.pth
      adapter/                          # LoRA 才有
        adapter_config.json
        adapter_model.bin 或 adapter_model.safetensors
      base_state.pth                    # LoRA 完整包装模型状态，含真实 base 参数
      best/                             # 周期 checkpoint 引用的 best 快照（若存在）
        manifest.json                   # 新版 best 的完整清单
        best_model.pth
        ...                             # 该 best 所需的 adapter/base
```

保存先分配新 UUID 版本，只在其 pending 目录写文件；每个普通文件使用同目录临时写入、flush/fsync，再替换目标。LoRA 的 save_pretrained 也只写 pending，失败直接失败，不再静默回退成另一种 Checkpoint 格式。adapter/base 缺失时不会发布版本。

所有成员 hash/size 生成后写 manifest，校验所需成员，再将文件 fsync。Windows 对 fsync 的文件句柄采用可写打开方式。pending 目录 rename 为正式版本后，才从完整版本原子更新 best / 周期 `.pth`，然后设置 `last_commit`、执行原周期别名清理并返回。Pipeline 在成功返回后才发出 committed 事件。

读者在旧 best 被替换前仍读取完整旧文件；若 Windows 文件共享模式拒绝替换，保存失败，旧 best 保留。新版文件包含 `commit_version`，`load_checkpoint` 会解析对应版本、验证 manifest 与 alias 的 hash 一致后加载。并发覆盖若与读者观察相冲突会明确报错，不混合两个版本。

崩溃/写盘失败可能留下 pending 或已经完整但未登记的版本；不会凭目录存在将其登记为 COMMITTED，也不自动重试覆盖原 attempt。目录原子可见性不等于对所有磁盘控制器/硬断电行为作持久性保证。

### 兼容性与引用

- `save_checkpoint` 仍返回原 best/周期 `.pth` 路径；`find_best_checkpoint`、`find_latest_checkpoint` 的命名和查找不变。既有 epoch / optimizer / scheduler / additional_info 字段保持原含义。
- 没有 `commit_version` 的旧可信 checkpoint 仍走既有加载路径；不因此声称它拥有完整 bundle。原 CLI CPU Checkpoint 保存、下一 Run 恢复及预测加载回归通过。
- 新版 Checkpoint 经 CheckpointManager 加载时需要其 manifest/版本成员。迁移新版产物应复制完整版本或使用 pin；只复制根目录新版 `.pth` 不构成可验证 bundle。旧单文件加载仍支持。
- 非 best checkpoint 将所指 best 版本按 manifest 成员复制到自身 `best/`，不复制目录里的未登记杂项。best 自引用写为自身文件名，不形成周期快照链。加载后 best 引用解析为当前 bundle 内的绝对路径，整体搬移仍成立；后续 best 覆盖不会改变此前周期快照的 best。
- LoRA 的 `base_state.pth` 保存当前包装模型完整 state_dict，包含真实 base 参数，避免只记录可能已经变化/缺失的外部 pretrained 路径。加载到已按原配置构造的包装模型后再加载 adapter；真实 PEFT 组合仍为 **UNVERIFIED**。旧 LoRA checkpoint 的原加载接口保留，但缺失完整 bundle 的旧 LoRA best 不会被静默打包为可验证引用。

### 保留策略的明确边界

**本阶段 `max_checkpoints` 清理根目录周期别名；`checkpoint_versions` 保留完整历史版本，尚无自动 GC。** best 别名保留，原 `find_latest` 的周期窗口不变。这样迟到的 JSONL 消费与正在 pin 的版本不会被训练清理提前移除，但磁盘占用可能持续增长，不能把 `max_checkpoints` 解释为整个版本档案的存储上限。

这是本轮为保证重放和 pin 一致性采用的保留选择，尚未实现引用感知回收。上线长训练前应结合磁盘配额和后续归档/GC 处理；没有隐藏自动删除。独立 pin 放在工作区 artifacts 下，始终不属于 Pipeline 的周期清理范围。

## 3. Manifest 与 pin

manifest 格式为 `cell-insight-bundle-v1`，包含 format、complete、version、kind、entrypoint、use_lora、files、runtime_compatibility。每个成员只有相对 path、size_bytes 和 sha256。拒绝重复 JSON 键、重复/大小写冲突路径、路径穿越、设备名、链接/junction、非有限值及未知字段。

当前界限：manifest 最多 1 MiB，成员最多 256 个，bundle 总成员大小最多 32 GiB。LoRA 必须含 base_state、adapter_config 和至少一种 adapter 权重文件。`runtime_compatibility` 仅能为 `UNVERIFIED` 或 `NOT_CHECKED`，字节完整性检查不能声明运行兼容性已验证。

```text
<workspace>/artifacts/pins/<asset_task_id>/
  .pending-<attempt_nonce>/
  <attempt_nonce>/
    manifest.json
    <manifest 内的相对成员>
```

pin 在 CPU Worker 中执行：校验固定请求的 manifest hash 和全部成员 → 逐个复制到目标工作区 pending → 比对复制中的每个成员 hash → 再次验证源 bundle 和目标 bundle → 在目标目录的同一父目录内 rename → 发事件。源路径可以处于另一卷；不会把源文件跨卷 rename 当成原子提交。本轮验证了“复制后本地发布”的调用边界，未实测第二块物理卷。

pin 保留相对布局和完整成员，包括 adapter/base/best；复制过程源版本发生变化即失败。原始 source 删除后，已提交 pin 仍可验证和再次 pin。不覆盖已发布 pin；用户同一个 Idempotency-Key 返回同一 Task。

对普通可信权重，`mode=weights` 仅复制 bytes、前后校验 hash，生成 kind=weights bundle，`runtime_compatibility=UNVERIFIED`。它不会被当作可 full resume 的 checkpoint，不构造模型、不调用 torch.load、不下载文件。

## 4. Task、事件与数据库事务

登记/pin 创建 `asset_prepare` Task，**不创建 Run 或 Experiment**，固定使用已有 `cpu:heavy` 槽；不能传入 GPU、shell、Python module 或执行器。Task 复用 CREATED → PREFLIGHT → QUEUED → RUNNING → FINALIZING → COMPLETED / FAILED / CANCELLED / INTERRUPTED 的现有生命周期与 Windows Job/进程身份核验。

静态资产 Preflight 检查请求、可信声明、本地路径存在和 CPU 槽。内容 hash 校验在 Worker 执行，期间不占 SQLite 写事务。Worker 按块轮询停止请求，发布前可取消；资产任务不提供“保存训练 checkpoint 后停止”。目录发布后的停止请求不能撤销已经提交的资产，沿用 Worker 的 too_late 语义。这不构成 P1-11 的训练安全停止实现。

`artifact.committed` 的 path 指向小型 manifest，sha256/size_bytes 描述 **manifest 本身**；实际成员大小与 hash 在 bundle_manifest 中。常规训练事件可以携带托管目录内绝对路径，由导入器转换为工作区相对路径；必须位于当前训练 attempt 内。asset_prepare 的输出必须精确属于该 Task/attempt 的 pin 目录，provenance 必须匹配冻结输入。

P1-05 的原小文件报告导入仍保留；bundle 使用最多两个后台校验线程。actor 只读取有 1 MiB 硬限制的 manifest，轮询大文件校验结果，不等待完整 hash。等待期间保留事件游标，提交前面的合法事件；进程已经退出时维持 FINALIZING 和资源 reservation，直到 final_source_seq 全部消费或明确失败。后台校验有 120 秒协作时限，关闭时发取消信号；单次 OS IO 阻塞仍不能保证即时打断。

成员完整性通过后，在短 SQLite 事务内一起写 task_events、artifacts 和消费游标。只有这个事务后 API 才看到 COMMITTED；asset_prepare 产物同时置 pinned=1，训练普通版本 pinned=0。API 重启可以从同一 JSONL 重新校验，不依赖内存 future 作为提交证据；重复事件不会重复建资产。

pin 的 `run_id=null`，metadata 保留 source_artifact_id / source_ref / source_sha256。将 pin 的来源 Run 与恢复 Run 血缘关联交给 P1-13；本轮不绕过 `_check_lineage`，也不声称恢复 Run 创建已可用。没有新增 run_artifacts 或通用 artifact_dependencies 表。

文件提交后事件写入失败时，Task 失败，可能保留未登记的完整目录；不会伪造完成事件。日志仍由 Worker stdout/stderr 与 EventWriter 管理，Run YAML/JSON 采用原子文件写入；Worker result.json 仍由原协议在事件持久化、Job 清理后写入，CheckpointManager 不代写 Task 终态。

## 5. 实际 API

所有端点继承既有 session、Host/Origin、readiness 与 no-store 边界；没有新增任意文件下载接口。

| API | 行为 |
| --- | --- |
| `POST /api/v1/artifacts/register` | 必须有 Idempotency-Key；输入 mode（weights/bundle）、绝对 source、expected_sha256、trusted=true；返回 CREATED asset_prepare Task |
| `POST /api/v1/artifacts/{id}/pin` | 必须有 Idempotency-Key；从已登记 COMMITTED bundle 构造固定输入，返回新 CPU Task |
| `POST /api/v1/tasks/{id}/submit` | 复用原接口启动资产任务，expected_version 必填 |
| `GET /api/v1/artifacts?run_id=...&limit=...&offset=...` | 有界分页元数据查询，limit 最大 500 |
| `GET /api/v1/artifacts/{id}` | 查询状态、pinned、manifest、provenance；明确返回 `verified_at_commit_not_rechecked_by_get`，不在每次 GET 重新扫描大文件 |
| 既有 Task / WS / Logs API | 查看资产任务状态、事件和日志，终态仍需进程与退出证据 |

示例登记 body（sha256 必须是所选文件的真实摘要，可使用既有 Preflight 权重观察结果）：

```json
{
  "mode": "weights",
  "source": "C:/models/local_weights.pth",
  "expected_sha256": "<64 位实际 SHA-256>",
  "trusted": true
}
```

health 的 stage 为 P1-10，新增 `asset_preparation` 能力；`training_execution=false` 与原训练执行 gate 不变。原 `worker_execution` 字段仍不表示完整训练执行已开放。没有启用 GPU 任务或真实训练适配器。

## 6. 验证结果与复现

| 测试组 | 最新结果 | 覆盖 |
| --- | --- | --- |
| `tests/test_checkpoint_commit.py` | **11/11 通过**，1.839 秒 | 普通/旧格式加载，版本搬移，磁盘满、原子替换拒绝、并发 best 读、best 引用隔离、周期别名清理、LoRA 结构缺件与失败无回退、Run JSON 原子性 |
| `tests/test_execution_hooks.py` | **14/14 通过**，5.448 秒 | 原事件等价性回归；新增真实 CPU Pipeline 保存后发 Checkpoint 事件、manifest 可验证，保存失败无事件 |
| `tests/test_configuration.py` | **22/22 通过**，3.236 秒 | 原配置链路及实际 CPU 保存/下一 Run 恢复 |
| `tests/test_pipeline_contracts.py -k checkpoint` | **2/2 通过**，0.231 秒 | 已有权重加载和真实 Checkpoint 的预测 CLI，无下载 |
| `workbench_tests/test_artifact_pin.py` | **14/14 通过**，7.053 秒；纳入 Workbench runner | pin/复制变动/磁盘失败/缺件/路径/重复 manifest 键；17 MiB bundle 后台验证不阻塞；真实隐藏 CPU Worker 登记与再次 pin，原 source 删除后仍完成 |
| `tests/run_workbench_tests.py` | **453/453 通过**，104.698 秒，0 失败/错误/跳过 | 全部既有 Workbench 行为与新增资产测试；不包含真实训练 |

LoRA 测试用 AdapterFixture 替身验证文件结构/失败语义，不代表真实 PEFT 训练恢复通过。跨卷测试核对源只读复制、目标同目录 rename 的路径，没有把同卷测试标为物理跨盘实测。所有业务数据均为临时目录中的合成内容。

仓库根目录 PowerShell：

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_checkpoint_commit.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_execution_hooks.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_configuration.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_pipeline_contracts.py -k checkpoint -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

## 7. 验收与剩余风险

P1-10 完成。本轮最终测试集合共 **502 项通过**（453 + 11 + 14 + 22 + 2；资产专项已计入 453，不重复计数）。

- 完整版本与独立 pin 才可通过验证登记；半产物、缺 adapter/base、hash 不匹配、源版本变化均拒绝。COMMITTED 仅代表文件完整性，不能替代模型/优化器/RNG 兼容验证。
- 本地可信文件声明不是恶意权重扫描；Web 和资产 Worker 不反序列化权重，原可信 CLI 的加载信任边界保持原样。
- 新版 bundle 要整体保留/搬移；不可变版本暂不 GC，LoRA 完整 base 以及每个周期的 best 副本会增加磁盘与 IO 成本。这是当前存储限制，长训练上线前须处理容量和回收策略。
- 文件系统上的“不可变”指本服务从不覆写正式版本，不防止同用户手工篡改。GET 返回的是提交时验证状态；新的 pin 会重新校验，未来恢复入口也必须重检。
- 后台校验线程和 hash 时限约束控制队列负担，但不能保证受损设备上的 OS IO 即刻响应；真实大模型/物理卷测试仍待补充。

下一项为 **P1-11：安全停止与取消 outcome**。本轮未开始该任务，未提供进程内暂停。
