# P1-13：full / weights-only 恢复 Run 与基础结果 API

验证日期：2026-12-14。承接 [P1-12](WORKBENCH_P1_12_IMPLEMENTATION.md)，对应 [Phase 1 计划 §11.6](WORKBENCH_ARCHITECTURE.md#p1-13-恢复-run-与结果查询)。

## 1. 本轮范围与状态

本轮实现已选择 Checkpoint pin 的 full / weights-only 恢复、新 Run/Task 血缘、基础 Run 结果/配置/环境查询，以及 Experiment 分组/归档。继续复用共享 runner、既有 Pipeline 恢复逻辑、Preflight、CPU pin Worker、SQLite 单写入协调和九状态 Task；没有创建前端、安装依赖或启动监听服务。

| 分类 | 内容 |
| --- | --- |
| 已有实现，继续复用 | `validate_resume_config`、`BasePipeline._load_pending_checkpoint / _restore_training_state`、Checkpoint bundle、pin 任务、受控 Worker、JSONL 和退出证据 |
| 本轮实现 | 恢复服务/受限 Checkpoint 检查、冻结恢复输入、Worker 私有 bundle 副本、请求幂等、父 Run/pin/源 artifact 关联；Run/Experiment API；非有限结果转换 |
| 已验证 | CPU G3 train→stop→pin→full resume→结果查询；连续训练与恢复等价对照；共 616 项不重复回归测试通过 |
| 尚未验证 | GPU/CUDA RNG/AMP/compile、真实 PEFT/LoRA、全部 Cellpose 组合；不以 CPU 测试代替这些组合 |
| 后续拟建 | P1-14 前端、P1-15 训练工作区、完整 G4/G5；历史 Run 导入和复杂实验比较仍不在本轮 |

本轮训练仅使用临时合成图像、CPU 和已有环境。HTTP 测试采用进程内 TestClient，Worker 是隐藏的真实 Windows 子进程。未运行用户数据/GPU 训练，未修改 defaults 或架构计划，未提交 Git commit。

## 2. 改动文件和依赖

| 文件 | 本轮职责 |
| --- | --- |
| [workbench/resume.py](../workbench/resume.py) | `ResumeInput`、选定 pin 的来源核对、父配置继承、恢复准备、幂等创建；API 进程不导入 torch |
| [workbench/resume_validation.py](../workbench/resume_validation.py) | 在有超时/容量限制的 Preflight helper 和持资源锁的 Worker 中，检查 bundle、受限加载、恢复状态与配置兼容 |
| [workbench/preflight.py](../workbench/preflight.py)、[preflight_helper.py](../workbench/preflight_helper.py)、[environment_probe.py](../workbench/environment_probe.py) | 冻结恢复描述/检查结果；submit/dispatch 重检；普通配置不能仅凭填写 load_checkpoint 绕过 pin；保存环境观察 |
| [workbench/adapters/training.py](../workbench/adapters/training.py) | 执行前再次核验恢复包，复制全部成员到 attempt 私有目录；托管 path 差异留痕；调用原 runner |
| [workbench/repository.py](../workbench/repository.py)、[supervisor.py](../workbench/supervisor.py) | 短事务中的幂等 Run/Task 创建、pin 来源血缘核对、环境快照、Experiment/Run 组织操作 |
| [workbench/runs.py](../workbench/runs.py)、[api/runs.py](../workbench/api/runs.py)、[api/experiments.py](../workbench/api/experiments.py)、[app.py](../workbench/app.py) | 基础查询、归档/分组、恢复 HTTP 接口、P1-13 health 能力 |
| [workbench/artifacts.py](../workbench/artifacts.py)、[adapters/asset_prepare.py](../workbench/adapters/asset_prepare.py) | 实际训练长路径 pin 的存在性检查；来源路径按原请求保留，避免 Windows 大小写规范化误判来源不一致 |
| [src/pipeline/base_pipeline.py](../src/pipeline/base_pipeline.py) | 仅将恢复入口/最佳 Checkpoint 的存在性检查接入既有内部长路径 IO；不改变训练算法和恢复步骤 |
| [workbench_tests/test_resume_run.py](../workbench_tests/test_resume_run.py)、[test_run_results.py](../workbench_tests/test_run_results.py) | 恢复/G3、API、组织与结果边界测试；纳入 [完整 Workbench 入口](../tests/run_workbench_tests.py) |

数据库沿用既有七张表和 v1 migration。没有修改已应用的 migration，也没有增加循环外键或未来阶段的空表。组织操作经过 Supervisor actor；Web/helper/Worker 不跨文件 IO 持有数据库写事务，Worker 不写 SQLite。

## 3. 选定版本、pin 与恢复创建

使用明确的两步资产流程，避免在 HTTP 请求内隐藏地复制大型 Checkpoint：

1. 查询源 Run 的 artifact，选定具体 COMMITTED Checkpoint。
2. `POST /api/v1/artifacts/{source_artifact_id}/pin` 创建既有 CPU pin Task，再显式 submit。等待任务完成，取得该任务生成的 COMMITTED pinned checkpoint artifact ID。
3. `POST /api/v1/runs/{parent_run_id}/resume`，传入这个 **pin ID**、`mode`、用户 overrides 和可选 Experiment/priority，携带 `Idempotency-Key`。
4. 服务核对 pin 的 source_artifact_id、source_sha256、版本以及源 Run，执行 Preflight。通过后原子创建新的 CREATED Run/Task；再显式 submit。

未 pin 的源 artifact 返回冲突，提示先执行 pin，不悄悄替换为其他 pin/latest。来源属于其他 Run、pin 非 COMMITTED、pin 内容变化、配置冲突或证据缺失均不会创建可执行恢复任务。已经创建后发生的 pin 变化仍会在 submit/dispatch 重检时拒绝；submit Preflight 失败按既有状态机进入 FAILED，不生成 Worker attempt。Worker 执行前再核对并复制完整 bundle。

新 Run 的 `parent_run_id` 指向源 Run，`resume_artifact_id` 指向使用的 pin；`input_snapshot.resume` 记录原始 source_artifact_id、版本、manifest SHA、模式和请求摘要。pin 的原始 `run_id` 仍为空，保留 asset_prepare Task 的身份，不能通过改写 pin 归属伪造血缘。

幂等摘要覆盖父 Run 和完整恢复请求。相同 key/请求返回同一 Task/Run，即使任务已提交或后端重启；不同请求复用 key 返回 409。事务中再次判定，覆盖并发准备完成的情况；同一逻辑请求可能留下未被引用的输入准备记录，但不会重复创建训练任务或覆盖旧目录。已有 SQL FK 继续保护 parent/pin 引用；本轮不开放硬删除或 GC。

当前产品接口面向已有 Workbench 父 Run 生成并完成 pin 的 Checkpoint。外部/历史 checkpoint 的自动导入、格式转换不在本轮；不完整或依赖 pickle 自定义对象的旧格式明确拒绝，不自动降为 weights-only。原 CLI 的旧格式兼容路径保持原样。

## 4. full 与 weights-only 的边界

继承父 Run 准备记录的 `canonical_authored`，包含其显式 overrides，避免把全部默认值、运行输出路径重新固化成 authored。原父 Run 配置/输出不修改。服务设置 `checkpoint.load_checkpoint` 模式字段，用户不能再用 overrides 改选路径或篡改模式。剩余配置仍走同一 Python resolver 和 `validate_resume_config`。

| 项目 | full | weights_only |
| --- | --- | --- |
| load_weight | true | true |
| load_optimizer / load_lr_scheduler / resume_epoch | true | false |
| 起点 | 保存 epoch + 1，保留全局步数/历史/RNG | epoch 0、全新优化器/scheduler/计数 |
| 优化参数变化 | 既有权威规则拒绝冲突，显式优化类 CLI override 也不绕过 | 允许经正常配置校验后修改 |
| 必需证据 | 完整 saved config、模型状态/LoRA bundle、optimizer、启用时的 scheduler、训练/RNG 状态 | 可不含 optimizer/scheduler/training_state；仍需要受控 bundle 和已知模型配置 |
| 目标 epochs | 必须大于恢复起点；不是“额外训练轮数” | 新优化过程的总轮数 |

增加总 epochs 可能改变派生 `lr_scheduler.config.max_epochs`；若与保存配置冲突则拒绝，既不暗中保留旧值，也不改成 weights-only。两个模式都检查模型/Pipeline/LoRA 配置身份。full 检查 Python/NumPy/Torch/DataLoader RNG 可恢复、计数、最佳路径在 manifest 内；CUDA full 需要 CUDA RNG，适用时需要 scaler。

Checkpoint 内容检查通过 `torch.load(..., map_location="cpu", weights_only=True)`，仅在隔离的有界 helper / Worker 内进行。API 只读有限 manifest 元数据，不加载模型、optimizer 或权重对象。配置身份/状态结构通过不等于所有模型 shape/dtype 组合通过：返回 `model_shape_runtime=UNVERIFIED_UNTIL_STRICT_LOAD`；实际模型仍由已有 factory/setup/严格权重加载核验，失败作为失败处理。

Preflight helper 保持既有 20 秒默认超时（最多 30 秒）、两个并发槽和输入/输出上限。大 Checkpoint 在期限内无法检查时返回未完成/失败，不绕过检查；不把 helper 当训练 Worker，也不执行 forward/backward。

Worker 在资源锁内重检冻结配置/代码 revision/恢复包，将所有成员及 manifest 复制到 `attempt/resume_input`，逐成员验证复制内容及前后源包 hash。实际 load path 指向该私有包，`execution_input.managed_diff` 记录变化。LoRA adapter/base/best 的相对关系保留；共享 runner 仍只创建一个新的 Pipeline Run。没有进程内暂停，也没有新的训练循环。

## 5. REST API 与数据展示

所有接口沿用本地 Session、来源/Host 边界、readiness gate、UUID 校验和错误信封。

| 方法/路径 | 返回/操作 |
| --- | --- |
| `GET /api/v1/runs?experiment_id=&status=&archived=&limit=&offset=` | 有界 Run 列表；默认未归档，limit 1–500 |
| `GET /api/v1/runs/{id}` | RunDTO、TaskDTO、管理层 error；包含父 Run/pin 身份 |
| `GET /api/v1/runs/{id}/configuration` | authored/resolved/provenance/input_snapshot、schema/config/source 摘要、托管 execution_input 记录 |
| `GET /api/v1/runs/{id}/environment` | Preflight 环境观察、源码 revision、包含 git 指纹的本地 Run 记录；不冒充实时资源监控 |
| `GET /api/v1/runs/{id}/results` | 管理层 status/outcome/error/exit_code、本地 Run 记录、training_results、状态差异标志与血缘 |
| `GET /api/v1/runs/{id}/artifacts` | 既有 artifact 服务的分页查询；metrics/logs/events 继续使用原接口 |
| `PATCH /api/v1/runs/{id}` | 移入活跃 Experiment；终态 Run 可归档/取消归档；不修改执行状态或输入快照 |
| `POST /api/v1/runs/{id}/resume` | `{checkpoint_artifact_id, mode: full\|weights_only, overrides?, experiment_id?, priority?}`；成功 201，新建 CREATED；幂等重放 200；冲突 409，Preflight 失败 422 |
| `GET/POST /api/v1/experiments` | 有界列表、创建基础分组（name/description/tags） |
| `GET/PATCH /api/v1/experiments/{id}` | 查询、部分更新/归档；PATCH 必须携带 expected_updated_at 防止覆盖并发编辑 |

Default Experiment 不能归档；归档 Experiment 不删除已有 Run，但不能成为新 Run 或分组移动的目标。归档 Run 仍可按 ID 查询其结果。没有 DELETE 训练数据接口。

新 Run 的 `environment_json` 保存输入准备时的环境观察；旧记录没有该快照时返回空对象，不制造过去的环境事实。归档/分组不会改写已提交的训练输入。

## 6. 结果文件和数值安全

仅允许读取已绑定 attempt 的固定 `run.json`、`training_results.json`、`execution_input.json`。目录必须严格等于 task/attempt 下的 pipeline_runs/绑定 ID；路径按既有 workspace 规则及长路径 bundle 安全检查拒绝越界、链接/junction。接口不接受客户端文件名或任意路径，不读取 Checkpoint 二进制。

每个记录最多读取 4 MiB，并限制深度/节点数、拒绝重复键。不存在/未绑定/过大/无效分别返回 `MISSING`、`UNBOUND`、`TOO_LARGE`、`INVALID_OR_UNREADABLE`，不伪造成功结果。结果中的 NaN/±Infinity 转为 null，同时在 `nonfinite` 列出 JSON Pointer 和 `value_status=NONFINITE`，源文件不修改。

管理层状态仍由已有退出/清理/事件证据裁决。API 同时展示本地状态，提供 `status_disagreement`，不会因 training_results/run.json 写了 completed 而把 FAILED 或 FINALIZING 改成 COMPLETED。API 重启后原进程退出码未知时仍可为 null。

## 7. 验证结果

最终通过 **616 项不重复测试**：Workbench 全量入口 479 项，CLI/Pipeline 独立回归 137 项。中间失败运行不计入通过结果，下表不重复累计包含关系。

| 测试组 | 状态 | 重点 |
| --- | --- | --- |
| 7 组 CLI/Pipeline 回归 | **137 项通过，40.547 秒** | configuration、training_runner、checkpoint_commit、safe_stop、execution_hooks、pipeline_contracts、audit_regressions |
| `test_run_results.py` | **5 项通过，包含在下方 479 项中**；独立运行 1.726 秒 | 查询/归档/分组/CAS、Session/readiness、无 torch 导入、缺失/过大/重复/越界文件、非有限值与底层状态差异 |
| `test_resume_run.py` | **8 项通过，包含在下方 479 项中** | CPU 连续训练与停止/full 恢复等价；weights-only；较旧版本选择；pin 改变；缺状态/LoRA；搬移；生产 classic UNet HTTP G3 |
| `tests/run_workbench_tests.py` | **479 项通过，497.575 秒** | 前序 Workbench 协议/数据库/事件/配置/Preflight/资产/训练适配器与新增 API/恢复用例 |

复现入口（已有环境，仓库根目录）：

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s workbench_tests -p test_resume_run.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s workbench_tests -p test_run_results.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

连续训练等价比较覆盖模型参数、optimizer tensor/state、scheduler、global_step、train/val history 和 patience。真实 HTTP G3 用例不替换 ModelRegistry/模型/训练循环，使用 classic UNet、CPU DataLoader 子进程、真实 Worker 和 pin Worker；仅设置线程数并记录测试拥有的进程用于清理。

收尾检查：`git diff --check` 通过；未发现遗留的本轮训练/资产 Worker、Preflight helper、DataLoader spawn 或测试进程。架构文档与 defaults 的 SHA-256 和本轮开始时一致；前序阶段未提交改动继续保留。

## 8. 剩余风险与边界

- GPU/LoRA/Cellpose 的完整实际恢复矩阵仍是 UNVERIFIED；结构完整性和配置一致性不等于所有第三方模型可恢复。
- pin → 恢复创建是显式多请求流程。本轮没有新增跨任务自动依赖调度；P1-14/15 UI 应显示 pin Task 进度，再使用返回的具体 pin ID。
- 原始图像文件没有完整 Dataset Version 冻结；submit/dispatch 重检只能观察当时状态。数据或第三方 nondeterministic 算子变化不能由保存 RNG 保证等价。
- CPU 验证中的严格数值一致有明确控制条件，不承诺 GPU、不同依赖版本/硬件或 DataLoader 调度下逐位一致。
- 受限加载明确不兼容需要自定义 pickle 对象的旧文件。没有自动转换、不下载缺失模型、不把缺状态的 full 请求悄悄改为 weights-only。
- 模式选择不会自动清空父配置中的其它初始化/辅助/推理权重设置；这些字段仍经过原 Preflight。若原始初始化文件已移动，需要通过正常配置 override 选择现有路径，或在相应模型支持时显式设为 null；不能把 bundle 完整性描述为所有模型构造都无需外部依赖。
- pin、Worker 私有输入和不可变 Checkpoint 会增加磁盘用量；本轮没有 GC。失败或并发准备可能留下未引用的冻结输入，等待未来受控维护策略。
- 有界结果 API 可能拒绝超过 4 MiB 的完整报告；已有 metrics/logs 接口继续分页读取，未来可增加专用分块结果协议，不能取消当前内存上限。

本轮停在 P1-13，不进入 P1-14。
