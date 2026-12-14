# P1-09 本地训练事件观察点实施报告

日期：2026-12-11（Asia/Shanghai）。依据：[Phase 1 实施计划 §11.6](WORKBENCH_ARCHITECTURE.md#116-p1-09-至-p1-13真实-pipeline-的最小接入)。

本轮实现默认关闭的 Pipeline 标量观察接口，并使用临时 CPU 小模型和合成数据验证。没有接入生产训练执行器，没有启动用户数据训练、GPU 训练或监听服务；没有安装依赖、创建前端项目，也没有进入 P1-10。原架构文档与训练默认配置保持不变。

## 1. 已有实现、本轮实现与后续边界

| 状态 | 能力与依据 |
| --- | --- |
| 已有实现 | `BasePipeline.train/_train_impl` 执行训练、验证、调度器、Checkpoint 和既有 W&B 回调；两个具体 Pipeline 提供实际 loss / validation 计算 |
| 已有实现 | P1-05 的 `EventWriter`、`EventImporter`、`MetricsService`、`EventReader` 提供 JSONL、SQLite 指标投影、游标重放；本轮复用其协议，没有新建消息总线 |
| 本轮已实现 | `BasePipeline.set_execution_sink(sink)`；`ExecutionObserver` 提供实际 optimizer 调用计数、step / epoch / summary 指标、phase 进度和写入失败传播 |
| 本轮已验证 | CPU 上 Unet / Cellpose 的事件开关等价性；W&B 开关使用内存替身；梯度累积、验证频率、空 val、LR 分组、早停、异常、JSONL 导入和重放 |
| 尚未验证 | 真实 CUDA GradScaler 溢出、编译模型、生产规模吞吐/磁盘开销、训练后实际推理及真实 W&B 服务。本轮 AMP 跳步是 CPU scaler 替身验证 |
| 后续拟建 | P1-10 原子 Checkpoint / pin；P1-11 安全停止；P1-12 真实 Worker / shared runner；P1-13 恢复 Run。没有提供进程内暂停或伪造停止确认 |

`workbench/preflight.py:BackgroundPreflight.execution_enabled` 仍为 `False`；`workbench/app.py` 仍报告 `training_execution=false`。API 的可用阶段标识仍为 P1-08，因为 P1-09 只增加内部 Pipeline 接口，不发布新的训练 API。

## 2. 文件与调用关系

| 文件 | 本轮改动 |
| --- | --- |
| [src/training/execution_hooks.py](../src/training/execution_hooks.py) | 新增 `EventSink`、`ExecutionObserver`、`ExecutionObservationError`、`ObservedLoader`；只依赖 Python 标准库 |
| [src/pipeline/base_pipeline.py](../src/pipeline/base_pipeline.py) | 新增 sink 设置入口；`train()` 管理观察器生命周期；在既有循环计算边界调用观察器 |
| [workbench/preflight_helper.py](../workbench/preflight_helper.py) | 将新观察模块纳入 Preflight 源码 revision，防止沿用修改前的准备包证据 |
| [tests/test_execution_hooks.py](../tests/test_execution_hooks.py) | 新增显式 CPU 小模型训练与事件集成测试，单独运行 |
| 本文 | 实施范围、事件语义、验证结果、剩余风险 |

```text
调用方显式 set_execution_sink(local_sink)
  → BasePipeline.train()
      → 创建 ExecutionObserver / 注册 optimizer step post-hook
      → _train_impl()
          → 原 train_step / backward / optimizer / callbacks
          → 观察已计算的 loss、optimizer 边界、batch 数量与 LR
          → 原 validate_epoch（透明计数 loader，只迭代一次）
          → 原 scheduler / epoch callback / checkpoint
          → epoch 指标与本次调用汇总
      → finish_run()
      → finally 移除 optimizer hook
  → local_sink(event_type, payload)
      → EventWriter.append 或未来 WorkerContext.emit
      → 既有 P1-05 导入、查询、重放
```

`sink=None` 是默认值，不创建观察器、不注册 optimizer hook、不写训练事件。现有 CLI 不传 sink，沿用原训练路径。启用时也不改 loss、梯度缩放/累积、梯度裁剪、optimizer / scheduler 顺序、验证频率、Checkpoint 格式或 W&B 回调参数与频率。没有为监控增加 forward，也没有将 tensor、prediction、图像、batch 或模型写入事件。

本轮没有把 sink 写入训练配置，也没有新增一套配置规则。`logging.step_frequency` 同时决定本地 optimizer step 指标采样间隔；本地 epoch 汇总独立于 `logging.epoch_frequency`，不受 W&B 是否启用影响。运行中更换 sink 会明确报错。

## 3. optimizer 步数与恢复坐标

现有循环在每个梯度累积提交边界执行 `self.global_step += 1`。GradScaler 可以跳过 `optimizer.step()`，但这个旧计数仍会递增。直接用它宣称实际 optimizer 更新次数会产生误导；直接改变它又会影响现有 callback 和恢复语义。

因此本轮明确保留两种坐标：

| 字段 | 含义 |
| --- | --- |
| 事件 / 指标 `global_step` | 本次 `train()` 调用中成功返回的 optimizer.step 次数；由 optimizer post-hook 计数，从 0 开始 |
| `axis=optimizer_step` 的 `axis_value` | 与上述实际调用次数相同；第一步是 1，不是 batch 编号 |
| `task.progress.pipeline_global_step` | 现有 Pipeline 计数，包含 checkpoint 恢复起点，完全不改变其语义 |
| `task.progress.global_step_scope=run_invocation` | 明示本次调用范围。未来恢复 Run 使用新的 Run 轴，不声称历史 checkpoint 计数是精确的实际更新总数 |
| `epoch` / `epoch_index` | 原训练循环的零基 epoch；恢复后从 `start_epoch` 开始，不重编号 |

这里的“实际 optimizer 步”指成功执行 optimizer.step，不能据此声称每个参数数值一定改变，例如零梯度时参数可能不变。当前工厂创建普通非 fused Adam / AdamW / SGD；观察器利用共同的 post-hook 接口。显式 fused 参数组会被拒绝，因为其内部 AMP 跳步可能仍调用 optimizer.step。自定义 optimizer 或内部抑制更新的扩展未验证。

测试中，4 个 epoch、每 epoch 3 个 batch、`accumulation_steps=2`，共 12 个 batch、8 个 optimizer 边界；模拟隔次 AMP 跳步时，观察轴为 4 步，原 Pipeline 轴仍为 8。恢复测试保留原计数 11 的起点，同时新观察轴从 0 开始，执行两步后分别为 13 与 2。

## 4. 事件与指标契约

只发出已存在的 `task.progress` 和 `metric.batch`；不发出 Task 终态、资源释放、Checkpoint committed 或停止 ack。`loop_finished` 只表明训练循环完成，不能替代 Worker 结果、文件提交和进程树退出证据。

`task.progress` 带 `observation_version=1`、`phase`、`stage`、`epoch_index`、`global_step` 及其作用域。phase 使用现有 `TaskPhase` 值：`training`、`validating`、`predicting`、`finalizing`。stage 区分 start、epoch_start、optimizer_boundary、epoch_finished、loop_finished 等；optimizer_boundary 另外携带 `optimizer_updated`、旧计数以及已处理 batch / sample 数。phase 是事件观察信息；将其同步到 Worker heartbeat 的适配留在 P1-12。

`metric.batch` 直接满足 P1-05 `MetricBatch/MetricPoint`，每批最多 256 个指标。series_key 使用 `split/name/axis/aggregation`，同名但不同语义的数据不会混入一条曲线。

| split / name | axis / aggregation | 语义 |
| --- | --- | --- |
| train / loss | optimizer_step / microbatch_mean | 本次成功更新对应累积窗口内，原始 microbatch loss 的算术平均；末尾不足窗口只统计实际 batch；不是样本加权平均 |
| optimizer / lr/group_N | optimizer_step / applied | 本次实际更新前各参数组 LR；组索引按 optimizer 顺序，采样频率同 step loss |
| train / loss | epoch / batch_mean | 每个实际训练 epoch 的全部 batch loss 平均，包含跳过验证或 epoch W&B callback 的 epoch |
| train_eval、val_eval / 原返回字段 | epoch / validation_result | 仅在实际执行对应 validate_epoch 时发出其返回标量；保留原函数聚合含义，不补零、不重新计算 |
| optimizer / lr/group_N | epoch / next_epoch | 本 epoch 调度器执行后的各组 LR，明确与 applied 区分 |
| train、train_eval、val_eval / batches、samples、wall_seconds | epoch / actual | 实际处理工作量与耗时，不使用配置 batch_size 推算样本数 |
| train / optimizer_steps、batches、samples、epochs | summary / actual | 本次调用实际完成的汇总；summary 的 axis_value 为 0 |

step 采样按本次实际 optimizer 步数取模，发生跳步时不在相同坐标写入伪造的新 loss 点。未采样的最后一步不强行插点，完整步数可看进度与 summary。每个 epoch 仍保留 loss / 工作量汇总。

训练 samples 从 batch 的 `image.shape[0]` 读取，支持 `input` 或 tuple 适配；验证用 `ObservedLoader` 透明计数并原样交付 batch。无法识别的布局标记未知，不回退为 `len(loader) * batch_size`。该计数是处理次数，包含重复采样，**不是唯一图像数**。测试的每 epoch 5 个训练样本按 2、2、1 分批，报告 5 而非 6；val 的 3 个样本报告 3 而非 4。

训练 wall_seconds 复用原有 epoch 训练段计时，包含该段同步观察 IO；不含后续验证和 Checkpoint。验证耗时仅测量原验证调用。没有虚构 ETA 或 GPU utilization。

有限 Python 数值转为 float；NaN / Inf 表示为 `value=null, value_status=NONFINITE`；未知为 `UNAVAILABLE`。tensor、布尔值及其它非标量拒绝。Unet 的 `loss_pixel` 等仅从原 validate 返回值读取；Cellpose 私有 W&B 累计器不被错误解释为单独 split 的验证结果。

## 5. 持久化与失败边界

sink 约定为可信本地函数 `sink(event_type, payload)`，签名可直接接收 `EventWriter.append` 或未来 `WorkerContext.emit`。Pipeline 不导入 Workbench、FastAPI、SQLite 或网络传输模块。任意用户自定义 callable 的行为不能由该类型约束保证；P1-12 只能接固定本地 Worker sink，不能接请求响应回调。

本轮采用同步本地写入，不引入线程队列和丢事件策略。训练无需等待 Web 客户端，但会承担本地文件写入延迟。既有 `EventWriter` 负责 source_seq、单写者约束、JSONL 逐行写入和失败后拒绝继续；最终 close / durable flush 仍由外层 writer / Worker 负责，观察器不拥有或关闭传入 sink。

sink 异常包装为 `ExecutionObservationError` 并保留原异常 cause，向训练调用方传播；既有 `train()` 错误路径把 Run 记录为 failed。不会吞掉磁盘错误继续训练，也不会补造连续事件或完成结果。成功与失败都会在 finally 移除本轮 optimizer hook。Run 记录自身的原子性、失败时 DataManager / W&B 的外层统一清理仍属后续任务，未在本轮重构。

Preflight revision 原已覆盖 `base_pipeline.py`，本轮补入 `execution_hooks.py`。源码变化后的旧 preparation 需要重新准备；运行中的旧 Preflight helper 不会悄悄使用新实现。该 revision 仍不是完整训练代码归档。

## 6. 验证与复现

环境：Windows，现有 `cellspace_wsy` Python；全部使用 `-B`，不安装依赖。CPU 专项使用临时目录、1×1 Conv2d、4×4 合成张量、`num_workers=0`；调用真实 Unet / Cellpose 的 prepare_data、loss、validation 和 callbacks。W&B 是内存替身，无远端连接。

| 测试组 | 结果 | 证明范围 |
| --- | --- | --- |
| `tests/test_execution_hooks.py` | **13/13 通过**，4.425 秒 | 含 Unet / Cellpose × W&B 开/关矩阵；事件开/关参数逐元素 `torch.equal`、相同结果/回调序列/forward 次数；每侧 22 次 forward，无监控额外 forward |
| 同组边界验证 | 通过 | accumulation=2、末尾小批次、step_frequency=2、validation.frequency=2、epoch_frequency=3；模拟 AMP 跳步、恢复坐标、空 val、早停、LR 各组、NaN/未知、磁盘错误、计算异常、hook 清理 |
| 同组 P1-05 集成 | 通过 | 实际 CPU 训练事件 → EventWriter JSONL → EventImporter SQLite → MetricsService / EventReader；再次导入无重复，消费游标后无新增历史事件 |
| `tests/test_configuration.py` | **22/22 通过**，3.483 秒 | 原 CLI 配置链路；含临时 CSV / CPU Conv2d 训练、Checkpoint 保存及下一 Run 恢复，未启用新 sink |
| `tests/run_workbench_tests.py` | **439/439 通过**，98.323 秒，无失败/错误/跳过 | 既有 Workbench 全套测试，包含隐藏 fake Worker；独立运行，不把 CPU 训练加入原 no-training runner；生产排队测试确认训练执行入口关闭 |

复现命令（仓库根目录 PowerShell）：

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_execution_hooks.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B -m unittest discover -s tests -p test_configuration.py -v
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' -B tests/run_workbench_tests.py
```

## 7. 验收结论与剩余风险

P1-09 完成；本轮三组共 **474 项测试通过**。本地事件接入、默认关闭、训练等价性、真实工作量、缺失值表达、协议复用和写入失败可见性已验证。完整 Web → 真实 Worker → Pipeline 闭环以及安全停止未实现，不能据此宣布 G3 或 Phase 1 完成。

后续必须验证：真实 CUDA AMP 和目标 optimizer 的计数行为；生产日志量及本地 IO 开销；训练失败与 sink 故障的外层收尾；Checkpoint committed 事件与已提交文件一致性；Worker 中 run.bound、heartbeat phase、最终结果与持久化完成的顺序。恢复 Run 的 UI 必须显示本次实际步数和原 Pipeline 起点，不能把两条轴混为历史累计曲线。

下一项是 **P1-10：Checkpoint 原子提交、pin 与资产准备**。本轮未开始该任务。
