# G5：实际 Cellpose GPU 最小闭环验证

日期：2026-12-14（Asia/Shanghai）。承接 [P1-16](WORKBENCH_P1_16_IMPLEMENTATION.md) 和 [P1-17](WORKBENCH_P1_17_IMPLEMENTATION.md)。用户已补齐本机数据和 `cpsam` 权重，并选择先验证最小可运行配置。

**实际 GPU 最小闭环 PASS，范围限定为 Cellpose / SAM ViT-L / BF16 + LoRA / batch size 1。** 已通过真实训练、API 重启、GPU 互斥、身份核验、安全停止、Checkpoint pin、full / weights-only 恢复及结果核对。此前“数据和权重未提供”的阻塞已解除。全参数训练、FP16 AMP、其他 backbone 和模型精度不在本次通过范围内；目标 GPU 上 sink 开关的性能对照仍未验证，不能将本记录外推为所有 G5 性能或模型组合均已通过。

本轮新增验证脚本和本文，更新相关状态文档；**没有修改业务代码、训练算法或循环，没有安装依赖、重建候选包或对外发布**。以下训练是用户真实样本上的 CUDA 优化步骤，非 fake Worker 或 CPU 替代网络。验证结束后 API 和 Worker 均已退出。

## 1. 输入核对与派生数据

输入目录：`C:\Users\CellS\Desktop\week_report\20261207`。

| 输入 | 实际检查 |
|---|---|
| `gt_0.csv` | 25 行、25 张唯一图像；全部 `split=train`、`sample_weight=1` |
| `gt/image`、`gt/mask`、`gt/nuc` | 对应文件齐全；图像 / mask 尺寸一致，15 组为 972×1296，10 组为 1040×1408 |
| cell_type | MDA-MB-231、mEC-25、A549、SKOV3、HT1080 各 5 张 |
| `cpsam` | 1,233,587,898 bytes；348 个 tensor key，304,628,928 个元素；全部已有 key 的 shape 与本地 `vit_sam.Transformer(vit_l, ps=8, bsize=256)` 相符 |
| 权重缺失项 | 只有非训练参数 `diam_labels`、`diam_mean`，使用现有默认值 30；运行日志记录 partial load，不宣称无缺失 strict load |

SHA256：

- 原始 CSV：`f9fa2d48ffd07d9e69cfe75a0c81d81dde67058c4cc10d69b3bf6e6f54db5172`。
- 原始权重：`e1440429eb384f95afe32bcba6510f90d518eaedc917ede549bed6804004abe2`。

原始 CSV 使用 `/mnt/disk2/.../gt/` 路径，且没有 `flow_path`。验证脚本按 `/gt/` 后的相对路径映射到本机，检查路径仍在指定数据根目录内，再写入独立 Windows CSV。使用既有 `src/models/cellpose/dynamics.py:masks_to_flows_gpu` 从实例 mask 生成 flow，并用 `tools/combine_mask_flows.py:combine_flow_and_mask` 组合 `[mask, dy, dx]`、float32、`[3,H,W]` 标签；25 个派生文件均检查形状和有限值。生成期间持有实际 GPU UUID 对应的 Workbench `ResourceLock`，未修改原 mask 或算法。

派生文件位于 `frontend/.local/g5-cellpose-20261214-a/flows/`，CSV 为同目录 `gt_windows_flows.csv`，SHA256 为 `a9cfdf307ad7bcc665b90f0eec08daadf7b877a619843ed562dfc71cd4befa04`。最终运行目录 `g5-cellpose-20261214-b` 复用这些已校验派生数据，复用记录见 `preparation-reuse.json`。原始 CSV、权重及映射文件在准备前后、最终运行结束后哈希一致。

本轮 image_key 为 `image_path`，保留现有 Pipeline 对单通道相位图的归一化和通道构造逻辑；`nuc_channel_path` 作为原始列保留，没有将核图自动合并输入。`cellpose_pred_path` / `dino_pred_path` 未用作训练标签。没有创建或伪造 val / test 划分。

## 2. 实际环境与配置

- Windows 11 `10.0.26100`，RTX 4060 Ti，8188 MiB，驱动 610.88；GPU UUID `a9da9d37-3f40-1c39-87ae-5a23f2de566c`。
- 直接解释器：`C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe`，Python 3.13.5，torch 2.7.1+cu128，PEFT 0.18.1，segment-anything 1.0；其余包版本在 `preflight.json`。
- 实际运行先前已安装的候选包：`C:\Users\CellS\AppData\Local\Temp\cellinsight-p117-delivery`。API / Worker 的 cwd 和 PYTHONPATH 指向此安装目录，启动入口为 `python -B -m workbench --enable-task-management --serve-ui`，经真实 TCP / REST / WebSocket 操作。
- 对应 wheel：`frontend/.local/p117-delivery/cellinsight-0.2.0-py3-none-any.whl`；本轮重新核对 SHA256 为 `970e83b9aa3fcb1e45700ce5adbac4bcce73382b3115ba1e1e6e6b9b366ed521`，包未变化。

| 配置 | 验收值 |
|---|---|
| Model / Pipeline | `cellpose` / `cellpose`；`net_type=vit_sam`、`backbone=vit_l`、patch size 8、bsize 256 |
| 数据 | 256×256 中心 crop/pad，关闭空间增强、cache、训练后推理及 val/train 验证；保留现有输入通道处理 |
| 采样 | `epoch_samples=1` **每 cell_type**，实际每 epoch 5 个样本 / 5 个 batch；25 张唯一图像不等于每 epoch 25 次采样 |
| 精度 | `model.use_bfloat16=true`、`training.use_bfloat16=true`；`training.use_amp=false`，没有 FP16 GradScaler 验证声明 |
| LoRA | r=4、alpha=8、bias=none、dropout=0.1；qkv / attn.proj / lin1 / lin2；modules_to_save=null；实际 1,572,864 个可训练参数（0.5137%） |
| 优化器 | Adam，lr=1e-5；batch size 1，accumulation_steps=1 |
| Scheduler | StepLR，step_size=10，gamma=0.1；显式固定 `lr_scheduler.config.max_epochs=50`，保持 full 恢复配置一致 |
| Windows DataLoader | num_workers=1、persistent_workers=true、prefetch_factor=2；观察到真实 spawn 子进程 |
| 终止范围 | 父任务上限 50 epochs，观察到指标并完成 API 重启后请求安全停止；两次恢复各执行一个 epoch |

完整 authored YAML、resolved 配置、Preflight 和冻结输入保存在证据目录。BF16 model 不意味着 PEFT 的所有可训练 tensor 都是 BF16；此处声明配置和实际执行结果，不对第三方内部 dtype 作统一假定。

## 3. 通过记录

最终证据目录：`frontend/.local/g5-cellpose-20261214-b/`。

| 检查 | 结果 / 证据 |
|---|---|
| 正式入口静态与环境 Preflight | PASS；真实权重 SHA、CUDA 设备、包、CSV / flow；EMPTY_VAL 和 GPU_MEMORY_IN_USE 保留为提示 |
| 实际优化 | 父 Run 完成 17 epochs、85 次 optimizer update；epoch loss 全部有限 |
| API 退出 / 重启 | 按 PID + FILETIME + executable 核验后终止测试 API；Worker 身份保持，API 离线时 JSONL 继续增长；重启接回同一 attempt |
| GPU 资源互斥 | API 退出期间第二个 `ResourceLock` 获取失败；所有任务结束后可重新获取 |
| PID 防误控 | 将观测 FILETIME 改动 1，inspect 返回 mismatch，terminate_verified 拒绝终止 |
| WebSocket | 重启前后使用新 ticket 从持久历史回放，均收到真实 `metric.batch`；本轮是协议客户端，未重复真实浏览器 GPU 页面验收 |
| 安全停止 | request 14:11:00.009 → seen 14:11:00.327 → ack 14:11:04.989 → finished 14:11:06.054；epoch_complete 边界保存 checkpoint；CANCELLED / cancelled 一致 |
| 子进程清理 | 父 Worker、观察到的 DataLoader Python 子进程及 conhost 均 exited；未按进程名批量终止 |
| Checkpoint pin | 固定停止记录指向的 `checkpoint_epoch_0016.pth`；pin Task COMPLETED，manifest / 成员 SHA 通过，包含 base_state 与 adapter |
| full 恢复 | 新 Run COMPLETED；恢复后执行 epoch 17；训练、optimizer、scheduler 计数延续，192 个 adapter tensor 相对父 checkpoint 实际变化 |
| weights-only 恢复 | 新 Run COMPLETED；从 epoch 0 重新开始，optimizer / scheduler 计数重置；192 个 adapter tensor 实际变化 |
| 结果一致性 | 父 Run cancelled，两次恢复 completed；API `status_disagreement=false`；4 个 Task 的 reservation 全部为 null |
| 持久化 | 275 条 Worker 源事件逐条对照 DB，source_seq 连续；297 条 metrics 与源事件数量一致；无 NONFINITE；SQLite integrity_check=ok，foreign_key_check 无错误 |
| 收尾 | 4 个登记 Worker 和观察到的 2 个父任务子进程均 exited，API 已退出，GPU 锁释放；原始输入哈希未变 |

训练状态直接从已校验 checkpoint 读取，而非只依据页面显示“完成”：

| 状态 | epoch（从 0 起） | global_step | Adam step | scheduler last_epoch | CUDA RNG 条目 |
|---|---:|---:|---:|---:|---:|
| 停止时 pin | 16 | 85 | 85 | 17 | 1 |
| full 完成后 | 17 | 90 | 90 | 18 | 1 |
| weights-only 完成后 | 0 | 5 | 5 | 1 | 1 |

Run 定位：父 Run `65d85577-4f0c-4abc-83c0-eb2a3c1ce99b`，full `cc93cd66-ce3c-4ded-a162-1c05d4bedca5`，weights-only `64ccd361-af15-48f6-ae85-74712a819b77`；pin artifact `f09d97bf-cb88-437f-8403-991673ee364c`。

主要文件：`inputs.json`（输入哈希 / 样本清单）、`acceptance.yaml`、`preflight.json`、`report.json`（执行 / API / WS / 进程证据）、`postcheck.json`（只读逐项断言）、`resources.jsonl`、`workspace/` 下的 DB、JSONL、日志、checkpoint。原始大文件和证据位于被忽略的 `.local`，不打进 wheel。

## 4. 首轮失败与修正

`g5-cellpose-20261214-a/report.json` 明确保留 `passed=false`，不能只报告成功样本。

首轮真实训练 / API 重启 / 停止 / pin 成功，但 full resume API 返回 422 `RESUME_PREFLIGHT_FAILED / RESUME_INCOMPATIBLE`：总 epochs 从 50 改为 18 时，未显式设置的 `lr_scheduler.config.max_epochs` 随之派生为 18，与 checkpoint 的 50 冲突。未创建恢复 Run、未自动降级 weights-only。修正验收 YAML，固定 max_epochs=50 后，在新工作区重新完成闭环，未修改验证规则。

首轮验证脚本还取了资产列表中第一个可 pin 的 checkpoint（epoch 0）。第二轮选择实际停止 checkpoint（epoch 16），只读 audit 核对其 ID 等于 Run 停止记录中的 `checkpoint_artifact_id`。最终脚本直接按该 ID 选择，避免依赖列表顺序。首轮的原始记录、任务及派生数据全部保留。

## 5. 性能观察与未验证范围

- 最终运行资源采样 113 次、约每 2 秒一次，整卡显存使用最大观测值 **6648 MiB**，系统可用 RAM 最低 **1,497,690,112 bytes**。包含其他桌面应用，且并非连续采集；不等于 PyTorch 独占显存或真实峰值保证。
- 父任务首 epoch 8.76 s，后续每 5 个样本约 1.25～1.81 s；full / weights-only 单 epoch 分别 8.34 / 5.76 s，包含各自 DataLoader 启动。仅为本次最小配置观测，不是完整数据遍历吞吐基准。
- 实际 PEFT checkpoint 的 adapter 路径长度达到 355 字符，保存 / pin / 两种加载成功。这仅证明本机 NTFS、当前 Python / PEFT 的具体路径，没有覆盖任意 Windows 宿主和更深路径。
- FP32 全参数训练、BF16 全参数训练、FP16 AMP、其他 LoRA 配置、SAM2 / DINO、GPU force-stop、CUDA 硬挂起、真实断电、其他环境均 **UNVERIFIED**。原 P1-16 / P1-17 的 CPU / fake 故障证据仍有原边界。
- 没有目标 GPU 上的 sink 开 / 关吞吐与内存对照，没有重新跑一小时真实 GPU 浏览器监控；已有一小时控制面负载和 CPU observer 对照见 P1-16，不能转称真实 Cellpose GPU 性能结果。
- 没有验证精度、独立验证集、预测可视化、ONNX 或完整训练收敛；loss 有限仅用于执行正确性检查。恢复状态连续也不等同于对照不断训运行的逐 bit 一致性证明。
- 日志中的空 val / test、非训练 diameter 参数缺失、关闭 best 时 monitor=loss 提示及第三方包警告保留，不隐藏这些观察。

## 6. 复现

验证工具：`workbench_tests/cellpose_gpu_probe.py`。不会由常规单测自动触发，需要明确执行。使用尚不存在的新输出目录；prepare 会生成实际 CUDA flow，run 会做真实 CUDA 训练，audit 只读核验。既有输入保持原样。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$g5Python = 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe'
$g5Args = @(
  '--install', 'C:\Users\CellS\AppData\Local\Temp\cellinsight-p117-delivery',
  '--root', 'C:\Users\CellS\Desktop\week_report\20261207\cell_insight\frontend\.local\g5-cellpose-new',
  '--csv', 'C:\Users\CellS\Desktop\week_report\20261207\gt_0.csv',
  '--data-root', 'C:\Users\CellS\Desktop\week_report\20261207\gt',
  '--weights', 'C:\Users\CellS\Desktop\week_report\20261207\cpsam'
)
& $g5Python -B workbench_tests/cellpose_gpu_probe.py prepare @g5Args
if ($LASTEXITCODE -ne 0) { throw 'G5 preparation failed' }
& $g5Python -B workbench_tests/cellpose_gpu_probe.py run @g5Args
if ($LASTEXITCODE -ne 0) { throw 'G5 execution failed; preserve report.json' }
& $g5Python -B workbench_tests/cellpose_gpu_probe.py audit @g5Args
if ($LASTEXITCODE -ne 0) { throw 'G5 evidence audit failed' }
```

资源采样是本轮额外只读观测，不是 probe 内置采集器。复现要求以 run 和 audit 的共同通过为准；发生失败时保留独立证据，不覆盖旧 report 或手工改数据库制造通过。
