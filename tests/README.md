# 回归测试

Pipeline 回归入口（项目根目录，使用 cellspace_wsy 环境）：

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'C:\Users\CellS\anaconda3\envs\cellspace_wsy\python.exe' tests/run_tests.py
```

- `test_audit_regressions.py`：保留下来的审计修复回归，24 项。
- `test_pipeline_contracts.py`：精简后模块契约与小型集成回归，24 项。
- `test_configuration.py`：统一配置、实验追溯、四个入口参数传递及 CPU 小样本训练/续训回归。
- 2026-12-09：在 `cellspace_wsy` 环境运行 67 项测试，全部通过，无跳过。
- 临时图像、CSV、权重、图表和实验快照放在临时目录，测试结束清理。
- 不下载模型、不运行业务数据训练、不访问 W&B 服务；配置回归会用临时图像和小型 CPU 网络执行真实优化步骤。
- 包含 Windows spawn worker、独立推理 CLI、checkpoint 加载、整图 tiling、评估样本对齐、真实离线图表输出。
- 经典 UNet 执行 CPU forward；Cellpose dynamics 契约使用 mock。没有覆盖真实 SAM/Hiera/DINO/CNNNet 权重、GPU AMP、真实 LoRA 恢复、ONNX Runtime 数值对齐。
- 绘图子进程不导入 PyTorch，规避本机两套 OpenMP runtime 同进程冲突，不使用跳过冲突检查的环境变量。

新增测试应验证可观察行为与模块之间的实际连接，不以类/函数存在作为完成标准。

## P1-16 验收（2026-12-14）

P1-17 启停 / 恢复 / 安装包记录见 [P1-17 报告](../docs/WORKBENCH_P1_17_IMPLEMENTATION.md) 和[操作手册](../docs/WORKBENCH_PHASE1_OPERATIONS.md)：本轮 94 项定向回归、安装目录 8 项发布专项、36 项组件测试和生产浏览器验证通过；正式 CLI 的 CPU train-stop-pin-full/weights-only、API 重启接管、Job 清理、全工作区备份还原及迁移拒绝均有实测。P1-16 的历史计数保留下方，不把本轮定向验证当作重新执行全量回归。

- 原 Pipeline / CLI 回归本轮最终执行 **138 项，全部通过，无跳过**（69.959 s）。包含新补的 W&B 初始化失败仍完成本地 Cellpose 合成训练 / metrics 的验证，不访问 W&B 网络服务。
- Workbench 独立入口：`python -B tests/run_workbench_tests.py`。新增真实 Uvicorn 进程崩溃、事务边界恢复、停止补发、结果早于退出、慢 WS、真实 DataLoader Job 清理及 Checkpoint 提交中杀进程。
- Workbench 本轮最终执行 **498 项，全部通过，无跳过**（1019.698 s）。长路径、只读查询排队和 JSON validator 重复编译已修复；资源释放等待的测试竞态及失败批次见 [P1-16 报告](../docs/WORKBENCH_P1_16_IMPLEMENTATION.md)，不同批次不直接相加。
- `python -B workbench_tests/benchmark_observer.py --epochs 300 --repetitions 5` 是显式 CPU 合成 Cellpose 循环 / 小网络观察开销对照，输出在 `frontend/.local/p116-observer-*`，不代表实际 backbone / GPU 性能。
- `frontend/e2e/training-workspace.spec.ts` 是 opt-in 长时用例。在 `frontend` 目录设置 `WORKBENCH_TEST_PYTHON` 和 `P116_SOAK_SECONDS=3600` 后，用现有 Playwright 执行；未设置时明确 skip，短测不算一小时验收。其他浏览器用例需等待其释放 5173 / 18765 端口后串行执行。
- 本轮 **3600.019 秒**真实浏览器负载通过：HTTP p95 **24.514 ms**、源事件到 DOM p95 **592 ms**、GC 后稳态 heap 中位数增长 **302,472 bytes**。JSONL 与 SQLite 记录的 **64,246 个指标点**一致，Worker 退出、Task 完成且资源已释放。该运行进程保留修复前的 validator 编译方式，版本边界见报告 §2.3。
- 长时用例结束后，既有 **6 项浏览器闭环全部通过**（2.3 min）；TypeScript 检查、**36 项前端组件测试**及生产 build 通过。真实执行使用合成数据和 CPU classic UNet，没有下载权重或执行实际 Cellpose GPU 训练。
- Windows 进程 / Job 测试需要真实 Windows；跳过不算验证。CPU Worker 使用跨工作区全局资源锁，不能与另一批 CPU Worker 浏览器用例并行启动。
- 本轮复用已安装的 psutil 5.9.0，测试 extra 声明 `psutil>=5.9`；没有安装新依赖。
- **G5 尚未通过：用户指定的实际 Cellpose 数据不在本机，权重待定；真实 GPU / AMP / LoRA train-stop-resume 为 NOT RUN / UNVERIFIED。未进入 P1-17。**
