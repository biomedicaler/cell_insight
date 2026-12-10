# 回归测试

唯一入口（项目根目录，使用 cellspace_wsy 环境）：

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
