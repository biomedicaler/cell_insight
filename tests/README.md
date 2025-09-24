# 测试文档

本目录包含了 Celllnsight 项目的自动化测试套件。

## 测试结构

```
tests/
├── conftest.py                      # pytest 配置和 fixtures
├── test_data_loading.py             # 数据加载相关测试
├── test_dataloader_deterministic.py # DataLoader确定性测试
├── test_dataloader_reproducibility.py # 数据可复现性完整测试
├── test_seed_control.py             # 随机种子控制快速测试
├── test_pipeline.py                 # 管道相关测试
├── test_models.py                   # 模型相关测试
├── test_utils.py                    # 工具函数测试
├── test_integration.py              # 集成测试
├── test_performance.py              # 性能测试
└── README.md                       # 本文档
```

## 运行测试

### 安装测试依赖

```bash
pip install pytest pytest-cov pytest-xdist
```

### 运行所有测试

```bash
# 在项目根目录下运行
pytest tests/

# 或者使用详细输出
pytest tests/ -v
```

### 运行特定测试文件

```bash
# 运行数据加载测试
pytest tests/test_data_loading.py -v

# 运行DataLoader确定性测试
pytest tests/test_dataloader_deterministic.py -v

# 运行数据可复现性测试
pytest tests/test_dataloader_reproducibility.py -v

# 运行随机种子控制测试
pytest tests/test_seed_control.py -v

# 运行管道测试
pytest tests/test_pipeline.py -v

# 运行模型测试
pytest tests/test_models.py -v
```

### 运行特定测试类

```bash
# 运行 ImageDataset 测试
pytest tests/test_data_loading.py::TestImageDataset -v

# 运行 BasePipeline 测试
pytest tests/test_pipeline.py::TestBasePipeline -v
```

### 运行特定测试方法

```bash
# 运行特定测试方法
pytest tests/test_data_loading.py::TestImageDataset::test_dataset_initialization -v
```

## 测试配置

### 并行测试

```bash
# 使用多进程并行运行测试
pytest tests/ -n auto

# 指定进程数
pytest tests/ -n 4
```

### 覆盖率测试

```bash
# 运行测试并生成覆盖率报告
pytest tests/ --cov=src --cov-report=html

# 生成终端覆盖率报告
pytest tests/ --cov=src --cov-report=term-missing
```

### 性能测试

```bash
# 运行性能测试（可能需要较长时间）
pytest tests/test_performance.py -v

# 跳过性能测试
pytest tests/ -k "not performance"
```

## 测试类型说明

### 1. 单元测试 (Unit Tests)

- **test_data_loading.py**: 测试数据加载、数据集、数据管理器等
- **test_dataloader_deterministic.py**: 测试DataLoader的确定性行为
- **test_dataloader_reproducibility.py**: 测试数据加载的完全可复现性
- **test_seed_control.py**: 测试随机种子控制机制
- **test_pipeline.py**: 测试各种管道类的功能
- **test_models.py**: 测试模型创建、前向传播、参数等
- **test_utils.py**: 测试工具函数和辅助功能

### 2. 集成测试 (Integration Tests)

- **test_integration.py**: 测试端到端的工作流程
- 测试不同组件之间的交互
- 测试完整的训练和推理流程

### 3. 确定性测试 (Deterministic Tests)

- **test_dataloader_deterministic.py**: 使用pytest框架测试DataLoader的确定性
- **test_dataloader_reproducibility.py**: 完整的数据可复现性测试套件
- **test_seed_control.py**: 快速验证随机种子控制机制
- 测试相同种子下结果的完全一致性
- 测试不同种子和epoch间的差异性
- 测试多线程环境下的可复现性

### 4. 性能测试 (Performance Tests)

- **test_performance.py**: 测试系统性能和内存使用
- 测试不同批次大小和输入尺寸的性能
- 测试GPU性能（如果可用）
- 测试内存泄漏和可扩展性

## 测试 Fixtures

### 通用 Fixtures

- `temp_dir`: 创建临时目录用于测试
- `sample_image_data`: 创建示例图像数据
- `sample_batch_data`: 创建示例批次数据
- `mock_config`: 创建模拟配置
- `mock_model`: 创建模拟模型
- `mock_optimizer`: 创建模拟优化器
- `mock_lr_scheduler`: 创建模拟学习率调度器
- `mock_data_manager`: 创建模拟数据管理器
- `mock_wandb`: 模拟 WandB 功能

## 测试最佳实践

### 1. 测试命名

- 测试类名以 `Test` 开头
- 测试方法名以 `test_` 开头
- 使用描述性的名称说明测试内容

### 2. 测试结构

```python
def test_functionality(self):
    """测试功能描述"""
    # Arrange: 准备测试数据
    # Act: 执行被测试的功能
    # Assert: 验证结果
```

### 3. 断言使用

```python
# 基本断言
assert condition, "错误信息"

# 异常断言
with pytest.raises(ValueError):
    function_that_raises_error()

# 近似断言
assert actual_value == pytest.approx(expected_value, rel=1e-3)
```

### 4. 模拟和补丁

```python
# 使用 patch 模拟外部依赖
with patch('module.function') as mock_function:
    mock_function.return_value = expected_value
    result = function_under_test()
    assert result == expected_value
```

## 持续集成

### GitHub Actions 配置

```yaml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.8
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
        pip install pytest pytest-cov
    - name: Run tests
      run: pytest tests/ --cov=src --cov-report=xml
    - name: Upload coverage
      uses: codecov/codecov-action@v1
```

## 故障排除

### 常见问题

1. **导入错误**: 确保在项目根目录下运行测试
2. **依赖缺失**: 安装所有测试依赖
3. **CUDA 测试失败**: 使用 `pytest -k "not gpu"` 跳过GPU测试
4. **性能测试超时**: 使用 `pytest -k "not performance"` 跳过性能测试

### 调试测试

```bash
# 运行单个测试并显示详细输出
pytest tests/test_data_loading.py::TestImageDataset::test_dataset_initialization -v -s

# 在第一个失败时停止
pytest tests/ -x

# 显示本地变量
pytest tests/ --tb=long
```

## 贡献指南

### 添加新测试

1. 为新功能创建对应的测试文件
2. 使用描述性的测试名称
3. 添加适当的文档字符串
4. 确保测试覆盖主要功能和边界情况

### 测试代码审查

- 检查测试是否覆盖了所有主要功能
- 确保测试是独立和可重复的
- 验证测试的断言是准确和有意义的
- 检查模拟和补丁的使用是否合适
