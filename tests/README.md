# CellInsight 测试计划

## 项目概述

CellInsight 是一个基于深度学习的细胞分割项目，主要包含以下核心模块：
- **模型系统**: 基于 Cellpose 和 Vision Transformer 的分割模型（重点测试 cellprob 模型）
- **数据加载系统**: 支持图像数据管理（不测试 COCO 格式）
- **训练流水线**: 完整的训练、验证和推理流程
- **评估系统**: 多种分割指标计算（包括 SegMetricsTorch）
- **可视化系统**: 结果展示和分析工具

## 测试策略

### 测试目标

1. **功能验证**: 验证各个功能模块正常工作
2. **训练流程**: 调用 `train_models.py` 训练一个 epoch，流程正常
3. **推理流程**: 推理流程正常工作

### 测试分类

1. **功能测试 (Functional Tests)**: 验证各个功能模块是否正常工作
2. **集成测试 (Integration Tests)**: 测试完整的训练和推理流程
3. **回归测试 (Regression Tests)**: 确保代码修改不破坏现有功能

### 测试覆盖率目标

- 代码覆盖率: ≥ 70%
- 关键功能覆盖率: 100%
- 流程完整性: 100%

### 重点测试功能

- **数据加载功能**: 验证数据加载、预处理、增强是否正常
- **数据随机性控制**: 验证数据处理的随机性完全可控（数据增强、可视化等）
- **时间统计**: 验证训练时间、推理时间统计是否准确
- **数据归一化**: 验证数据预处理和归一化是否正常
- **配置管理**: 验证配置文件加载和参数覆盖是否正常
- **检查点管理**: 验证模型保存和加载是否正常
- **评估指标**: 验证各种评估指标计算是否准确

### 随机性控制说明

**数据随机性（需要完全可控）**:
- 数据增强的随机性（旋转、翻转、缩放等）
- 数据加载的随机性（批次顺序、采样等）
- 多进程环境下的随机性（worker种子隔离）

**模型随机性（部分可控）**:
- 模型权重初始化（由随机种子控制）
- Dropout层的随机性（由随机种子控制）
- 某些特定层可能无法完全控制随机性（如某些CUDA操作、第三方库等）

**测试重点**: 
- 确保数据处理的随机性完全可控
- 确保模型中可以控制的部分（权重初始化、dropout等）由随机种子控制
- 对于无法完全控制的模型随机性，确保不影响数据处理的复现性

## 测试用例详细规划

### 1. 功能测试 (test_functional.py)

#### 1.1 数据加载功能测试

**测试目标**: 验证数据加载功能正常

**测试用例**:
- `test_image_loading()`: 测试图像文件加载
- `test_mask_loading()`: 测试掩码文件加载
- `test_data_format_support()`: 测试支持的数据格式 (.tif, .png, .jpg)
- `test_directory_structure_handling()`: 测试目录结构处理

#### 1.2 数据预处理功能测试

**测试目标**: 验证数据预处理功能正常

**测试用例**:
- `test_image_normalization()`: 测试图像归一化
- `test_data_type_conversion()`: 测试数据类型转换
- `test_image_resizing()`: 测试图像尺寸调整
- `test_data_augmentation()`: 测试数据增强功能

#### 1.3 随机性控制测试

**测试目标**: 验证随机性控制（数据完全可控，模型部分可控）

**测试用例**:
- `test_data_augmentation_reproducibility()`: 测试数据增强可复现性
- `test_data_loading_reproducibility()`: 测试数据加载可复现性
- `test_worker_seed_isolation()`: 测试多进程环境下的种子隔离
- `test_epoch_seed_consistency()`: 测试epoch间种子一致性
- `test_model_controllable_randomness()`: 测试模型可控随机性（权重初始化、dropout等）
- `test_different_seeds_different_data()`: 测试不同种子的数据差异性


#### 1.4 配置管理功能测试

**测试目标**: 验证配置管理功能正常

**测试用例**:
- `test_config_loading()`: 测试配置文件加载
- `test_config_validation()`: 测试配置验证
- `test_parameter_override()`: 测试参数覆盖

#### 1.5 评估指标功能测试

**测试目标**: 验证评估指标计算正常

**测试用例**:
- `test_dice_calculation()`: 测试Dice系数计算
- `test_iou_calculation()`: 测试IoU计算
- `test_precision_recall_calculation()`: 测试精确率和召回率计算
- `test_metrics_consistency()`: 测试指标计算一致性

### 2. 集成测试 (test_integration.py)

#### 2.1 完整训练流程测试

**测试目标**: 验证调用 `train_models.py` 训练一个 epoch 流程正常

**测试用例**:
- `test_train_models_single_epoch()`: 测试调用 train_models.py 训练一个 epoch
- `test_training_workflow_completeness()`: 测试训练工作流完整性
- `test_data_loading_to_training()`: 测试数据加载到训练的完整流程
- `test_training_to_validation()`: 测试训练到验证的完整流程

#### 2.2 推理流程测试

**测试目标**: 验证推理流程正常

**测试用例**:
- `test_inference_workflow()`: 测试推理工作流
- `test_model_loading_for_inference()`: 测试模型加载用于推理
- `test_inference_data_processing()`: 测试推理数据处理

### 3. 回归测试 (test_regression.py)

#### 3.1 功能回归测试

**测试目标**: 确保代码修改不破坏现有功能

**测试用例**:
- `test_data_training_reproducibility()`: 测试数据训练可复现性
- `test_inference_consistency()`: 测试推理一致性
- `test_metrics_consistency()`: 测试指标一致性

## 核心测试用例

### 1. 关键功能测试 (test_core_functionality.py)

**测试目标**: 验证核心功能正常工作

**测试用例**:
- `test_data_loading_functionality()`: 测试数据加载功能
- `test_data_preprocessing_functionality()`: 测试数据预处理功能
- `test_randomness_control()`: 测试随机性控制
- `test_configuration_management()`: 测试配置管理功能
- `test_evaluation_metrics()`: 测试评估指标功能

### 2. 训练流程测试 (test_training_workflow.py)

**测试目标**: 验证调用 `train_models.py` 训练一个 epoch 流程正常

**测试用例**:
- `test_train_models_single_epoch()`: 测试调用 train_models.py 训练一个 epoch
- `test_training_workflow_completeness()`: 测试训练工作流完整性

### 3. 推理流程测试 (test_inference_workflow.py)

**测试目标**: 验证推理流程正常

**测试用例**:
- `test_inference_workflow()`: 测试推理工作流
- `test_inference_data_processing()`: 测试推理数据处理

### 4. 端到端测试 (test_end_to_end.py)

**测试目标**: 验证完整的端到端流程

**测试用例**:
- `test_complete_workflow()`: 测试完整工作流（训练+推理）
- `test_data_workflow_reproducibility()`: 测试数据工作流可复现性

## 测试环境要求

### 软件要求
- Python 3.8+
- PyTorch 1.12+
- CUDA 11.0+ (可选)
- 测试依赖包 (见 requirements-test.txt)

### 测试数据准备

#### 1. 单元测试数据
- 小尺寸测试图像 (32x32, 64x64)
- 模拟掩码数据
- 边界条件测试数据

#### 2. 集成测试数据
- 中等尺寸测试图像 (256x256, 512x512)
- 完整的数据集结构
- 多种格式的测试数据

## 测试执行策略

### 1. 测试执行顺序
1. 功能测试 (最快，最基础)
2. 集成测试 (中等速度)
3. 端到端测试 (最慢，最全面)
4. 回归测试 (持续集成)

### 2. 测试环境隔离
- 每个测试使用独立的临时目录
- 测试间不共享状态
- 清理测试产生的文件

### 3. 测试数据管理
- 使用固定种子生成测试数据
- 避免依赖外部数据文件
- 提供数据生成工具

## 测试质量保证

### 1. 代码覆盖率
- 使用 pytest-cov 测量覆盖率
- 目标覆盖率: ≥ 70%
- 关键功能覆盖率: 100%

### 2. 测试稳定性
- 使用固定随机种子
- 避免时间相关的测试
- 处理异步操作

### 3. 测试可维护性
- 清晰的测试命名
- 详细的测试文档
- 模块化的测试结构

## 测试工具和框架

### 主要测试框架
- **pytest**: 主要测试框架
- **pytest-cov**: 代码覆盖率
- **pytest-xdist**: 并行测试
- **pytest-mock**: 模拟对象

### 测试工具
- **torch.testing**: PyTorch测试工具
- **numpy.testing**: NumPy测试工具
- **PIL**: 图像处理测试
- **tempfile**: 临时文件管理


## 测试执行命令

### 基本测试命令
```bash
# 运行所有测试
pytest

# 运行特定模块测试
pytest tests/test_functional.py

# 运行特定测试文件
pytest tests/test_core_functionality.py

# 运行特定测试用例
pytest tests/test_core_functionality.py::test_data_loading_functionality

# 并行运行测试
pytest -n auto

# 生成覆盖率报告
pytest --cov=src --cov-report=html

# 生成测试报告
pytest --html=test-report.html --self-contained-html
```

### 测试环境设置
```bash
# 安装测试依赖
pip install -r requirements-test.txt

# 设置测试环境变量
export PYTHONPATH=$PWD:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0  # 可选，指定GPU

# 运行测试
pytest
```

### 测试文档生成
```bash
# 生成测试用例文档
python -c "
import subprocess
import os

def generate_test_docs():
    # 运行测试收集
    result = subprocess.run(['pytest', 'tests/', '--collect-only', '-q'], 
                          capture_output=True, text=True)
    
    # 解析测试收集结果
    test_cases = []
    for line in result.stdout.split('\n'):
        if '::' in line and 'test_' in line:
            test_cases.append(line.strip())
    
    # 生成文档
    with open('test_documentation.md', 'w', encoding='utf-8') as f:
        f.write('# 测试用例文档\n\n')
        f.write('## 测试用例列表\n\n')
        for i, test_case in enumerate(test_cases, 1):
            f.write(f'{i}. {test_case}\n')
        
        f.write('\n## 测试执行结果\n\n')
        f.write('详细的测试执行结果请参考 test-report.html\n')
    
    print('测试文档已生成: test_documentation.md')

generate_test_docs()
"
```

## 测试数据生成

### 1. 模拟数据生成器
- 随机图像生成
- 合成掩码生成
- 边界条件数据生成

### 2. 真实数据准备
- 小规模真实数据集
- 多种格式数据
- 标注数据验证

### 3. 数据验证工具
- 数据格式检查
- 数据完整性验证
- 数据质量评估

## 持续集成配置

### GitLab CI 配置 (.gitlab-ci.yml)
```yaml
stages:
  - test
  - coverage
  - docs

variables:
  PYTHON_VERSION: "3.8"
  PIP_CACHE_DIR: "$CI_PROJECT_DIR/.cache/pip"

cache:
  paths:
    - .cache/pip
    - venv/

test:
  stage: test
  image: python:${PYTHON_VERSION}
  before_script:
    - python -m venv venv
    - source venv/bin/activate
    - pip install --upgrade pip
    - pip install -r requirements.txt
    - pip install -r requirements-test.txt
  script:
    - source venv/bin/activate
    - pytest tests/ -v --tb=short
  artifacts:
    reports:
      junit: test-results.xml
    paths:
      - test-results.xml
    expire_in: 1 week

coverage:
  stage: coverage
  image: python:${PYTHON_VERSION}
  before_script:
    - python -m venv venv
    - source venv/bin/activate
    - pip install --upgrade pip
    - pip install -r requirements.txt
    - pip install -r requirements-test.txt
  script:
    - source venv/bin/activate
    - pytest tests/ --cov=src --cov-report=xml --cov-report=html
  artifacts:
    reports:
      coverage_report:
        coverage_format: cobertura
        path: coverage.xml
    paths:
      - coverage.xml
      - htmlcov/
    expire_in: 1 week
  coverage: '/TOTAL.*\s+(\d+%)$/'

docs:
  stage: docs
  image: python:${PYTHON_VERSION}
  before_script:
    - python -m venv venv
    - source venv/bin/activate
    - pip install --upgrade pip
    - pip install -r requirements.txt
    - pip install -r requirements-test.txt
    - pip install pytest-html sphinx sphinx-rtd-theme
  script:
    - source venv/bin/activate
    - pytest tests/ --html=test-report.html --self-contained-html
    - python -c "
import pytest
import subprocess
import os

# 生成测试文档
def generate_test_docs():
    # 运行测试并生成报告
    result = subprocess.run(['pytest', 'tests/', '--collect-only', '-q'], 
                          capture_output=True, text=True)
    
    # 解析测试收集结果
    test_cases = []
    for line in result.stdout.split('\n'):
        if '::' in line and 'test_' in line:
            test_cases.append(line.strip())
    
    # 生成文档
    with open('test_documentation.md', 'w', encoding='utf-8') as f:
        f.write('# 测试用例文档\n\n')
        f.write('## 测试用例列表\n\n')
        for i, test_case in enumerate(test_cases, 1):
            f.write(f'{i}. {test_case}\n')
        
        f.write('\n## 测试执行结果\n\n')
        f.write('详细的测试执行结果请参考 test-report.html\n')
    
    print('测试文档已生成: test_documentation.md')

generate_test_docs()
"
  artifacts:
    paths:
      - test-report.html
      - test_documentation.md
    expire_in: 1 month
  only:
    - main
    - develop
```

## 测试报告

### 1. 测试结果报告
- 测试通过率
- 失败测试详情

### 2. 覆盖率报告
- 代码覆盖率统计
- 未覆盖代码分析
- 覆盖率趋势

## 测试维护

### 1. 定期更新
- 测试用例更新
- 测试数据更新
- 测试工具升级

### 2. 测试优化
- 测试稳定性改进
- 测试覆盖率提升

### 3. 问题跟踪
- 测试失败原因分析
- 测试用例改进
- 测试环境问题解决

---

## 总结

本测试计划专注于 CellInsight 项目的核心功能验证，确保各个功能模块正常工作，训练和推理流程能够正常运行。

### 主要特点

1. **功能导向**: 重点验证各个功能模块是否正常工作
2. **流程验证**: 确保调用 `train_models.py` 训练一个 epoch 流程正常
3. **推理验证**: 确保推理流程正常工作
4. **GitLab CI 集成**: 完整的 GitLab CI/CD 配置，支持自动化测试和文档生成
5. **测试文档导出**: 便利的测试文档生成功能，便于团队协作和文档维护
6. **WandB可视化**: 可视化功能通过WandB实现，无需单独测试

### 核心测试目标

1. **功能验证**: 验证数据加载、预处理、配置管理、评估指标等功能正常
2. **训练流程**: 调用 `train_models.py` 训练一个 epoch，流程正常
3. **推理流程**: 推理流程正常工作
4. **随机性控制**: 验证随机性控制（数据完全可控，模型部分可控）
5. **可复现性**: 确保训练过程中的数据处理完全可复现，模型可控部分由种子控制

### 通过实施这个测试计划，我们可以：

1. **确保功能正常**: 通过功能测试确保各个模块正常工作
2. **验证流程完整**: 通过集成测试确保训练和推理流程完整
3. **提高开发效率**: 通过自动化测试和文档生成加速开发迭代
4. **建立质量保证体系**: 通过 GitLab CI 建立持续集成的质量保证体系
5. **便于团队协作**: 通过测试文档导出功能便于团队协作和知识共享

### 测试文档导出功能

测试完成后，可以通过以下方式导出测试文档：
- 自动生成测试用例列表
- 生成详细的测试执行报告
- 支持 HTML 格式的测试报告
- 集成到 GitLab CI 中自动生成和保存
