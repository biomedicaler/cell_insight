# CellInsight 测试文档

**生成时间**: 2025-09-24 05:07:55
**测试文件数**: 4
**测试用例数**: 27

## 目录

- [test_core_functionality.py](#test_core_functionalitypy)
- [test_end_to_end.py](#test_end_to_endpy)
- [test_inference_workflow.py](#test_inference_workflowpy)
- [test_training_workflow.py](#test_training_workflowpy)

## test_core_functionality.py

**测试类数**: 1
**测试用例数**: 9

### 测试用例

#### test_data_dir

- **文件**: `test_core_functionality.py`
- **类**: `TestCoreFunctionality`
- **行号**: 30

**描述**:

测试数据目录

---

#### test_data_loading_functionality

- **文件**: `test_core_functionality.py`
- **类**: `TestCoreFunctionality`
- **行号**: 66

**描述**:

测试数据加载功能

---

#### test_data_preprocessing_functionality

- **文件**: `test_core_functionality.py`
- **类**: `TestCoreFunctionality`
- **行号**: 95

**描述**:

测试数据预处理功能

---

#### test_randomness_control

- **文件**: `test_core_functionality.py`
- **类**: `TestCoreFunctionality`
- **行号**: 125

**描述**:

测试随机性控制

---

#### test_configuration_management

- **文件**: `test_core_functionality.py`
- **类**: `TestCoreFunctionality`
- **行号**: 163

**描述**:

测试配置管理功能

---

#### test_evaluation_metrics

- **文件**: `test_core_functionality.py`
- **类**: `TestCoreFunctionality`
- **行号**: 185

**描述**:

测试评估指标功能

---

#### test_model_creation

- **文件**: `test_core_functionality.py`
- **类**: `TestCoreFunctionality`
- **行号**: 216

**描述**:

测试模型创建功能

---

#### test_model_forward_pass

- **文件**: `test_core_functionality.py`
- **类**: `TestCoreFunctionality`
- **行号**: 238

**描述**:

测试模型前向传播

---

#### test_pipeline_normalization

- **文件**: `test_core_functionality.py`
- **类**: `TestCoreFunctionality`
- **行号**: 269

**描述**:

测试pipeline中的归一化处理

---

## test_end_to_end.py

**测试类数**: 1
**测试用例数**: 6

### 测试用例

#### test_data_dir

- **文件**: `test_end_to_end.py`
- **类**: `TestEndToEnd`
- **行号**: 30

**描述**:

测试数据目录

---

#### test_complete_workflow

- **文件**: `test_end_to_end.py`
- **类**: `TestEndToEnd`
- **行号**: 143

**描述**:

测试完整工作流（训练+推理）

---

#### test_data_workflow_reproducibility

- **文件**: `test_end_to_end.py`
- **类**: `TestEndToEnd`
- **行号**: 208

**描述**:

测试数据工作流可复现性

---

#### test_workflow_error_handling

- **文件**: `test_end_to_end.py`
- **类**: `TestEndToEnd`
- **行号**: 246

**描述**:

测试工作流错误处理

---

#### test_model_training_inference_consistency

- **文件**: `test_end_to_end.py`
- **类**: `TestEndToEnd`
- **行号**: 290

**描述**:

测试模型训练和推理一致性

---

#### test_metrics_calculation_consistency

- **文件**: `test_end_to_end.py`
- **类**: `TestEndToEnd`
- **行号**: 346

**描述**:

测试指标计算一致性

---

## test_inference_workflow.py

**测试类数**: 1
**测试用例数**: 6

### 测试用例

#### test_data_dir

- **文件**: `test_inference_workflow.py`
- **类**: `TestInferenceWorkflow`
- **行号**: 28

**描述**:

测试数据目录

---

#### test_inference_workflow

- **文件**: `test_inference_workflow.py`
- **类**: `TestInferenceWorkflow`
- **行号**: 90

**描述**:

测试推理工作流

---

#### test_model_loading_for_inference

- **文件**: `test_inference_workflow.py`
- **类**: `TestInferenceWorkflow`
- **行号**: 130

**描述**:

测试模型加载用于推理

---

#### test_inference_data_processing

- **文件**: `test_inference_workflow.py`
- **类**: `TestInferenceWorkflow`
- **行号**: 156

**描述**:

测试推理数据处理

---

#### test_inference_result_generation

- **文件**: `test_inference_workflow.py`
- **类**: `TestInferenceWorkflow`
- **行号**: 189

**描述**:

测试推理结果生成

---

#### test_inference_metrics_calculation

- **文件**: `test_inference_workflow.py`
- **类**: `TestInferenceWorkflow`
- **行号**: 253

**描述**:

测试推理指标计算

---

## test_training_workflow.py

**测试类数**: 1
**测试用例数**: 6

### 测试用例

#### test_data_dir

- **文件**: `test_training_workflow.py`
- **类**: `TestTrainingWorkflow`
- **行号**: 25

**描述**:

测试数据目录

---

#### test_config

- **文件**: `test_training_workflow.py`
- **类**: `TestTrainingWorkflow`
- **行号**: 37

**描述**:

测试配置

---

#### test_train_models_single_epoch

- **文件**: `test_training_workflow.py`
- **类**: `TestTrainingWorkflow`
- **行号**: 138

**描述**:

测试调用 train_models.py 训练一个 epoch

---

#### test_training_workflow_completeness

- **文件**: `test_training_workflow.py`
- **类**: `TestTrainingWorkflow`
- **行号**: 194

**描述**:

测试训练工作流完整性

---

#### test_training_data_flow

- **文件**: `test_training_workflow.py`
- **类**: `TestTrainingWorkflow`
- **行号**: 221

**描述**:

测试训练数据流

---

#### test_training_validation_flow

- **文件**: `test_training_workflow.py`
- **类**: `TestTrainingWorkflow`
- **行号**: 255

**描述**:

测试训练验证流程

---

## 测试统计

### 按类型统计

- **功能测试**: 9 个
- **推理流程测试**: 6 个
- **端到端测试**: 6 个
- **训练流程测试**: 6 个

## 运行说明

### 运行所有测试
```bash
python tests/run_tests.py
```

### 运行特定类型测试
```bash
# 功能测试
python tests/run_tests.py --type functional

# 训练流程测试
python tests/run_tests.py --type workflow

# 推理流程测试
python tests/run_tests.py --type inference

# 端到端测试
python tests/run_tests.py --type e2e
```

### 使用pytest直接运行
```bash
# 运行所有测试
pytest tests/

# 运行特定文件
pytest tests/test_core_functionality.py

# 运行特定测试用例
pytest tests/test_core_functionality.py::TestCoreFunctionality::test_data_loading_functionality
```
