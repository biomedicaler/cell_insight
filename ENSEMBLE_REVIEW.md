# Ensemble功能实现Review

## 问题描述
Ensemble推理结果（转换成mask后）完全和lora一模一样，说明cpsam（预训练模型）没有起到作用。

## 代码执行流程分析

### 1. 模型初始化阶段（训练时）

**位置**: `base_pipeline.py` 第935-992行 `setup_model` 方法

```python
def setup_model(self, model):
    # 第941行：接收预训练模型（已加载cpsam权重）
    self.model = model.to(self.device)
    
    # 第944-948行：应用LoRA配置
    lora_config = get_lora_config(self.training_config)
    if lora_config is not None:
        self.model = apply_lora_to_model(self.model, lora_config)  # ⚠️ 此时self.model变成PeftModel
    
    # 第992行：加载checkpoint（如果配置了）
    self._load_pending_checkpoint()  # 加载LoRA权重
```

**此时状态**:
- `self.model`: PeftModel（预训练cpsam权重 + LoRA结构 + LoRA权重）

### 2. 训练完成后的推理阶段

**位置**: `base_pipeline.py` 第929行 `train` 方法

```python
# 训练完成后运行推理
self.run_inference()
```

**位置**: `base_pipeline.py` 第1009-1014行 `run_inference` 方法

```python
# 第1009-1014行：复制模型
if self.ensemble_enabled and self.model is not None:
    self.logger.info("启用ensemble模式，正在复制预训练模型...")
    self.model_ensemble = copy.deepcopy(self.model)  # ⚠️ 问题所在！
    self.model_ensemble.eval()
    self.logger.info("预训练模型复制完成")
```

**问题分析**:
- 此时 `self.model` 已经是训练好的LoRA模型（PeftModel）
- `copy.deepcopy(self.model)` 复制的是**整个PeftModel**，包括：
  - 预训练权重（cpsam）
  - LoRA适配器结构
  - **训练好的LoRA权重**（这是问题！）

### 3. 加载Checkpoint阶段

**位置**: `base_pipeline.py` 第1049-1054行

```python
# 加载checkpoint到self.model
self.load_checkpoint(
    checkpoint_path,
    load_model=True,
    load_optimizer=False,
    load_lr_scheduler=False
)
```

**此时状态**:
- `self.model`: PeftModel（预训练cpsam权重 + LoRA结构 + checkpoint中的LoRA权重）
- `self.model_ensemble`: PeftModel（预训练cpsam权重 + LoRA结构 + **训练好的LoRA权重**）

### 4. 推理阶段

**位置**: `cellpose_pipeline.py` 第326-343行

```python
if self.ensemble_enabled and self.model_ensemble is not None:
    pred_cpsam = net_utils.run_net_tiled(self.model_ensemble, ...)  # ⚠️ 实际上是LoRA模型
    pred_lora = net_utils.run_net_tiled(self.model, ...)            # LoRA模型
    predictions = 0.5 * pred_cpsam + 0.5 * pred_lora
```

**问题**:
- `model_ensemble` 和 `self.model` 都是LoRA模型
- 两者都包含训练好的LoRA权重
- 虽然 `model_ensemble` 的LoRA权重可能来自训练过程中的某个状态，但本质上都是LoRA模型
- 因此 `pred_cpsam` 和 `pred_lora` 非常相似，ensemble结果和单独lora一样

## 根本原因

**复制时机错误**：
- 在 `run_inference` 中复制 `self.model` 时，`self.model` 已经是LoRA模型
- 应该在 `setup_model` 中，**应用LoRA之前**复制预训练模型

## 正确的实现应该是

### 方案1：在setup_model中复制（推荐）

```python
def setup_model(self, model):
    self.model = model.to(self.device)
    
    # 如果启用ensemble，在应用LoRA之前复制预训练模型
    if self.ensemble_enabled:
        self.logger.info("启用ensemble模式，正在复制预训练模型...")
        self.model_ensemble = copy.deepcopy(self.model)  # ✅ 此时是纯预训练模型
        self.model_ensemble.eval()
        self.logger.info("预训练模型复制完成")
    
    # 然后应用LoRA
    lora_config = get_lora_config(self.training_config)
    if lora_config is not None:
        self.model = apply_lora_to_model(self.model, lora_config)
    
    # ... 其余代码
```

### 方案2：在模型初始化时保存预训练权重

在模型创建时（`model.py`），保存预训练权重，然后在ensemble时重新加载。

## 当前实现的问题总结

1. **复制时机错误**：在 `run_inference` 中复制时，`self.model` 已经是LoRA模型
2. **模型状态混淆**：`model_ensemble` 实际上是LoRA模型，不是纯预训练模型
3. **结果相同**：因为两个模型都是LoRA模型，ensemble结果和单独lora一样

## 验证方法

可以通过以下方式验证：

1. **检查模型类型**：
   ```python
   from peft import PeftModel
   print(isinstance(self.model_ensemble, PeftModel))  # 应该是True（当前错误）
   print(isinstance(self.model, PeftModel))           # 应该是True
   ```

2. **检查模型参数**：
   ```python
   # 检查model_ensemble是否有LoRA参数
   for name, param in self.model_ensemble.named_parameters():
       if 'lora' in name.lower():
           print(f"model_ensemble有LoRA参数: {name}")  # 当前会打印（错误）
   ```

3. **对比预测结果**：
   ```python
   # 如果pred_cpsam和pred_lora几乎相同，说明问题存在
   diff = np.abs(pred_cpsam - pred_lora).mean()
   print(f"预测差异: {diff}")  # 当前应该很小（错误）
   ```

## 修复建议

**立即修复**：将复制操作移到 `setup_model` 中，在应用LoRA之前执行。

**长期优化**：
1. 在模型初始化时保存预训练权重路径
2. Ensemble时重新加载预训练模型（而不是复制）
3. 添加验证逻辑，确保 `model_ensemble` 是纯预训练模型

---

## ✅ 修复状态

**已修复**（2026-01-15）：
- ✅ 将ensemble模型复制操作移到 `setup_model` 中，在应用LoRA之前执行
- ✅ 在 `run_inference` 中保留兼容性检查（处理直接调用run_inference的情况）
- ✅ 确保 `model_ensemble` 始终是纯预训练模型（cpsam权重），不包含LoRA结构

**修复后的执行流程**：
1. `setup_model` 中：在应用LoRA之前复制预训练模型 → `model_ensemble` = 纯预训练模型
2. `setup_model` 中：应用LoRA到 `self.model` → `self.model` = PeftModel（预训练+LoRA）
3. 训练完成后：`self.model` 包含训练好的LoRA权重
4. `run_inference` 中：加载checkpoint到 `self.model`（如果指定）
5. Ensemble推理：`model_ensemble`（纯预训练） + `self.model`（LoRA） → 真正的ensemble效果

