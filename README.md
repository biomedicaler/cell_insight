# CellInsight - 深度学习细胞分割项目

## 项目简介

CellInsight 是一个基于深度学习的细胞分割项目，专门用于处理显微镜图像中的细胞检测和分割任务。该项目提供了完整的深度学习流水线，包括数据处理、模型训练、质量评估和结果可视化等功能。

## 项目特性

- 🧬 **专业细胞分割**: 基于 Cellpose 和 Vision Transformer 的先进分割算法
- 🔄 **大图处理**: 支持大尺寸图像的分块处理和结果合并
- 📊 **质量评估**: 多种评估指标和可视化工具
- 🎨 **丰富可视化**: 交互式结果展示和分析工具
- 🧪 **自动化测试**: 完整的测试框架确保代码质量
- ⚡ **高性能**: 优化的数据处理和模型推理流程
- 🔧 **模块化设计**: 高度可扩展的架构，支持多种模型和数据处理方式
- 📈 **实验跟踪**: 集成 WandB 进行实验管理和可视化

## 项目结构

```
CellInsight/
├── README.md                     # 项目说明文档
├── requirements.txt              # Python依赖包
├── setup.py                     # 项目安装配置
├── environment.yml               # Conda环境配置
├── train_models.py              # 主训练脚本
├── src/                         # 源代码目录
│   ├── __init__.py
│   ├── models/                  # 神经网络模型
│   │   ├── __init__.py
│   │   ├── base_model.py        # 基础模型类
│   │   ├── auto_factory.py      # 模型自动工厂
│   │   ├── auto_discovery.py    # 模型自动发现
│   │   ├── registry.py          # 模型注册器
│   │   ├── cellpose/            # Cellpose模型实现
│   │   │   ├── __init__.py
│   │   │   ├── model.py         # Cellpose模型包装器
│   │   │   ├── models.py        # Cellpose原始模型
│   │   │   ├── transformer_mp.py # TransformerMP网络
│   │   │   ├── vit_sam.py       # ViT-SAM模型
│   │   │   └── config.yaml      # Cellpose配置
│   │   └── cell_insight/        # CellInsight模型实现
│   │       ├── __init__.py
│   │       └── transformer_mp.py
│   ├── dataloader/              # 数据加载器
│   │   ├── __init__.py
│   │   ├── base_data_manager.py # 基础数据管理器
│   │   ├── image_data_manager.py # 图像数据管理器
│   │   ├── coco_data_manager.py # COCO数据管理器
│   │   ├── data_manager_factory.py # 数据管理器工厂
│   │   ├── image_dataset.py     # 图像数据集
│   │   └── coco_dataset.py      # COCO数据集
│   ├── pipeline/                # 训练流水线
│   │   ├── __init__.py
│   │   ├── base_pipeline.py     # 基础流水线
│   │   ├── cellpose_pipeline.py # Cellpose流水线
│   │   ├── wandb_pipeline.py    # WandB流水线
│   │   ├── wandb_cellpose_pipeline.py # WandB Cellpose流水线
│   │   ├── metric_pipeline.py   # 指标流水线
│   │   └── visualization_pipeline.py # 可视化流水线
│   ├── evaluation/              # 质量评估组件
│   │   ├── __init__.py
│   │   ├── base_metrics.py      # 评估指标基类
│   │   └── segmentation_metrics.py # 分割评估指标
│   ├── training/                # 训练相关
│   │   ├── __init__.py
│   │   └── ...
│   ├── utils/                   # 工具函数
│   │   ├── __init__.py
│   │   └── ...
│   └── visualization/           # 可视化组件
│       ├── __init__.py
│       └── ...
├── tests/                       # 测试目录
│   ├── __init__.py
│   └── ...
├── results/                     # 结果目录
│   └── base_config.yaml
├── logs/                        # 日志目录
├── wandb/                       # WandB实验跟踪目录
└── __pycache__/                 # Python缓存目录
```

## 核心组件

### 1. 模型系统 (Models)
- **CellposeModel**: 基于 Cellpose 的细胞分割模型
- **TransformerMP**: 基于 Vision Transformer 的多尺度分割网络
- **ViT-SAM**: 结合 SAM 的 Vision Transformer 模型
- **自动模型工厂**: 支持动态模型加载和配置

### 2. 数据加载系统 (DataLoader)
- **ImageDataManager**: 图像数据管理器，支持多种格式
- **COCODataManager**: COCO格式数据管理器
- **数据增强**: 自动数据增强和预处理
- **内存优化**: 高效的大数据集处理

### 3. 训练流水线 (Pipeline)
- **BasePipeline**: 基础训练流水线
- **CellposePipeline**: 专门的 Cellpose 训练流水线
- **WandBPipeline**: 集成 WandB 的实验跟踪流水线
- **指标流水线**: 训练过程中的指标计算和记录

### 4. 评估系统 (Evaluation)
- **分割指标**: IoU, Dice, F1, 精确度, 召回率等
- **细胞计数**: 细胞数量统计和准确性评估
- **边界质量**: 分割边界质量分析

### 5. 可视化系统 (Visualization)
- **结果展示**: 分割结果的可视化展示
- **指标图表**: 训练指标和评估结果的可视化
- **交互式查看**: 支持交互式结果查看

## 快速开始

### 环境配置

#### 使用 Conda 创建环境

```bash
# 创建环境
conda env create -f environment.yml

# 激活环境
conda activate cell_insight
```

#### 使用 pip 安装

```bash
# 安装依赖
pip install -r requirements.txt
```

### 基本使用

#### 训练模型

```bash
# 训练 Cellpose 模型
python train_models.py --models cellpose --epochs 100

# 训练多个模型
python train_models.py --models cellpose,cell_insight --epochs 50

# 指定数据目录和输出目录
python train_models.py --models cellpose --data_dir /path/to/data --output_dir /path/to/results
```

#### 配置模型

每个模型都有独立的配置文件，位于 `src/models/{model_name}/config.yaml`：

```yaml
# 模型配置示例
model:
  name: "CellposeModel"
  pretrained_model: "cpsam"
  backbone: "vit_b"
  patch_size: 8
  bsize: 256
  rdrop: 0.4

# 训练配置
training:
  learning_rate: 0.001
  batch_size: 8
  num_epochs: 100
  optimizer:
    type: "adam"
    lr: 0.001
    weight_decay: 0.0001

# 数据配置
data:
  data_dir: "/path/to/your/dataset"
  image_formats: [".tif", ".tiff", ".png", ".jpg"]
  label_type: "flow_labels"
```

## 支持的模型

### Cellpose
- **描述**: 基于 Cellpose 的细胞分割模型
- **特点**: 支持多种细胞类型，高精度分割
- **配置**: `src/models/cellpose/config.yaml`

### Cell Insight
- **描述**: 自定义的细胞分割模型
- **特点**: 基于 Transformer 架构，支持多尺度特征提取
- **配置**: `src/models/cell_insight/config.yaml`

## 数据格式

### 支持的数据格式
- **图像格式**: TIFF, PNG, JPEG, JPG
- **标签格式**: 流场标签 (flow_labels)
- **数据结构**: 支持预分割的数据集结构

### 数据目录结构
```
data/
├── train/          # 训练数据
│   ├── images/     # 训练图像
│   ├── masks/      # 训练掩码
│   └── flows/      # 训练流场
├── val/            # 验证数据
│   ├── images/     # 验证图像
│   ├── masks/      # 验证掩码
│   └── flows/      # 验证流场
└── test/           # 测试数据
    ├── images/     # 测试图像
    ├── masks/      # 测试掩码
    └── flows/      # 测试流场
```

## 实验跟踪

项目集成了 WandB 进行实验跟踪：

- **项目**: cellinsight
- **实体**: crxc
- **功能**: 训练指标可视化、模型权重保存、超参数调优

## 测试

运行测试套件：

```bash
# 运行所有测试
pytest tests/

# 运行特定测试
pytest tests/test_models.py -v

# 运行集成测试
pytest tests/test_integration.py -v
```

## 开发指南

### 添加新模型

1. 在 `src/models/` 下创建新的模型目录
2. 实现模型类，继承 `BaseModel`
3. 创建配置文件 `config.yaml`
4. 在 `src/models/registry.py` 中注册模型

### 添加新数据管理器

1. 在 `src/dataloader/` 下创建新的数据管理器
2. 继承 `BaseDataManager` 类
3. 在 `src/dataloader/data_manager_factory.py` 中注册

### 添加新流水线

1. 在 `src/pipeline/` 下创建新的流水线
2. 继承 `BasePipeline` 类
3. 实现必要的抽象方法
