#!/usr/bin/env python3
"""
通用模型训练脚本
轻量级训练协调器，具体训练逻辑交给Pipeline处理
--checkpoint_save_dir /mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/checkpoints
使用示例:
    # 基本训练
    python train_models.py --models cellprob unet --epochs 50

    # 使用随机种子进行可复现训练
    python train_models.py --models cellprob unet --epochs 50 --seed 42

    # 强制覆盖所有配置
    python train_models.py --models cellprob --force_config \\
        --epochs 100 --learning_rate 0.001 --batch_size 16 \\
        --seed 123

    # 查看可用选项
    python train_models.py --list-models
"""

import os
import sys
import yaml
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
import time
import json

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.models.auto_factory import AutoModelFactory


def load_model_config(model_name: str) -> Dict[str, Any]:
    """加载模型特定配置

    Args:
        model_name: 模型名称

    Returns:
        Dict[str, Any]: 模型配置
    """
    # 使用auto_factory获取模型信息
    factory = AutoModelFactory()
    model_info = factory.get_model_info(model_name)

    if not model_info:
        raise ValueError(f"未找到模型: {model_name}")

    return model_info["config"]


def merge_configs(
    base_config: Dict[str, Any], model_config: Dict[str, Any]
) -> Dict[str, Any]:
    """合并基础配置和模型配置

    Args:
        base_config: 基础配置
        model_config: 模型配置

    Returns:
        Dict[str, Any]: 合并后的配置
    """
    # 以模型配置为基础
    merged_config = model_config.copy()

    # 用基础配置覆盖模型配置（如果基础配置存在）
    if base_config:
        for key, value in base_config.items():
            if (
                key in merged_config
                and isinstance(merged_config[key], dict)
                and isinstance(value, dict)
            ):
                # 递归合并字典
                merged_config[key].update(value)
            else:
                # 直接覆盖
                merged_config[key] = value

    return merged_config


def setup_logging(config: Dict[str, Any], model_name: str) -> logging.Logger:
    """设置日志"""
    log_config = config.get("logging", {})
    log_level = getattr(logging, log_config.get("level", "INFO"))

    # 创建日志目录
    log_dir = Path(log_config.get("log_dir", "./logs")) / model_name
    log_dir.mkdir(parents=True, exist_ok=True)

    # 配置日志
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "training.log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    logger = logging.getLogger(f"{model_name}_trainer")
    logger.info(f"开始训练模型: {model_name}")
    return logger


def train_single_model(
    model_name: str,
    base_config: Dict[str, Any],
    output_dir: Path,
    data_dir: Optional[str] = None,
    force_config: bool = False,
    epochs: Optional[int] = None,
    learning_rate: Optional[float] = None,
    batch_size: Optional[int] = None,
    device: Optional[str] = None,
    inference_datasets: Optional[List[str]] = None,
    early_stopping: Optional[bool] = None,
    patience: int = 20,
    min_delta: float = 0.001,
    monitor_metric: str = "val_loss",
    seed: Optional[int] = None,
    # Checkpoint参数
    checkpoint_save_dir: Optional[str] = None,
    save_frequency: Optional[int] = None,
    checkpoint_monitor: Optional[str] = None,
) -> Dict[str, Any]:
    """训练单个模型

    Args:
        model_name: 模型名称
        base_config: 基础配置
        output_dir: 输出目录
        data_dir: 数据目录（覆盖配置文件）
        force_config: 是否强制使用命令行参数，覆盖配置文件中的所有对应设置
        epochs: 训练轮数（覆盖配置文件）
        learning_rate: 学习率（覆盖配置文件）
        batch_size: 批次大小（覆盖配置文件）
        device: 训练设备（覆盖配置文件）
        inference_datasets: 推理数据集列表（覆盖配置文件）
        early_stopping: 是否启用早停机制
        patience: 早停耐心值（多少个epoch没有改善就停止）
        min_delta: 早停最小改善阈值
        monitor_metric: 早停监控指标
        seed: 随机种子（覆盖配置文件，用于可复现的训练）
        checkpoint_save_dir: 检查点保存目录（覆盖配置文件）
        save_frequency: 检查点保存频率（覆盖配置文件）
        checkpoint_monitor: 检查点监控指标（覆盖配置文件）

    Returns:
        Dict[str, Any]: 训练结果
    """
    try:
        # 加载模型配置
        model_config = load_model_config(model_name)
        config = merge_configs(base_config, model_config)

        # 设置日志
        logger = setup_logging(config, model_name)

        # 处理数据目录
        if data_dir:
            if force_config:
                # 强制覆盖模式：无论配置如何都使用命令行指定的路径
                if "data" not in config:
                    config["data"] = {}
                config["data"]["data_dir"] = data_dir
                # 如果是COCO格式，也更新coco配置
                if "coco" in config["data"]:
                    config["data"]["coco"]["data_dir"] = data_dir
                logger.info(f"强制使用数据目录: {data_dir}")
            else:
                # 智能选择模式：如果配置中没有数据路径，则使用命令行指定的
                config_data_dir = config.get("data", {}).get("data_dir")
                if not config_data_dir:
                    if "data" not in config:
                        config["data"] = {}
                    config["data"]["data_dir"] = data_dir
                    # 如果是COCO格式，也更新coco配置
                    if "coco" in config["data"]:
                        config["data"]["coco"]["data_dir"] = data_dir
                    logger.info(f"配置中未指定数据目录，使用: {data_dir}")
                else:
                    logger.info(f"使用配置中的数据目录: {config_data_dir}")

        # 处理训练参数覆盖
        if force_config:
            # 强制覆盖模式：使用命令行参数覆盖所有对应设置
            if epochs is not None:
                if "training" not in config:
                    config["training"] = {}
                config["training"]["epochs"] = epochs
                logger.info(f"强制设置训练轮数: {epochs}")

            if learning_rate is not None:
                if "training" not in config:
                    config["training"] = {}
                config["training"]["learning_rate"] = learning_rate
                # 同时更新optimizer中的lr
                if "optimizer" not in config["training"]:
                    config["training"]["optimizer"] = {}
                config["training"]["optimizer"]["lr"] = learning_rate
                logger.info(f"强制设置学习率: {learning_rate}")

            if batch_size is not None:
                if "training" not in config:
                    config["training"] = {}
                config["training"]["batch_size"] = batch_size
                logger.info(f"强制设置批次大小: {batch_size}")

            if device is not None:
                if "training" not in config:
                    config["training"] = {}
                config["training"]["device"] = device
                logger.info(f"强制设置训练设备: {device}")

            # 早停配置（force_config模式下，如果提供了命令行参数则覆盖）
            if early_stopping is not None:
                if "early_stopping" not in config:
                    config["early_stopping"] = {}
                config["early_stopping"]["enabled"] = early_stopping
                config["early_stopping"]["patience"] = patience
                config["early_stopping"]["min_delta"] = min_delta
                config["early_stopping"]["monitor"] = monitor_metric
                config["early_stopping"]["mode"] = "min"  # val_loss越小越好
                logger.info(
                    f"强制设置早停配置: enabled={early_stopping}, patience={patience}, min_delta={min_delta}, monitor={monitor_metric}"
                )
            else:
                logger.info("force_config模式下未提供早停参数，使用config文件中的设置")

            # 随机种子配置
            if seed is not None:
                config["seed"] = seed
                logger.info(f"强制设置随机种子: {seed}")
        else:
            # 智能选择模式：如果配置中没有设置，则使用命令行参数
            if epochs is not None and config.get("training", {}).get("epochs") is None:
                if "training" not in config:
                    config["training"] = {}
                config["training"]["epochs"] = epochs
                logger.info(f"配置中未指定训练轮数，使用: {epochs}")

            if (
                learning_rate is not None
                and config.get("training", {}).get("learning_rate") is None
            ):
                if "training" not in config:
                    config["training"] = {}
                config["training"]["learning_rate"] = learning_rate
                if "optimizer" not in config["training"]:
                    config["training"]["optimizer"] = {}
                config["training"]["optimizer"]["lr"] = learning_rate
                logger.info(f"配置中未指定学习率，使用: {learning_rate}")

            if (
                batch_size is not None
                and config.get("training", {}).get("batch_size") is None
            ):
                if "training" not in config:
                    config["training"] = {}
                config["training"]["batch_size"] = batch_size
                logger.info(f"配置中未指定批次大小，使用: {batch_size}")

            if device is not None and config.get("training", {}).get("device") is None:
                if "training" not in config:
                    config["training"] = {}
                config["training"]["device"] = device
                logger.info(f"配置中未指定训练设备，使用: {device}")

            # 早停配置（智能选择模式）
            # 只有当config中没有enabled设置，且命令行参数提供了值时，才使用命令行参数
            if config.get("early_stopping", {}).get("enabled") is None:
                if early_stopping is not None:
                    # 命令行参数提供了值，且config中没有设置
                    if "early_stopping" not in config:
                        config["early_stopping"] = {}
                    config["early_stopping"]["enabled"] = early_stopping
                    config["early_stopping"]["patience"] = patience
                    config["early_stopping"]["min_delta"] = min_delta
                    config["early_stopping"]["monitor"] = monitor_metric
                    config["early_stopping"]["mode"] = "min"  # val_loss越小越好
                    logger.info(
                        f"配置中未指定早停设置，使用命令行参数: enabled={early_stopping}, patience={patience}, min_delta={min_delta}, monitor={monitor_metric}"
                    )
                else:
                    # config中没有设置，命令行也没有提供，使用默认值False（禁用）
                    if "early_stopping" not in config:
                        config["early_stopping"] = {}
                    config["early_stopping"]["enabled"] = False
                    logger.info("配置中未指定早停设置，默认禁用早停")
            else:
                logger.info(f"使用配置中的早停设置: enabled={config.get('early_stopping', {}).get('enabled')}")

            # 随机种子配置（智能选择模式）
            if seed is not None and config.get("seed") is None:
                config["seed"] = seed
                logger.info(f"配置中未指定随机种子，使用: {seed}")
            elif seed is not None:
                logger.info(f"使用配置中的随机种子设置")

        # Checkpoint配置覆盖
        if "checkpoint" not in config:
            config["checkpoint"] = {}

        # 处理checkpoint保存目录 - 为每个模型创建子目录
        if force_config:
            if checkpoint_save_dir is not None:
                # 为当前模型创建子目录
                model_checkpoint_dir = Path(checkpoint_save_dir) / model_name
                config["checkpoint"]["save_dir"] = str(model_checkpoint_dir)
                logger.info(f"强制设置检查点保存目录: {model_checkpoint_dir}")

            if save_frequency is not None:
                config["checkpoint"]["save_frequency"] = save_frequency
                logger.info(f"强制设置检查点保存频率: {save_frequency}")

            if checkpoint_monitor is not None:
                config["checkpoint"]["monitor"] = checkpoint_monitor
                logger.info(f"强制设置检查点监控指标: {checkpoint_monitor}")
        else:
            # 智能选择模式：如果配置中没有设置，则使用命令行参数
            if (
                checkpoint_save_dir is not None
                and config.get("checkpoint", {}).get("save_dir") is None
            ):
                # 为当前模型创建子目录
                model_checkpoint_dir = Path(checkpoint_save_dir) / model_name
                config["checkpoint"]["save_dir"] = str(model_checkpoint_dir)
                logger.info(f"配置中未指定检查点保存目录，使用: {model_checkpoint_dir}")

            if (
                save_frequency is not None
                and config.get("checkpoint", {}).get("save_frequency") is None
            ):
                config["checkpoint"]["save_frequency"] = save_frequency
                logger.info(f"配置中未指定检查点保存频率，使用: {save_frequency}")

            if (
                checkpoint_monitor is not None
                and config.get("checkpoint", {}).get("monitor") is None
            ):
                config["checkpoint"]["monitor"] = checkpoint_monitor
                logger.info(f"配置中未指定检查点监控指标，使用: {checkpoint_monitor}")

        # 创建Pipeline
        factory = AutoModelFactory()
        # 优先使用配置文件中的pipeline类型，如果没有则使用模型名称
        pipeline_type = config.get("pipeline", {}).get("type", model_name)
        pipeline = factory.create_pipeline(pipeline_type, config)
        logger.info(f"Pipeline创建完成: {pipeline_type}")

        # 创建模型
        model = factory.create_model(model_name, config.get("model", {}))
        logger.info(f"模型创建完成: {model_name}")

        # 设置模型到Pipeline
        pipeline.setup_model(model)
        logger.info("模型已设置到Pipeline")

        # 更新推理配置
        if "inference" not in config:
            config["inference"] = {}

        # 设置推理输出目录为 output_dir/model_name
        config["inference"]["output_dir"] = str(output_dir / model_name)

        # 设置推理数据集
        if inference_datasets is not None:
            if force_config:
                # 强制覆盖模式：无论配置如何都使用命令行参数
                config["inference"]["datasets"] = {
                    "train": "train" in inference_datasets,
                    "val": "val" in inference_datasets,
                    "test": "test" in inference_datasets,
                }
                logger.info(f"强制设置推理数据集: {inference_datasets}")
            else:
                # 智能选择模式：如果配置中没有设置推理数据集，则使用命令行参数
                if "datasets" not in config["inference"]:
                    config["inference"]["datasets"] = {
                        "train": "train" in inference_datasets,
                        "val": "val" in inference_datasets,
                        "test": "test" in inference_datasets,
                    }
                    logger.info(f"配置中未指定推理数据集，使用: {inference_datasets}")
                else:
                    logger.info(f"使用配置中的推理数据集设置")

        # 开始训练
        logger.info("开始训练...")
        start_time = time.time()
        # 调用Pipeline的训练方法
        training_results = pipeline.train(config)

        end_time = time.time()
        training_time = end_time - start_time

        # 保存训练结果
        results = {
            "model_name": model_name,
            "training_time": training_time,
            "config": config,
            "results": training_results,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        # 保存结果到文件
        results_file = output_dir / model_name / "training_results.json"
        results_file.parent.mkdir(parents=True, exist_ok=True)

        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"训练推理完成，耗时: {training_time:.2f}s")
        logger.info(f"结果已保存到: {results_file}")

        return results

    except Exception as e:
        logging.error(f"训练模型 {model_name} 失败: {e}")
        import traceback

        traceback.print_exc()
        return {
            "model_name": model_name,
            "error": str(e),
            "success": False,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }


def create_simple_summary(results: List[Dict[str, Any]], output_dir: Path):
    """创建简单的训练总结

    Args:
        results: 训练结果列表
        output_dir: 输出目录
    """
    # 保存简单的JSON总结
    summary = {
        "training_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_models": len(results),
        "successful_models": len([r for r in results if "training_time" in r]),
        "failed_models": len([r for r in results if "training_time" not in r]),
        "results": results,
    }

    summary_file = output_dir / "training_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    print(f"📋 训练总结已保存到: {summary_file}")


def list_available_models():
    """列出所有可用的模型"""
    factory = AutoModelFactory()
    models = factory.list_models()

    print("可用的模型:")
    for i, model_name in enumerate(models, 1):
        print(f"  {i}. {model_name}")

    return models


def setup_cuda_deterministic():
    """设置CUDA确定性环境，用于支持可复现训练"""
    import os

    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        print("已自动设置CUBLAS_WORKSPACE_CONFIG=:4096:8以支持CUDA确定性算法")


def main():
    """主函数"""
    # 在程序开始时就设置CUDA确定性环境
    setup_cuda_deterministic()

    parser = argparse.ArgumentParser(description="通用模型训练脚本")
    parser.add_argument(
        "--models",
        nargs="+",
        default=['cellpose'],
        help="要训练的模型列表，按顺序执行",
    )
    parser.add_argument("--list-models", action="store_true", help="列出所有可用的模型")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="基础配置文件路径（可选，默认使用模型目录下的config.yaml）",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="数据目录（智能模式：如果配置中未指定则使用此路径）",
    )
    parser.add_argument(
        "--force_config",
        action="store_true",
        default=True,
        help="强制模式：使用命令行参数覆盖配置文件中的所有对应设置",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default='/mnt/disk1/cell_space/dataset/Incucyte_data/cell_1/inference_results/cellpose',
        help="输出目录(推理配置中output_dir的父目录，会为每个模型创建子目录)",
    )

    # 训练参数
    parser.add_argument(
        "--epochs", type=int, default=100, help="训练轮数（覆盖配置文件设置）"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=None, help="学习率（覆盖配置文件设置）"
    )
    parser.add_argument(
        "--batch_size", type=int, default=None, help="批次大小（覆盖配置文件设置）"
    )
    parser.add_argument(
        "--device", type=str, default=None, help="训练设备（覆盖配置文件设置）"
    )

    # 早停参数已移除，现在完全由config文件控制
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="早停耐心值（多少个epoch没有改善就停止，默认20）",
    )
    parser.add_argument(
        "--min_delta",
        type=float,
        default=0.001,
        help="早停最小改善阈值（默认0.001）",
    )
    parser.add_argument(
        "--monitor_metric",
        type=str,
        default="loss",
        help="早停监控指标（默认val_loss）",
    )

    # Checkpoint参数
    parser.add_argument(
        "--checkpoint_save_dir",
        type=str,
        default=None,
        help="检查点保存目录（覆盖配置文件设置）",
    )
    parser.add_argument(
        "--save_frequency",
        type=int,
        default=None,
        help="检查点保存频率（每N个epoch保存一次，覆盖配置文件设置）",
    )
    parser.add_argument(
        "--checkpoint_monitor",
        type=str,
        default=None,
        help="检查点监控指标（覆盖配置文件设置）",
    )

    # 随机种子参数
    parser.add_argument(
        "--seed",
        type=int,
        default=1314,
        help="随机种子（覆盖配置文件设置，用于可复现的训练）",
    )

    # 推理参数
    parser.add_argument(
        "--inference_datasets",
        nargs="+",
        choices=["train", "val", "test"],
        default=["train", "val", "test"],
        help="指定推理数据集（默认：train val test）",
    )

    parser.add_argument(
        "--resume", type=str, default=None, help="从检查点恢复训练（指定模型名）"
    )
    parser.add_argument("--summary", action="store_true", help="生成训练总结报告")

    args = parser.parse_args()

    # 如果只是列出模型，则直接返回
    if args.list_models:
        list_available_models()
        return

    # 加载基础配置
    if args.config:
        # 使用指定的配置文件
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"配置文件不存在: {config_path}")
            sys.exit(1)

        with open(config_path, "r", encoding="utf-8") as f:
            base_config = yaml.safe_load(f)
    else:
        # 使用默认配置（空配置，让模型配置作为主要配置）
        base_config = {}

    # 覆盖配置（在训练时处理，因为此时配置已经合并）

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 验证模型是否存在
    factory = AutoModelFactory()
    available_models = factory.list_models()

    invalid_models = [model for model in args.models if model not in available_models]
    if invalid_models:
        print(f"❌ 以下模型不存在: {', '.join(invalid_models)}")
        print("可用的模型:")
        for model in available_models:
            print(f"  - {model}")
        sys.exit(1)

    # 训练模型
    success_count = 0
    total_count = len(args.models)
    all_results = []

    print(f"🚀 开始训练 {total_count} 个模型: {', '.join(args.models)}")
    print("=" * 60)

    for i, model_name in enumerate(args.models):
        print(f"\n📦 训练模型 {i+1}/{total_count}: {model_name}")
        print("-" * 40)

        result = train_single_model(
            model_name,
            base_config,
            output_dir,
            args.data_dir,
            args.force_config,
            args.epochs,
            args.learning_rate,
            args.batch_size,
            args.device,
            args.inference_datasets,
            None,  # early_stopping 现在完全由config文件控制
            args.patience,
            args.min_delta,
            args.monitor_metric,
            args.seed,
            # Checkpoint参数
            args.checkpoint_save_dir,
            args.save_frequency,
            args.checkpoint_monitor,
        )
        all_results.append(result)

        if "training_time" in result:
            success_count += 1
            print(f"✅ 模型 {model_name} 训练完成")
        else:
            print(f"❌ 模型 {model_name} 训练失败")

    print("\n" + "=" * 60)
    print(f"🎉 训练完成！成功: {success_count}/{total_count}")

    # 生成简单总结
    if args.summary:
        print("\n📊 生成训练总结...")
        create_simple_summary(all_results, output_dir)

    if success_count < total_count:
        print("⚠️ 部分模型训练失败，请检查日志")


if __name__ == "__main__":
    main()
