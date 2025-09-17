#!/usr/bin/env python3
"""
通用模型训练脚本
轻量级训练协调器，具体训练逻辑交给Pipeline处理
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
    force_data_dir: bool = False,
) -> Dict[str, Any]:
    """训练单个模型

    Args:
        model_name: 模型名称
        base_config: 基础配置
        output_dir: 输出目录
        data_dir: 数据目录（覆盖配置文件）
        force_data_dir: 是否强制使用data_dir，覆盖所有配置中的数据路径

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
            if force_data_dir:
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

        logger.info(f"训练完成，耗时: {training_time:.2f}s")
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


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="通用模型训练脚本")
    parser.add_argument(
        "--models", nargs="+", default=["cellpose"], help="要训练的模型列表，按顺序执行"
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
        "--force_data_dir",
        action="store_true",
        help="强制模式：无论配置如何都使用--data_dir指定的路径",
    )
    parser.add_argument("--output_dir", type=str, default="./results", help="输出目录")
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

    # 保存基础配置
    with open(output_dir / "base_config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(base_config, f, default_flow_style=False, allow_unicode=True)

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
            model_name, base_config, output_dir, args.data_dir, args.force_data_dir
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
