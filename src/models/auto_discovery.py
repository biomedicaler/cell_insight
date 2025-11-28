"""
自动发现模块
自动发现和加载所有模型和Pipeline
"""

import importlib
import pkgutil
from pathlib import Path
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


def auto_discover_models():
    """自动发现所有模型和Pipeline"""
    """自动发现并导入所有模型和Pipeline模块"""

    # 获取models包路径
    models_path = Path(__file__).parent

    # 自动发现所有子模块
    for importer, modname, ispkg in pkgutil.iter_modules([str(models_path)]):
        # 跳过特殊模块和已删除的模块
        if modname.startswith("_"):
            continue

        # 跳过非模型模块
        if modname in ["registry", "auto_factory", "auto_discovery", "base_model"]:
            continue

        try:
            # 导入模块
            module_name = f"src.models.{modname}"
            importlib.import_module(module_name)
            logger.debug(f"自动导入模块: {module_name}")
        except Exception as e:
            logger.warning(f"导入模块失败 {modname}: {e}")
            # 继续处理其他模块，不中断

    # 递归发现pipeline模块
    discover_pipeline_modules()


def discover_pipeline_modules():
    """递归发现所有pipeline模块"""
    import src.pipeline

    # 获取pipeline包的路径
    pipeline_path = Path(src.pipeline.__file__).parent

    logger.debug(f"开始递归扫描pipeline目录: {pipeline_path}")

    # 递归扫描所有子目录
    discovered_modules = []
    for py_file in pipeline_path.rglob("*.py"):
        # 跳过__init__.py和__pycache__目录
        if py_file.name == "__init__.py" or "__pycache__" in str(py_file):
            continue

        # 计算相对于pipeline目录的模块路径
        relative_path = py_file.relative_to(pipeline_path)
        module_parts = list(relative_path.parts[:-1]) + [relative_path.stem]

        # 构建完整的模块名
        module_name = "src.pipeline." + ".".join(module_parts)
        discovered_modules.append(module_name)

        try:
            __import__(module_name)
            logger.debug(f"成功导入Pipeline模块: {module_name}")
        except Exception as e:
            logger.warning(f"导入Pipeline模块失败 {module_name}: {e}")
            # 继续导入其他模块，不中断

    logger.debug(f"发现并尝试导入 {len(discovered_modules)} 个pipeline模块")
    return discovered_modules


def discover_model_files() -> List[Path]:
    """发现所有模型文件

    Returns:
        List[Path]: 模型文件路径列表
    """
    models_path = Path(__file__).parent
    model_files = []

    # 查找所有model.py文件
    for model_file in models_path.rglob("model.py"):
        if model_file.parent.name != "__pycache__":
            model_files.append(model_file)

    return model_files


def discover_config_files() -> List[Path]:
    """发现所有配置文件

    Returns:
        List[Path]: 配置文件路径列表
    """
    models_path = Path(__file__).parent
    config_files = []

    # 查找所有config.yaml文件
    for config_file in models_path.rglob("config.yaml"):
        if config_file.parent.name != "__pycache__":
            config_files.append(config_file)

    return config_files


def validate_model_structure() -> Dict[str, Any]:
    """验证模型结构

    Returns:
        Dict[str, Any]: 验证结果
    """
    results = {
        "valid_models": [],
        "invalid_models": [],
        "missing_configs": [],
        "errors": [],
    }

    model_files = discover_model_files()
    config_files = discover_config_files()

    # 检查每个模型文件
    for model_file in model_files:
        model_name = model_file.parent.name

        try:
            # 检查是否有对应的配置文件
            config_file = model_file.parent / "config.yaml"
            if not config_file.exists():
                results["missing_configs"].append(str(config_file))

            # 检查模型文件是否可以导入
            # 计算相对于项目根目录的模块路径
            project_root = Path(__file__).parent.parent.parent
            module_path = model_file.relative_to(project_root)
            module_parts = list(module_path.parts)
            module_name = ".".join(module_parts).replace(".py", "")

            importlib.import_module(module_name)
            results["valid_models"].append(model_name)

        except Exception as e:
            results["invalid_models"].append(model_name)
            results["errors"].append(f"{model_name}: {e}")

    return results


def auto_register_all():
    """自动注册所有模型和Pipeline"""
    """自动发现并注册所有模型和Pipeline"""

    logger.info("开始自动发现模型和Pipeline...")

    # 自动发现模块
    auto_discover_models()

    # 验证结构
    validation_results = validate_model_structure()

    if validation_results["valid_models"]:
        logger.info(f"发现有效模型: {validation_results['valid_models']}")

    if validation_results["invalid_models"]:
        logger.warning(f"发现无效模型: {validation_results['invalid_models']}")

    if validation_results["missing_configs"]:
        logger.warning(f"缺少配置文件: {validation_results['missing_configs']}")

    if validation_results["errors"]:
        for error in validation_results["errors"]:
            logger.error(f"验证错误: {error}")

    # 显示发现的pipeline信息
    try:
        from src.models.auto_factory import AutoModelFactory

        factory = AutoModelFactory()
        pipelines = factory.list_pipelines()
        logger.info(f"发现 {len(pipelines)} 个Pipeline: {pipelines}")
    except Exception as e:
        logger.warning(f"获取Pipeline列表失败: {e}")

    logger.info("自动发现完成")


# 在模块导入时自动执行发现
if __name__ == "__main__":
    # 当直接运行此文件时，设置路径并执行发现
    import sys
    import os

    project_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    sys.path.insert(0, project_root)

    print("🔍 开始自动发现模型和Pipeline...")
    auto_register_all()

    # 测试导入
    try:
        from src.models import list_models, list_pipelines

        print(f"✅ 发现模型: {list_models()}")
        print(f"✅ 发现Pipeline: {list_pipelines()}")
    except Exception as e:
        print(f"❌ 导入测试失败: {e}")
else:
    # 作为模块导入时自动执行
    auto_register_all()
