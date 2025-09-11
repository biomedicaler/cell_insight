"""
自动模型工厂
基于依赖注入的自动模型创建和管理
"""

from typing import Dict, Any, List, Optional
import logging
from .registry import (
    ModelRegistry,
    create_model,
    create_pipeline,
    create_model_with_pipeline,
)

logger = logging.getLogger(__name__)


class AutoModelFactory:
    """自动模型工厂"""

    def __init__(self):
        """初始化工厂"""
        self.registry = ModelRegistry()
        # 自动发现模型和Pipeline
        self.discover_models()

    def list_models(self) -> List[str]:
        """列出所有可用的模型

        Returns:
            List[str]: 模型名称列表
        """
        return self.registry.list_models()

    def list_pipelines(self) -> List[str]:
        """列出所有可用的Pipeline

        Returns:
            List[str]: Pipeline名称列表
        """
        return self.registry.list_pipelines()

    def get_model_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        """获取模型信息

        Args:
            model_name: 模型名称

        Returns:
            Optional[Dict[str, Any]]: 模型信息
        """
        model_info = self.registry.get_model(model_name)
        if not model_info:
            return None

        # 加载配置信息
        config = {}
        if model_info["config_file"]:
            config = self.registry._load_config(model_info["config_file"])

        return {
            "name": model_name,
            "class_name": model_info["class"].__name__,
            "module": model_info["module"],
            "config_file": model_info["config_file"],
            "config": config,
        }

    def create_model(self, model_name: str, config: Dict[str, Any] = None):
        """创建模型实例

        Args:
            model_name: 模型名称
            config: 配置字典

        Returns:
            模型实例
        """
        try:
            return self.registry.create_model(model_name, config)
        except Exception as e:
            logger.error(f"创建模型失败 {model_name}: {e}")
            raise

    def create_pipeline(self, pipeline_name: str, config: Dict[str, Any] = None):
        """创建Pipeline实例

        Args:
            pipeline_name: Pipeline名称
            config: 配置字典

        Returns:
            Pipeline实例
        """
        try:
            return self.registry.create_pipeline(pipeline_name, config)
        except Exception as e:
            logger.error(f"创建Pipeline失败 {pipeline_name}: {e}")
            raise

    def create_model_with_pipeline(
        self, model_name: str, config: Dict[str, Any] = None
    ):
        """创建模型和Pipeline

        Args:
            model_name: 模型名称
            config: 配置字典

        Returns:
            tuple: (model, pipeline)
        """
        try:
            return self.registry.create_model_with_pipeline(model_name, config)
        except Exception as e:
            logger.error(f"创建模型和Pipeline失败 {model_name}: {e}")
            raise

    def discover_models(self) -> Dict[str, Dict[str, Any]]:
        """发现所有已注册的模型

        Returns:
            Dict[str, Dict[str, Any]]: 模型信息字典
        """
        models = {}
        for model_name in self.list_models():
            models[model_name] = self.get_model_info(model_name)
        return models

    def validate_model(self, model_name: str) -> bool:
        """验证模型是否可以正常创建

        Args:
            model_name: 模型名称

        Returns:
            bool: 是否有效
        """
        try:
            model = self.create_model(model_name)
            return model is not None
        except Exception as e:
            logger.warning(f"模型验证失败 {model_name}: {e}")
            return False

    def get_model_dependencies(self, model_name: str) -> List[str]:
        """获取模型依赖

        Args:
            model_name: 模型名称

        Returns:
            List[str]: 依赖列表
        """
        model_info = self.get_model_info(model_name)
        if not model_info:
            return []

        dependencies = []
        config = model_info.get("config", {})

        # 检查Pipeline依赖
        pipeline_config = config.get("pipeline", {})
        if pipeline_config:
            pipeline_type = pipeline_config.get("type")
            if pipeline_type:
                dependencies.append(f"pipeline:{pipeline_type}")

        # 检查其他依赖
        model_config = config.get("model", {})
        if "backbone" in model_config:
            dependencies.append(f"backbone:{model_config['backbone']}")

        return dependencies


# 全局工厂实例
factory = AutoModelFactory()


# 便捷函数
def list_models() -> List[str]:
    """列出所有模型"""
    return factory.list_models()


def list_pipelines() -> List[str]:
    """列出所有Pipeline"""
    return factory.list_pipelines()


def create_model(model_name: str, config: Dict[str, Any] = None):
    """创建模型"""
    return factory.create_model(model_name, config)


def create_pipeline(pipeline_name: str, config: Dict[str, Any] = None):
    """创建Pipeline"""
    return factory.create_pipeline(pipeline_name, config)


def create_model_with_pipeline(model_name: str, config: Dict[str, Any] = None):
    """创建模型和Pipeline"""
    return factory.create_model_with_pipeline(model_name, config)


def get_model_info(model_name: str) -> Optional[Dict[str, Any]]:
    """获取模型信息"""
    return factory.get_model_info(model_name)


def discover_models() -> Dict[str, Dict[str, Any]]:
    """发现所有模型"""
    return factory.discover_models()
