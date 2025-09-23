"""
模型注册系统
基于依赖注入的自动模型注册和发现
"""

import inspect
import yaml
from abc import ABC, abstractmethod
from typing import Dict, Any, Type, Callable, Optional, List
from pathlib import Path
import logging
from ..utils.yaml_loader import load_model_config_with_wandb_vars

logger = logging.getLogger(__name__)


class ModelRegistry:
    """模型注册表"""

    _models: Dict[str, Dict[str, Any]] = {}
    _pipelines: Dict[str, Type] = {}

    @classmethod
    def register_model(cls, name: str, config_file: str = None):
        """模型注册装饰器

        Args:
            name: 模型名称
            config_file: 配置文件路径（相对于models目录）
        """

        def decorator(model_class: Type):
            # 确定配置文件路径
            final_config_file = config_file
            if final_config_file is None:
                module_path = Path(model_class.__module__.replace(".", "/"))
                final_config_file = f"{module_path.name}/config.yaml"

            # 获取模型信息
            model_info = {
                "class": model_class,
                "name": name,
                "config_file": final_config_file,
                "module": model_class.__module__,
                "creator": getattr(model_class, "create", None) or model_class,
            }

            cls._models[name] = model_info
            logger.info(f"注册模型: {name} -> {model_class.__name__}")
            return model_class

        return decorator

    @classmethod
    def register_pipeline(cls, name: str):
        """Pipeline注册装饰器

        Args:
            name: Pipeline名称
        """

        def decorator(pipeline_class: Type):
            cls._pipelines[name] = pipeline_class
            logger.info(f"注册Pipeline: {name} -> {pipeline_class.__name__}")
            return pipeline_class

        return decorator

    @classmethod
    def get_model(cls, name: str) -> Optional[Dict[str, Any]]:
        """获取模型信息

        Args:
            name: 模型名称

        Returns:
            Dict[str, Any]: 模型信息
        """
        return cls._models.get(name)

    @classmethod
    def get_pipeline(cls, name: str) -> Optional[Type]:
        """获取Pipeline类

        Args:
            name: Pipeline名称

        Returns:
            Type: Pipeline类
        """
        return cls._pipelines.get(name)

    @classmethod
    def list_models(cls) -> List[str]:
        """列出所有注册的模型

        Returns:
            List[str]: 模型名称列表
        """
        return list(cls._models.keys())

    @classmethod
    def list_pipelines(cls) -> List[str]:
        """列出所有注册的Pipeline

        Returns:
            List[str]: Pipeline名称列表
        """
        return list(cls._pipelines.keys())

    @classmethod
    def create_model(cls, name: str, config: Dict[str, Any] = None) -> Any:
        """创建模型实例

        Args:
            name: 模型名称
            config: 配置字典

        Returns:
            Any: 模型实例
        """
        model_info = cls.get_model(name)
        if not model_info:
            raise ValueError(f"未找到模型: {name}")

        creator = model_info["creator"]

        # 如果配置为None，尝试从配置文件加载
        if config is None and model_info["config_file"]:
            config = cls._load_config(model_info["config_file"])

        return creator(config)

    @classmethod
    def create_pipeline(cls, name: str, config: Dict[str, Any] = None) -> Any:
        """创建Pipeline实例

        Args:
            name: Pipeline名称
            config: 配置字典

        Returns:
            Any: Pipeline实例
        """
        pipeline_class = cls.get_pipeline(name)
        if not pipeline_class:
            raise ValueError(f"未找到Pipeline: {name}")

        return pipeline_class(config)

    @classmethod
    def create_model_with_pipeline(
        cls, model_name: str, config: Dict[str, Any] = None
    ) -> tuple:
        """创建模型和对应的Pipeline

        Args:
            model_name: 模型名称
            config: 配置字典

        Returns:
            tuple: (model, pipeline) 模型实例和Pipeline实例
        """
        # 创建模型
        model = cls.create_model(model_name, config)

        # 从配置中获取Pipeline信息
        if config is None:
            model_info = cls.get_model(model_name)
            if model_info and model_info["config_file"]:
                config = cls._load_config(model_info["config_file"])

        # 获取Pipeline类型
        pipeline_config = config.get("pipeline", {}) if config else {}
        pipeline_type = pipeline_config.get("type", "segmentation")
        pipeline_params = pipeline_config.get("config", {})

        # 创建Pipeline
        pipeline = cls.create_pipeline(pipeline_type, pipeline_params)
        pipeline.set_model(model)

        return model, pipeline

    @classmethod
    def _load_config(cls, config_file: str) -> Dict[str, Any]:
        """加载配置文件

        Args:
            config_file: 配置文件路径

        Returns:
            Dict[str, Any]: 配置字典
        """
        config_path = Path(__file__).parent / config_file
        try:
            # 使用支持变量替换的YAML加载器
            config = load_model_config_with_wandb_vars("model", str(config_path))
            return config
        except FileNotFoundError:
            logger.warning(f"配置文件不存在: {config_path}")
            return {}
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            return {}


class AutoModelMeta(type):
    """自动模型元类"""

    def __new__(mcs, name, bases, namespace, **kwargs):
        cls = super().__new__(mcs, name, bases, namespace)

        # 自动注册模型
        if hasattr(cls, "_model_name") and cls._model_name:
            ModelRegistry.register_model(
                cls._model_name, getattr(cls, "_config_file", None)
            )(cls)

        return cls


class AutoPipelineMeta(type):
    """自动Pipeline元类"""

    def __new__(mcs, name, bases, namespace, **kwargs):
        cls = super().__new__(mcs, name, bases, namespace)

        # 自动注册Pipeline
        if hasattr(cls, "_pipeline_name") and cls._pipeline_name:
            ModelRegistry.register_pipeline(cls._pipeline_name)(cls)

        return cls


# 便捷函数
def register_model(name: str, config_file: str = None):
    """模型注册装饰器"""
    return ModelRegistry.register_model(name, config_file)


def register_pipeline(name: str):
    """Pipeline注册装饰器"""
    return ModelRegistry.register_pipeline(name)


def create_model(name: str, config: Dict[str, Any] = None):
    """创建模型实例"""
    return ModelRegistry.create_model(name, config)


def create_pipeline(name: str, config: Dict[str, Any] = None):
    """创建Pipeline实例"""
    return ModelRegistry.create_pipeline(name, config)


def create_model_with_pipeline(model_name: str, config: Dict[str, Any] = None):
    """创建模型和Pipeline"""
    return ModelRegistry.create_model_with_pipeline(model_name, config)
