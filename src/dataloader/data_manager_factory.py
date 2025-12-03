"""
数据管理器工厂
用于创建不同类型的数据管理器
"""

from typing import Dict, Any
import logging
from .base_data_manager import BaseDataManager
from .image_data_manager import ImageDataManager
from .coco_data_manager import LiveCellCOCODataManager
from .csv_data_manager import CSVDataManager

logger = logging.getLogger(__name__)


class DataManagerFactory:
    """数据管理器工厂"""

    _managers = {
        "livecell_coco": LiveCellCOCODataManager,
        "image": ImageDataManager,
        "csv": CSVDataManager,
    }

    @classmethod
    def create_manager(
        cls, manager_type: str, config: Dict[str, Any]
    ) -> BaseDataManager:
        """创建数据管理器

        Args:
            manager_type: 管理器类型 ("livecell_coco", "image", "csv")
            config: 配置字典

        Returns:
            BaseDataManager: 数据管理器实例
        """
        if manager_type not in cls._managers:
            available_types = ", ".join(cls._managers.keys())
            raise ValueError(
                f"不支持的数据管理器类型: {manager_type}. 可用类型: {available_types}"
            )

        manager_class = cls._managers[manager_type]
        return manager_class(config)

    @classmethod
    def list_managers(cls):
        """列出所有可用的管理器类型"""
        return list(cls._managers.keys())

    @classmethod
    def register_manager(cls, name: str, manager_class):
        """注册新的管理器类型"""
        cls._managers[name] = manager_class
        logger.info(f"注册新的数据管理器: {name}")

    @classmethod
    def unregister_manager(cls, name: str):
        """注销管理器类型"""
        if name in cls._managers:
            del cls._managers[name]
            logger.info(f"注销数据管理器: {name}")
        else:
            logger.warning(f"尝试注销不存在的管理器: {name}")

    @classmethod
    def get_manager_info(cls, manager_type: str) -> Dict[str, Any]:
        """获取管理器信息"""
        if manager_type not in cls._managers:
            return {}

        manager_class = cls._managers[manager_type]
        return {
            "name": manager_type,
            "class": manager_class.__name__,
            "module": manager_class.__module__,
            "description": manager_class.__doc__ or "无描述",
        }

    @classmethod
    def get_all_managers_info(cls) -> Dict[str, Dict[str, Any]]:
        """获取所有管理器信息"""
        return {name: cls.get_manager_info(name) for name in cls._managers.keys()}


def create_data_manager(manager_type: str, config: Dict[str, Any]) -> BaseDataManager:
    """创建数据管理器的便捷函数"""
    return DataManagerFactory.create_manager(manager_type, config)
