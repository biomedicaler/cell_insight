"""
LoRA工具函数
提供LoRA初始化和配置解析功能
"""

import logging
from typing import Dict, Any, Optional, List
import torch.nn as nn

logger = logging.getLogger(__name__)


def get_lora_config(training_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """从训练配置中获取LoRA配置
    
    Args:
        training_config: 训练配置字典
        
    Returns:
        Optional[Dict[str, Any]]: LoRA配置字典，如果未启用则返回None
    """
    lora_config = training_config.get("lora", {})
    
    if not lora_config.get("enabled", False):
        return None
    
    # 默认配置
    config = {
        "r": lora_config.get("r", 8),
        "lora_alpha": lora_config.get("lora_alpha", 16),
        "target_modules": lora_config.get("target_modules", None),
        "lora_dropout": lora_config.get("lora_dropout", 0.1),
        "bias": lora_config.get("bias", "none"),
        "modules_to_save": lora_config.get("modules_to_save", None),
    }
    
    # 如果没有指定target_modules，尝试自动检测
    if config["target_modules"] is None:
        config["target_modules"] = _get_default_target_modules()
    
    logger.info(f"LoRA配置: r={config['r']}, alpha={config['lora_alpha']}, "
                f"target_modules={config['target_modules']}")
    
    return config


def _get_default_target_modules() -> List[str]:
    """获取默认的LoRA目标模块名称
    
    对于ViT/SAM模型，通常应用到attention层的qkv和out投影
    
    Returns:
        List[str]: 目标模块名称列表
    """
    # 默认目标模块，适用于ViT/SAM架构
    # 这些是常见的attention层名称模式
    return [
        "qkv",  # Query-Key-Value投影
        "out",  # Output投影
        "q_proj", "k_proj", "v_proj", "o_proj",  # 分离的QKV投影
    ]


def apply_lora_to_model(model: nn.Module, lora_config: Dict[str, Any]) -> nn.Module:
    """将LoRA应用到模型
    
    Args:
        model: 要应用LoRA的模型
        lora_config: LoRA配置字典
        
    Returns:
        nn.Module: 应用LoRA后的模型（PeftModel包装）
    """
    try:
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError:
        raise ImportError(
            "peft库未安装。请运行: pip install peft"
        )
    
    
    # 创建LoRA配置
    peft_config = LoraConfig(
        r=lora_config["r"],
        lora_alpha=lora_config["lora_alpha"],
        target_modules=lora_config["target_modules"],
        lora_dropout=lora_config["lora_dropout"],
        bias=lora_config["bias"],
    )
    
    # 应用LoRA到模型
    peft_model = get_peft_model(model, peft_config)
    
    # 打印可训练参数统计
    peft_model.print_trainable_parameters()
    
    logger.info("LoRA已成功应用到模型")
    
    return peft_model


def is_peft_model(model: nn.Module) -> bool:
    """检查模型是否为PeftModel
    
    Args:
        model: 要检查的模型
        
    Returns:
        bool: 如果是PeftModel返回True
    """
    if not hasattr(model, "peft_config"):
        return False
    try:
        from peft import PeftModel
        return isinstance(model, PeftModel)
    except ImportError:
        return False


def has_peft_methods(model: nn.Module) -> bool:
    """检查模型是否有peft相关方法（save_pretrained等）
    
    Args:
        model: 要检查的模型
        
    Returns:
        bool: 如果有peft方法返回True
    """
    return hasattr(model, "save_pretrained") and hasattr(model, "load_adapter")

