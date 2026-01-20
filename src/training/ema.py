"""
指数移动平均（EMA）模块
用于在训练过程中维护模型参数的移动平均，提升模型泛化能力
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any
import copy
import logging

logger = logging.getLogger(__name__)


class EMA:
    """
    指数移动平均（Exponential Moving Average）
    
    EMA通过维护模型参数的平滑版本来提升模型的泛化能力和稳定性。
    在训练结束后或验证时使用EMA模型通常能获得更好的效果。
    
    使用方法:
        ema = EMA(model, decay=0.999)
        for batch in dataloader:
            loss = train_step(batch)
            loss.backward()
            optimizer.step()
            ema.update()  # 每次优化器更新后调用
        
        # 验证时使用EMA模型
        ema.apply_shadow()  # 应用EMA参数
        validate(model)
        ema.restore()  # 恢复原始参数
    """
    
    def __init__(
        self, 
        model: nn.Module, 
        decay: float = 0.999,
        warmup_steps: int = 0,
        update_after_step: int = 0,
    ):
        """
        Args:
            model: 要进行EMA的模型
            decay: EMA衰减率，越接近1表示平滑程度越高
                   推荐值：0.999-0.9999
            warmup_steps: warmup步数，在此期间decay线性增加
            update_after_step: 在此步数之后才开始EMA更新
        """
        self.model = model
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.update_after_step = update_after_step
        self.step = 0
        
        # 存储EMA参数的影子副本
        self.shadow = {}
        # 存储原始参数的备份（用于恢复）
        self.backup = {}
        
        # 初始化影子参数
        self._init_shadow()
        
        logger.info(f"EMA初始化: decay={decay}, warmup_steps={warmup_steps}")
    
    def _init_shadow(self):
        """初始化影子参数为模型当前参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def _get_decay(self) -> float:
        """获取当前衰减率（支持warmup）"""
        if self.step < self.update_after_step:
            return 0.0
        
        step = self.step - self.update_after_step
        
        if self.warmup_steps > 0 and step < self.warmup_steps:
            # warmup期间线性增加decay
            return self.decay * step / self.warmup_steps
        
        return self.decay
    
    @torch.no_grad()
    def update(self):
        """更新EMA参数（应在每次optimizer.step()后调用）"""
        self.step += 1
        decay = self._get_decay()
        
        if decay == 0.0:
            return
        
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                # EMA更新: shadow = decay * shadow + (1 - decay) * param
                self.shadow[name].mul_(decay).add_(param.data, alpha=1 - decay)
    
    def apply_shadow(self):
        """将EMA参数应用到模型（验证/推理时使用）"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])
    
    def restore(self):
        """恢复原始模型参数"""
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}
    
    def state_dict(self) -> Dict[str, Any]:
        """保存EMA状态"""
        return {
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
            "step": self.step,
            "decay": self.decay,
        }
    
    def load_state_dict(self, state_dict: Dict[str, Any]):
        """加载EMA状态"""
        self.step = state_dict.get("step", 0)
        shadow_state = state_dict.get("shadow", {})
        for name, param in shadow_state.items():
            if name in self.shadow:
                self.shadow[name].copy_(param.to(self.shadow[name].device))
        logger.info(f"EMA状态已加载: step={self.step}")
    
    def copy_to_model(self, model: nn.Module):
        """将EMA参数复制到另一个模型"""
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])


def get_ema_config(training_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """从训练配置中获取EMA配置
    
    Args:
        training_config: 训练配置字典
    
    Returns:
        EMA配置字典，如果未启用则返回None
    """
    ema_config = training_config.get("ema", {})
    if not ema_config.get("enabled", False):
        return None
    
    return {
        "decay": ema_config.get("decay", 0.999),
        "warmup_steps": ema_config.get("warmup_steps", 0),
        "update_after_step": ema_config.get("update_after_step", 0),
    }


def create_ema(model: nn.Module, config: Dict[str, Any]) -> Optional[EMA]:
    """创建EMA实例
    
    Args:
        model: 模型实例
        config: EMA配置字典
    
    Returns:
        EMA实例，如果配置为None则返回None
    """
    if config is None:
        return None
    
    return EMA(
        model=model,
        decay=config.get("decay", 0.999),
        warmup_steps=config.get("warmup_steps", 0),
        update_after_step=config.get("update_after_step", 0),
    )

