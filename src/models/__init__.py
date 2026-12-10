"""Trainable models; optional backbones are loaded on demand."""
from .registry import ModelRegistry, create_model, create_pipeline
__all__ = ["ModelRegistry", "create_model", "create_pipeline"]
