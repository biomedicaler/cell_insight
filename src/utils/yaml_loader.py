"""Explicit YAML loading. No hidden global W&B configuration."""
from .config import read_experiment, expand_variables


def load_yaml_with_vars(file_path, variables=None):
    data=read_experiment(file_path)
    variables=variables or {}
    # Keep model_name interpolation; environment expansion has one shared syntax.
    return expand_variables(data,variables.get("model_name",""))


def load_model_config_with_wandb_vars(model_name, config_file):
    """Legacy function name; only the explicitly provided file is read."""
    return expand_variables(read_experiment(config_file),model_name)
