"""
YAML加载工具
支持变量替换的YAML加载器
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


def load_yaml_with_vars(
    file_path: str, variables: Dict[str, str] = None
) -> Dict[str, Any]:
    """加载YAML文件并替换变量

    Args:
        file_path: YAML文件路径
        variables: 变量字典，用于替换YAML中的变量

    Returns:
        Dict[str, Any]: 加载的配置
    """
    if variables is None:
        variables = {}

    # 添加环境变量
    env_vars = dict(os.environ)
    all_vars = {**env_vars, **variables}

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # 替换变量
        content = _replace_variables(content, all_vars)

        # 解析YAML
        config = yaml.safe_load(content)
        return config

    except Exception as e:
        logger.error(f"加载YAML文件失败: {file_path}, 错误: {e}")
        return {}


def _replace_variables(content: str, variables: Dict[str, str]) -> str:
    """替换内容中的变量

    Args:
        content: 原始内容
        variables: 变量字典

    Returns:
        str: 替换后的内容
    """
    for var_name, var_value in variables.items():
        # 替换 ${VAR_NAME} 格式
        content = content.replace(f"${{{var_name}}}", str(var_value))
        # 替换 $VAR_NAME 格式
        content = content.replace(f"${var_name}", str(var_value))

    return content


def _expand_variables_in_dict(data: Any, variables: Dict[str, str]) -> Any:
    """递归地在数据结构中展开变量

    Args:
        data: 要处理的数据
        variables: 变量字典

    Returns:
        Any: 展开后的数据
    """
    if isinstance(data, dict):
        return {k: _expand_variables_in_dict(v, variables) for k, v in data.items()}
    elif isinstance(data, list):
        return [_expand_variables_in_dict(item, variables) for item in data]
    elif isinstance(data, str):
        # 替换字符串中的变量
        result = data
        for var_name, var_value in variables.items():
            result = result.replace(f"${{{var_name}}}", str(var_value))
            result = result.replace(f"${var_name}", str(var_value))
        return result
    else:
        return data


def load_model_config_with_wandb_vars(
    model_name: str, config_file: str
) -> Dict[str, Any]:
    """加载模型配置并自动设置WandB变量

    Args:
        model_name: 模型名称
        config_file: 配置文件路径

    Returns:
        Dict[str, Any]: 加载的配置
    """
    # 从全局WandB配置加载变量
    wandb_config_path = (
        Path(__file__).parent.parent.parent / "configs" / "wandb_config.yaml"
    )

    variables = {}
    if wandb_config_path.exists():
        try:
            with open(wandb_config_path, "r", encoding="utf-8") as f:
                wandb_config = yaml.safe_load(f)

            # 提取变量
            variables.update(
                {
                    "experiment_name": wandb_config.get("experiment_name", "default"),
                    "project": wandb_config.get("project", "cellinsight"),
                    "entity": wandb_config.get("entity", "crxc"),
                    "base_tags": wandb_config.get("base_tags", ["cellinsight"]),
                }
            )
        except Exception as e:
            logger.warning(f"加载WandB配置失败: {e}")

    # 先加载YAML文件
    try:
        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except Exception as e:
        logger.error(f"加载YAML文件失败: {config_file}, 错误: {e}")
        return {}

    # 递归展开变量
    config = _expand_variables_in_dict(config, variables)

    return config


def test_yaml_loading():
    """测试YAML加载功能"""
    print("🧪 测试YAML变量替换功能...")

    # 创建测试文件
    test_content = """
# 测试配置
name: "test-${experiment_name}"
project: "${project}"
entity: "${entity}"
tags: ["${model_name}", "test"]
"""

    test_file = Path(__file__).parent / "test_config.yaml"
    with open(test_file, "w", encoding="utf-8") as f:
        f.write(test_content)

    # 测试变量替换
    variables = {
        "experiment_name": "10-25",
        "project": "my-project",
        "entity": "test-user",
        "model_name": "unet",
    }

    config = load_yaml_with_vars(str(test_file), variables)

    print("原始内容:")
    print(test_content)
    print("\n替换后配置:")
    print(config)

    # 验证结果
    assert config["name"] == "test-10-25"
    assert config["project"] == "my-project"
    assert config["entity"] == "test-user"
    assert config["tags"] == ["unet", "test"]

    print("\n✅ YAML变量替换测试通过!")

    # 清理测试文件
    test_file.unlink()


if __name__ == "__main__":
    test_yaml_loading()
