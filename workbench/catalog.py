"""Read-only registry projection. Never import a model implementation."""
from src.models.registry import ModelRegistry
from src.utils.config_spec import ConfigSpecProvider


def model_catalog():
    pipelines = set(ModelRegistry.list_pipelines())
    items = []
    for name in ModelRegistry.list_models():
        try:
            ConfigSpecProvider(name)
        except ValueError:
            continue  # Web configuration needs a declared Python specification.
        info = ModelRegistry.get_model_info(name)
        items.append({"name": name, "pipeline_type": name if name in pipelines else None,
                      "configuration_available": True, "training_declared": name in pipelines,
                      "runtime_verified": False, "implementation_module": info["module"],
                      "default_label_type": info["config"]["csv"]["label_type"]})
    return {"items": items, "scope": "registry_declarations"}
