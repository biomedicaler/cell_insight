"""Explicit, lazy model/task catalog. Import only the requested implementation."""
from importlib import import_module
from pathlib import Path
from ..utils.yaml_loader import load_model_config_with_wandb_vars
from ..utils.config import code_defaults, resolve_config

class ModelRegistry:
    _models = {}
    _pipelines = {}
    _model_modules = {"cellpose": "src.models.cellpose.model", "unet": "src.models.unet.model"}
    _pipeline_modules = {"cellpose": "src.pipeline.cellpose.cellpose_pipeline", "unet": "src.pipeline.unet.unet_pipeline"}

    @classmethod
    def register_model(cls, name, config_file=None):
        def register(implementation):
            cls._models[name] = {"class": implementation, "name": name,
                "module": implementation.__module__, "config_file": config_file,
                "creator": implementation}
            return implementation
        return register

    @classmethod
    def register_pipeline(cls, name):
        def register(implementation):
            cls._pipelines[name] = implementation
            return implementation
        return register

    @classmethod
    def get_model(cls, name):
        if name not in cls._models and name in cls._model_modules:
            import_module(cls._model_modules[name])
        return cls._models.get(name)

    @classmethod
    def get_pipeline(cls, name):
        if name not in cls._pipelines and name in cls._pipeline_modules:
            import_module(cls._pipeline_modules[name])
        return cls._pipelines.get(name)

    @classmethod
    def list_models(cls):
        return sorted(cls._model_modules.keys() | cls._models.keys())

    @classmethod
    def list_pipelines(cls):
        return sorted(cls._pipeline_modules.keys() | cls._pipelines.keys())

    @staticmethod
    def _load_config(config_file):
        return load_model_config_with_wandb_vars(Path(config_file).parts[0], Path(__file__).parent / config_file)

    @classmethod
    def get_model_info(cls, name):
        # Config inspection does not import a model or any optional backbone dependency.
        if name in cls._model_modules:
            path = f"{name}/config.yaml"
            return {"name": name, "module": cls._model_modules[name],
                    "config_file": path, "config": code_defaults(name)}
        info = cls.get_model(name)
        if info is None:
            return None
        return {**info, "config": cls._load_config(info["config_file"]) if info["config_file"] else {}}

    @classmethod
    def create_model(cls, name, config=None):
        info = cls.get_model(name)
        if info is None:
            raise ValueError(f"Unsupported model {name!r}; available: {cls.list_models()}")
        if config is None:
            config = cls.get_model_info(name)["config"].get("model", {})
        return info["creator"](config)

    @classmethod
    def create_pipeline(cls, name, config=None):
        implementation = cls.get_pipeline(name)
        if implementation is None:
            raise ValueError(f"Unsupported pipeline {name!r}; available: {cls.list_pipelines()}")
        return implementation(resolve_config(name, config or {}))

register_model = ModelRegistry.register_model
register_pipeline = ModelRegistry.register_pipeline
create_model = ModelRegistry.create_model
create_pipeline = ModelRegistry.create_pipeline
list_models = ModelRegistry.list_models
