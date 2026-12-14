"""Minimal runtime plus opt-in backbone, evaluation, tracking and export extras."""
from pathlib import Path
from setuptools import find_packages, setup

setup(
    name="cellinsight", version="0.2.0",
    description="Cell model training, inference and evaluation",
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["src", "src.*", "tools", "tools.*", "workbench", "workbench.*"]),
    py_modules=["train_models", "predict", "evaluate"],
    package_data={"src.models": ["cellpose/config.yaml", "unet/config.yaml"],
                  "workbench": ["migrations/*.sql", "static/index.html", "static/assets/*"]},
    python_requires=">=3.10",
    install_requires=["torch>=2.7", "numpy>=1.26", "pandas>=2.0", "scipy>=1.11",
                      "opencv-python-headless>=4.8", "Pillow>=10", "tifffile", "tqdm", "PyYAML>=6"],
    extras_require={
        "cellpose": ["fastremap", "fill-voids"],
        "sam": ["segment-anything"],
        "lora": ["peft>=0.18"],
        "wandb": ["wandb==0.21.1", "protobuf==6.33.6"],
        "evaluation": ["matplotlib"],
        "hausdorff": ["torchmetrics>=1.6"],
        "data": ["scikit-learn"],
        "export": ["onnx", "onnxruntime"],
        "workbench": ["fastapi==0.118.2", "starlette==0.48.0", "pydantic==2.11.7",
                      "uvicorn==0.37.0", "anyio==4.11.0", "websockets==15.0.1"],
        "workbench-test": ["httpx==0.28.1", "jsonschema==4.26.0", "psutil>=5.9"],
    },
)
