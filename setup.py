"""Minimal runtime plus opt-in backbone, evaluation, tracking and export extras."""
from pathlib import Path
from setuptools import find_packages, setup

setup(
    name="cellinsight", version="0.2.0",
    description="Cell model training, inference and evaluation",
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    package_data={"src.models": ["cellpose/config.yaml", "unet/config.yaml"]},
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
    },
)
