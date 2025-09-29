from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# 直接在 setup.py 中定义依赖，而不是从 requirements.txt 读取
requirements = [
    "torch>=2.0.0",
    "torchvision>=0.15.0",
    "torchmetrics>=1.0.0",
    "numpy>=1.21.0",
    "opencv-python-headless>=4.5.0",
    "pillow>=8.0.0",
    "scikit-image>=0.19.0",
    "matplotlib>=3.5.0",
    "tqdm>=4.60.0",
    "pyyaml>=6.0",
    "wandb>=0.15.0",
    "segment-anything>=1.0",
]

setup(
    name="cellinsight",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="深度学习细胞分割项目",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/CellInsight",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.2.0",
            "black>=21.0.0",
            "flake8>=3.9.0",
            "mypy>=0.910",
        ],
    },
)
