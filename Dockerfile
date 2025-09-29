# filename: Dockerfile

# 1. 使用官方 PyTorch 镜像作为基础。
# 这个镜像现在已经自带 Conda 环境。
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel

# 2. 拷贝您的环境定义文件
COPY environment.yml .

# 3. 直接使用镜像里已有的 Conda 来创建您的专属环境
# 我们删除了所有手动下载和安装 Miniconda 的步骤
RUN conda env create -f environment.yml && \
    conda clean -afy

# 4. 设置入口点，使用 conda run (保持不变)
# 确保 environment.yml 中的环境名（例如 my-app-env）是正确的
ENTRYPOINT ["conda", "run", "-n", "cellInsight", "--no-capture-output", "--live-stream"]

# 5. 设置一个默认命令 (保持不变)
CMD ["/bin/bash"]
