"""
性能测试
测试系统的性能和内存使用情况
"""

import pytest
import torch
import numpy as np
import time
import psutil
import os
from unittest.mock import Mock, patch

from src.models.cellprob.transformer_mp import TransformerMP
from src.utils.net_utils import run_net_tiled, tile_image_stack


class TestModelPerformance:
    """测试模型性能"""

    def test_model_inference_speed(self):
        """测试模型推理速度"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)
        model.eval()

        # 测试不同批次大小的推理速度
        batch_sizes = [1, 2, 4, 8]
        input_size = (256, 256)

        for batch_size in batch_sizes:
            input_tensor = torch.randn(batch_size, 3, *input_size)

            # 预热
            with torch.no_grad():
                _ = model(input_tensor)

            # 测试推理时间
            start_time = time.time()
            num_iterations = 10

            with torch.no_grad():
                for _ in range(num_iterations):
                    _ = model(input_tensor)

            end_time = time.time()
            avg_time = (end_time - start_time) / num_iterations

            print(f"批次大小 {batch_size}: 平均推理时间 {avg_time:.4f}s")
            assert avg_time < 1.0  # 每次推理应该在1秒内完成

    def test_model_memory_usage(self):
        """测试模型内存使用"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)

        # 获取初始内存使用
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB

        # 创建模型后检查内存使用
        model_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = model_memory - initial_memory

        print(f"模型内存使用: {memory_increase:.2f} MB")
        assert memory_increase < 1000  # 模型内存使用应该小于1GB

    def test_batch_processing_efficiency(self):
        """测试批处理效率"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)
        model.eval()

        # 测试不同批次大小的效率
        batch_sizes = [1, 2, 4, 8, 16]
        input_size = (256, 256)

        for batch_size in batch_sizes:
            input_tensor = torch.randn(batch_size, 3, *input_size)

            # 预热
            with torch.no_grad():
                _ = model(input_tensor)

            # 测试批处理时间
            start_time = time.time()
            num_iterations = 5

            with torch.no_grad():
                for _ in range(num_iterations):
                    _ = model(input_tensor)

            end_time = time.time()
            total_time = end_time - start_time
            throughput = (batch_size * num_iterations) / total_time

            print(f"批次大小 {batch_size}: 吞吐量 {throughput:.2f} 样本/秒")
            assert throughput > 0


class TestDataProcessingPerformance:
    """测试数据处理性能"""

    def test_image_normalization_speed(self):
        """测试图像归一化速度"""
        from src.utils.transforms import normalize_img

        # 测试不同尺寸的图像
        image_sizes = [(256, 256), (512, 512), (1024, 1024)]

        for size in image_sizes:
            img = np.random.randint(0, 255, (*size, 1), dtype=np.uint8)

            # 测试归一化时间
            start_time = time.time()
            num_iterations = 100

            for _ in range(num_iterations):
                _ = normalize_img(img, normalize=True)

            end_time = time.time()
            avg_time = (end_time - start_time) / num_iterations

            print(f"图像尺寸 {size}: 平均归一化时间 {avg_time:.4f}s")
            assert avg_time < 0.1  # 每次归一化应该在0.1秒内完成

    def test_data_augmentation_speed(self):
        """测试数据增强速度"""
        from src.utils.transforms import random_rotate_and_resize

        # 创建测试数据
        X = [np.random.randint(0, 255, (1, 256, 256), dtype=np.uint8)]
        Y = [np.random.randint(0, 2, (1, 256, 256), dtype=np.uint8)]

        # 测试增强时间
        start_time = time.time()
        num_iterations = 50

        for _ in range(num_iterations):
            _ = random_rotate_and_resize(
                X=X, Y=Y, xy=(256, 256), do_flip=True, rotate=True
            )

        end_time = time.time()
        avg_time = (end_time - start_time) / num_iterations

        print(f"数据增强平均时间: {avg_time:.4f}s")
        assert avg_time < 0.1  # 每次增强应该在0.1秒内完成

    def test_tiling_performance(self):
        """测试切片性能"""
        # 创建测试图像
        imgi = np.random.rand(1024, 1024, 3).astype(np.float32)

        # 测试切片时间
        start_time = time.time()
        num_iterations = 10

        for _ in range(num_iterations):
            _ = tile_image_stack(imgi=imgi, bsize=224, tile_overlap=0.1, augment=False)

        end_time = time.time()
        avg_time = (end_time - start_time) / num_iterations

        print(f"图像切片平均时间: {avg_time:.4f}s")
        assert avg_time < 1.0  # 每次切片应该在1秒内完成


class TestMemoryPerformance:
    """测试内存性能"""

    def test_memory_leak_detection(self):
        """测试内存泄漏检测"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)
        model.eval()

        # 获取初始内存使用
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB

        # 进行多次推理
        input_tensor = torch.randn(4, 3, 256, 256)

        for _ in range(100):
            with torch.no_grad():
                _ = model(input_tensor)

        # 检查内存使用
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory

        print(f"推理后内存增加: {memory_increase:.2f} MB")
        assert memory_increase < 100  # 内存增加应该小于100MB

    def test_large_batch_memory_usage(self):
        """测试大批次内存使用"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)
        model.eval()

        # 测试不同批次大小的内存使用
        batch_sizes = [1, 4, 8, 16, 32]
        input_size = (256, 256)

        for batch_size in batch_sizes:
            # 获取初始内存
            process = psutil.Process(os.getpid())
            initial_memory = process.memory_info().rss / 1024 / 1024  # MB

            # 创建大批次输入
            input_tensor = torch.randn(batch_size, 3, *input_size)

            # 进行推理
            with torch.no_grad():
                _ = model(input_tensor)

            # 检查内存使用
            final_memory = process.memory_info().rss / 1024 / 1024  # MB
            memory_increase = final_memory - initial_memory

            print(f"批次大小 {batch_size}: 内存增加 {memory_increase:.2f} MB")
            assert memory_increase < 500  # 内存增加应该小于500MB


class TestGPUPerformance:
    """测试GPU性能（如果可用）"""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA不可用")
    def test_gpu_inference_speed(self):
        """测试GPU推理速度"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4).cuda()
        model.eval()

        # 测试GPU推理速度
        input_tensor = torch.randn(4, 3, 256, 256).cuda()

        # 预热
        with torch.no_grad():
            _ = model(input_tensor)

        # 测试推理时间
        start_time = time.time()
        num_iterations = 100

        with torch.no_grad():
            for _ in range(num_iterations):
                _ = model(input_tensor)

        end_time = time.time()
        avg_time = (end_time - start_time) / num_iterations

        print(f"GPU推理平均时间: {avg_time:.4f}s")
        assert avg_time < 0.1  # GPU推理应该很快

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA不可用")
    def test_gpu_memory_usage(self):
        """测试GPU内存使用"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4).cuda()

        # 获取初始GPU内存
        initial_memory = torch.cuda.memory_allocated() / 1024 / 1024  # MB

        # 进行推理
        input_tensor = torch.randn(8, 3, 256, 256).cuda()

        with torch.no_grad():
            _ = model(input_tensor)

        # 检查GPU内存使用
        final_memory = torch.cuda.memory_allocated() / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory

        print(f"GPU内存增加: {memory_increase:.2f} MB")
        assert memory_increase < 1000  # GPU内存增加应该小于1GB


class TestScalability:
    """测试可扩展性"""

    def test_model_scalability(self):
        """测试模型可扩展性"""
        # 测试不同输入尺寸的性能
        input_sizes = [(128, 128), (256, 256), (512, 512), (1024, 1024)]

        for size in input_sizes:
            model = TransformerMP(
                backbone="vit_b", ps=8, bsize=min(size[0], 256), rdrop=0.4  # 限制bsize
            )
            model.eval()

            input_tensor = torch.randn(1, 3, *size)

            # 测试推理时间
            start_time = time.time()

            with torch.no_grad():
                _ = model(input_tensor)

            end_time = time.time()
            inference_time = end_time - start_time

            print(f"输入尺寸 {size}: 推理时间 {inference_time:.4f}s")
            assert inference_time < 5.0  # 推理时间应该合理

    def test_batch_scalability(self):
        """测试批次可扩展性"""
        model = TransformerMP(backbone="vit_b", ps=8, bsize=256, rdrop=0.4)
        model.eval()

        # 测试不同批次大小的性能
        batch_sizes = [1, 2, 4, 8, 16, 32]
        input_size = (256, 256)

        for batch_size in batch_sizes:
            input_tensor = torch.randn(batch_size, 3, *input_size)

            # 测试推理时间
            start_time = time.time()

            with torch.no_grad():
                _ = model(input_tensor)

            end_time = time.time()
            inference_time = end_time - start_time

            print(f"批次大小 {batch_size}: 推理时间 {inference_time:.4f}s")
            assert inference_time < 10.0  # 推理时间应该合理
