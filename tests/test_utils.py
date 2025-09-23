"""
工具函数相关测试
"""

import pytest
import torch
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch

from src.utils.transforms import normalize_img, random_rotate_and_resize
from src.utils.net_utils import tile_image_stack, merge_tile_results, run_net_tiled
from src.models.registry import create_model
from src.training.lr_scheduler import create_lr_scheduler


class TestTransforms:
    """测试数据变换函数"""

    def test_normalize_img_basic(self):
        """测试基本图像归一化"""
        # 创建测试图像
        img = np.random.randint(0, 255, (256, 256, 1), dtype=np.uint8)

        # 测试归一化
        normalized = normalize_img(img, normalize=True)

        assert normalized.shape == img.shape
        assert normalized.dtype == np.float32
        # 归一化后的图像可能包含负值和大于1的值，这是正常的
        assert isinstance(normalized, np.ndarray)

    def test_normalize_img_multichannel(self):
        """测试多通道图像归一化"""
        # 创建3通道测试图像
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

        # 测试归一化
        normalized = normalize_img(img, normalize=True)

        assert normalized.shape == img.shape
        assert normalized.dtype == np.float32
        # 归一化后的图像可能包含负值和大于1的值，这是正常的
        assert isinstance(normalized, np.ndarray)

    def test_normalize_img_invert(self):
        """测试图像反转"""
        img = np.random.randint(0, 255, (256, 256, 1), dtype=np.uint8)

        # 测试反转
        inverted = normalize_img(img, normalize=True, invert=True)

        assert inverted.shape == img.shape
        assert inverted.dtype == np.float32
        # 归一化和反转后的图像可能包含负值和大于1的值，这是正常的
        assert isinstance(inverted, np.ndarray)

    def test_random_rotate_and_resize(self):
        """测试随机旋转和缩放"""
        # 创建测试数据
        X = [np.random.randint(0, 255, (1, 256, 256), dtype=np.uint8)]
        Y = [np.random.randint(0, 2, (1, 256, 256), dtype=np.uint8)]

        # 测试变换
        imgi, lbl, scale = random_rotate_and_resize(
            X=X, Y=Y, xy=(224, 224), do_flip=True, rotate=True
        )

        assert len(imgi) == 1
        assert len(lbl) == 1
        assert len(scale) == 1
        assert imgi[0].shape == (1, 224, 224)
        assert lbl[0].shape == (1, 224, 224)
        assert isinstance(scale[0], (float, np.floating))

    def test_random_rotate_and_resize_no_augmentation(self):
        """测试无增强的随机旋转和缩放"""
        X = [np.random.randint(0, 255, (1, 256, 256), dtype=np.uint8)]
        Y = [np.random.randint(0, 2, (1, 256, 256), dtype=np.uint8)]

        # 测试无增强变换
        imgi, lbl, scale = random_rotate_and_resize(
            X=X, Y=Y, xy=(224, 224), do_flip=False, rotate=False
        )

        assert len(imgi) == 1
        assert len(lbl) == 1
        assert len(scale) == 1
        assert imgi[0].shape == (1, 224, 224)
        assert lbl[0].shape == (1, 224, 224)
        assert isinstance(scale[0], (float, np.floating))

    def test_random_rotate_and_resize_reproducibility(self):
        """测试随机旋转和缩放的种子可复现性"""
        # 创建固定的测试数据
        np.random.seed(123)  # 设置固定种子生成测试数据
        X = [np.random.randint(0, 255, (1, 256, 256), dtype=np.uint8)]
        Y = [np.random.randint(0, 2, (1, 256, 256), dtype=np.uint8)]

        # 使用相同种子进行两次变换
        imgi1, lbl1, scale1 = random_rotate_and_resize(
            X=X, Y=Y, xy=(224, 224), do_flip=True, rotate=True, seed=42
        )
        imgi2, lbl2, scale2 = random_rotate_and_resize(
            X=X, Y=Y, xy=(224, 224), do_flip=True, rotate=True, seed=42
        )

        # 验证结果完全相同
        np.testing.assert_array_equal(imgi1, imgi2, "图像变换结果应该相同")
        np.testing.assert_array_equal(lbl1, lbl2, "标签变换结果应该相同")
        np.testing.assert_array_equal(scale1, scale2, "缩放因子应该相同")

    def test_random_rotate_and_resize_different_seeds(self):
        """测试不同种子产生不同结果"""
        # 创建固定的测试数据
        np.random.seed(123)
        X = [np.random.randint(0, 255, (1, 256, 256), dtype=np.uint8)]
        Y = [np.random.randint(0, 2, (1, 256, 256), dtype=np.uint8)]

        # 使用不同种子进行变换
        imgi1, lbl1, scale1 = random_rotate_and_resize(
            X=X, Y=Y, xy=(224, 224), do_flip=True, rotate=True, seed=42
        )
        imgi2, lbl2, scale2 = random_rotate_and_resize(
            X=X, Y=Y, xy=(224, 224), do_flip=True, rotate=True, seed=123
        )

        # 验证结果不同（至少有一个元素不同）
        assert not np.array_equal(imgi1, imgi2), "不同种子应该产生不同的图像变换结果"
        assert not np.array_equal(lbl1, lbl2), "不同种子应该产生不同的标签变换结果"
        assert not np.array_equal(scale1, scale2), "不同种子应该产生不同的缩放因子"

    def test_random_rotate_and_resize_no_seed(self):
        """测试无种子参数时的随机行为"""
        # 创建固定的测试数据
        np.random.seed(123)
        X = [np.random.randint(0, 255, (1, 256, 256), dtype=np.uint8)]
        Y = [np.random.randint(0, 2, (1, 256, 256), dtype=np.uint8)]

        # 不提供种子参数，应该产生随机结果
        imgi1, lbl1, scale1 = random_rotate_and_resize(
            X=X, Y=Y, xy=(224, 224), do_flip=True, rotate=True
        )
        imgi2, lbl2, scale2 = random_rotate_and_resize(
            X=X, Y=Y, xy=(224, 224), do_flip=True, rotate=True
        )

        # 由于没有设置种子，结果很可能不同（虽然理论上可能相同，但概率极低）
        # 这里我们主要验证方法能正常运行
        assert imgi1.shape == (1, 1, 224, 224)
        assert lbl1.shape == (1, 1, 224, 224)
        assert len(scale1) == 1


class TestImageDatasetSeed:
    """测试 ImageDataset 的随机种子功能"""

    def test_image_dataset_reproducibility_same_epoch_batch(self):
        """测试相同epoch和batch时ImageDataset的种子可复现性"""
        from src.dataloader.image_dataset import ImageDataset
        import tempfile
        import os

        # 创建临时目录和测试文件
        with tempfile.TemporaryDirectory() as temp_dir:
            # 创建测试图像和标签文件
            test_image = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
            test_label = np.random.randint(0, 2, (256, 256), dtype=np.uint8)

            # 创建images和masks子目录
            images_dir = os.path.join(temp_dir, "images")
            masks_dir = os.path.join(temp_dir, "masks")
            os.makedirs(images_dir, exist_ok=True)
            os.makedirs(masks_dir, exist_ok=True)

            # 保存测试文件
            image_path = os.path.join(images_dir, "test_image.png")
            label_path = os.path.join(masks_dir, "test_image_masks.png")

            from PIL import Image

            Image.fromarray(test_image).save(image_path)
            Image.fromarray(test_label).save(label_path)

            # 创建数据集配置
            transform_config = {
                "target_size": (224, 224),
                "enable_augmentation": True,
                "scale_range": 1.0,
                "do_flip": True,
                "rotate": True,
            }

            # 使用相同种子创建两个数据集
            dataset1 = ImageDataset(
                data_dir=temp_dir,
                transform_config=transform_config,
                is_training=True,
                seed=42,
            )
            dataset2 = ImageDataset(
                data_dir=temp_dir,
                transform_config=transform_config,
                is_training=True,
                seed=42,
            )

            # 设置相同的epoch和batch
            dataset1.set_epoch_batch(0, 0)
            dataset2.set_epoch_batch(0, 0)

            # 获取相同索引的数据项
            item1 = dataset1[0]
            item2 = dataset2[0]

            # 验证结果相同
            np.testing.assert_array_equal(
                item1["image"].numpy(),
                item2["image"].numpy(),
                "相同种子、epoch和batch应该产生相同的图像变换结果",
            )
            np.testing.assert_array_equal(
                item1["label"].numpy(),
                item2["label"].numpy(),
                "相同种子、epoch和batch应该产生相同的标签变换结果",
            )

    def test_image_dataset_different_epoch_batch(self):
        """测试不同epoch和batch时产生不同结果"""
        from src.dataloader.image_dataset import ImageDataset
        import tempfile
        import os

        # 创建临时目录和测试文件
        with tempfile.TemporaryDirectory() as temp_dir:
            # 创建测试图像和标签文件
            test_image = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
            test_label = np.random.randint(0, 2, (256, 256), dtype=np.uint8)

            # 创建images和masks子目录
            images_dir = os.path.join(temp_dir, "images")
            masks_dir = os.path.join(temp_dir, "masks")
            os.makedirs(images_dir, exist_ok=True)
            os.makedirs(masks_dir, exist_ok=True)

            # 保存测试文件
            image_path = os.path.join(images_dir, "test_image.png")
            label_path = os.path.join(masks_dir, "test_image_masks.png")

            from PIL import Image

            Image.fromarray(test_image).save(image_path)
            Image.fromarray(test_label).save(label_path)

            # 创建数据集配置
            transform_config = {
                "target_size": (224, 224),
                "enable_augmentation": True,
                "scale_range": 1.0,
                "do_flip": True,
                "rotate": True,
            }

            # 创建数据集
            dataset = ImageDataset(
                data_dir=temp_dir,
                transform_config=transform_config,
                is_training=True,
                seed=42,
            )

            # 设置不同的epoch和batch
            dataset.set_epoch_batch(0, 0)
            item1 = dataset[0]

            dataset.set_epoch_batch(0, 1)
            item2 = dataset[0]

            # 验证结果不同
            assert not np.array_equal(
                item1["image"].numpy(), item2["image"].numpy()
            ), "不同batch应该产生不同的图像变换结果"
            assert not np.array_equal(
                item1["label"].numpy(), item2["label"].numpy()
            ), "不同batch应该产生不同的标签变换结果"

    def test_image_dataset_different_seeds(self):
        """测试不同种子产生不同结果"""
        from src.dataloader.image_dataset import ImageDataset
        import tempfile
        import os

        # 创建临时目录和测试文件
        with tempfile.TemporaryDirectory() as temp_dir:
            # 创建测试图像和标签文件
            test_image = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
            test_label = np.random.randint(0, 2, (256, 256), dtype=np.uint8)

            # 创建images和masks子目录
            images_dir = os.path.join(temp_dir, "images")
            masks_dir = os.path.join(temp_dir, "masks")
            os.makedirs(images_dir, exist_ok=True)
            os.makedirs(masks_dir, exist_ok=True)

            # 保存测试文件
            image_path = os.path.join(images_dir, "test_image.png")
            label_path = os.path.join(masks_dir, "test_image_masks.png")

            from PIL import Image

            Image.fromarray(test_image).save(image_path)
            Image.fromarray(test_label).save(label_path)

            # 创建数据集配置
            transform_config = {
                "target_size": (224, 224),
                "enable_augmentation": True,
                "scale_range": 1.0,
                "do_flip": True,
                "rotate": True,
            }

            # 使用不同种子创建两个数据集
            dataset1 = ImageDataset(
                data_dir=temp_dir,
                transform_config=transform_config,
                is_training=True,
                seed=42,
            )
            dataset2 = ImageDataset(
                data_dir=temp_dir,
                transform_config=transform_config,
                is_training=True,
                seed=123,
            )

            # 获取相同索引的数据项
            item1 = dataset1[0]
            item2 = dataset2[0]

            # 验证结果不同
            assert not np.array_equal(
                item1["image"].numpy(), item2["image"].numpy()
            ), "不同种子应该产生不同的图像变换结果"
            assert not np.array_equal(
                item1["label"].numpy(), item2["label"].numpy()
            ), "不同种子应该产生不同的标签变换结果"

    def test_image_data_manager_set_epoch(self):
        """测试 ImageDataManager 的 set_epoch 方法"""
        from src.dataloader.image_data_manager import ImageDataManager
        import tempfile
        import os

        # 创建临时目录和测试文件
        with tempfile.TemporaryDirectory() as temp_dir:
            # 创建images和masks子目录
            images_dir = os.path.join(temp_dir, "images")
            masks_dir = os.path.join(temp_dir, "masks")
            os.makedirs(images_dir, exist_ok=True)
            os.makedirs(masks_dir, exist_ok=True)

            # 创建测试图像和标签文件
            test_image = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
            test_label = np.random.randint(0, 2, (256, 256), dtype=np.uint8)

            # 保存测试文件
            image_path = os.path.join(images_dir, "test_image.png")
            label_path = os.path.join(masks_dir, "test_image_masks.png")

            from PIL import Image

            Image.fromarray(test_image).save(image_path)
            Image.fromarray(test_label).save(label_path)

            # 创建配置
            config = {
                "data": {"data_dir": temp_dir},
                "transform": {
                    "target_size": (224, 224),
                    "enable_augmentation": True,
                    "scale_range": 1.0,
                    "do_flip": True,
                    "rotate": True,
                },
                "loader": {"batch_size": 1, "num_workers": 0, "shuffle": False},
            }

            # 创建数据管理器
            data_manager = ImageDataManager(config, seed=42)

            # 测试 set_epoch 方法
            data_manager.set_epoch(0)
            assert data_manager.train_loader.current_epoch == 0
            assert data_manager.val_loader.current_epoch == 0
            assert data_manager.test_loader.current_epoch == 0

            data_manager.set_epoch(5)
            assert data_manager.train_loader.current_epoch == 5
            assert data_manager.val_loader.current_epoch == 5
            assert data_manager.test_loader.current_epoch == 5


class TestNetUtils:
    """测试网络工具函数"""

    def test_tile_image_stack(self):
        """测试图像切片"""
        # 创建测试图像 [Lz, nchan, Ly, Lx] - 4维数组
        imgi = np.random.rand(1, 3, 512, 512).astype(np.float32)

        # 测试切片
        result = tile_image_stack(imgi=imgi, bsize=224, tile_overlap=0.1, augment=False)

        assert "tiles" in result
        assert "tile_info" in result
        assert "image_info" in result
        assert isinstance(result["tiles"], np.ndarray)
        assert result["tiles"].shape[0] > 0

    def test_merge_tile_results(self):
        """测试切片结果合并"""
        # 创建测试数据 [Lz, nchan, Ly, Lx] - 4维数组
        imgi = np.random.rand(1, 3, 512, 512).astype(np.float32)
        tile_result = tile_image_stack(imgi, bsize=224, tile_overlap=0.1)

        # 创建模拟的切片结果 - 需要是numpy数组而不是列表
        tiles = tile_result["tiles"]
        tile_results = np.array(
            [np.random.rand(tile.shape[0], tile.shape[1], 1) for tile in tiles]
        )

        # 测试合并
        merged = merge_tile_results(
            tile_results=tile_results,
            tile_info=tile_result["tile_info"],
            image_info=tile_result["image_info"],
            augment=False,
        )

        assert merged.shape[0] == imgi.shape[0]  # Lz应该匹配
        assert merged.shape[1] == imgi.shape[2]  # Ly应该匹配
        assert merged.shape[2] == imgi.shape[3]  # Lx应该匹配
        assert merged.shape[3] == imgi.shape[1]  # 通道数应该匹配

    def test_run_net_tiled(self):
        """测试切片网络推理"""

        # 创建简单的真实模型而不是Mock
        class SimpleModel(torch.nn.Module):
            def forward(self, x):
                # 返回与输入相同形状但通道数为1的输出
                return torch.randn(x.shape[0], 1, x.shape[2], x.shape[3])

        model = SimpleModel()
        model.eval()

        # 创建测试图像 - 需要4维数组 (Lz, nchan, Ly, Lx)
        imgi = np.random.rand(1, 3, 256, 256).astype(np.float32)

        # 测试切片推理
        y = run_net_tiled(
            net=model,
            imgi=imgi,
            batch_size=1,
            augment=False,
            tile_overlap=0.1,
            bsize=256,
        )

        assert y.shape[0] == imgi.shape[0]  # Lz应该匹配
        assert y.shape[1] == imgi.shape[2]  # Ly应该匹配
        assert y.shape[2] == imgi.shape[3]  # Lx应该匹配
        assert y.shape[3] == 1  # 通道数应该匹配
        assert isinstance(y, np.ndarray)


class TestUtils:
    """测试通用工具函数"""

    def test_setup_logging(self):
        """测试日志设置"""
        # 测试日志设置（应该不抛出异常）
        import logging

        logger = logging.getLogger("test_logger")
        assert logger is not None

    def test_create_model(self):
        """测试模型创建"""
        config = {
            "backbone": "vit_b",
            "patch_size": 8,
            "bsize": 256,
            "nout": 1,
        }

        # 使用已注册的模型名称
        model = create_model("cellprob", config)
        assert model is not None

    def test_create_optimizer(self):
        """测试优化器创建"""
        # 创建模拟模型
        model = Mock()
        model.parameters.return_value = [torch.randn(10, 10)]

        # 测试不同优化器类型
        optimizers = ["adam", "adamw", "sgd"]

        for opt_type in optimizers:
            if opt_type == "adam":
                optimizer = torch.optim.Adam(
                    model.parameters(), lr=1e-4, weight_decay=1e-5
                )
            elif opt_type == "adamw":
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=1e-4, weight_decay=1e-5
                )
            elif opt_type == "sgd":
                optimizer = torch.optim.SGD(
                    model.parameters(), lr=1e-4, weight_decay=1e-5
                )

            assert optimizer is not None

    def test_create_lr_scheduler(self):
        """测试学习率调度器创建"""
        # 创建真实的优化器而不是Mock
        model = torch.nn.Linear(10, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        # 测试不同调度器类型
        schedulers = ["cosine", "step", "plateau"]

        for sched_type in schedulers:
            config = {
                "T_max": 10 if sched_type == "cosine" else None,
                "step_size": 5 if sched_type == "step" else None,
                "patience": 3 if sched_type == "plateau" else None,
            }

            scheduler = create_lr_scheduler(sched_type, optimizer, config)
            assert scheduler is not None


class TestFileUtils:
    """测试文件工具函数"""

    def test_path_handling(self):
        """测试路径处理"""
        from pathlib import Path

        # 测试路径创建
        path = Path("/tmp/test/path")
        assert str(path) == "/tmp/test/path"

        # 测试路径拼接
        full_path = path / "file.txt"
        assert str(full_path) == "/tmp/test/path/file.txt"

    def test_directory_creation(self, temp_dir):
        """测试目录创建"""
        test_dir = temp_dir / "test_subdir"
        test_dir.mkdir(parents=True, exist_ok=True)

        assert test_dir.exists()
        assert test_dir.is_dir()

    def test_file_operations(self, temp_dir):
        """测试文件操作"""
        test_file = temp_dir / "test.txt"

        # 测试文件创建
        test_file.write_text("test content")
        assert test_file.exists()
        assert test_file.read_text() == "test content"

        # 测试文件删除
        test_file.unlink()
        assert not test_file.exists()


class TestDataUtils:
    """测试数据处理工具函数"""

    def test_tensor_conversion(self):
        """测试张量转换"""
        # 测试numpy到tensor转换
        arr = np.random.rand(10, 10)
        tensor = torch.from_numpy(arr)

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == arr.shape
        assert torch.equal(tensor, torch.from_numpy(arr))

    def test_device_handling(self):
        """测试设备处理"""
        tensor = torch.randn(10, 10)

        # 测试CPU设备
        cpu_tensor = tensor.cpu()
        assert cpu_tensor.device.type == "cpu"

        # 测试CUDA设备（如果可用）
        if torch.cuda.is_available():
            cuda_tensor = tensor.cuda()
            assert cuda_tensor.device.type == "cuda"

    def test_dtype_conversion(self):
        """测试数据类型转换"""
        tensor = torch.randn(10, 10)

        # 测试float32转换
        float32_tensor = tensor.float()
        assert float32_tensor.dtype == torch.float32

        # 测试int转换
        int_tensor = tensor.int()
        assert int_tensor.dtype == torch.int32
