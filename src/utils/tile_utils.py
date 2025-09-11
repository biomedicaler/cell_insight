"""
图像分拆和合并工具类
基于Cellpose的tile处理流程，支持GPU加速
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, Tuple, Union, List, Callable
import logging
from .transforms import (
    make_tiles,
    average_tiles,
    get_pad_yx,
    resize_image,
    unaugment_tiles,
)

logger = logging.getLogger(__name__)


class TileProcessor:
    """图像分拆和合并处理器"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        """初始化tile处理器

        Args:
            device: 计算设备
        """
        self.device = torch.device(device)

    def prepare_image_for_tiling(
        self,
        image: np.ndarray,
        rsz: Optional[float] = None,
        min_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """准备图像进行分拆

        Args:
            image: 输入图像 [Lz, Ly, Lx, nchan] 或 [Ly, Lx, nchan]
            rsz: 调整大小系数
            min_size: 最小尺寸

        Returns:
            Tuple[np.ndarray, np.ndarray]: (处理后的图像, 填充信息)
        """
        # 确保图像是4D
        if image.ndim == 3:
            image = image[np.newaxis, ...]  # [1, Ly, Lx, nchan]

        Lz, Ly0, Lx0, nchan = image.shape

        # 调整大小
        if rsz is not None:
            if not isinstance(rsz, (list, np.ndarray)):
                rsz = [rsz, rsz]
            Lyr, Lxr = int(Ly0 * rsz[0]), int(Lx0 * rsz[1])
        else:
            Lyr, Lxr = Ly0, Lx0

        # 计算填充
        ypad1, ypad2, xpad1, xpad2 = get_pad_yx(Lyr, Lxr, min_size=min_size)
        Ly, Lx = Lyr + ypad1 + ypad2, Lxr + xpad1 + xpad2
        pads = np.array([[0, 0], [ypad1, ypad2], [xpad1, xpad2]])

        # 处理每个z切片
        processed_images = []
        for z in range(Lz):
            # 调整大小
            if rsz is not None:
                imgb = resize_image(image[z], rsz=rsz)
            else:
                imgb = image[z].copy()

            # 转换维度并填充
            imgb = np.pad(imgb.transpose(2, 0, 1), pads, mode="constant")
            processed_images.append(imgb)

        processed_image = np.stack(processed_images, axis=0)
        return processed_image, pads

    def create_tiles(
        self,
        image: np.ndarray,
        bsize: int = 224,
        augment: bool = False,
        tile_overlap: float = 0.1,
    ) -> Tuple[np.ndarray, List, List, int, int]:
        """创建图像tiles

        Args:
            image: 输入图像 [nchan, Ly, Lx]
            bsize: tile大小
            augment: 是否使用数据增强
            tile_overlap: tile重叠比例

        Returns:
            Tuple[np.ndarray, List, List, int, int]: (tiles, ysub, xsub, Ly, Lx)
        """
        return make_tiles(
            image, bsize=bsize, augment=augment, tile_overlap=tile_overlap
        )

    def process_tiles_batch(
        self,
        tiles: np.ndarray,
        model_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
        batch_size: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """批量处理tiles

        Args:
            tiles: tiles数组 [ntiles, nchan, bsize, bsize]
            model_fn: 模型推理函数，输入tensor，返回(predictions, style)
            batch_size: 批处理大小

        Returns:
            Tuple[np.ndarray, np.ndarray]: (predictions, styles)
        """
        ntiles = tiles.shape[0]
        nout = None
        predictions = None
        styles = None

        # 转换为tensor
        tiles_tensor = torch.from_numpy(tiles).float().to(self.device)

        # 批量处理
        for j in range(0, ntiles, batch_size):
            bslc = slice(j, min(j + batch_size, ntiles))
            batch_tiles = tiles_tensor[bslc]

            # 模型推理
            pred_batch, style_batch = model_fn(batch_tiles)

            # 转换为numpy
            pred_np = pred_batch.detach().cpu().numpy()
            style_np = style_batch.detach().cpu().numpy()

            # 初始化输出数组
            if predictions is None:
                nout = pred_np.shape[1]
                predictions = np.zeros(
                    (ntiles, nout, tiles.shape[2], tiles.shape[3]), "float32"
                )
                styles = np.zeros((ntiles, 256), "float32")

            predictions[bslc] = pred_np
            styles[bslc] = style_np

        return predictions, styles

    def merge_tiles(
        self,
        predictions: np.ndarray,
        ysub: List,
        xsub: List,
        Ly: int,
        Lx: int,
        augment: bool = False,
    ) -> np.ndarray:
        """合并tiles结果

        Args:
            predictions: 预测结果 [ntiles, nout, bsize, bsize]
            ysub: y方向tile位置列表
            xsub: x方向tile位置列表
            Ly: 图像高度
            Lx: 图像宽度
            augment: 是否使用数据增强

        Returns:
            np.ndarray: 合并后的结果 [nout, Ly, Lx]
        """
        if augment:
            # 重塑为网格形状
            ny = int(np.sqrt(len(ysub)))
            nx = len(ysub) // ny
            predictions = np.reshape(
                predictions,
                (
                    ny,
                    nx,
                    predictions.shape[1],
                    predictions.shape[2],
                    predictions.shape[3],
                ),
            )
            # 反增强
            predictions = unaugment_tiles(predictions)
            # 重塑回原始形状
            predictions = np.reshape(
                predictions,
                (-1, predictions.shape[2], predictions.shape[3], predictions.shape[4]),
            )

        # 平均tiles
        return average_tiles(predictions, ysub, xsub, Ly, Lx)

    def process_image_stack(
        self,
        images: np.ndarray,
        model_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
        batch_size: int = 8,
        augment: bool = False,
        tile_overlap: float = 0.1,
        bsize: int = 224,
        rsz: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """处理图像堆栈

        Args:
            images: 输入图像 [Lz, Ly, Lx, nchan]
            model_fn: 模型推理函数
            batch_size: 批处理大小
            augment: 是否使用数据增强
            tile_overlap: tile重叠比例
            bsize: tile大小
            rsz: 调整大小系数

        Returns:
            Tuple[np.ndarray, np.ndarray]: (predictions, styles)
        """
        Lz, Ly0, Lx0, nchan = images.shape

        # 准备图像
        processed_images, pads = self.prepare_image_for_tiling(images, rsz=rsz)

        # 计算tile数量
        if augment:
            ny = max(2, int(np.ceil(2.0 * processed_images.shape[2] / bsize)))
            nx = max(2, int(np.ceil(2.0 * processed_images.shape[3] / bsize)))
        else:
            ny = (
                1
                if processed_images.shape[2] <= bsize
                else int(
                    np.ceil(
                        (1.0 + 2 * tile_overlap) * processed_images.shape[2] / bsize
                    )
                )
            )
            nx = (
                1
                if processed_images.shape[3] <= bsize
                else int(
                    np.ceil(
                        (1.0 + 2 * tile_overlap) * processed_images.shape[3] / bsize
                    )
                )
            )

        ntiles = ny * nx
        nimgs = max(1, batch_size // ntiles)
        niter = int(np.ceil(Lz / nimgs))

        # 初始化输出
        predictions_stack = None
        styles_stack = None

        for k in range(niter):
            inds = np.arange(k * nimgs, min(Lz, (k + 1) * nimgs))
            IMGa = np.zeros((ntiles * len(inds), nchan, bsize, bsize), "float32")

            # 创建tiles
            for i, b in enumerate(inds):
                imgb = processed_images[b]  # [nchan, Ly, Lx]
                IMG, ysub, xsub, Lyt, Lxt = self.create_tiles(
                    imgb, bsize=bsize, augment=augment, tile_overlap=tile_overlap
                )
                IMGa[i * ntiles : (i + 1) * ntiles] = np.reshape(
                    IMG, (ny * nx, nchan, bsize, bsize)
                )

            # 处理tiles
            ya, stylea = self.process_tiles_batch(IMGa, model_fn, batch_size)

            # 合并tiles
            for i, b in enumerate(inds):
                if i == 0 and k == 0:
                    nout = ya.shape[1]
                    predictions_stack = np.zeros(
                        (
                            Lz,
                            nout,
                            processed_images.shape[2],
                            processed_images.shape[3],
                        ),
                        "float32",
                    )
                    styles_stack = np.zeros((Lz, 256), "float32")

                y = ya[i * ntiles : (i + 1) * ntiles]
                yfi = self.merge_tiles(y, ysub, xsub, Lyt, Lxt, augment)

                # 移除填充
                ypad1, ypad2, xpad1, xpad2 = pads[1], pads[2]
                yfi = yfi[:, ypad1 : Lyt - ypad2, xpad1 : Lxt - xpad2]

                predictions_stack[b] = yfi

                # 处理style
                stylei = stylea[i * ntiles : (i + 1) * ntiles].sum(axis=0)
                stylei /= (stylei**2).sum() ** 0.5
                styles_stack[b] = stylei

        # 转换维度
        predictions_stack = predictions_stack.transpose(0, 2, 3, 1)

        return predictions_stack, styles_stack


class TileImageProcessor:
    """基于tile的图像处理器，整合分拆和合并功能"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        """初始化tile图像处理器

        Args:
            device: 计算设备
        """
        self.device = torch.device(device)
        self.tile_processor = TileProcessor(device)

    def process_single_image(
        self,
        image: np.ndarray,
        model_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
        config: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """处理单张图像

        Args:
            image: 输入图像 [Ly, Lx, nchan]
            model_fn: 模型推理函数
            config: 处理配置

        Returns:
            Tuple[np.ndarray, np.ndarray]: (predictions, style)
        """
        # 转换为4D
        if image.ndim == 3:
            image = image[np.newaxis, ...]  # [1, Ly, Lx, nchan]

        # 处理图像堆栈
        predictions, styles = self.tile_processor.process_image_stack(
            image, model_fn, **config
        )

        # 返回单张图像结果
        return predictions[0], styles[0]

    def process_image_batch(
        self,
        images: np.ndarray,
        model_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
        config: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """批量处理图像

        Args:
            images: 输入图像 [B, Ly, Lx, nchan]
            model_fn: 模型推理函数
            config: 处理配置

        Returns:
            Tuple[np.ndarray, np.ndarray]: (predictions, styles)
        """
        # 转换为4D
        if images.ndim == 3:
            images = images[np.newaxis, ...]  # [1, Ly, Lx, nchan]

        # 处理图像堆栈
        predictions, styles = self.tile_processor.process_image_stack(
            images, model_fn, **config
        )

        return predictions, styles

    def create_processing_config(
        self,
        batch_size: int = 8,
        augment: bool = False,
        tile_overlap: float = 0.1,
        bsize: int = 224,
        rsz: Optional[float] = None,
    ) -> Dict[str, Any]:
        """创建处理配置

        Args:
            batch_size: 批处理大小
            augment: 是否使用数据增强
            tile_overlap: tile重叠比例
            bsize: tile大小
            rsz: 调整大小系数

        Returns:
            Dict[str, Any]: 处理配置
        """
        return {
            "batch_size": batch_size,
            "augment": augment,
            "tile_overlap": tile_overlap,
            "bsize": bsize,
            "rsz": rsz,
        }


# 便捷函数
def create_tile_processor(
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> TileImageProcessor:
    """创建tile图像处理器

    Args:
        device: 计算设备

    Returns:
        TileImageProcessor: tile图像处理器实例
    """
    return TileImageProcessor(device)


def quick_tile_process(
    image: np.ndarray,
    model_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """快速tile处理

    Args:
        image: 输入图像
        model_fn: 模型推理函数
        device: 计算设备

    Returns:
        Tuple[np.ndarray, np.ndarray]: (predictions, style)
    """
    processor = create_tile_processor(device)
    config = processor.create_processing_config()
    return processor.process_single_image(image, model_fn, config)
