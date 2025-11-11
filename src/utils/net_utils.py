import logging
import numpy as np
import torch
from tqdm import trange
from src.utils import transforms, utils

core_logger = logging.getLogger(__name__)
tqdm_out = utils.TqdmToLogger(core_logger, level=logging.INFO)


def _to_device(x, device, dtype=torch.float32):
    """
    Converts the input tensor or numpy array to the specified device.

    Args:
        x (torch.Tensor or numpy.ndarray): The input tensor or numpy array.
        device (torch.device): The target device.

    Returns:
        torch.Tensor: The converted tensor on the specified device.
    """
    if not isinstance(x, torch.Tensor):
        X = torch.from_numpy(x).to(device, dtype=dtype)
        return X
    else:
        return x


def _from_device(X):
    """
    Converts a PyTorch tensor from the device to a NumPy array on the CPU.

    Args:
        X (torch.Tensor): The input PyTorch tensor.

    Returns:
        numpy.ndarray: The converted NumPy array.
    """
    # The cast is so numpy conversion always works
    x = X.detach().cpu().to(torch.float32).numpy()
    return x


def _forward(net, x):
    """Converts images to torch tensors, runs the network model, and returns numpy arrays.

    Args:
        net (torch.nn.Module): The network model.
        x (numpy.ndarray): The input images.

    Returns:
        Tuple[numpy.ndarray, numpy.ndarray]: The output predictions (flows and cellprob) and style features.
    """
    # 获取设备，如果没有device属性则使用默认设备
    device = getattr(
        net, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    # 获取数据类型，如果没有dtype属性则使用默认类型
    dtype = getattr(net, "dtype", torch.float32)

    X = _to_device(x, device=device, dtype=dtype)
    net.eval()
    with torch.no_grad():
        y = net(X)
    del X
    y = _from_device(y)
    return y


def tile_image_stack(imgi, bsize=256, tile_overlap=0.1, augment=False, rsz=None):
    """
    将图像堆栈分割成小切片，用于大图推理。

    Args:
        imgi (np.ndarray): 输入图像堆栈，形状为 [Lz x nchan x Ly x Lx]
        bsize (int, optional): 切片大小 [bsize x bsize]. 默认为 224
        tile_overlap (float, optional): 切片重叠比例. 默认为 0.1
        augment (bool, optional): 是否使用数据增强（翻转重叠区域）. 默认为 False
        rsz (float, optional): 图像缩放系数. 默认为 None（不缩放）

    Returns:
        Dict: 包含以下键的字典:
            - 'tiles': 切片列表，每个切片形状为 [nchan, bsize, bsize]
            - 'tile_info': 切片信息列表，每个元素包含:
                - 'z_idx': 原始图像在堆栈中的索引
                - 'tile_idx': 切片在图像中的索引
                - 'ysub': y方向切片位置
                - 'xsub': x方向切片位置
                - 'Lyt': 切片在y方向的目标长度
                - 'Lxt': 切片在x方向的目标长度
            - 'image_info': 图像信息:
                - 'original_shape': 原始图像形状
                - 'padded_shape': 填充后图像形状
                - 'pads': 填充信息
                - 'ny': y方向切片数量
                - 'nx': x方向切片数量
    """
    # 确保 imgi 是 numpy 数组
    if hasattr(imgi, "cpu"):  # 如果是 PyTorch Tensor
        imgi = imgi.cpu().numpy()

    Lz, nchan, Ly0, Lx0 = imgi.shape

    # 处理缩放
    if rsz is not None:
        if not isinstance(rsz, list) and not isinstance(rsz, np.ndarray):
            rsz = [rsz, rsz]
        Lyr, Lxr = int(Ly0 * rsz[0]), int(Lx0 * rsz[1])
    else:
        Lyr, Lxr = Ly0, Lx0

    ly, lx = bsize, bsize
    ypad1, ypad2, xpad1, xpad2 = transforms.get_pad_yx(
        Lyr, Lxr, min_size=(bsize, bsize)
    )
    Ly, Lx = Lyr + ypad1 + ypad2, Lxr + xpad1 + xpad2
    pads = np.array([[0, 0], [ypad1, ypad2], [xpad1, xpad2]])

    # 计算切片数量
    if augment:
        ny = max(2, int(np.ceil(2.0 * Ly / bsize)))
        nx = max(2, int(np.ceil(2.0 * Lx / bsize)))
    else:
        ny = 1 if Ly <= bsize else int(np.ceil((1.0 + 2 * tile_overlap) * Ly / bsize))
        nx = 1 if Lx <= bsize else int(np.ceil((1.0 + 2 * tile_overlap) * Lx / bsize))

    ntiles = ny * nx

    # 存储所有切片和信息
    all_tiles = []
    all_tile_info = []

    for b in range(Lz):
        # 处理单个图像
        # 确保 imgi[b] 是 numpy 数组
        img_slice = imgi[b]
        if hasattr(img_slice, "cpu"):  # 如果是 PyTorch Tensor
            img_slice = img_slice.cpu().numpy()

        imgb = (
            transforms.resize_image(img_slice, rsz=rsz)
            if rsz is not None
            else img_slice.copy()
        )
        imgb = np.pad(imgb, pads, mode="constant")

        # 生成切片
        IMG, ysub, xsub, Lyt, Lxt = transforms.make_tiles(
            imgb, bsize=bsize, augment=augment, tile_overlap=tile_overlap
        )

        # 重塑切片并添加到列表
        tiles = np.reshape(IMG, (ny * nx, nchan, ly, lx))
        all_tiles.append(tiles)

        # 存储切片信息
        for i in range(ny * nx):
            all_tile_info.append(
                {
                    "z_idx": b,
                    "tile_idx": i,
                    "ysub": ysub,
                    "xsub": xsub,
                    "Lyt": Lyt,
                    "Lxt": Lxt,
                    "ny": ny,
                    "nx": nx,
                }
            )

    # 合并所有切片
    all_tiles = np.concatenate(all_tiles, axis=0)

    return {
        "tiles": all_tiles,
        "tile_info": all_tile_info,
        "image_info": {
            "original_shape": (Lz, Ly0, Lx0, nchan),
            "padded_shape": (Lz, Ly, Lx, nchan),
            "pads": pads,
            "ny": ny,
            "nx": nx,
            "ntiles_per_image": ntiles,
        },
    }


def merge_tile_results(tile_results, tile_info, image_info, augment=False):
    """
    将切片推理结果合并回原始图像大小。

    Args:
        tile_results (np.ndarray): 切片推理结果，形状为 [n_tiles, n_channels, bsize, bsize]
        tile_info (list): 切片信息列表，来自 tile_image_stack
        image_info (dict): 图像信息，来自 tile_image_stack
        augment (bool, optional): 是否使用了数据增强. 默认为 False

    Returns:
        np.ndarray: 合并后的结果，形状为 [Lz x Ly x Lx x n_channels]
    """
    Lz, Ly0, Lx0, nchan = image_info["original_shape"]
    Ly, Lx = image_info["padded_shape"][1], image_info["padded_shape"][2]
    pads = image_info["pads"]
    ny, nx = image_info["ny"], image_info["nx"]
    ntiles = image_info["ntiles_per_image"]

    nout = tile_results.shape[1]
    ly, lx = tile_results.shape[2], tile_results.shape[3]

    # 初始化输出数组
    yf = np.zeros((Lz, nout, Ly, Lx), "float32")

    # 按图像分组处理
    for b in range(Lz):
        # 获取当前图像的切片结果
        start_idx = b * ntiles
        end_idx = (b + 1) * ntiles
        y = tile_results[start_idx:end_idx]

        # 获取切片信息（所有图像使用相同的切片信息）
        tile_info_sample = tile_info[start_idx]
        ysub, xsub = tile_info_sample["ysub"], tile_info_sample["xsub"]
        Lyt, Lxt = tile_info_sample["Lyt"], tile_info_sample["Lxt"]

        # 处理数据增强
        if augment:
            y = np.reshape(y, (ny, nx, nout, ly, lx))
            y = transforms.unaugment_tiles(y)
            y = np.reshape(y, (-1, nout, ly, lx))

        # 合并切片
        yfi = transforms.average_tiles(y, ysub, xsub, Lyt, Lxt)
        yf[b] = yfi[:, :Ly, :Lx]

    # 移除填充
    ypad1, ypad2 = pads[1]
    xpad1, xpad2 = pads[2]
    yf = yf[:, :, ypad1 : Ly - ypad2, xpad1 : Lx - xpad2]

    # 转置到 [Lz x Ly x Lx x n_channels] 格式
    yf = yf.transpose(0, 2, 3, 1)

    return yf


def run_net_tiled(
    net, imgi, batch_size=8, augment=False, tile_overlap=0.1, bsize=256, rsz=None
):
    """
    使用切片方式运行网络推理（通用版本）。

    这是一个便捷函数，内部调用 tile_image_stack 和 merge_tile_results。
    支持任何类型的网络输出，不限于细胞概率。

    Args:
        net (class): 网络模型，可以是任何输出类型的网络
        imgi (np.ndarray): 输入图像或图像堆栈，形状为 [Lz x nchan x Ly x Lx]
        batch_size (int, optional): 每批次处理的切片数量. 默认为 8
        rsz (float, optional): 图像缩放系数. 默认为 1.0
        augment (bool, optional): 是否使用数据增强（翻转重叠区域）. 默认为 False
        tile_overlap (float, optional): 切片重叠比例. 默认为 0.1
        bsize (int, optional): 切片大小 [bsize x bsize]. 默认为 224

    Returns:
        Tuple[numpy.ndarray, numpy.ndarray]: 网络输出 y 和 style
            y: 网络输出，形状为 [Lz x Ly x Lx x n_channels]，通道数取决于网络输出
    """
    # 确保模型在GPU上
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if hasattr(net, "to"):
        net = net.to(device)

    # 1. 切片图像
    tile_data = tile_image_stack(imgi, bsize, tile_overlap, augment, rsz)
    tiles = tile_data["tiles"]
    tile_info = tile_data["tile_info"]
    image_info = tile_data["image_info"]

    # 2. 运行网络推理
    Lz = image_info["original_shape"][0]
    ntiles = image_info["ntiles_per_image"]
    nchan = image_info["original_shape"][3]
    ly, lx = bsize, bsize

    # 运行推理
    niter = int(np.ceil(Lz))
    ziterator = (
        trange(niter, file=tqdm_out, mininterval=30)
        if niter > 10 or Lz > 1
        else range(niter)
    )

    ya = None
    nout, ly, lx = None, None

    for k in ziterator:
        inds = np.arange(k, min(Lz, k + 1))
        IMGa = np.zeros((ntiles * len(inds), nchan, ly, lx), "float32")

        for i, b in enumerate(inds):
            start_idx = b * ntiles
            end_idx = (b + 1) * ntiles
            IMGa[i * ntiles : (i + 1) * ntiles] = tiles[start_idx:end_idx]

        # 运行网络
        for j in range(0, IMGa.shape[0], batch_size):
            bslc = slice(j, min(j + batch_size, IMGa.shape[0]))
            ya0 = _forward(net, IMGa[bslc])
            if ya is None:
                nout = ya0.shape[1]
                ly = ya0.shape[2]
                lx = ya0.shape[3]
                ya = np.zeros((tiles.shape[0], nout, ly, lx), "float32")

            for i, b in enumerate(inds):
                tile_start = i * ntiles
                tile_end = (i + 1) * ntiles

                # 计算当前批次与当前图像切片的交集
                batch_start = j
                batch_end = min(j + batch_size, IMGa.shape[0])

                # 计算交集范围
                intersect_start = max(batch_start, tile_start)
                intersect_end = min(batch_end, tile_end)

                if intersect_start < intersect_end:
                    # 计算在ya0中的对应位置
                    ya0_start = intersect_start - batch_start
                    ya0_end = intersect_end - batch_start

                    # 计算在ya中的对应位置
                    ya_start = b * ntiles + (intersect_start - tile_start)
                    ya_end = b * ntiles + (intersect_end - tile_start)

                    ya[ya_start:ya_end] = ya0[ya0_start:ya0_end]

    # 3. 合并结果
    yf = merge_tile_results(ya, tile_info, image_info, augment)

    return yf
