"""
Copyright © 2025 Howard Hughes Medical Institute, Authored by Carsen Stringer , Michael Rariden and Marius Pachitariu.
"""

import logging
from typing import List, Optional

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from torch.fft import fft2, fftshift, ifft2

transforms_logger = logging.getLogger(__name__)


def _taper_mask(ly=224, lx=224, sig=7.5):
    """
    Generate a taper mask.

    Args:
        ly (int): The height of the mask. Default is 224.
        lx (int): The width of the mask. Default is 224.
        sig (float): The sigma value for the tapering function. Default is 7.5.

    Returns:
        numpy.ndarray: The taper mask.

    """
    bsize = max(224, max(ly, lx))
    xm = np.arange(bsize)
    xm = np.abs(xm - xm.mean())
    mask = 1 / (1 + np.exp((xm - (bsize / 2 - 20)) / sig))
    mask = mask * mask[:, np.newaxis]
    mask = mask[
        bsize // 2 - ly // 2 : bsize // 2 + ly // 2 + ly % 2,
        bsize // 2 - lx // 2 : bsize // 2 + lx // 2 + lx % 2,
    ]
    return mask


def unaugment_tiles(y):
    """Reverse test-time augmentations for averaging (includes flipping of flowsY and flowsX).

    Args:
        y (float32): Array of shape (ntiles_y, ntiles_x, chan, Ly, Lx) where chan = (flowsY, flowsX, cell prob).
            For models with only 1 channel (e.g., Unet, Cellprob), chan = (cell prob).

    Returns:
        float32: Array of shape (ntiles_y, ntiles_x, chan, Ly, Lx).

    """
    nchan = y.shape[2]
    for j in range(y.shape[0]):
        for i in range(y.shape[1]):
            if j % 2 == 0 and i % 2 == 1:
                y[j, i] = y[j, i, :, ::-1, :]
                # 只有流场通道才需要取反（nchan >= 2）
                if nchan >= 2:
                    y[j, i, 0] *= -1  # flowsY
            elif j % 2 == 1 and i % 2 == 0:
                y[j, i] = y[j, i, :, :, ::-1]
                # 只有流场通道才需要取反（nchan >= 2）
                if nchan >= 2:
                    y[j, i, 1] *= -1  # flowsX
            elif j % 2 == 1 and i % 2 == 1:
                y[j, i] = y[j, i, :, ::-1, ::-1]
                # 只有流场通道才需要取反（nchan >= 2）
                if nchan >= 2:
                    y[j, i, 0] *= -1  # flowsY
                    y[j, i, 1] *= -1  # flowsX
    return y


def average_tiles(y, ysub, xsub, Ly, Lx):
    """
    Average the results of the network over tiles.

    Args:
        y (float): Output of cellpose network for each tile. Shape: [ntiles x nclasses x bsize x bsize]
        ysub (list): List of arrays with start and end of tiles in Y of length ntiles
        xsub (list): List of arrays with start and end of tiles in X of length ntiles
        Ly (int): Size of pre-tiled image in Y (may be larger than original image if image size is less than bsize)
        Lx (int): Size of pre-tiled image in X (may be larger than original image if image size is less than bsize)

    Returns:
        yf (float32): Network output averaged over tiles. Shape: [nclasses x Ly x Lx]
    """
    Navg = np.zeros((Ly, Lx))
    yf = np.zeros((y.shape[1], Ly, Lx), np.float32)
    # taper edges of tiles
    mask = _taper_mask(ly=y.shape[-2], lx=y.shape[-1])
    for j in range(len(ysub)):
        yf[:, ysub[j][0] : ysub[j][1], xsub[j][0] : xsub[j][1]] += y[j] * mask
        Navg[ysub[j][0] : ysub[j][1], xsub[j][0] : xsub[j][1]] += mask
    yf /= Navg
    return yf


def make_tiles(imgi, bsize=256, augment=False, tile_overlap=0.1):
    """Make tiles of image to run at test-time.

    Args:
        imgi (np.ndarray): Array of shape (nchan, Ly, Lx) representing the input image.
        bsize (int, optional): Size of tiles. Defaults to 224.
        augment (bool, optional): Whether to flip tiles and set tile_overlap=2. Defaults to False.
        tile_overlap (float, optional): Fraction of overlap of tiles. Defaults to 0.1.

    Returns:
        A tuple containing (IMG, ysub, xsub, Ly, Lx):
        IMG (np.ndarray): Array of shape (ntiles, nchan, bsize, bsize) representing the tiles.
        ysub (list): List of arrays with start and end of tiles in Y of length ntiles.
        xsub (list): List of arrays with start and end of tiles in X of length ntiles.
        Ly (int): Height of the input image.
        Lx (int): Width of the input image.
    """
    nchan, Ly, Lx = imgi.shape
    if augment:
        bsize = np.int32(bsize)
        # pad if image smaller than bsize
        if Ly < bsize:
            imgi = np.concatenate((imgi, np.zeros((nchan, bsize - Ly, Lx))), axis=1)
            Ly = bsize
        if Lx < bsize:
            imgi = np.concatenate((imgi, np.zeros((nchan, Ly, bsize - Lx))), axis=2)
        Ly, Lx = imgi.shape[-2:]

        # tiles overlap by half of tile size
        ny = max(2, int(np.ceil(2.0 * Ly / bsize)))
        nx = max(2, int(np.ceil(2.0 * Lx / bsize)))
        ystart = np.linspace(0, Ly - bsize, ny).astype(int)
        xstart = np.linspace(0, Lx - bsize, nx).astype(int)

        ysub = []
        xsub = []

        # flip tiles so that overlapping segments are processed in rotation
        IMG = np.zeros((len(ystart), len(xstart), nchan, bsize, bsize), np.float32)
        for j in range(len(ystart)):
            for i in range(len(xstart)):
                ysub.append([ystart[j], ystart[j] + bsize])
                xsub.append([xstart[i], xstart[i] + bsize])
                IMG[j, i] = imgi[
                    :, ysub[-1][0] : ysub[-1][1], xsub[-1][0] : xsub[-1][1]
                ]
                # flip tiles to allow for augmentation of overlapping segments
                if j % 2 == 0 and i % 2 == 1:
                    IMG[j, i] = IMG[j, i, :, ::-1, :]
                elif j % 2 == 1 and i % 2 == 0:
                    IMG[j, i] = IMG[j, i, :, :, ::-1]
                elif j % 2 == 1 and i % 2 == 1:
                    IMG[j, i] = IMG[j, i, :, ::-1, ::-1]
    else:
        tile_overlap = min(0.5, max(0.05, tile_overlap))
        bsizeY, bsizeX = min(bsize, Ly), min(bsize, Lx)
        bsizeY = np.int32(bsizeY)
        bsizeX = np.int32(bsizeX)
        # tiles overlap by 10% tile size
        ny = 1 if Ly <= bsize else int(np.ceil((1.0 + 2 * tile_overlap) * Ly / bsize))
        nx = 1 if Lx <= bsize else int(np.ceil((1.0 + 2 * tile_overlap) * Lx / bsize))
        ystart = np.linspace(0, Ly - bsizeY, ny).astype(int)
        xstart = np.linspace(0, Lx - bsizeX, nx).astype(int)

        ysub = []
        xsub = []
        IMG = np.zeros((len(ystart), len(xstart), nchan, bsizeY, bsizeX), np.float32)
        for j in range(len(ystart)):
            for i in range(len(xstart)):
                ysub.append([ystart[j], ystart[j] + bsizeY])
                xsub.append([xstart[i], xstart[i] + bsizeX])
                IMG[j, i] = imgi[
                    :, ysub[-1][0] : ysub[-1][1], xsub[-1][0] : xsub[-1][1]
                ]

    return IMG, ysub, xsub, Ly, Lx


def normalize99(Y, lower=1, upper=99, copy=True, downsample=False):
    """
    Normalize the image so that 0.0 corresponds to the 1st percentile and 1.0 corresponds to the 99th percentile.

    Args:
        Y (ndarray): The input image (for downsample, use [Ly x Lx] or [Lz x Ly x Lx]).
        lower (int, optional): The lower percentile. Defaults to 1.
        upper (int, optional): The upper percentile. Defaults to 99.
        copy (bool, optional): Whether to create a copy of the input image. Defaults to True.
        downsample (bool, optional): Whether to downsample image to compute percentiles. Defaults to False.

    Returns:
        ndarray: The normalized image.
    """
    X = Y.copy() if copy else Y
    X = X.astype("float32") if X.dtype != "float64" and X.dtype != "float32" else X
    if downsample and X.size > 224**3:
        nskip = [max(1, X.shape[i] // 224) for i in range(X.ndim)]
        nskip[0] = max(1, X.shape[0] // 50) if X.ndim == 3 else nskip[0]
        slc = tuple([slice(0, X.shape[i], nskip[i]) for i in range(X.ndim)])
        x01 = np.percentile(X[slc], lower)
        x99 = np.percentile(X[slc], upper)
    else:
        x01 = np.percentile(X, lower)
        x99 = np.percentile(X, upper)
    if x99 - x01 > 1e-3:
        X -= x01
        X /= x99 - x01
    else:
        X[:] = 0
    return X


def normalize99_tile(
    img,
    blocksize=100,
    lower=1.0,
    upper=99.0,
    tile_overlap=0.1,
    norm3D=False,
    smooth3D=1,
    is3D=False,
):
    """Compute normalization like normalize99 function but in tiles.

    Args:
        img (numpy.ndarray): Array of shape (Lz x) Ly x Lx (x nchan) containing the image.
        blocksize (float, optional): Size of tiles. Defaults to 100.
        lower (float, optional): Lower percentile for normalization. Defaults to 1.0.
        upper (float, optional): Upper percentile for normalization. Defaults to 99.0.
        tile_overlap (float, optional): Fraction of overlap of tiles. Defaults to 0.1.
        norm3D (bool, optional): Use same tiled normalization for each z-plane. Defaults to False.
        smooth3D (int, optional): Smoothing factor for 3D normalization. Defaults to 1.
        is3D (bool, optional): Set to True if image is a 3D stack. Defaults to False.

    Returns:
        numpy.ndarray: Normalized image array of shape (Lz x) Ly x Lx (x nchan).
    """
    is1c = True if img.ndim == 2 or (is3D and img.ndim == 3) else False
    is3D = True if img.ndim > 3 or (is3D and img.ndim == 3) else False
    img = img[..., np.newaxis] if is1c else img
    img = img[np.newaxis, ...] if img.ndim == 3 else img
    Lz, Ly, Lx, nchan = img.shape

    tile_overlap = min(0.5, max(0.05, tile_overlap))
    blocksizeY, blocksizeX = min(blocksize, Ly), min(blocksize, Lx)
    blocksizeY = np.int32(blocksizeY)
    blocksizeX = np.int32(blocksizeX)
    # tiles overlap by 10% tile size
    ny = (
        1
        if Ly <= blocksize
        else int(np.ceil((1.0 + 2 * tile_overlap) * Ly / blocksize))
    )
    nx = (
        1
        if Lx <= blocksize
        else int(np.ceil((1.0 + 2 * tile_overlap) * Lx / blocksize))
    )
    ystart = np.linspace(0, Ly - blocksizeY, ny).astype(int)
    xstart = np.linspace(0, Lx - blocksizeX, nx).astype(int)
    ysub = []
    xsub = []
    for j in range(len(ystart)):
        for i in range(len(xstart)):
            ysub.append([ystart[j], ystart[j] + blocksizeY])
            xsub.append([xstart[i], xstart[i] + blocksizeX])

    x01_tiles_z = []
    x99_tiles_z = []
    for z in range(Lz):
        IMG = np.zeros(
            (len(ystart), len(xstart), blocksizeY, blocksizeX, nchan), "float32"
        )
        k = 0
        for j in range(len(ystart)):
            for i in range(len(xstart)):
                IMG[j, i] = img[z, ysub[k][0] : ysub[k][1], xsub[k][0] : xsub[k][1], :]
                k += 1
        x01_tiles = np.percentile(IMG, lower, axis=(-3, -2))
        x99_tiles = np.percentile(IMG, upper, axis=(-3, -2))

        # fill areas with small differences with neighboring squares
        to_fill = np.zeros(x01_tiles.shape[:2], "bool")
        for c in range(nchan):
            to_fill = x99_tiles[:, :, c] - x01_tiles[:, :, c] < +1e-3
            if to_fill.sum() > 0 and to_fill.sum() < x99_tiles[:, :, c].size:
                fill_vals = np.nonzero(to_fill)
                fill_neigh = np.nonzero(~to_fill)
                nearest_neigh = (
                    (fill_vals[0] - fill_neigh[0][:, np.newaxis]) ** 2
                    + (fill_vals[1] - fill_neigh[1][:, np.newaxis]) ** 2
                ).argmin(axis=0)
                x01_tiles[fill_vals[0], fill_vals[1], c] = x01_tiles[
                    fill_neigh[0][nearest_neigh], fill_neigh[1][nearest_neigh], c
                ]
                x99_tiles[fill_vals[0], fill_vals[1], c] = x99_tiles[
                    fill_neigh[0][nearest_neigh], fill_neigh[1][nearest_neigh], c
                ]
            elif to_fill.sum() > 0 and to_fill.sum() == x99_tiles[:, :, c].size:
                x01_tiles[:, :, c] = 0
                x99_tiles[:, :, c] = 1
        x01_tiles_z.append(x01_tiles)
        x99_tiles_z.append(x99_tiles)

    x01_tiles_z = np.array(x01_tiles_z)
    x99_tiles_z = np.array(x99_tiles_z)
    # do not smooth over z-axis if not normalizing separately per plane
    for a in range(2):
        x01_tiles_z = gaussian_filter1d(x01_tiles_z, 1, axis=a)
        x99_tiles_z = gaussian_filter1d(x99_tiles_z, 1, axis=a)
    if norm3D:
        smooth3D = 1 if smooth3D == 0 else smooth3D
        x01_tiles_z = gaussian_filter1d(x01_tiles_z, smooth3D, axis=a)
        x99_tiles_z = gaussian_filter1d(x99_tiles_z, smooth3D, axis=a)

    if not norm3D and Lz > 1:
        x01 = np.zeros((len(x01_tiles_z), Ly, Lx, nchan), "float32")
        x99 = np.zeros((len(x01_tiles_z), Ly, Lx, nchan), "float32")
        for z in range(Lz):
            x01_rsz = cv2.resize(
                x01_tiles_z[z], (Lx, Ly), interpolation=cv2.INTER_LINEAR
            )
            x01[z] = x01_rsz[..., np.newaxis] if nchan == 1 else x01_rsz
            x99_rsz = cv2.resize(
                x99_tiles_z[z], (Lx, Ly), interpolation=cv2.INTER_LINEAR
            )
            x99[z] = x99_rsz[..., np.newaxis] if nchan == 1 else x01_rsz
        if (x99 - x01).min() < 1e-3:
            raise ZeroDivisionError(
                "cannot use norm3D=False with tile_norm, sample is too sparse; set norm3D=True or tile_norm=0"
            )
    else:
        x01 = cv2.resize(
            x01_tiles_z.mean(axis=0), (Lx, Ly), interpolation=cv2.INTER_LINEAR
        )
        x99 = cv2.resize(
            x99_tiles_z.mean(axis=0), (Lx, Ly), interpolation=cv2.INTER_LINEAR
        )
        if x01.ndim < 3:
            x01 = x01[..., np.newaxis]
            x99 = x99[..., np.newaxis]

    if is1c:
        img, x01, x99 = img.squeeze(), x01.squeeze(), x99.squeeze()
    elif not is3D:
        img, x01, x99 = img[0], x01[0], x99[0]

    # normalize
    img -= x01
    img /= x99 - x01

    return img


def gaussian_kernel(sigma, Ly, Lx, device=torch.device("cpu")):
    """
    Generates a 2D Gaussian kernel.

    Args:
        sigma (float): Standard deviation of the Gaussian distribution.
        Ly (int): Number of pixels in the y-axis.
        Lx (int): Number of pixels in the x-axis.
        device (torch.device, optional): Device to store the kernel tensor. Defaults to torch.device("cpu").

    Returns:
        torch.Tensor: 2D Gaussian kernel tensor.

    """
    y = torch.linspace(-Ly / 2, Ly / 2 + 1, Ly, device=device)
    x = torch.linspace(-Ly / 2, Ly / 2 + 1, Lx, device=device)
    y, x = torch.meshgrid(y, x, indexing="ij")
    kernel = torch.exp(-(y**2 + x**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    return kernel


def smooth_sharpen_img(
    img, smooth_radius=6, sharpen_radius=12, device=torch.device("cpu"), is3D=False
):
    """Sharpen blurry images with surround subtraction and/or smooth noisy images.

    Args:
        img (float32): Array that's (Lz x) Ly x Lx (x nchan).
        smooth_radius (float, optional): Size of gaussian smoothing filter, recommended to be 1/10-1/4 of cell diameter
            (if also sharpening, should be 2-3x smaller than sharpen_radius). Defaults to 6.
        sharpen_radius (float, optional): Size of gaussian surround filter, recommended to be 1/8-1/2 of cell diameter
            (if also smoothing, should be 2-3x larger than smooth_radius). Defaults to 12.
        device (torch.device, optional): Device on which to perform sharpening.
            Will be faster on GPU but need to ensure GPU has RAM for image. Defaults to torch.device("cpu").
        is3D (bool, optional): If image is 3D stack (only necessary to set if img.ndim==3). Defaults to False.

    Returns:
        img_sharpen (float32): Array that's (Lz x) Ly x Lx (x nchan).
    """
    img_sharpen = torch.from_numpy(img.astype("float32")).to(device)
    shape = img_sharpen.shape

    is1c = True if img_sharpen.ndim == 2 or (is3D and img_sharpen.ndim == 3) else False
    is3D = True if img_sharpen.ndim > 3 or (is3D and img_sharpen.ndim == 3) else False
    img_sharpen = img_sharpen.unsqueeze(-1) if is1c else img_sharpen
    img_sharpen = img_sharpen.unsqueeze(0) if img_sharpen.ndim == 3 else img_sharpen
    Lz, Ly, Lx, nchan = img_sharpen.shape

    if smooth_radius > 0:
        kernel = gaussian_kernel(smooth_radius, Ly, Lx, device=device)
        if sharpen_radius > 0:
            kernel += -1 * gaussian_kernel(sharpen_radius, Ly, Lx, device=device)
    elif sharpen_radius > 0:
        kernel = -1 * gaussian_kernel(sharpen_radius, Ly, Lx, device=device)
        kernel[Ly // 2, Lx // 2] = 1

    fhp = fft2(kernel)
    for z in range(Lz):
        for c in range(nchan):
            img_filt = torch.real(
                ifft2(fft2(img_sharpen[z, :, :, c]) * torch.conj(fhp))
            )
            img_filt = fftshift(img_filt)
            img_sharpen[z, :, :, c] = img_filt

    img_sharpen = img_sharpen.reshape(shape)
    return img_sharpen.cpu().numpy()


def normalize_img(
    img,
    normalize=True,
    norm3D=True,
    invert=False,
    lowhigh=None,
    percentile=(1.0, 99.0),
    sharpen_radius=0,
    smooth_radius=0,
    tile_norm_blocksize=0,
    tile_norm_smooth3D=1,
    axis=-1,
):
    """Normalize each channel of the image with optional inversion, smoothing, and sharpening.

    Args:
        img (ndarray): The input image. It should have at least 3 dimensions.
            If it is 4-dimensional, it assumes the first non-channel axis is the Z dimension.
        normalize (bool, optional): Whether to perform normalization. Defaults to True.
        norm3D (bool, optional): Whether to normalize in 3D. If True, the entire 3D stack will
            be normalized per channel. If False, normalization is applied per Z-slice. Defaults to False.
        invert (bool, optional): Whether to invert the image. Useful if cells are dark instead of bright.
            Defaults to False.
        lowhigh (tuple or ndarray, optional): The lower and upper bounds for normalization.
            Can be a tuple of two values (applied to all channels) or an array of shape (nchan, 2)
            for per-channel normalization. Incompatible with smoothing and sharpening.
            Defaults to None.
        percentile (tuple, optional): The lower and upper percentiles for normalization. If provided, it should be
            a tuple of two values. Each value should be between 0 and 100. Defaults to (1.0, 99.0).
        sharpen_radius (int, optional): The radius for sharpening the image. Defaults to 0.
        smooth_radius (int, optional): The radius for smoothing the image. Defaults to 0.
        tile_norm_blocksize (int, optional): The block size for tile-based normalization. Defaults to 0.
        tile_norm_smooth3D (int, optional): The smoothness factor for tile-based normalization in 3D. Defaults to 1.
        axis (int, optional): The channel axis to loop over for normalization. Defaults to -1.

    Returns:
        ndarray: The normalized image of the same size.

    Raises:
        ValueError: If the image has less than 3 dimensions.
        ValueError: If the provided lowhigh or percentile values are invalid.
        ValueError: If the image is inverted without normalization.

    """
    if img.ndim < 3:
        error_message = "Image needs to have at least 3 dimensions"
        transforms_logger.critical(error_message)
        raise ValueError(error_message)

    img_norm = img if img.dtype == "float32" else img.astype(np.float32)
    if axis != -1 and axis != img_norm.ndim - 1:
        img_norm = np.moveaxis(img_norm, axis, -1)  # Move channel axis to last

    nchan = img_norm.shape[-1]

    # Validate and handle lowhigh bounds
    if lowhigh is not None:
        lowhigh = np.array(lowhigh)
        if lowhigh.shape == (2,):
            lowhigh = np.tile(lowhigh, (nchan, 1))  # Expand to per-channel bounds
        elif lowhigh.shape != (nchan, 2):
            error_message = "`lowhigh` must have shape (2,) or (nchan, 2)"
            transforms_logger.critical(error_message)
            raise ValueError(error_message)

    # Validate percentile
    if percentile is None:
        percentile = (1.0, 99.0)
    elif not (0 <= percentile[0] < percentile[1] <= 100):
        error_message = "Invalid percentile range, should be between 0 and 100"
        transforms_logger.critical(error_message)
        raise ValueError(error_message)

    # Apply normalization based on lowhigh or percentile
    cgood = np.zeros(nchan, "bool")
    if lowhigh is not None:
        for c in range(nchan):
            lower = lowhigh[c, 0]
            upper = lowhigh[c, 1]
            img_norm[..., c] -= lower
            img_norm[..., c] /= upper - lower
            cgood[c] = True
    else:
        # Apply sharpening and smoothing if specified
        if sharpen_radius > 0 or smooth_radius > 0:
            img_norm = smooth_sharpen_img(
                img_norm, sharpen_radius=sharpen_radius, smooth_radius=smooth_radius
            )

        # Apply tile-based normalization or standard normalization
        if tile_norm_blocksize > 0:
            img_norm = normalize99_tile(
                img_norm,
                blocksize=tile_norm_blocksize,
                lower=percentile[0],
                upper=percentile[1],
                smooth3D=tile_norm_smooth3D,
                norm3D=norm3D,
            )
            cgood[:] = True
        elif normalize:
            if img_norm.ndim == 3 or norm3D:  # i.e. if YXC, or ZYXC with norm3D=True
                for c in range(nchan):
                    if np.ptp(img_norm[..., c]) > 0.0:
                        img_norm[..., c] = normalize99(
                            img_norm[..., c],
                            lower=percentile[0],
                            upper=percentile[1],
                            copy=False,
                            downsample=True,
                        )
                        cgood[c] = True
            else:  # i.e. if ZYXC with norm3D=False then per Z-slice
                for z in range(img_norm.shape[0]):
                    for c in range(nchan):
                        if np.ptp(img_norm[z, ..., c]) > 0.0:
                            img_norm[z, ..., c] = normalize99(
                                img_norm[z, ..., c],
                                lower=percentile[0],
                                upper=percentile[1],
                                copy=False,
                                downsample=True,
                            )
                            cgood[c] = True

    if invert:
        if lowhigh is not None or tile_norm_blocksize > 0 or normalize:
            for c in range(nchan):
                if cgood[c]:
                    img_norm[..., c] = 1 - img_norm[..., c]
        else:
            error_message = "Cannot invert image without normalization"
            transforms_logger.critical(error_message)
            raise ValueError(error_message)

    # Move channel axis back to the original position
    if axis != -1 and axis != img_norm.ndim - 1:
        img_norm = np.moveaxis(img_norm, -1, axis)

    # The transformer can get confused if a channel is all 1's instead of all 0's:
    for i, chan_did_normalize in enumerate(cgood):
        if not chan_did_normalize:
            if img_norm.ndim == 3:
                img_norm[:, :, i] = 0
            if img_norm.ndim == 4:
                img_norm[:, :, :, i] = 0


    return img_norm


def resize_safe(img, Ly, Lx, interpolation=cv2.INTER_LINEAR):
    """OpenCV resize function does not support uint32.

    This function converts the image to float32 before resizing and then converts it back to uint32. Not safe!
    References issue: https://github.com/MouseLand/cellpose/issues/937

    Implications:
    * Runtime: Runtime increases by 5x-50x due to type casting. However, with resizing being very efficient, this is not
    a big issue. A 10,000x10,000 image takes 0.47s instead of 0.016s to cast and resize on 32 cores on GPU.
    * Memory: However, memory usage increases. Not tested by how much.

    Args:
        img (ndarray): Image of size [Ly x Lx].
        Ly (int): Desired height of the resized image.
        Lx (int): Desired width of the resized image.
        interpolation (int, optional): OpenCV interpolation method. Defaults to cv2.INTER_LINEAR.

    Returns:
        ndarray: Resized image of size [Ly x Lx].

    """

    # cast image
    cast = img.dtype == np.uint32
    if cast:
        img = img.astype(np.float32)

    # resize
    img = cv2.resize(img, (Lx, Ly), interpolation=interpolation)

    # cast back
    if cast:
        img = img.round().astype(np.uint32)

    return img


def resize_image(
    img0, Ly=None, Lx=None, rsz=None, interpolation=cv2.INTER_LINEAR, no_channels=False
):
    """Resize image for computing flows / unresize for computing dynamics.

    Args:
        img0 (ndarray): Image of size [Y x X x nchan] or [Lz x Y x X x nchan] or [Lz x Y x X].
        Ly (int, optional): Desired height of the resized image. Defaults to None.
        Lx (int, optional): Desired width of the resized image. Defaults to None.
        rsz (float, optional): Resize coefficient(s) for the image. If Ly is None, rsz is used. Defaults to None.
        interpolation (int, optional): OpenCV interpolation method. Defaults to cv2.INTER_LINEAR.
        no_channels (bool, optional): Flag indicating whether to treat the third dimension as a channel.
            Defaults to False.

    Returns:
        ndarray: Resized image of size [Ly x Lx x nchan] or [Lz x Ly x Lx x nchan].

    Raises:
        ValueError: If Ly is None and rsz is None.

    """
    if Ly is None and rsz is None:
        error_message = "must give size to resize to or factor to use for resizing"
        transforms_logger.critical(error_message)
        raise ValueError(error_message)

    if Ly is None:
        # determine Ly and Lx using rsz
        if not isinstance(rsz, list) and not isinstance(rsz, np.ndarray):
            rsz = [rsz, rsz]
        if no_channels:
            Ly = int(img0.shape[-2] * rsz[-2])
            Lx = int(img0.shape[-1] * rsz[-1])
        else:
            Ly = int(img0.shape[-3] * rsz[-2])
            Lx = int(img0.shape[-2] * rsz[-1])

    # no_channels useful for z-stacks, so the third dimension is not treated as a channel
    # but if this is called for grayscale images, they first become [Ly,Lx,2] so ndim=3 but
    if (img0.ndim > 2 and no_channels) or (img0.ndim == 4 and not no_channels):
        if Ly == 0 or Lx == 0:
            raise ValueError(
                "anisotropy too high / low -- not enough pixels to resize to ratio"
            )
        for i, img in enumerate(img0):
            imgi = resize_safe(img, Ly, Lx, interpolation=interpolation)
            if i == 0:
                if no_channels:
                    imgs = np.zeros((img0.shape[0], Ly, Lx), imgi.dtype)
                else:
                    imgs = np.zeros((img0.shape[0], Ly, Lx, img0.shape[-1]), imgi.dtype)
            imgs[i] = imgi if imgi.ndim > 2 or no_channels else imgi[..., np.newaxis]
    else:
        imgs = resize_safe(img0, Ly, Lx, interpolation=interpolation)
    return imgs


def get_pad_yx(Ly, Lx, div=16, extra=1, min_size=None):
    if min_size is None or Ly >= min_size[-2]:
        Lpad = int(div * np.ceil(Ly / div) - Ly)
    else:
        Lpad = min_size[-2] - Ly
    ypad1 = extra * div // 2 + Lpad // 2
    ypad2 = extra * div // 2 + Lpad - Lpad // 2
    if min_size is None or Lx >= min_size[-1]:
        Lpad = int(div * np.ceil(Lx / div) - Lx)
    else:
        Lpad = min_size[-1] - Lx
    xpad1 = extra * div // 2 + Lpad // 2
    xpad2 = extra * div // 2 + Lpad - Lpad // 2

    return ypad1, ypad2, xpad1, xpad2


def pad_image_ND(img0, div=16, extra=1, min_size=None, zpad=False):
    """Pad image for test-time so that its dimensions are a multiple of 16 (2D or 3D).

    Args:
        img0 (ndarray): Image of size [nchan (x Lz) x Ly x Lx].
        div (int, optional): Divisor for padding. Defaults to 16.
        extra (int, optional): Extra padding. Defaults to 1.
        min_size (tuple, optional): Minimum size of the image. Defaults to None.

    Returns:
        A tuple containing (I, ysub, xsub) or (I, ysub, xsub, zsub), I is padded image, -sub are ranges of pixels in the padded image corresponding to img0.

    """
    Ly, Lx = img0.shape[-2:]
    ypad1, ypad2, xpad1, xpad2 = get_pad_yx(
        Ly, Lx, div=div, extra=extra, min_size=min_size
    )

    if img0.ndim > 3:
        if zpad:
            Lpad = int(div * np.ceil(img0.shape[-3] / div) - img0.shape[-3])
            zpad1 = extra * div // 2 + Lpad // 2
            zpad2 = extra * div // 2 + Lpad - Lpad // 2
        else:
            zpad1, zpad2 = 0, 0
        pads = np.array([[0, 0], [zpad1, zpad2], [ypad1, ypad2], [xpad1, xpad2]])
    else:
        pads = np.array([[0, 0], [ypad1, ypad2], [xpad1, xpad2]])

    I = np.pad(img0, pads, mode="constant")

    ysub = np.arange(ypad1, ypad1 + Ly)
    xsub = np.arange(xpad1, xpad1 + Lx)
    if zpad:
        zsub = np.arange(zpad1, zpad1 + img0.shape[-3])
        return I, ysub, xsub, zsub
    else:
        return I, ysub, xsub


def random_rotate_and_resize(
    X,
    Y=None,
    scale_range=1.0,
    xy=(224, 224),
    do_3D=False,
    zcrop=48,
    do_flip=True,
    rotate=True,
    rescale=None,
    unet=False,
    random_per_image=True,
    seed=None,
    invert=False,
):
    """Augmentation by random rotation and resizing.

    Args:
        X (list of ND-arrays, float): List of image arrays of size [nchan x Ly x Lx] or [Ly x Lx].
        Y (list of ND-arrays, float, optional): List of image labels of size [nlabels x Ly x Lx] or [Ly x Lx].
            The 1st channel of Y is always nearest-neighbor interpolated (assumed to be masks or 0-1 representation).
            If Y.shape[0]==3 and not unet, then the labels are assumed to be [cell probability, Y flow, X flow].
            If unet, second channel is dist_to_bound. Defaults to None.
        scale_range (float, optional): Range of resizing of images for augmentation.
            Images are resized by (1-scale_range/2) + scale_range * np.random.rand(). Defaults to 1.0.
        xy (tuple, int, optional): Size of transformed images to return. Defaults to (224,224).
        do_flip (bool, optional): Whether or not to flip images horizontally. Defaults to True.
        rotate (bool, optional): Whether or not to rotate images. Defaults to True.
        rescale (array, float, optional): How much to resize images by before performing augmentations. Defaults to None.
        unet (bool, optional): Whether or not to use unet. Defaults to False.
        random_per_image (bool, optional): Different random rotate and resize per image. Defaults to True.
        seed (int, optional): Random seed for reproducible results. If None, uses current random state. Defaults to None.

    Returns:
        A tuple containing (imgi, lbl, scale): imgi (ND-array, float): Transformed images in array [nimg x nchan x xy[0] x xy[1]];
        lbl (ND-array, float): Transformed labels in array [nimg x nchan x xy[0] x xy[1]];
        scale (array, float): Amount each image was resized by.
    """
    # Set random seed for reproducibility
    if seed is not None:
        np.random.seed(seed)

    scale_range = (
        max(0, min(2, float(scale_range))) if scale_range is not None else scale_range
    )
    nimg = len(X)
    if X[0].ndim > 2:
        nchan = X[0].shape[0]
    else:
        nchan = 1
    if do_3D and X[0].ndim > 3:
        shape = (zcrop, xy[0], xy[1])
    else:
        shape = (xy[0], xy[1])
    imgi = np.zeros((nimg, nchan, *shape), "float32")

    lbl = []
    if Y is not None:
        if Y[0].ndim > 2:
            nt = Y[0].shape[0]
        else:
            nt = 1
        lbl = np.zeros((nimg, nt, *shape), np.float32)

    scale = np.ones(nimg, np.float32)

    for n in range(nimg):

        if random_per_image or n == 0:
            Ly, Lx = X[n].shape[-2:]
            # generate random augmentation parameters
            flip = np.random.rand() > 0.5
            should_invert = invert and (np.random.rand() > 0.75)
            theta = np.random.rand() * np.pi * 2 if rotate else 0.0
            if scale_range is None:
                scale[n] = 2 ** (4 * np.random.rand() - 2)
            else:
                scale[n] = (1 - scale_range / 2) + scale_range * np.random.rand()
            if rescale is not None:
                scale[n] *= 1.0 / rescale[n]
            dxy = np.maximum(
                0, np.array([Lx * scale[n] - xy[1], Ly * scale[n] - xy[0]])
            )
            dxy = (
                np.random.rand(
                    2,
                )
                - 0.5
            ) * dxy

            # create affine transform
            cc = np.array([Lx / 2, Ly / 2])
            cc1 = cc - np.array([Lx - xy[1], Ly - xy[0]]) / 2 + dxy
            pts1 = np.float32([cc, cc + np.array([1, 0]), cc + np.array([0, 1])])
            pts2 = np.float32(
                [
                    cc1,
                    cc1 + scale[n] * np.array([np.cos(theta), np.sin(theta)]),
                    cc1
                    + scale[n]
                    * np.array([np.cos(np.pi / 2 + theta), np.sin(np.pi / 2 + theta)]),
                ]
            )
            M = cv2.getAffineTransform(pts1, pts2)

        img = X[n].copy()
        if should_invert:
            img = 1.0 - img
        if Y is not None:
            labels = Y[n].copy()
            if labels.ndim < 3:
                labels = labels[np.newaxis, :, :]

        if do_3D:
            Lz = X[n].shape[-3]
            flip_z = np.random.rand() > 0.5
            lz = int(np.round(zcrop / scale[n]))
            iz = np.random.randint(0, Lz - lz)
            img = img[:, iz : iz + lz, :, :]
            if Y is not None:
                labels = labels[:, iz : iz + lz, :, :]

        if do_flip:
            if flip:
                img = img[..., ::-1]
                if Y is not None:
                    labels = labels[..., ::-1]
                    if nt > 1 and not unet:
                        labels[-1] = -labels[-1]
            if do_3D and flip_z:
                img = img[:, ::-1]
                if Y is not None:
                    labels = labels[:, ::-1]
                    if nt > 1 and not unet:
                        labels[-3] = -labels[-3]

        for k in range(nchan):
            if do_3D:
                img0 = np.zeros((lz, xy[0], xy[1]), "float32")
                for z in range(lz):
                    I = cv2.warpAffine(
                        img[k, z], M, (xy[1], xy[0]), flags=cv2.INTER_LINEAR
                    )
                    img0[z] = I
                if scale[n] != 1.0:
                    for y in range(imgi.shape[-2]):
                        imgi[n, k, :, y] = cv2.resize(
                            img0[:, y], (xy[1], zcrop), interpolation=cv2.INTER_LINEAR
                        )
                else:
                    imgi[n, k] = img0
            else:
                I = cv2.warpAffine(img[k], M, (xy[1], xy[0]), flags=cv2.INTER_LINEAR)
                imgi[n, k] = I

        if Y is not None:
            for k in range(nt):
                if nt == 1:
                    flag = cv2.INTER_NEAREST
                else:
                    flag = cv2.INTER_NEAREST if k < nt - 2 else cv2.INTER_LINEAR
                if do_3D:
                    lbl0 = np.zeros((lz, xy[0], xy[1]), "float32")
                    for z in range(lz):
                        I = cv2.warpAffine(labels[k, z], M, (xy[1], xy[0]), flags=flag)
                        lbl0[z] = I
                    if scale[n] != 1.0:
                        for y in range(lbl.shape[-2]):
                            lbl[n, k, :, y] = cv2.resize(
                                lbl0[:, y], (xy[1], zcrop), interpolation=flag
                            )
                    else:
                        lbl[n, k] = lbl0
                else:
                    lbl[n, k] = cv2.warpAffine(labels[k], M, (xy[1], xy[0]), flags=flag)

            if nt > 1 and not unet:
                v1 = lbl[n, -1].copy()
                v2 = lbl[n, -2].copy()
                lbl[n, -2] = -v1 * np.sin(-theta) + v2 * np.cos(-theta)
                lbl[n, -1] = v1 * np.cos(-theta) + v2 * np.sin(-theta)

    return imgi, lbl, scale


def apply_rgb_input_channel_aug(
    image: np.ndarray,
    src_num_channels: int,
    single_channel_zero_prob: float = 0.0,
    rgb_grayscale_prob: float = 0.0,
) -> np.ndarray:
    """在几何缩放/旋转前对 HxWx3 做与「加载时通道策略」同分布的训练增强（需通过配置开启）。

    Args:
        image: HxWx3, 与 Dataset 中 ``normalize_img`` 之后一致，一般为 float32。
        src_num_channels: 转为 RGB 前的源通道数（1=单通道 repeat，2/3/…=多通道）；
            若未知（如旧缓存无元数据）可传 -1，此时用通道间差分启发式粗判单通道/彩色。
        single_channel_zero_prob: 对源为单通道 repeat 的 RGB，三通道独立置零的伯努利概率（0=关闭）。
        rgb_grayscale_prob: 对源≥2 通道的图像，以该概率用 RGB 三通道均值灰度化并重复到 3 通道（0=关闭）。

    Returns:
        同形状 array；灰度化分支为 float 数组。
    """
    if image.ndim != 3 or image.shape[2] != 3:
        return image
    if single_channel_zero_prob <= 0.0 and rgb_grayscale_prob <= 0.0:
        return image

    eff_src = int(src_num_channels)
    if eff_src < 0:
        max_ptp = float(np.max(np.ptp(image, axis=2)))
        eff_src = 1 if max_ptp < 1e-2 else 3

    out = image
    if eff_src == 1 and single_channel_zero_prob > 0.0:
        out = np.ascontiguousarray(out).copy()
        drop = np.random.random(3) < float(single_channel_zero_prob)
        out[:, :, drop] = 0.0
    elif eff_src >= 2 and rgb_grayscale_prob > 0.0:
        if float(np.random.random()) < float(rgb_grayscale_prob):
            rgb = out[:, :, :3].astype(np.float32, copy=False)
            g = rgb.mean(axis=2, keepdims=True)
            out = np.repeat(g, 3, axis=2)

    return out


def channel_shuffle_color_augment(
    image: np.ndarray,
    copy_zero_channels_prob: float = 0.1,
    brightness_std: float = 0.2,
    contrast_low: float = -2.0,
    contrast_high: float = 2.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """在几何增强之后、退化增强之前：通道重排，再以一定概率用非零通道填充全零通道，再逐通道亮度/对比度扰动。

    Args:
        image: H×W×C，float32，值域约 [0,1]。
        copy_zero_channels_prob: 触发「随机非零通道复制到全零通道」的概率。
        brightness_std: 每通道整体亮度偏移 ~ N(0, brightness_std)。
        contrast_low/high: 对比度缩放系数，逐通道 out = mean + u * (x - mean)，u ~ U(low, high)。
        seed: 随机种子；None 时使用全局 ``np.random``。

    Returns:
        同形状 float32，裁剪到 [0,1]。
    """
    out = np.ascontiguousarray(image, dtype=np.float32)
    if out.ndim != 3 or out.shape[2] != 3:
        return out

    rng = np.random.RandomState(seed) if seed is not None else None

    def _rand() -> float:
        return float(rng.rand()) if rng is not None else float(np.random.rand())

    def _permute(n: int) -> np.ndarray:
        return rng.permutation(n) if rng is not None else np.random.permutation(n)

    def _uniform(a: float, b: float) -> float:
        return float(rng.uniform(a, b)) if rng is not None else float(np.random.uniform(a, b))

    def _normal(mu: float, sigma: float) -> float:
        return float(rng.normal(mu, sigma)) if rng is not None else float(np.random.normal(mu, sigma))

    def _choice(arr: np.ndarray) -> int:
        return int(rng.choice(arr)) if rng is not None else int(np.random.choice(arr))

    perm = _permute(3)
    out = out[:, :, perm].copy()

    if _rand() < float(copy_zero_channels_prob):
        eps = 1e-6
        nonzero_idx = [i for i in range(3) if out[..., i].max() > eps]
        zero_idx = [i for i in range(3) if out[..., i].max() <= eps]
        if nonzero_idx and zero_idx:
            src = _choice(np.array(nonzero_idx, dtype=np.int64))
            for zi in zero_idx:
                out[:, :, zi] = out[:, :, src]

    for i in range(3):
        ch = out[:, :, i]
        mean = float(ch.mean())
        cf = _uniform(float(contrast_low), float(contrast_high))
        ch = mean + cf * (ch - mean)
        ch = ch + _normal(0.0, float(brightness_std))
        out[:, :, i] = ch

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _even_partition_1d(ids: np.ndarray, n_groups: int) -> List[np.ndarray]:
    """将长度为 k 的下标数组均分为 n_groups 段，各段大小至多差 1（前 remainder 段多 1 个）。"""
    k = len(ids)
    if n_groups <= 0:
        return []
    base = k // n_groups
    rem = k % n_groups
    out: List[np.ndarray] = []
    start = 0
    for g in range(n_groups):
        sz = base + (1 if g < rem else 0)
        out.append(ids[start : start + sz])
        start += sz
    return out


def build_pixel_degradation_batch_plan(
    batch_size: int,
    prob: float,
    poisson_noise: bool = True,
    gaussian_blur: bool = True,
    downsample: bool = True,
    aniso_blur: bool = True,
    rng: Optional[np.random.RandomState] = None,
) -> np.ndarray:
    """
    为整 batch 生成退化计划：约 ``prob`` 比例的样本做退化，这些样本在已开启的退化类型间尽量均匀分配。

    Returns:
        np.ndarray: shape ``(batch,)``，``int64``。-1 表示不退化；否则为 0–3（与 ``random_pixel_degradation`` 分支一致）。
    """
    if rng is None:
        rng = np.random.RandomState()
    available: List[int] = []
    if poisson_noise:
        available.append(0)
    if gaussian_blur:
        available.append(1)
    if downsample:
        available.append(2)
    if aniso_blur:
        available.append(3)
    plan = np.full(batch_size, -1, dtype=np.int64)
    if not available:
        return plan
    k = int(round(float(batch_size) * float(prob)))
    k = max(0, min(batch_size, k))
    if k == 0:
        return plan
    chosen = np.arange(batch_size, dtype=np.int64)
    rng.shuffle(chosen)
    chosen = chosen[:k]
    rng.shuffle(chosen)
    n_t = len(available)
    parts = _even_partition_1d(chosen, n_t)
    for gi, part in enumerate(parts):
        typ = available[gi]
        if len(part):
            plan[part] = typ
    return plan


def random_pixel_degradation(
    image: np.ndarray,
    prob: float = 0.5,
    poisson_noise: bool = True,
    poisson_lam_range: tuple = (0.5, 5.0), # 根据论文测试参数，lambda通常较小以产生大噪声
    gaussian_blur: bool = True,
    gaussian_sigma_range: tuple = (2.0, 8.0),
    downsample: bool = True,
    downsample_factor_range: tuple = (2.0, 10.0),
    aniso_blur: bool = True,
    aniso_factor_range: tuple = (2.0, 12.0),
    seed: int = None,
    batch_plan: Optional[int] = None,
    rng: Optional[np.random.RandomState] = None,
) -> np.ndarray:
    if rng is None:
        if seed is not None:
            rng = np.random.RandomState(seed)
        else:
            rng = np.random.RandomState()

    available = []
    if poisson_noise:
        available.append(0)
    if gaussian_blur:
        available.append(1)
    if downsample:
        available.append(2)
    if aniso_blur:
        available.append(3)
    if not available:
        return image

    if batch_plan is not None:
        if batch_plan < 0:
            return image
        if batch_plan not in available:
            return image
        choice = batch_plan
    else:
        if rng.rand() > prob:
            return image
        choice = rng.choice(available)
    h, w = image.shape[:2]
    out = image.copy()

    # 0 - 泊松噪声 (Shot Noise)
    if choice == 0:
        lam = rng.uniform(*poisson_lam_range)
        noisy = rng.poisson(np.clip(out, 0, None) * lam) / lam
        out = noisy.astype(np.float32)

    # 1 - 高斯模糊 + 微弱泊松噪声
    elif choice == 1:
        sigma = rng.uniform(*gaussian_sigma_range)
        for c in range(out.shape[2]):
            out[:, :, c] = gaussian_filter(out[:, :, c], sigma=sigma)
        out = rng.poisson(np.clip(out, 0, None) * 120.0) / 120.0
        out = out.astype(np.float32)

    # 2 - 各向同性下采样 
    elif choice == 2:
        factor = rng.uniform(*downsample_factor_range)
        sigma = factor / 2.0  
        
        for c in range(out.shape[2]):
            out[:, :, c] = gaussian_filter(out[:, :, c], sigma=sigma)
            
        small_h, small_w = max(1, int(h / factor)), max(1, int(w / factor))
        small = cv2.resize(out, (small_w, small_h), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 3 - 各向异性下采样
    elif choice == 3:
        factor = rng.uniform(*aniso_factor_range)
        sigma = factor / 2.0
        axis = rng.randint(0, 2)  # 0=垂直(y轴), 1=水平(x轴)
        
        for c in range(out.shape[2]):
            out[:, :, c] = gaussian_filter1d(out[:, :, c], sigma=sigma, axis=axis)
            
        if axis == 0:
            small_h, small_w = max(1, int(h / factor)), w
        else:
            small_h, small_w = h, max(1, int(w / factor))
            
        small = cv2.resize(out, (small_w, small_h), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 1% - 99% 重新归一化
    p1 = np.percentile(out, 1)
    p99 = np.percentile(out, 99)
    if p99 > p1:
        out = (out - p1) / (p99 - p1)
    out = np.clip(out, 0, 1).astype(np.float32)

    return out
