"""Core raster I/O utilities including GeoTIFF and Cloud-Optimized GeoTIFF support."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.shutil
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.transform import array_bounds
from rasterio.windows import Window


@dataclass
class RasterData:
    """In-memory representation of a georeferenced multi-band raster.

    Parameters
    ----------
    data : np.ndarray
        Raster pixel values with shape ``(count, height, width)`` when read
        through :func:`read_raster`. Supports both ``np.ndarray`` and
        ``np.ma.MaskedArray``.
    profile : dict[str, Any]
        Rasterio-compatible dataset metadata profile.
    crs : rasterio.crs.CRS | None
        Coordinate reference system of the raster, if defined.
    transform : rasterio.Affine
        Affine geotransform mapping pixel coordinates to spatial coordinates.
    nodata : int | float | None, optional
        NoData sentinel value, by default ``None``.
    descriptions : tuple[str | None, ...], optional
        Per-band descriptions, by default ``()``.
    """

    data: np.ndarray
    profile: dict[str, Any]
    crs: CRS | None
    transform: Affine
    nodata: int | float | None = None
    descriptions: tuple[str | None, ...] = ()

    def __post_init__(self) -> None:
        if self.data.ndim not in (2, 3):
            msg = (
                "RasterData.data must be a 2D (height, width) or "
                f"3D (count, height, width) array, got {self.data.ndim}D."
            )
            raise ValueError(msg)

    @property
    def count(self) -> int:
        """Number of bands in the raster."""
        return int(self.data.shape[0]) if self.data.ndim == 3 else 1

    @property
    def height(self) -> int:
        """Number of rows (pixels along the y-axis)."""
        return int(self.data.shape[-2])

    @property
    def width(self) -> int:
        """Number of columns (pixels along the x-axis)."""
        return int(self.data.shape[-1])

    @property
    def shape(self) -> tuple[int, int, int]:
        """Raster dimensions as ``(count, height, width)``."""
        return (self.count, self.height, self.width)

    @property
    def res(self) -> tuple[float, float]:
        """Spatial pixel resolution ``(x_res, y_res)`` derived from ``transform``."""
        a, b, _, d, e, _ = self.transform[:6]
        if b == 0 and d == 0:
            return (abs(float(a)), abs(float(e)))
        return (float(math.hypot(a, d)), float(math.hypot(b, e)))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Spatial bounding box ``(left, bottom, right, top)``."""
        left, bottom, right, top = array_bounds(self.height, self.width, self.transform)
        return (float(left), float(bottom), float(right), float(top))


def _is_remote_or_vsi_path(path_str: str) -> bool:
    """Return True if path looks like a remote URI or GDAL VSI path."""
    return "://" in path_str or path_str.startswith("/vsi")


def _normalize_band_indices(
    bands: int | Sequence[int] | None,
    band_count: int,
) -> list[int] | None:
    """Validate and normalize 1-based band selection into a list or ``None``."""
    if bands is None:
        return None
    if isinstance(bands, bool):
        msg = "bands must be an int or sequence of ints, not bool."
        raise TypeError(msg)
    if isinstance(bands, int):
        indices = [bands]
    else:
        indices = list(bands)
        if not indices:
            msg = "bands sequence must not be empty."
            raise ValueError(msg)
        if any(isinstance(b, bool) or not isinstance(b, int) for b in indices):
            msg = "All band indices must be integers."
            raise TypeError(msg)

    for idx in indices:
        if idx < 1 or idx > band_count:
            msg = (
                f"Band index {idx} is out of bounds for raster with {band_count} bands."
            )
            raise ValueError(msg)
    return indices


def _prepare_write_array(
    data: np.ndarray,
    nodata: int | float | None,
) -> np.ndarray:
    """Convert a 2D or 3D array (including MaskedArray) to 3D ``(count, H, W)``."""
    if isinstance(data, np.ma.MaskedArray):
        arr: np.ndarray = (
            np.asarray(data.filled(nodata))
            if nodata is not None
            else np.asarray(data.filled())
        )
    else:
        arr = np.asarray(data)

    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    elif arr.ndim != 3:
        msg = (
            "data must be a 2D (height, width) or "
            f"3D (count, height, width) array, got {arr.ndim}D."
        )
        raise ValueError(msg)
    return arr


def read_raster(
    path: str | Path,
    *,
    bands: int | Sequence[int] | None = None,
    masked: bool = False,
    window: Window | None = None,
) -> RasterData:
    """Read a raster file into a :class:`RasterData` container.

    Parameters
    ----------
    path : str | Path
        Local file path or GDAL-readable URI.
    bands : int | Sequence[int] | None, optional
        1-based band index or sequence of band indices to read. If ``None``,
        all bands are read.
    masked : bool, optional
        If ``True``, return a ``numpy.ma.MaskedArray`` masked by the dataset
        NoData value or internal mask.
    window : rasterio.windows.Window | None, optional
        Spatial subset window to read. When provided, ``transform``,
        ``height``, and ``width`` are updated accordingly.

    Returns
    -------
    RasterData
        Loaded raster data (always 3D ``(count, height, width)``) and metadata.
    """
    path_str = os.fspath(path)
    if not _is_remote_or_vsi_path(path_str) and not Path(path_str).exists():
        msg = f"Raster file not found: {path_str}"
        raise FileNotFoundError(msg)

    with rasterio.open(path_str) as src:
        band_indices = _normalize_band_indices(bands, src.count)
        if band_indices is None:
            data = src.read(masked=masked, window=window)
            descriptions = tuple(src.descriptions)
        else:
            data = src.read(band_indices, masked=masked, window=window)
            descriptions = tuple(src.descriptions[idx - 1] for idx in band_indices)

        if data.ndim == 2:
            data = data[np.newaxis, :, :]

        transform = (
            src.window_transform(window) if window is not None else src.transform
        )
        profile = dict(src.profile)
        profile.update(
            count=int(data.shape[0]),
            height=int(data.shape[1]),
            width=int(data.shape[2]),
            dtype=str(data.dtype),
            transform=transform,
        )

        return RasterData(
            data=data,
            profile=profile,
            crs=src.crs,
            transform=transform,
            nodata=src.nodata,
            descriptions=descriptions,
        )


def write_raster(
    path: str | Path,
    data: np.ndarray,
    profile: Mapping[str, Any],
    *,
    nodata: int | float | None = None,
    descriptions: Sequence[str | None] | None = None,
    compress: str | None = "DEFLATE",
    overwrite: bool = True,
    cog: bool = False,
) -> Path:
    """Write a 2D or 3D array to a GeoTIFF (or Cloud-Optimized GeoTIFF).

    Parameters
    ----------
    path : str | Path
        Destination file path. Parent directories are created automatically.
    data : np.ndarray
        Array with shape ``(height, width)`` or ``(count, height, width)``.
    profile : Mapping[str, Any]
        Base rasterio profile dictionary. The caller's mapping is never mutated.
    nodata : int | float | None, optional
        NoData value to record in the output metadata.
    descriptions : Sequence[str | None] | None, optional
        Optional per-band descriptions matching the number of bands.
    compress : str | None, optional
        Compression codec (e.g. ``"DEFLATE"``, ``"LZW"``), by default ``"DEFLATE"``.
    overwrite : bool, optional
        Whether to overwrite an existing file. If ``False`` and ``path`` exists,
        raises :class:`FileExistsError`.
    cog : bool, optional
        If ``True``, delegates writing to :func:`write_cog`.

    Returns
    -------
    Path
        Path to the written raster file.
    """
    if cog:
        return write_cog(
            path,
            data,
            profile,
            nodata=nodata,
            descriptions=descriptions,
            compress=compress,
            overwrite=overwrite,
        )

    out_path = Path(path)
    if not overwrite and out_path.exists():
        msg = f"Destination file already exists and overwrite=False: {out_path}"
        raise FileExistsError(msg)

    effective_nodata = nodata if nodata is not None else profile.get("nodata")
    arr = _prepare_write_array(data, effective_nodata)

    if descriptions is not None and len(descriptions) != arr.shape[0]:
        msg = (
            f"Number of descriptions ({len(descriptions)}) must match "
            f"band count ({arr.shape[0]})."
        )
        raise ValueError(msg)

    out_profile: dict[str, Any] = dict(profile)
    out_profile.update(
        driver="GTiff",
        count=int(arr.shape[0]),
        height=int(arr.shape[1]),
        width=int(arr.shape[2]),
        dtype=str(arr.dtype),
    )
    if compress is not None:
        out_profile["compress"] = compress
    else:
        out_profile.pop("compress", None)

    if nodata is not None:
        out_profile["nodata"] = nodata

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **out_profile) as dst:
        dst.write(arr)
        if descriptions is not None:
            for idx, desc in enumerate(descriptions, start=1):
                if desc is not None:
                    dst.set_band_description(idx, desc)

    return out_path


def write_cog(
    path: str | Path,
    data: np.ndarray,
    profile: Mapping[str, Any],
    *,
    nodata: int | float | None = None,
    descriptions: Sequence[str | None] | None = None,
    compress: str | None = "DEFLATE",
    blocksize: int = 512,
    overview_resampling: str = "nearest",
    overwrite: bool = True,
) -> Path:
    """Write a 2D or 3D array to a Cloud-Optimized GeoTIFF (COG).

    Writes an intermediate GeoTIFF inside a temporary directory and converts it
    to COG via GDAL's ``COG`` driver using ``rasterio.shutil.copy``.

    Parameters
    ----------
    path : str | Path
        Destination COG path. Parent directories are created automatically.
    data : np.ndarray
        Array with shape ``(height, width)`` or ``(count, height, width)``.
    profile : Mapping[str, Any]
        Base rasterio profile dictionary. The caller's mapping is never mutated.
    nodata : int | float | None, optional
        NoData value to store in the output dataset.
    descriptions : Sequence[str | None] | None, optional
        Optional per-band descriptions matching the number of bands.
    compress : str | None, optional
        COG compression codec, by default ``"DEFLATE"``.
    blocksize : int, optional
        Internal tile size in pixels, by default ``512``.
    overview_resampling : str, optional
        Resampling algorithm for internal overviews, by default ``"nearest"``.
    overwrite : bool, optional
        Whether to overwrite an existing file. If ``False`` and ``path`` exists,
        raises :class:`FileExistsError`.

    Returns
    -------
    Path
        Path to the written COG file.
    """
    out_path = Path(path)
    if not overwrite and out_path.exists():
        msg = f"Destination file already exists and overwrite=False: {out_path}"
        raise FileExistsError(msg)

    if blocksize <= 0:
        msg = f"blocksize must be a positive integer, got {blocksize}."
        raise ValueError(msg)

    effective_nodata = nodata if nodata is not None else profile.get("nodata")
    arr = _prepare_write_array(data, effective_nodata)

    if descriptions is not None and len(descriptions) != arr.shape[0]:
        msg = (
            f"Number of descriptions ({len(descriptions)}) must match "
            f"band count ({arr.shape[0]})."
        )
        raise ValueError(msg)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    cog_options: dict[str, Any] = {
        "BLOCKSIZE": blocksize,
        "OVERVIEW_RESAMPLING": overview_resampling.upper(),
        "BIGTIFF": "IF_SAFER",
    }
    if compress is not None:
        cog_options["COMPRESS"] = compress

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_tif = Path(tmpdir) / "intermediate.tif"
        write_raster(
            tmp_tif,
            arr,
            profile,
            nodata=nodata,
            descriptions=descriptions,
            compress=None,
            overwrite=True,
            cog=False,
        )
        rasterio.shutil.copy(tmp_tif, out_path, driver="COG", **cog_options)

    return out_path


def is_cog(path: str | Path) -> bool:
    """Check whether a raster file is a valid Cloud-Optimized GeoTIFF (COG).

    Parameters
    ----------
    path : str | Path
        Path or URI to the raster file.

    Returns
    -------
    bool
        ``True`` if the file is a valid GeoTIFF with ``IMAGE_STRUCTURE`` tag
        ``LAYOUT=COG``, otherwise ``False``.
    """
    path_str = os.fspath(path)
    if not _is_remote_or_vsi_path(path_str) and not Path(path_str).exists():
        msg = f"Raster file not found: {path_str}"
        raise FileNotFoundError(msg)

    with rasterio.open(path_str) as src:
        if src.driver != "GTiff":
            return False
        structure_tags = src.tags(ns="IMAGE_STRUCTURE")
        return bool(structure_tags.get("LAYOUT") == "COG")
