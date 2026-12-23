"""Post-classification cleanup utilities for categorical raster maps."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
from rasterio.features import sieve as rasterio_sieve
from scipy.ndimage import convolve1d

from rsflow.io import RasterData, read_raster, write_cog, write_raster

RasterInput: TypeAlias = str | Path | RasterData

_SIEVE_SUPPORTED_DTYPES = (np.uint8, np.int16, np.uint16, np.int32)


def _int_fits_dtype(value: int, dtype: np.dtype[Any]) -> bool:
    """Return True if integer ``value`` fits within integer ``dtype`` bounds."""
    info = np.iinfo(dtype)
    return int(info.min) <= value <= int(info.max)


def _check_overwrite(out_path: str | Path | None, overwrite: bool) -> None:
    """Raise FileExistsError upfront if ``out_path`` exists and ``overwrite=False``."""
    if out_path is not None and not overwrite and Path(out_path).exists():
        msg = f"Output file already exists and overwrite=False: {out_path}"
        raise FileExistsError(msg)


def _load_categorical_band(
    raster: RasterInput,
    band: int,
    nodata: int | None,
) -> tuple[RasterData, np.ndarray, np.ndarray, int | None, str | None]:
    """Load and validate a single 1-based integer categorical band."""
    if isinstance(band, bool) or not isinstance(band, int) or band < 1:
        msg = f"band must be a 1-based positive integer, got {band!r}."
        raise ValueError(msg)

    if nodata is not None and (isinstance(nodata, bool) or not isinstance(nodata, int)):
        msg = f"nodata must be an integer or None, got {nodata!r}."
        raise ValueError(msg)

    if isinstance(raster, RasterData):
        if band > raster.count:
            msg = (
                f"Band index {band} is out of bounds for raster with "
                f"{raster.count} bands."
            )
            raise ValueError(msg)
        src = raster
        band_idx0 = band - 1
        band_desc = (
            src.descriptions[band_idx0] if band_idx0 < len(src.descriptions) else None
        )
    elif isinstance(raster, (str, Path)):
        try:
            src = read_raster(raster, bands=band)
        except IndexError as exc:
            msg = f"Band index {band} is out of bounds for raster {raster!r}."
            raise ValueError(msg) from exc
        band_idx0 = 0
        band_desc = src.descriptions[0] if src.descriptions else None
    else:
        msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
        raise TypeError(msg)

    band_slice = src.data[band_idx0]
    if isinstance(band_slice, np.ma.MaskedArray):
        raw = np.array(band_slice.data, copy=True)
        invalid = np.array(np.ma.getmaskarray(band_slice), dtype=bool, copy=True)
    else:
        raw = np.array(band_slice, copy=True)
        invalid = np.zeros(raw.shape, dtype=bool)

    if not np.issubdtype(raw.dtype, np.integer):
        msg = (
            f"Categorical post-processing requires an integer raster dtype, "
            f"got {raw.dtype}. Pass an integer classification map."
        )
        raise ValueError(msg)

    effective_nodata: int | None
    if nodata is not None:
        effective_nodata = int(nodata)
    elif src.nodata is not None:
        if isinstance(src.nodata, (int, np.integer)) and not isinstance(
            src.nodata, bool
        ):
            effective_nodata = int(src.nodata)
        elif (
            isinstance(src.nodata, (float, np.floating))
            and math.isfinite(float(src.nodata))
            and float(src.nodata).is_integer()
        ):
            effective_nodata = int(src.nodata)
        else:
            msg = (
                f"Raster nodata value {src.nodata!r} is not an integer. "
                "Specify an explicit integer nodata value."
            )
            raise ValueError(msg)
    else:
        effective_nodata = None

    if effective_nodata is not None:
        invalid |= raw == effective_nodata

    return src, raw, ~invalid, effective_nodata, band_desc


def _build_single_band_result(
    src: RasterData,
    out_2d: np.ndarray,
    effective_nodata: int | None,
    band_desc: str | None,
    out_path: str | Path | None,
    *,
    cog: bool,
    overwrite: bool,
) -> RasterData:
    """Wrap a 2D categorical result in a 3D RasterData and optionally write to disk."""
    out_data = out_2d[np.newaxis, :, :]
    out_profile: dict[str, Any] = dict(src.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        dtype=str(out_data.dtype),
        count=1,
        height=src.height,
        width=src.width,
        crs=src.crs,
        transform=src.transform,
        nodata=effective_nodata,
    )
    descriptions: tuple[str | None, ...] = (band_desc,)

    result = RasterData(
        data=out_data,
        profile=out_profile,
        crs=src.crs,
        transform=src.transform,
        nodata=effective_nodata,
        descriptions=descriptions,
    )

    if out_path is not None:
        write_desc = descriptions if band_desc is not None else None
        if cog:
            write_cog(
                out_path,
                result.data,
                result.profile,
                nodata=result.nodata,
                descriptions=write_desc,
                overwrite=overwrite,
            )
        else:
            write_raster(
                out_path,
                result.data,
                result.profile,
                nodata=result.nodata,
                descriptions=write_desc,
                overwrite=overwrite,
            )

    return result


def sieve_classes(
    raster: RasterInput,
    size: int = 10,
    *,
    connectivity: Literal[4, 8] = 4,
    band: int = 1,
    nodata: int | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Remove small isolated class patches from a categorical raster map.

    Wraps GDAL's C-speed :func:`rasterio.features.sieve` to merge connected
    polygons smaller than ``size`` pixels into their largest neighboring class
    while leaving NoData pixels untouched.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input integer classification raster. Never mutated.
    size : int, optional
        Minimum connected patch size in pixels to preserve (must be ``>= 2``),
        by default ``10``.
    connectivity : {4, 8}, optional
        Pixel connectivity used to define connected regions (4-way orthogonal
        or 8-way including diagonals), by default ``4``.
    band : int, optional
        1-based band index to process, by default ``1``.
    nodata : int | None, optional
        Integer NoData value. Defaults to ``raster.nodata`` when available.
    out_path : str | Path | None, optional
        If provided, saves the cleaned raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`rsflow.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Cleaned single-band integer classification raster of shape
        ``(1, height, width)``.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        msg = f"size must be an integer >= 2, got {size!r}."
        raise ValueError(msg)
    if isinstance(connectivity, bool) or connectivity not in (4, 8):
        msg = f"connectivity must be 4 or 8, got {connectivity!r}."
        raise ValueError(msg)
    _check_overwrite(out_path, overwrite)

    src, arr, valid_mask, effective_nodata, band_desc = _load_categorical_band(
        raster, band, nodata
    )

    # Ensure dtype is supported by rasterio.features.sieve and fits effective_nodata.
    needs_int32 = arr.dtype not in _SIEVE_SUPPORTED_DTYPES or (
        effective_nodata is not None
        and not _int_fits_dtype(effective_nodata, arr.dtype)
    )
    if needs_int32:
        i32 = np.iinfo(np.int32)
        if arr.size > 0 and (
            int(arr.min()) < int(i32.min) or int(arr.max()) > int(i32.max)
        ):
            msg = (
                f"Raster values [{int(arr.min())}, {int(arr.max())}] exceed int32 "
                "range supported by rasterio.features.sieve."
            )
            raise ValueError(msg)
        if effective_nodata is not None and not (
            int(i32.min) <= effective_nodata <= int(i32.max)
        ):
            msg = (
                f"nodata value {effective_nodata} exceeds int32 range supported "
                "by rasterio.features.sieve."
            )
            raise ValueError(msg)
        work_arr = np.ascontiguousarray(arr.astype(np.int32))
    else:
        work_arr = np.ascontiguousarray(arr)

    if not np.any(valid_mask):
        out_2d = work_arr.copy()
        if effective_nodata is not None:
            out_2d[:] = effective_nodata
    else:
        sieve_mask: np.ndarray | None = None if bool(np.all(valid_mask)) else valid_mask
        out_2d = np.asarray(
            rasterio_sieve(
                work_arr,
                size=size,
                connectivity=connectivity,
                mask=sieve_mask,
            )
        )
        if effective_nodata is not None:
            out_2d[~valid_mask] = effective_nodata

    return _build_single_band_result(
        src,
        out_2d,
        effective_nodata,
        band_desc,
        out_path,
        cog=cog,
        overwrite=overwrite,
    )


def majority_filter(
    raster: RasterInput,
    size: int = 3,
    *,
    band: int = 1,
    nodata: int | None = None,
    preserve_nodata: bool = True,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Apply a vectorized modal (majority) filter to a categorical raster map.

    Computes class frequencies in a square ``size x size`` moving window using
    separable C-speed 1D convolutions (:func:`scipy.ndimage.convolve1d`) with
    deterministic tie-breaking that preserves the center pixel's original class
    whenever it ties for the modal count.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input integer classification raster. Never mutated.
    size : int, optional
        Odd window size in pixels (``>= 3``, e.g., ``3``, ``5``, ``7``),
        by default ``3``.
    band : int, optional
        1-based band index to process, by default ``1``.
    nodata : int | None, optional
        Integer NoData value. Defaults to ``raster.nodata`` when available.
    preserve_nodata : bool, optional
        If ``True``, NoData pixels always remain NoData. If ``False``, NoData
        pixels with at least one valid neighbor are filled with the local
        majority class, by default ``True``.
    out_path : str | Path | None, optional
        If provided, saves the filtered raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`rsflow.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Majority-filtered single-band integer raster of shape
        ``(1, height, width)``.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 3 or size % 2 == 0:
        msg = f"size must be an odd integer >= 3 (e.g. 3, 5, 7), got {size!r}."
        raise ValueError(msg)
    _check_overwrite(out_path, overwrite)

    src, arr, valid_mask, effective_nodata, band_desc = _load_categorical_band(
        raster, band, nodata
    )

    if effective_nodata is not None and not _int_fits_dtype(
        effective_nodata, arr.dtype
    ):
        i32 = np.iinfo(np.int32)
        if not (int(i32.min) <= effective_nodata <= int(i32.max)):
            msg = f"nodata value {effective_nodata} does not fit in int32."
            raise ValueError(msg)
        work_arr = arr.astype(np.int32, copy=True)
    else:
        work_arr = arr.copy()

    unique_classes = np.unique(work_arr[valid_mask])
    if unique_classes.size == 0:
        out_2d = work_arr.copy()
        if effective_nodata is not None:
            out_2d[:] = effective_nodata
    else:
        kernel = np.ones(size, dtype=np.int32)
        best_count = np.zeros(work_arr.shape, dtype=np.int32)
        best_class = work_arr.copy()
        orig_count = np.zeros(work_arr.shape, dtype=np.int32)

        for cls in unique_classes:
            ind = ((work_arr == cls) & valid_mask).astype(np.int32)
            cnt = convolve1d(
                convolve1d(ind, kernel, axis=0, mode="constant", cval=0),
                kernel,
                axis=1,
                mode="constant",
                cval=0,
            )
            is_orig = (work_arr == cls) & valid_mask
            orig_count[is_orig] = cnt[is_orig]

            better = cnt > best_count
            best_count[better] = cnt[better]
            best_class[better] = cls

        out_2d = best_class
        tied_with_orig = valid_mask & (orig_count == best_count)
        out_2d[tied_with_orig] = work_arr[tied_with_orig]

        if effective_nodata is not None:
            if preserve_nodata:
                out_2d[~valid_mask] = effective_nodata
            else:
                out_2d[(~valid_mask) & (best_count == 0)] = effective_nodata

    return _build_single_band_result(
        src,
        out_2d,
        effective_nodata,
        band_desc,
        out_path,
        cog=cog,
        overwrite=overwrite,
    )
