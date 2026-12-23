"""Spatial ROI clipping and seamless multi-tile raster mosaicking utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.mask
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.warp import calculate_default_transform, reproject
from rasterio.windows import Window, from_bounds
from shapely.geometry.base import BaseGeometry

from rsflow.io import RasterData, read_raster, write_cog, write_raster
from rsflow.preprocess.align import _resolve_resampling
from rsflow.preprocess.change import hist_match

RasterInput: TypeAlias = str | Path | RasterData
GeometryInput: TypeAlias = (
    str | Path | gpd.GeoDataFrame | BaseGeometry | Sequence[BaseGeometry]
)
MosaicMethod = Literal["first", "last", "min", "max", "mean"]

_VALID_MOSAIC_METHODS = frozenset({"first", "last", "min", "max", "mean"})


def _load_raster(raster: RasterInput) -> RasterData:
    """Load a raster path or return an existing :class:`RasterData` instance."""
    if isinstance(raster, RasterData):
        return raster
    if isinstance(raster, (str, Path)):
        return read_raster(raster)
    msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
    raise TypeError(msg)


def _load_geometries(
    geometry: GeometryInput,
    raster_crs: CRS | None,
) -> list[BaseGeometry]:
    """Load and normalize AOI geometries into the target raster CRS."""
    if isinstance(geometry, (str, Path)):
        gdf = gpd.read_file(geometry)
        return _load_geometries(gdf, raster_crs)

    if isinstance(geometry, gpd.GeoDataFrame):
        valid = geometry.geometry.notna() & ~geometry.geometry.is_empty
        if not bool(valid.any()):
            msg = "Input GeoDataFrame contains no valid non-empty geometries."
            raise ValueError(msg)
        cleaned = geometry.loc[valid].copy()
        if cleaned.crs is not None:
            if raster_crs is None:
                msg = (
                    "Cannot reproject geometry with CRS "
                    f"{cleaned.crs.to_string()!r} because raster.crs is None."
                )
                raise ValueError(msg)
            if cleaned.crs != raster_crs:
                cleaned = cleaned.to_crs(raster_crs)
        return list(cleaned.geometry)

    if isinstance(geometry, BaseGeometry):
        if geometry.is_empty:
            msg = "Input geometry is empty."
            raise ValueError(msg)
        return [geometry]

    if isinstance(geometry, Sequence):
        geoms: list[BaseGeometry] = []
        for item in geometry:
            if not isinstance(item, BaseGeometry):
                msg = (
                    "All elements in geometry sequence must be shapely BaseGeometry, "
                    f"got {type(item).__name__}."
                )
                raise TypeError(msg)
            if not item.is_empty:
                geoms.append(item)
        if not geoms:
            msg = "Input geometry sequence contains no valid non-empty geometries."
            raise ValueError(msg)
        return geoms

    msg = (
        "geometry must be a file path, GeoDataFrame, shapely geometry, or "
        f"sequence of geometries, got {type(geometry).__name__}."
    )
    raise TypeError(msg)


def _resolve_clip_dtype_and_nodata(
    src_dtype: np.dtype[Any],
    src_nodata: int | float | None,
    nodata: int | float | None,
) -> tuple[np.dtype[Any], int | float, bool]:
    """Determine output dtype, effective nodata, and float32 promotion flag."""
    raw_nd = nodata if nodata is not None else src_nodata
    if raw_nd is None:
        if np.issubdtype(src_dtype, np.floating):
            return src_dtype, float("nan"), False
        return np.dtype(np.float32), float("nan"), True

    if np.issubdtype(src_dtype, np.integer):
        if isinstance(raw_nd, (float, np.floating)):
            return np.dtype(np.float32), float(raw_nd), True
        info = np.iinfo(src_dtype)
        if raw_nd < info.min or raw_nd > info.max:
            return np.dtype(np.float32), float(raw_nd), True
        return src_dtype, int(raw_nd), False

    return src_dtype, float(raw_nd), False


def _clip_dataset(
    src: Any,
    geometry: GeometryInput,
    *,
    crop: bool,
    all_touched: bool,
    invert: bool,
    nodata: int | float | None,
) -> RasterData:
    """Apply ``rasterio.mask.mask`` on an open dataset and return ``RasterData``."""
    shapes = _load_geometries(geometry, src.crs)
    src_dtype = np.dtype(src.dtypes[0])
    out_dtype, effective_nodata, promote_f32 = _resolve_clip_dtype_and_nodata(
        src_dtype,
        src.nodata,
        nodata,
    )
    effective_crop = False if invert else crop

    try:
        masked_arr, out_transform = rasterio.mask.mask(
            src,
            shapes,
            crop=effective_crop,
            all_touched=all_touched,
            invert=invert,
            filled=False,
        )
    except ValueError as exc:
        if "overlap" in str(exc).lower():
            msg = "Input geometry does not overlap the raster extent."
            raise ValueError(msg) from exc
        raise

    mask_3d = np.array(np.ma.getmaskarray(masked_arr), dtype=bool, copy=True)
    raw_data = np.asarray(masked_arr.data)

    # Also propagate pre-existing source nodata/NaN pixels uniformly
    if np.issubdtype(raw_data.dtype, np.floating):
        mask_3d |= ~np.isfinite(raw_data)
    if src.nodata is not None and not (
        isinstance(src.nodata, (float, np.floating)) and math.isnan(float(src.nodata))
    ):
        mask_3d |= raw_data == src.nodata

    out_data = raw_data.astype(out_dtype, copy=True) if promote_f32 else raw_data.copy()
    out_data[mask_3d] = out_dtype.type(effective_nodata)

    out_profile: dict[str, Any] = dict(src.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        count=int(out_data.shape[0]),
        height=int(out_data.shape[1]),
        width=int(out_data.shape[2]),
        dtype=str(out_data.dtype),
        transform=out_transform,
        crs=src.crs,
        nodata=effective_nodata,
    )

    return RasterData(
        data=out_data,
        profile=out_profile,
        crs=src.crs,
        transform=out_transform,
        nodata=effective_nodata,
        descriptions=tuple(src.descriptions),
    )


def _save_raster_output(
    raster: RasterData,
    out_path: str | Path,
    *,
    cog: bool,
    overwrite: bool,
) -> Path:
    """Write ``raster`` to ``out_path`` as a GeoTIFF or COG."""
    descs = (
        raster.descriptions if any(d is not None for d in raster.descriptions) else None
    )
    if cog:
        return write_cog(
            out_path,
            raster.data,
            raster.profile,
            nodata=raster.nodata,
            descriptions=descs,
            overwrite=overwrite,
        )
    return write_raster(
        out_path,
        raster.data,
        raster.profile,
        nodata=raster.nodata,
        descriptions=descs,
        overwrite=overwrite,
    )


def clip_raster(
    raster: RasterInput,
    geometry: GeometryInput,
    *,
    crop: bool = True,
    all_touched: bool = False,
    invert: bool = False,
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Clip or mask a raster to one or more AOI polygon geometries.

    Automatically reprojects vector inputs when their CRS differs from the
    raster CRS. When ``nodata`` and ``raster.nodata`` are both ``None`` on an
    integer raster, the output is safely promoted to ``float32`` with ``np.nan``
    NoData so valid zero pixels are never silently overwritten.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input raster to clip. Opened directly via ``rasterio.open`` when given
        a path; never mutated when given a :class:`RasterData`.
    geometry : str | Path | GeoDataFrame | BaseGeometry | Sequence[BaseGeometry]
        Clipping polygon(s) as a vector file path, GeoDataFrame, or shapely
        geometry/sequence.
    crop : bool, optional
        If ``True``, shrinks the output raster extent to the geometry bounding
        box, by default ``True``. Automatically disabled when ``invert=True``.
    all_touched : bool, optional
        If ``True``, includes all pixels touched by geometry boundaries, by
        default ``False``.
    invert : bool, optional
        If ``True``, masks pixels *inside* the geometry instead of outside, by
        default ``False``.
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``raster.nodata`` or ``np.nan``.
    out_path : str | Path | None, optional
        If provided, writes the clipped raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`rsflow.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Clipped 3D raster with updated ``height``, ``width``, ``transform``,
        and preserved ``descriptions``.
    """
    if out_path is not None and not overwrite and Path(out_path).exists():
        msg = f"Destination file already exists and overwrite=False: {out_path}"
        raise FileExistsError(msg)

    if isinstance(raster, (str, Path)):
        with rasterio.open(raster) as src:
            result = _clip_dataset(
                src,
                geometry,
                crop=crop,
                all_touched=all_touched,
                invert=invert,
                nodata=nodata,
            )
    elif isinstance(raster, RasterData):
        if isinstance(raster.data, np.ma.MaskedArray):
            fill_val = (
                raster.nodata if raster.nodata is not None else raster.data.fill_value
            )
            mem_data = np.asarray(raster.data.filled(fill_val))
        else:
            mem_data = np.asarray(raster.data)

        mem_profile: dict[str, Any] = {
            "driver": "GTiff",
            "count": raster.count,
            "height": raster.height,
            "width": raster.width,
            "dtype": str(mem_data.dtype),
            "crs": raster.crs,
            "transform": raster.transform,
            "nodata": raster.nodata,
        }
        with MemoryFile() as memfile:
            with memfile.open(**mem_profile) as dst:
                dst.write(mem_data)
                for idx, desc in enumerate(raster.descriptions, start=1):
                    if desc is not None:
                        dst.set_band_description(idx, desc)
            with memfile.open() as src:
                result = _clip_dataset(
                    src,
                    geometry,
                    crop=crop,
                    all_touched=all_touched,
                    invert=invert,
                    nodata=nodata,
                )
    else:
        msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
        raise TypeError(msg)

    if out_path is not None:
        _save_raster_output(result, out_path, cog=cog, overwrite=overwrite)

    return result


def _reproject_tile_to_crs(
    tile: RasterData,
    dst_crs: CRS,
    resampling_enum: Any,
) -> RasterData:
    """Reproject a single tile into ``dst_crs`` using default target dimensions."""
    if tile.crs == dst_crs:
        return tile

    dst_transform, dst_width, dst_height = calculate_default_transform(
        tile.crs,
        dst_crs,
        tile.width,
        tile.height,
        *tile.bounds,
    )

    if isinstance(tile.data, np.ma.MaskedArray):
        fill_val = tile.nodata if tile.nodata is not None else tile.data.fill_value
        src_arr = np.asarray(tile.data.filled(fill_val))
        src_nd = tile.nodata if tile.nodata is not None else fill_val
    else:
        src_arr = np.asarray(tile.data)
        src_nd = tile.nodata

    dst_dtype = (
        src_arr.dtype
        if np.issubdtype(src_arr.dtype, np.floating)
        else np.dtype(np.float32)
    )
    if src_nd is not None:
        dst_nd: float = float(src_nd)
    else:
        dst_nd = float("nan")

    dst_arr = np.full(
        (tile.count, dst_height, dst_width),
        dst_dtype.type(dst_nd),
        dtype=dst_dtype,
    )
    for b_idx in range(tile.count):
        reproject(
            source=src_arr[b_idx],
            destination=dst_arr[b_idx],
            src_transform=tile.transform,
            src_crs=tile.crs,
            src_nodata=src_nd,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=dst_nd,
            resampling=resampling_enum,
        )

    out_profile = dict(tile.profile)
    out_profile.update(
        driver="GTiff",
        crs=dst_crs,
        transform=dst_transform,
        height=dst_height,
        width=dst_width,
        dtype=str(dst_dtype),
        nodata=dst_nd,
    )
    return RasterData(
        data=dst_arr,
        profile=out_profile,
        crs=dst_crs,
        transform=dst_transform,
        nodata=dst_nd,
        descriptions=tile.descriptions,
    )


def _tile_to_float64(tile: RasterData) -> tuple[np.ndarray, float]:
    """Return a float64 copy of ``tile.data`` with invalid pixels set to NaN."""
    if isinstance(tile.data, np.ma.MaskedArray):
        raw = np.asarray(tile.data.data)
        invalid = np.array(np.ma.getmaskarray(tile.data), dtype=bool, copy=True)
    else:
        raw = np.asarray(tile.data)
        invalid = np.zeros(raw.shape, dtype=bool)

    arr = raw.astype(np.float64, copy=True)
    invalid |= ~np.isfinite(arr)
    if tile.nodata is not None and not (
        isinstance(tile.nodata, (float, np.floating)) and math.isnan(float(tile.nodata))
    ):
        invalid |= raw == tile.nodata

    arr[invalid] = np.nan
    return arr, float("nan")


def _parse_target_res(
    target_res: float | tuple[float, float] | None,
    fallback: tuple[float, float],
) -> tuple[float, float]:
    """Validate and normalize ``target_res`` into positive ``(x_res, y_res)``."""
    if target_res is None:
        return fallback
    if isinstance(target_res, (int, float)) and not isinstance(target_res, bool):
        val = float(target_res)
        if not math.isfinite(val) or val <= 0.0:
            msg = f"target_res must be positive, got {target_res!r}."
            raise ValueError(msg)
        return (val, val)
    if isinstance(target_res, tuple) and len(target_res) == 2:
        rx, ry = float(target_res[0]), float(target_res[1])
        if not (math.isfinite(rx) and math.isfinite(ry)) or rx <= 0.0 or ry <= 0.0:
            msg = f"target_res values must be positive, got {target_res!r}."
            raise ValueError(msg)
        return (rx, ry)
    msg = f"target_res must be a float or 2-tuple (x_res, y_res), got {target_res!r}."
    raise ValueError(msg)


def mosaic_rasters(
    rasters: Sequence[RasterInput],
    *,
    method: MosaicMethod = "first",
    resampling: str = "bilinear",
    match_hist: bool = False,
    reference_index: int = 0,
    target_crs: Any = None,
    target_res: float | tuple[float, float] | None = None,
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Mosaic multiple raster tiles onto a unified grid with overlap blending.

    Supports automatic CRS reprojection, optional radiometric histogram
    matching against a reference tile (``match_hist=True``), five overlap
    blending strategies (``"first"``, ``"last"``, ``"min"``, ``"max"``,
    ``"mean"``), and GeoTIFF / COG export.

    Parameters
    ----------
    rasters : Sequence[str | Path | RasterData]
        Non-empty sequence of input raster tiles with matching band counts and
        defined CRSs. Never mutated.
    method : {"first", "last", "min", "max", "mean"}, optional
        Strategy for resolving overlapping valid pixels (case-insensitive), by
        default ``"first"``.
    resampling : str, optional
        Resampling kernel used when reprojecting or placing tiles onto the
        mosaic grid, by default ``"bilinear"``.
    match_hist : bool, optional
        If ``True``, harmonizes all non-reference tiles to
        ``rasters[reference_index]`` via :func:`rsflow.preprocess.hist_match`
        prior to mosaicking, by default ``False``.
    reference_index : int, optional
        0-based index of the reference tile defining default CRS, resolution,
        band descriptions, and histogram target, by default ``0``.
    target_crs : Any, optional
        Optional target CRS accepted by ``rasterio.crs.CRS.from_user_input``.
        Defaults to ``rasters[reference_index].crs``.
    target_res : float | tuple[float, float] | None, optional
        Optional output pixel size ``res`` or ``(x_res, y_res)`` in target CRS
        units. Defaults to the reference tile's resolution.
    nodata : int | float | None, optional
        Output NoData value. Defaults to reference tile's ``nodata``, or
        ``np.nan`` for float outputs / ``-9999.0`` when integer data is promoted
        to ``float32``.
    out_path : str | Path | None, optional
        If provided, writes the mosaic raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`rsflow.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Seamless mosaicked 3D raster with updated profile and preserved
        reference ``descriptions``.
    """
    if len(rasters) == 0:
        msg = "rasters must contain at least one raster."
        raise ValueError(msg)
    if isinstance(reference_index, bool) or not (0 <= reference_index < len(rasters)):
        msg = (
            f"reference_index must be in [0, {len(rasters) - 1}], "
            f"got {reference_index!r}."
        )
        raise ValueError(msg)

    method_key = method.strip().lower()
    if method_key not in _VALID_MOSAIC_METHODS:
        valid = ", ".join(sorted(_VALID_MOSAIC_METHODS))
        msg = f"Unknown mosaic method {method!r}. Valid options: {valid}."
        raise ValueError(msg)

    resampling_enum = _resolve_resampling(resampling)

    if out_path is not None and not overwrite and Path(out_path).exists():
        msg = f"Destination file already exists and overwrite=False: {out_path}"
        raise FileExistsError(msg)

    loaded = [_load_raster(item) for item in rasters]

    expected_count = loaded[0].count
    for idx, tile in enumerate(loaded):
        if tile.crs is None:
            msg = f"Raster at index {idx} has crs=None; all tiles must define a CRS."
            raise ValueError(msg)
        if tile.count != expected_count:
            msg = (
                f"All rasters must have the same band count: tile 0 has "
                f"{expected_count} bands, tile {idx} has {tile.count} bands."
            )
            raise ValueError(msg)

    ref_orig = loaded[reference_index]

    # Single-tile shortcut when no CRS or resolution change is requested
    if len(loaded) == 1 and target_crs is None and target_res is None:
        single_data = ref_orig.data.copy()
        single_profile = dict(ref_orig.profile)
        single = RasterData(
            data=single_data,
            profile=single_profile,
            crs=ref_orig.crs,
            transform=ref_orig.transform,
            nodata=ref_orig.nodata,
            descriptions=ref_orig.descriptions,
        )
        if out_path is not None:
            _save_raster_output(single, out_path, cog=cog, overwrite=overwrite)
        return single

    eff_crs = (
        CRS.from_user_input(target_crs) if target_crs is not None else ref_orig.crs
    )
    assert eff_crs is not None

    working_tiles: list[RasterData] = list(loaded)
    if match_hist:
        ref_f32_arr, _ = _tile_to_float64(ref_orig)
        ref_nd = float(ref_orig.nodata) if ref_orig.nodata is not None else float("nan")
        ref_f32_data = ref_f32_arr.astype(np.float32)
        ref_f32_data[~np.isfinite(ref_f32_arr)] = np.float32(ref_nd)
        ref_f32_profile = dict(ref_orig.profile)
        ref_f32_profile.update(dtype="float32", nodata=ref_nd)
        ref_f32 = RasterData(
            data=ref_f32_data,
            profile=ref_f32_profile,
            crs=ref_orig.crs,
            transform=ref_orig.transform,
            nodata=ref_nd,
            descriptions=ref_orig.descriptions,
        )
        harmonized: list[RasterData] = []
        for idx, tile in enumerate(working_tiles):
            if idx == reference_index:
                harmonized.append(ref_f32)
            else:
                harmonized.append(hist_match(tile, ref_f32))
        working_tiles = harmonized

    reproj_tiles = [
        _reproject_tile_to_crs(tile, eff_crs, resampling_enum) for tile in working_tiles
    ]

    ref_reproj = reproj_tiles[reference_index]
    res_x, res_y = _parse_target_res(target_res, ref_reproj.res)

    left = min(tile.bounds[0] for tile in reproj_tiles)
    bottom = min(tile.bounds[1] for tile in reproj_tiles)
    right = max(tile.bounds[2] for tile in reproj_tiles)
    top = max(tile.bounds[3] for tile in reproj_tiles)

    dst_width = max(1, int(math.ceil((right - left) / res_x - 1e-9)))
    dst_height = max(1, int(math.ceil((top - bottom) / res_y - 1e-9)))
    dst_transform = from_origin(left, top, res_x, res_y)

    # Determine output dtype and effective nodata
    if method_key == "mean" or match_hist:
        out_dtype: np.dtype[Any] = np.dtype(np.float32)
    else:
        out_dtype = np.result_type(*(tile.data.dtype for tile in reproj_tiles))

    ref_nd_val = ref_orig.nodata
    if nodata is not None:
        raw_nd: int | float = nodata
        if np.issubdtype(out_dtype, np.integer):
            if isinstance(raw_nd, (float, np.floating)):
                out_dtype = np.dtype(np.float32)
                effective_nodata: int | float = float(raw_nd)
            else:
                info = np.iinfo(out_dtype)
                if raw_nd < info.min or raw_nd > info.max:
                    out_dtype = np.dtype(np.float32)
                    effective_nodata = float(raw_nd)
                else:
                    effective_nodata = int(raw_nd)
        else:
            effective_nodata = float(raw_nd)
    elif ref_nd_val is not None:
        effective_nodata = (
            float(ref_nd_val)
            if np.issubdtype(out_dtype, np.floating)
            else int(ref_nd_val)
        )
    elif np.issubdtype(out_dtype, np.floating):
        effective_nodata = float("nan")
    else:
        out_dtype = np.dtype(np.float32)
        effective_nodata = -9999.0

    canvas_shape = (expected_count, dst_height, dst_width)
    filled = np.zeros(canvas_shape, dtype=bool)
    canvas = np.zeros(canvas_shape, dtype=np.float64)
    count_arr = np.zeros(canvas_shape, dtype=np.int32) if method_key == "mean" else None

    for tile in reproj_tiles:
        win = from_bounds(*tile.bounds, transform=dst_transform)
        c0 = max(0, int(math.floor(win.col_off)))
        r0 = max(0, int(math.floor(win.row_off)))
        c1 = min(dst_width, int(math.ceil(win.col_off + win.width)))
        r1 = min(dst_height, int(math.ceil(win.row_off + win.height)))
        if c1 <= c0 or r1 <= r0:
            continue

        win_h, win_w = r1 - r0, c1 - c0
        win_transform = rasterio.windows.transform(
            Window(c0, r0, win_w, win_h),
            dst_transform,
        )

        tile_f64, tile_nd = _tile_to_float64(tile)
        tile_win = np.full((expected_count, win_h, win_w), np.nan, dtype=np.float64)

        for b_idx in range(expected_count):
            reproject(
                source=tile_f64[b_idx],
                destination=tile_win[b_idx],
                src_transform=tile.transform,
                src_crs=tile.crs,
                src_nodata=tile_nd,
                dst_transform=win_transform,
                dst_crs=eff_crs,
                dst_nodata=np.nan,
                resampling=resampling_enum,
            )

        t_valid = np.isfinite(tile_win)
        if not np.any(t_valid):
            continue

        sub_canvas = canvas[:, r0:r1, c0:c1]
        sub_filled = filled[:, r0:r1, c0:c1]

        if method_key == "first":
            take = t_valid & ~sub_filled
            sub_canvas[take] = tile_win[take]
            sub_filled |= take
        elif method_key == "last":
            sub_canvas[t_valid] = tile_win[t_valid]
            sub_filled |= t_valid
        elif method_key == "min":
            new_px = t_valid & ~sub_filled
            ov_px = t_valid & sub_filled
            sub_canvas[new_px] = tile_win[new_px]
            sub_canvas[ov_px] = np.minimum(sub_canvas[ov_px], tile_win[ov_px])
            sub_filled |= t_valid
        elif method_key == "max":
            new_px = t_valid & ~sub_filled
            ov_px = t_valid & sub_filled
            sub_canvas[new_px] = tile_win[new_px]
            sub_canvas[ov_px] = np.maximum(sub_canvas[ov_px], tile_win[ov_px])
            sub_filled |= t_valid
        else:  # mean
            assert count_arr is not None
            sub_cnt = count_arr[:, r0:r1, c0:c1]
            sub_canvas[t_valid] += tile_win[t_valid]
            sub_cnt[t_valid] += 1
            sub_filled |= t_valid

    if method_key == "mean":
        assert count_arr is not None
        safe_cnt = np.where(count_arr > 0, count_arr, 1)
        canvas = np.where(count_arr > 0, canvas / safe_cnt, np.nan)

    out_data = canvas.astype(out_dtype)
    out_data[~filled] = out_dtype.type(effective_nodata)

    out_profile: dict[str, Any] = {
        "driver": "GTiff",
        "count": expected_count,
        "height": dst_height,
        "width": dst_width,
        "dtype": str(out_dtype),
        "crs": eff_crs,
        "transform": dst_transform,
        "nodata": effective_nodata,
    }
    result = RasterData(
        data=out_data,
        profile=out_profile,
        crs=eff_crs,
        transform=dst_transform,
        nodata=effective_nodata,
        descriptions=ref_orig.descriptions,
    )

    if out_path is not None:
        _save_raster_output(result, out_path, cog=cog, overwrite=overwrite)

    return result
