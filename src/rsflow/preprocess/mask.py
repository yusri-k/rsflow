"""Vectorized cloud/shadow masking and surface reflectance scaling utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rsflow._internal import (
    RasterInput,
    check_overwrite,
    load_raster,
    save_raster_output,
)
from rsflow.io import RasterData

_SENSOR_PRESETS: dict[str, tuple[float, float]] = {
    "sentinel2": (1e-4, 0.0),
    "sentinel2_l2a": (1e-4, 0.0),
    "sentinel2_pb04": (1e-4, -0.1),
    "sentinel2_l2a_pb04": (1e-4, -0.1),
    "landsat_c2": (2.75e-5, -0.2),
    "landsat_c2_sr": (2.75e-5, -0.2),
}

# Landsat Collection 2 Level-2 QA_PIXEL bit flags
_LANDSAT_BIT_FILL = 1 << 0
_LANDSAT_BIT_DILATED_CLOUD = 1 << 1
_LANDSAT_BIT_CIRRUS = 1 << 2
_LANDSAT_BIT_CLOUD = 1 << 3
_LANDSAT_BIT_CLOUD_SHADOW = 1 << 4
_LANDSAT_BIT_SNOW = 1 << 5


def _extract_quality_band(
    raster: RasterData,
    quality: RasterInput | np.ndarray,
    *,
    name: str,
) -> tuple[np.ndarray, int | float | None]:
    """Validate and extract a 2D quality band (SCL or QA_PIXEL) and its nodata."""
    if isinstance(quality, np.ndarray):
        if quality.ndim != 2 or quality.shape != (raster.height, raster.width):
            msg = (
                f"{name} array must be 2D with shape "
                f"({raster.height}, {raster.width}), got {quality.shape}."
            )
            raise ValueError(msg)
        return quality, None

    q_raster = load_raster(quality)
    if q_raster.count != 1:
        msg = f"{name} raster must have 1 band (count == 1), got {q_raster.count}."
        raise ValueError(msg)
    if (
        q_raster.height != raster.height
        or q_raster.width != raster.width
        or q_raster.crs != raster.crs
        or q_raster.transform != raster.transform
    ):
        msg = (
            f"{name} raster grid does not match input raster "
            "(height, width, crs, and transform must be identical). "
            'Align it first using align_to_reference(..., resampling="nearest").'
        )
        raise ValueError(msg)
    return q_raster.data[0], q_raster.nodata


def _existing_invalid_mask(
    data: np.ndarray,
    nodata: int | float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract raw array values and a 3D boolean mask of existing nodata/NaN pixels."""
    if isinstance(data, np.ma.MaskedArray):
        invalid = np.array(np.ma.getmaskarray(data), dtype=bool, copy=True)
        raw = np.asarray(data.data)
    else:
        raw = np.asarray(data)
        invalid = np.zeros(raw.shape, dtype=bool)

    if np.issubdtype(raw.dtype, np.floating):
        invalid |= ~np.isfinite(raw)

    if nodata is not None:
        if isinstance(nodata, (float, np.floating)) and math.isnan(float(nodata)):
            pass
        else:
            invalid |= raw == nodata

    return raw, invalid


def _build_output_profile(
    src_profile: dict[str, Any],
    *,
    dtype: np.dtype[Any],
    count: int,
    height: int,
    width: int,
    crs: Any,
    transform: Any,
    nodata: int | float | None,
) -> dict[str, Any]:
    """Build an updated GeoTIFF profile copy without mutating the source profile."""
    out_profile = dict(src_profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        dtype=str(dtype),
        count=count,
        height=height,
        width=width,
        crs=crs,
        transform=transform,
        nodata=nodata,
    )
    return out_profile


def apply_mask(
    raster: RasterInput,
    invalid_mask: np.ndarray,
    *,
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Apply a 2D boolean invalid-pixel mask across all bands of a raster.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input raster to mask. The input object is never mutated.
    invalid_mask : np.ndarray
        2D boolean array with shape ``(height, width)`` where ``True`` marks
        pixels to discard (fill with NoData).
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``raster.nodata``. If both are
        ``None``, the output array is promoted to ``float32`` with ``np.nan``
        as NoData. When an integer raster receives a floating-point or
        out-of-range NoData value (such as ``np.nan``), the output array is
        safely promoted to ``float32``.
    out_path : str | Path | None, optional
        If provided, writes the masked raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`rsflow.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        New masked raster with updated profile metadata and preserved
        ``descriptions``.
    """
    check_overwrite(out_path, overwrite)
    src_raster = load_raster(raster)

    mask_arr = np.asarray(invalid_mask)
    if mask_arr.ndim != 2 or mask_arr.shape != (src_raster.height, src_raster.width):
        msg = (
            f"invalid_mask must be a 2D array with shape "
            f"({src_raster.height}, {src_raster.width}), got {mask_arr.shape}."
        )
        raise ValueError(msg)
    if mask_arr.dtype.kind != "b":
        msg = f"invalid_mask must have boolean dtype, got {mask_arr.dtype!s}."
        raise ValueError(msg)

    raw, old_invalid = _existing_invalid_mask(src_raster.data, src_raster.nodata)
    effective_nodata: int | float | None = (
        nodata if nodata is not None else src_raster.nodata
    )

    out_dtype: np.dtype[Any]
    if effective_nodata is None:
        out_dtype = np.dtype(np.float32)
        effective_nodata = float("nan")
    elif np.issubdtype(raw.dtype, np.integer):
        if isinstance(effective_nodata, (float, np.floating)):
            out_dtype = np.dtype(np.float32)
        else:
            info = np.iinfo(raw.dtype)
            if effective_nodata < info.min or effective_nodata > info.max:
                out_dtype = np.dtype(np.float32)
            else:
                out_dtype = raw.dtype
    else:
        out_dtype = raw.dtype

    out_data = raw.astype(out_dtype, copy=True)
    fill_val = out_dtype.type(effective_nodata)
    out_data[old_invalid] = fill_val
    out_data[:, mask_arr] = fill_val

    out_profile = _build_output_profile(
        src_raster.profile,
        dtype=out_data.dtype,
        count=src_raster.count,
        height=src_raster.height,
        width=src_raster.width,
        crs=src_raster.crs,
        transform=src_raster.transform,
        nodata=effective_nodata,
    )
    result = RasterData(
        data=out_data,
        profile=out_profile,
        crs=src_raster.crs,
        transform=src_raster.transform,
        nodata=effective_nodata,
        descriptions=src_raster.descriptions,
    )

    save_raster_output(result, out_path, cog=cog, overwrite=overwrite)
    return result


def mask_sentinel2_scl(
    raster: RasterInput,
    scl: RasterInput | np.ndarray,
    *,
    invalid_classes: Sequence[int] = (0, 1, 3, 8, 9, 10),
    mask_snow: bool = False,
    mask_dark: bool = False,
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Mask clouds, shadows, and invalid pixels using Sentinel-2 L2A SCL.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input Sentinel-2 raster.
    scl : str | Path | RasterData | np.ndarray
        Scene Classification Layer (single-band raster aligned to ``raster`` or
        2D array of shape ``(height, width)``).
    invalid_classes : Sequence[int], optional
        SCL class codes to mask, by default ``(0, 1, 3, 8, 9, 10)``
        (no data, saturated/defective, cloud shadows, medium/high-probability
        clouds, thin cirrus).
    mask_snow : bool, optional
        If ``True``, also masks SCL class ``11`` (snow/ice), by default ``False``.
    mask_dark : bool, optional
        If ``True``, also masks SCL class ``2`` (dark/cast shadow features),
        by default ``False``.
    nodata : int | float | None, optional
        Output NoData value forwarded to :func:`apply_mask`.
    out_path : str | Path | None, optional
        Optional output path forwarded to :func:`apply_mask`.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`rsflow.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Masked raster with invalid SCL pixels replaced by NoData.
    """
    check_overwrite(out_path, overwrite)
    src_raster = load_raster(raster)
    scl_band, scl_nodata = _extract_quality_band(src_raster, scl, name="scl")

    if isinstance(scl_band, np.ma.MaskedArray):
        scl_invalid = np.array(np.ma.getmaskarray(scl_band), dtype=bool, copy=True)
        scl_raw = np.asarray(scl_band.data)
    else:
        scl_raw = np.asarray(scl_band)
        scl_invalid = np.zeros(scl_raw.shape, dtype=bool)

    if np.issubdtype(scl_raw.dtype, np.floating):
        scl_invalid |= np.isnan(scl_raw)
    if scl_nodata is not None and not (
        isinstance(scl_nodata, (float, np.floating)) and math.isnan(float(scl_nodata))
    ):
        scl_invalid |= scl_raw == scl_nodata

    classes = set(invalid_classes)
    if mask_snow:
        classes.add(11)
    if mask_dark:
        classes.add(2)

    invalid_mask = np.isin(scl_raw, list(classes)) | scl_invalid
    return apply_mask(
        src_raster,
        invalid_mask,
        nodata=nodata,
        out_path=out_path,
        cog=cog,
        overwrite=overwrite,
    )


def mask_landsat_qa(
    raster: RasterInput,
    qa_pixel: RasterInput | np.ndarray,
    *,
    mask_fill: bool = True,
    mask_dilated_cloud: bool = True,
    mask_cirrus: bool = True,
    mask_cloud: bool = True,
    mask_cloud_shadow: bool = True,
    mask_snow: bool = False,
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Mask clouds, shadows, and fill pixels using Landsat C2 L2 ``QA_PIXEL``.

    Uses Collection 2 bit definitions: bit 0 (Fill), bit 1 (Dilated Cloud),
    bit 2 (Cirrus), bit 3 (Cloud), bit 4 (Cloud Shadow), bit 5 (Snow).

    Parameters
    ----------
    raster : str | Path | RasterData
        Input Landsat raster.
    qa_pixel : str | Path | RasterData | np.ndarray
        Integer ``QA_PIXEL`` band (single-band raster aligned to ``raster`` or
        2D integer array of shape ``(height, width)``).
    mask_fill : bool, optional
        Mask bit 0 (Fill), by default ``True``.
    mask_dilated_cloud : bool, optional
        Mask bit 1 (Dilated Cloud), by default ``True``.
    mask_cirrus : bool, optional
        Mask bit 2 (Cirrus), by default ``True``.
    mask_cloud : bool, optional
        Mask bit 3 (Cloud), by default ``True``.
    mask_cloud_shadow : bool, optional
        Mask bit 4 (Cloud Shadow), by default ``True``.
    mask_snow : bool, optional
        Mask bit 5 (Snow), by default ``False``.
    nodata : int | float | None, optional
        Output NoData value forwarded to :func:`apply_mask`.
    out_path : str | Path | None, optional
        Optional output path forwarded to :func:`apply_mask`.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`rsflow.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Masked raster with flagged QA pixels replaced by NoData.
    """
    check_overwrite(out_path, overwrite)
    src_raster = load_raster(raster)
    qa_band, qa_nodata = _extract_quality_band(src_raster, qa_pixel, name="qa_pixel")

    if isinstance(qa_band, np.ma.MaskedArray):
        qa_invalid = np.array(np.ma.getmaskarray(qa_band), dtype=bool, copy=True)
        qa_raw = np.asarray(qa_band.data)
    else:
        qa_raw = np.asarray(qa_band)
        qa_invalid = np.zeros(qa_raw.shape, dtype=bool)

    if not np.issubdtype(qa_raw.dtype, np.integer):
        msg = (
            "qa_pixel must have an integer dtype for bitmask operations, "
            f"got {qa_raw.dtype!s}."
        )
        raise ValueError(msg)

    bitmask = 0
    if mask_fill:
        bitmask |= _LANDSAT_BIT_FILL
    if mask_dilated_cloud:
        bitmask |= _LANDSAT_BIT_DILATED_CLOUD
    if mask_cirrus:
        bitmask |= _LANDSAT_BIT_CIRRUS
    if mask_cloud:
        bitmask |= _LANDSAT_BIT_CLOUD
    if mask_cloud_shadow:
        bitmask |= _LANDSAT_BIT_CLOUD_SHADOW
    if mask_snow:
        bitmask |= _LANDSAT_BIT_SNOW

    invalid_mask = (np.bitwise_and(qa_raw, bitmask) != 0) | qa_invalid
    if qa_nodata is not None:
        invalid_mask |= qa_raw == qa_nodata

    return apply_mask(
        src_raster,
        invalid_mask,
        nodata=nodata,
        out_path=out_path,
        cog=cog,
        overwrite=overwrite,
    )


def scale_reflectance(
    raster: RasterInput,
    *,
    sensor: str | None = None,
    scale: float | None = None,
    offset: float | None = None,
    clip: tuple[float, float] | None = (0.0, 1.0),
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Convert raw digital numbers (DN) to physical surface reflectance.

    Applies ``reflectance = DN * scale + offset`` in ``float32`` on valid pixels
    while preserving NoData pixels unscaled and unclipped.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input raster containing digital numbers. Never mutated.
    sensor : str | None, optional
        Case-insensitive sensor preset:
        ``"sentinel2"`` / ``"sentinel2_l2a"`` (``scale=1e-4, offset=0.0``),
        ``"sentinel2_pb04"`` / ``"sentinel2_l2a_pb04"``
        (``scale=1e-4, offset=-0.1``), or
        ``"landsat_c2"`` / ``"landsat_c2_sr"`` (``scale=2.75e-5, offset=-0.2``).
    scale : float | None, optional
        Multiplicative scale factor. Overrides preset if ``sensor`` is given;
        required when ``sensor is None``.
    offset : float | None, optional
        Additive offset. Overrides preset if ``sensor`` is given; defaults to
        ``0.0`` when ``sensor is None``.
    clip : tuple[float, float] | None, optional
        Optional ``(vmin, vmax)`` range with ``vmin < vmax`` to clip valid
        reflectance values, by default ``(0.0, 1.0)``. Pass ``None`` to disable.
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``raster.nodata`` if defined, otherwise
        ``np.nan``.
    out_path : str | Path | None, optional
        If provided, writes the scaled raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`rsflow.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        3D ``float32`` surface reflectance raster with updated profile and
        preserved ``descriptions``.
    """
    check_overwrite(out_path, overwrite)
    if sensor is not None:
        key = sensor.strip().lower()
        preset = _SENSOR_PRESETS.get(key)
        if preset is None:
            valid = ", ".join(sorted(_SENSOR_PRESETS))
            msg = f"Unknown sensor preset {sensor!r}. Valid presets: {valid}."
            raise ValueError(msg)
        eff_scale = float(scale) if scale is not None else preset[0]
        eff_offset = float(offset) if offset is not None else preset[1]
    else:
        if scale is None:
            msg = "Either 'sensor' or 'scale' must be provided."
            raise ValueError(msg)
        eff_scale = float(scale)
        eff_offset = float(offset) if offset is not None else 0.0

    if not (math.isfinite(eff_scale) and math.isfinite(eff_offset)):
        msg = f"scale and offset must be finite, got ({eff_scale!r}, {eff_offset!r})."
        raise ValueError(msg)

    if clip is not None:
        if len(clip) != 2:
            msg = f"clip must be a 2-tuple (vmin, vmax), got {clip!r}."
            raise ValueError(msg)
        vmin, vmax = float(clip[0]), float(clip[1])
        if not (math.isfinite(vmin) and math.isfinite(vmax)) or vmin >= vmax:
            msg = f"clip must satisfy finite vmin < vmax, got {clip!r}."
            raise ValueError(msg)

    src_raster = load_raster(raster)
    raw, invalid = _existing_invalid_mask(src_raster.data, src_raster.nodata)
    valid_mask = ~invalid

    if nodata is not None:
        effective_nodata: float = float(nodata)
    elif src_raster.nodata is not None:
        effective_nodata = float(src_raster.nodata)
    else:
        effective_nodata = float("nan")

    scaled = np.empty(src_raster.shape, dtype=np.float32)
    valid_scaled = raw[valid_mask].astype(np.float32) * np.float32(
        eff_scale
    ) + np.float32(eff_offset)
    if clip is not None:
        valid_scaled = np.clip(
            valid_scaled,
            np.float32(clip[0]),
            np.float32(clip[1]),
        )
    scaled[valid_mask] = valid_scaled
    scaled[invalid] = np.float32(effective_nodata)

    out_profile = _build_output_profile(
        src_raster.profile,
        dtype=scaled.dtype,
        count=src_raster.count,
        height=src_raster.height,
        width=src_raster.width,
        crs=src_raster.crs,
        transform=src_raster.transform,
        nodata=effective_nodata,
    )
    result = RasterData(
        data=scaled,
        profile=out_profile,
        crs=src_raster.crs,
        transform=src_raster.transform,
        nodata=effective_nodata,
        descriptions=src_raster.descriptions,
    )

    save_raster_output(result, out_path, cog=cog, overwrite=overwrite)
    return result
