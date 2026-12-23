"""NoData-safe vectorized focal (moving-window) statistics and local texture."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import convolve, maximum_filter, minimum_filter

from rsflow.io import RasterData, read_raster, write_cog, write_raster

RasterInput: TypeAlias = str | Path | RasterData

_FOCAL_STATS = frozenset({"mean", "std", "var", "min", "max", "range", "sum", "median"})
_MEDIAN_ROW_CHUNK = 256


def _build_footprint(
    size: int,
    shape: Literal["square", "circle"] = "square",
) -> np.ndarray:
    """Build a 2D boolean moving-window footprint of shape ``(size, size)``."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 3 or size % 2 == 0:
        msg = f"size must be an odd integer >= 3 (e.g. 3, 5, 7), got {size!r}."
        raise ValueError(msg)

    if not isinstance(shape, str):
        msg = f"shape must be 'square' or 'circle', got {shape!r}."
        raise ValueError(msg)

    shape_norm = shape.strip().lower()
    if shape_norm == "square":
        return np.ones((size, size), dtype=bool)
    if shape_norm == "circle":
        radius = size // 2
        yy, xx = np.ogrid[:size, :size]
        return np.asarray(
            ((yy - radius) ** 2 + (xx - radius) ** 2) <= (radius * radius)
        )

    msg = f"Unknown window shape {shape!r}. Expected 'square' or 'circle'."
    raise ValueError(msg)


def _normalize_stats(stats: str | Sequence[str]) -> list[str]:
    """Normalize and validate requested focal statistics, keeping unique order."""
    raw_items: list[Any]
    if isinstance(stats, str):
        raw_items = [stats]
    elif isinstance(stats, bytes):
        msg = "stats must be a str or sequence of str, not bytes."
        raise TypeError(msg)
    else:
        raw_items = list(stats)

    if not raw_items:
        msg = "stats must contain at least one statistic name."
        raise ValueError(msg)

    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, str):
            msg = f"Statistic name must be str, got {type(item).__name__}."
            raise TypeError(msg)
        name = item.strip().lower()
        if name not in _FOCAL_STATS:
            valid = ", ".join(sorted(_FOCAL_STATS))
            msg = f"Unknown focal statistic {item!r}. Expected one of: {valid}."
            raise ValueError(msg)
        if name not in seen:
            normalized.append(name)
            seen.add(name)

    return normalized


def _resolve_band_indices(
    raster: RasterData,
    bands: Sequence[int | str] | None,
) -> list[int]:
    """Resolve 1-based band indices or case-insensitive names to 0-based indices."""
    if bands is None:
        return list(range(raster.count))
    if isinstance(bands, (str, bytes)):
        msg = "bands must be a sequence of 1-based ints or band names, not str."
        raise TypeError(msg)

    band_list = list(bands)
    if not band_list:
        msg = "bands sequence must not be empty."
        raise ValueError(msg)

    indices: list[int] = []
    for item in band_list:
        if isinstance(item, bool):
            msg = "Band selector must be a 1-based int or band name str, not bool."
            raise ValueError(msg)
        if isinstance(item, int):
            if item < 1 or item > raster.count:
                msg = (
                    f"Band index {item} is out of bounds for raster "
                    f"with {raster.count} bands."
                )
                raise ValueError(msg)
            indices.append(item - 1)
        elif isinstance(item, str):
            needle = item.strip().lower()
            matched: int | None = None
            for idx, desc in enumerate(raster.descriptions):
                if (
                    idx < raster.count
                    and isinstance(desc, str)
                    and desc.strip().lower() == needle
                ):
                    matched = idx
                    break
            if matched is None and needle.startswith("b") and needle[1:].isdigit():
                pos = int(needle[1:])
                if 1 <= pos <= raster.count:
                    matched = pos - 1
            if matched is None:
                avail = [
                    d for d in raster.descriptions if isinstance(d, str) and d.strip()
                ]
                msg = (
                    f"Unknown band name {item!r}. Available descriptions: {avail!r} "
                    f"(count={raster.count})."
                )
                raise ValueError(msg)
            indices.append(matched)
        else:
            msg = f"Band selector must be int or str, got {type(item).__name__}."
            raise TypeError(msg)

    return indices


def _extract_band_valid(
    raster: RasterData,
    band_idx0: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a 2D float64 band array and 2D boolean valid-pixel mask."""
    band = raster.data[band_idx0]
    if isinstance(band, np.ma.MaskedArray):
        raw = np.asarray(band.data)
        invalid = np.array(np.ma.getmaskarray(band), dtype=bool, copy=True)
    else:
        raw = np.asarray(band)
        invalid = np.zeros(raw.shape, dtype=bool)

    band_f64 = raw.astype(np.float64, copy=True)
    invalid |= ~np.isfinite(band_f64)

    nodata = raster.nodata
    if nodata is not None and not (
        isinstance(nodata, (float, np.floating)) and math.isnan(float(nodata))
    ):
        invalid |= raw == nodata

    return band_f64, ~invalid


def _compute_chunked_median(
    band_f64: np.ndarray,
    valid_mask: np.ndarray,
    out_valid: np.ndarray,
    footprint: np.ndarray,
) -> np.ndarray:
    """Compute NoData-safe focal median in row chunks without All-NaN warnings."""
    height, width = band_f64.shape
    size = int(footprint.shape[0])
    pad = size // 2

    nan_band = np.where(valid_mask, band_f64, np.nan)
    padded = np.pad(nan_band, pad_width=pad, mode="constant", constant_values=np.nan)
    med_out = np.full((height, width), np.nan, dtype=np.float64)

    for r0 in range(0, height, _MEDIAN_ROW_CHUNK):
        r1 = min(height, r0 + _MEDIAN_ROW_CHUNK)
        chunk_valid = out_valid[r0:r1, :]
        if not np.any(chunk_valid):
            continue
        sub_padded = padded[r0 : r1 + 2 * pad, :]
        windows = sliding_window_view(sub_padded, (size, size))
        valid_samples = windows[chunk_valid][:, footprint]
        chunk_out = med_out[r0:r1, :]
        chunk_out[chunk_valid] = np.nanmedian(valid_samples, axis=1)

    return med_out


def focal_stats(
    raster: RasterInput,
    stats: str | Sequence[str] = ("mean", "std"),
    *,
    size: int = 3,
    shape: Literal["square", "circle"] = "square",
    bands: Sequence[int | str] | None = None,
    min_valid: int = 1,
    preserve_nodata: bool = True,
    append: bool = False,
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    cog: bool = False,
    overwrite: bool = True,
) -> RasterData:
    """Compute NoData-safe vectorized focal statistics and local texture layers.

    Evaluates moving-window statistics across selected raster bands at C-speed
    using :mod:`scipy.ndimage` filters and chunked sliding windows, completely
    preventing NaN bleeding from cloud-masked pixels or raster borders.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input raster path or :class:`rsflow.io.RasterData`. Never mutated.
    stats : str | Sequence[str], optional
        One or more statistic names (case-insensitive; duplicates are
        deduplicated while preserving order). Supported values: ``"mean"``,
        ``"std"``, ``"var"``, ``"min"``, ``"max"``, ``"range"``, ``"sum"``,
        and ``"median"``. Defaults to ``("mean", "std")``.
    size : int, optional
        Odd window side length in pixels (``>= 3``, e.g., ``3``, ``5``, ``7``),
        by default ``3``.
    shape : {"square", "circle"}, optional
        Moving-window footprint geometry, by default ``"square"``.
    bands : Sequence[int | str] | None, optional
        Optional subset of 1-based band indices or case-insensitive band names
        to process. If ``None``, all bands are processed.
    min_valid : int, optional
        Minimum number of valid neighbors required inside the window for a
        pixel to receive a valid output (``1 <= min_valid <= footprint.sum()``),
        by default ``1``.
    preserve_nodata : bool, optional
        If ``True``, pixels that are NoData in the input remain NoData in the
        output. If ``False``, NoData pixels with at least ``min_valid`` valid
        neighbors are gap-filled, by default ``True``.
    append : bool, optional
        If ``True``, prepends all original input bands (as ``float32``) ahead
        of the focal feature bands, by default ``False``.
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``raster.nodata`` if defined,
        otherwise ``np.nan``.
    out_path : str | Path | None, optional
        If provided, writes the output raster to disk.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, writes a Cloud-Optimized
        GeoTIFF via :func:`rsflow.io.write_cog`, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        3D ``float32`` raster containing focal bands named
        ``"{band_label}_{stat}_{size}x{size}"`` (plus original bands when
        ``append=True``).
    """
    if out_path is not None and not overwrite and Path(out_path).exists():
        msg = f"Output file already exists and overwrite=False: {out_path}"
        raise FileExistsError(msg)

    stat_list = _normalize_stats(stats)
    footprint = _build_footprint(size, shape)
    max_valid = int(footprint.sum())
    if (
        isinstance(min_valid, bool)
        or not isinstance(min_valid, int)
        or not (1 <= min_valid <= max_valid)
    ):
        msg = (
            f"min_valid must be an integer in [1, {max_valid}] for "
            f"{size}x{size} {shape!r} footprint, got {min_valid!r}."
        )
        raise ValueError(msg)

    if isinstance(raster, RasterData):
        src = raster
    elif isinstance(raster, (str, Path)):
        src = read_raster(raster)
    else:
        msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
        raise TypeError(msg)

    selected_indices = _resolve_band_indices(src, bands)

    if nodata is not None:
        effective_nodata = float(nodata)
    elif src.nodata is not None:
        effective_nodata = float(src.nodata)
    else:
        effective_nodata = float("nan")
    nodata_f32 = np.float32(effective_nodata)

    out_bands: list[np.ndarray] = []
    out_names: list[str] = []

    if append:
        for idx0 in range(src.count):
            orig_f64, orig_valid = _extract_band_valid(src, idx0)
            orig_f32 = orig_f64.astype(np.float32)
            orig_f32[~orig_valid] = nodata_f32
            out_bands.append(orig_f32)
            raw_desc = src.descriptions[idx0] if idx0 < len(src.descriptions) else None
            label = (
                raw_desc.strip()
                if isinstance(raw_desc, str) and raw_desc.strip()
                else f"band_{idx0 + 1}"
            )
            out_names.append(label)

    kernel = footprint.astype(np.float64)
    stat_set = set(stat_list)
    need_sum_or_mean = bool(stat_set & {"sum", "mean"})
    need_var_or_std = bool(stat_set & {"var", "std"})
    need_min = bool(stat_set & {"min", "range"})
    need_max = bool(stat_set & {"max", "range"})
    need_median = "median" in stat_set

    height, width = src.height, src.width

    for idx0 in selected_indices:
        raw_desc = src.descriptions[idx0] if idx0 < len(src.descriptions) else None
        band_label = (
            raw_desc.strip()
            if isinstance(raw_desc, str) and raw_desc.strip()
            else f"band_{idx0 + 1}"
        )

        band_f64, valid_mask = _extract_band_valid(src, idx0)
        count_valid = np.rint(
            convolve(valid_mask.astype(np.float64), kernel, mode="constant", cval=0.0)
        ).astype(np.int32)

        out_valid = count_valid >= min_valid
        if preserve_nodata:
            out_valid = out_valid & valid_mask

        if not np.any(out_valid):
            for stat_name in stat_list:
                out_bands.append(np.full((height, width), nodata_f32, dtype=np.float32))
                out_names.append(f"{band_label}_{stat_name}_{size}x{size}")
            continue

        denom = np.where(count_valid > 0, count_valid.astype(np.float64), 1.0)
        computed: dict[str, np.ndarray] = {}

        if need_sum_or_mean:
            filled = np.where(valid_mask, band_f64, 0.0)
            sum_valid = convolve(filled, kernel, mode="constant", cval=0.0)
            if "sum" in stat_set:
                computed["sum"] = sum_valid
            if "mean" in stat_set:
                computed["mean"] = sum_valid / denom

        if need_var_or_std:
            shift = float(np.mean(band_f64[valid_mask]))
            shifted = np.where(valid_mask, band_f64 - shift, 0.0)
            s1 = convolve(shifted, kernel, mode="constant", cval=0.0)
            s2 = convolve(shifted * shifted, kernel, mode="constant", cval=0.0)
            mean_s = s1 / denom
            var_arr = np.maximum(0.0, (s2 / denom) - (mean_s * mean_s))
            if "var" in stat_set:
                computed["var"] = var_arr
            if "std" in stat_set:
                computed["std"] = np.sqrt(var_arr)

        local_min: np.ndarray | None = None
        local_max: np.ndarray | None = None
        if need_min:
            arr_inf = np.where(valid_mask, band_f64, np.inf)
            local_min = minimum_filter(
                arr_inf, footprint=footprint, mode="constant", cval=np.inf
            )
            if "min" in stat_set:
                computed["min"] = local_min

        if need_max:
            arr_ninf = np.where(valid_mask, band_f64, -np.inf)
            local_max = maximum_filter(
                arr_ninf, footprint=footprint, mode="constant", cval=-np.inf
            )
            if "max" in stat_set:
                computed["max"] = local_max

        if "range" in stat_set and local_max is not None and local_min is not None:
            computed["range"] = np.where(out_valid, local_max - local_min, 0.0)

        if need_median:
            computed["median"] = _compute_chunked_median(
                band_f64, valid_mask, out_valid, footprint
            )

        for stat_name in stat_list:
            stat_f32 = computed[stat_name].astype(np.float32)
            stat_f32[~out_valid] = nodata_f32
            out_bands.append(stat_f32)
            out_names.append(f"{band_label}_{stat_name}_{size}x{size}")

    out_data = np.stack(out_bands, axis=0)
    out_profile: dict[str, Any] = dict(src.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        dtype="float32",
        count=int(out_data.shape[0]),
        height=height,
        width=width,
        crs=src.crs,
        transform=src.transform,
        nodata=effective_nodata,
    )

    out_descriptions = tuple(out_names)
    result = RasterData(
        data=out_data,
        profile=out_profile,
        crs=src.crs,
        transform=src.transform,
        nodata=effective_nodata,
        descriptions=out_descriptions,
    )

    if out_path is not None:
        if cog:
            write_cog(
                out_path,
                result.data,
                result.profile,
                nodata=result.nodata,
                descriptions=out_descriptions,
                overwrite=overwrite,
            )
        else:
            write_raster(
                out_path,
                result.data,
                result.profile,
                nodata=result.nodata,
                descriptions=out_descriptions,
                overwrite=overwrite,
            )

    return result
