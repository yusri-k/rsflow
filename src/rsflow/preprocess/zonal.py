"""Zonal statistics for continuous and categorical rasters."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeAlias

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.features import geometry_mask
from rasterio.transform import Affine, array_bounds
from rasterio.windows import Window, from_bounds
from rasterio.windows import transform as window_transform

from rsflow.io import RasterData

RasterInput: TypeAlias = str | Path | RasterData
VectorInput: TypeAlias = str | Path | gpd.GeoDataFrame

_FIXED_STATS = frozenset(
    {"count", "sum", "mean", "std", "min", "max", "median", "majority"}
)
_PERCENTILE_RE = re.compile(r"^p([+-]?\d+(?:\.\d+)?)$")


def _parse_stats(stats: Sequence[str]) -> list[tuple[str, float | None]]:
    """Validate and parse continuous zonal statistic names."""
    if isinstance(stats, (str, bytes)):
        msg = "stats must be a sequence of statistic names, not a single str."
        raise TypeError(msg)

    tokens = list(stats)
    if not tokens:
        msg = "stats must contain at least one statistic name."
        raise ValueError(msg)

    parsed: list[tuple[str, float | None]] = []
    seen: set[str] = set()
    for raw_tok in tokens:
        if not isinstance(raw_tok, str):
            msg = f"Statistic name must be a str, got {type(raw_tok).__name__}."
            raise TypeError(msg)
        name = raw_tok.strip().lower()
        if name in seen:
            continue
        if name in _FIXED_STATS:
            parsed.append((name, None))
            seen.add(name)
            continue

        match = _PERCENTILE_RE.match(name)
        if match is not None:
            q = float(match.group(1))
            if not math.isfinite(q) or not (0.0 <= q <= 100.0):
                msg = f"Percentile statistic {raw_tok!r} must be in [0, 100], got {q}."
                raise ValueError(msg)
            parsed.append((name, q))
            seen.add(name)
            continue

        valid = ", ".join(sorted(_FIXED_STATS))
        msg = (
            f"Unknown statistic {raw_tok!r}. Expected one of: {valid}, "
            "or a percentile token like 'p10', 'p50', 'p90'."
        )
        raise ValueError(msg)

    return parsed


def _pixel_area_hectares(crs: CRS | None, transform: Affine) -> float | None:
    """Compute single-pixel area in hectares for projected CRSs, else ``None``."""
    if crs is None or not crs.is_projected:
        return None
    raw_units = getattr(crs, "linear_units_factor", None)
    if isinstance(raw_units, tuple) and len(raw_units) >= 2:
        factor = float(raw_units[1])
    elif isinstance(raw_units, (int, float)):
        factor = float(raw_units)
    else:
        factor = 1.0
    res_x = abs(float(transform.a))
    res_y = abs(float(transform.e))
    return (res_x * res_y * (factor**2)) / 10_000.0


def _sanitize_class_label(label: str, fallback: int) -> str:
    """Clean a human-readable class name for safe GeoDataFrame column naming."""
    cleaned = re.sub(r"\s+", "_", label.strip())
    return cleaned if cleaned else str(fallback)


def _geom_window(
    geom: Any,
    raster_bounds: tuple[float, float, float, float],
    transform: Affine,
    width: int,
    height: int,
) -> tuple[Window, Affine] | None:
    """Compute a clipped integer pixel window for a single geometry, or ``None``."""
    if geom is None or geom.is_empty:
        return None

    r_left, r_bottom, r_right, r_top = raster_bounds
    g_minx, g_miny, g_maxx, g_maxy = geom.bounds
    if g_maxx < r_left or g_minx > r_right or g_maxy < r_bottom or g_miny > r_top:
        return None

    raw_win = from_bounds(g_minx, g_miny, g_maxx, g_maxy, transform=transform)
    col_start = max(0, math.floor(float(raw_win.col_off)))
    row_start = max(0, math.floor(float(raw_win.row_off)))
    col_stop = min(width, math.ceil(float(raw_win.col_off) + float(raw_win.width)))
    row_stop = min(height, math.ceil(float(raw_win.row_off) + float(raw_win.height)))

    win_w = col_stop - col_start
    win_h = row_stop - row_start
    if win_w <= 0 or win_h <= 0:
        return None

    win = Window(col_start, row_start, win_w, win_h)
    return win, window_transform(win, transform)


def _filter_valid_pixels(
    block: np.ndarray,
    poly_mask: np.ndarray,
    nodata: int | float | None,
) -> np.ndarray:
    """Extract 1D valid raster values inside ``poly_mask``."""
    if isinstance(block, np.ma.MaskedArray):
        raw = np.asarray(block.data)
        invalid = np.array(np.ma.getmaskarray(block), dtype=bool, copy=True)
    else:
        raw = np.asarray(block)
        invalid = np.zeros(raw.shape, dtype=bool)

    if np.issubdtype(raw.dtype, np.floating):
        invalid |= ~np.isfinite(raw)

    if nodata is not None:
        if isinstance(nodata, (float, np.floating)) and math.isnan(float(nodata)):
            if np.issubdtype(raw.dtype, np.floating):
                invalid |= np.isnan(raw)
        else:
            invalid |= raw == nodata

    inside_valid = poly_mask & (~invalid)
    return raw[inside_valid]


def _extract_zone_values_from_dataset(
    src: rasterio.DatasetReader,
    geometries: Sequence[Any],
    *,
    band: int,
    all_touched: bool,
) -> list[np.ndarray]:
    """Read per-polygon valid pixels window-by-window from an open rasterio dataset."""
    r_bounds = array_bounds(src.height, src.width, src.transform)
    results: list[np.ndarray] = []
    empty_dtype = np.dtype(src.dtypes[band - 1])

    for geom in geometries:
        win_info = _geom_window(geom, r_bounds, src.transform, src.width, src.height)
        if win_info is None:
            results.append(np.empty(0, dtype=empty_dtype))
            continue
        win, win_tf = win_info
        block = src.read(band, window=win)
        poly_mask = geometry_mask(
            [geom],
            out_shape=(int(win.height), int(win.width)),
            transform=win_tf,
            invert=True,
            all_touched=all_touched,
        )
        results.append(_filter_valid_pixels(block, poly_mask, src.nodata))

    return results


def _extract_zone_values_from_rasterdata(
    raster: RasterData,
    geometries: Sequence[Any],
    *,
    band: int,
    all_touched: bool,
) -> list[np.ndarray]:
    """Slice per-polygon valid pixels window-by-window from an in-memory RasterData."""
    r_bounds = array_bounds(raster.height, raster.width, raster.transform)
    band_2d = raster.data[band - 1]
    empty_dtype = raster.data.dtype
    results: list[np.ndarray] = []

    for geom in geometries:
        win_info = _geom_window(
            geom, r_bounds, raster.transform, raster.width, raster.height
        )
        if win_info is None:
            results.append(np.empty(0, dtype=empty_dtype))
            continue
        win, win_tf = win_info
        r0 = int(win.row_off)
        c0 = int(win.col_off)
        r1 = r0 + int(win.height)
        c1 = c0 + int(win.width)
        block = band_2d[r0:r1, c0:c1]
        poly_mask = geometry_mask(
            [geom],
            out_shape=(int(win.height), int(win.width)),
            transform=win_tf,
            invert=True,
            all_touched=all_touched,
        )
        results.append(_filter_valid_pixels(block, poly_mask, raster.nodata))

    return results


def zonal_stats(
    raster: RasterInput,
    zones: VectorInput,
    *,
    band: int = 1,
    stats: Sequence[str] = ("count", "mean", "std", "min", "max"),
    categorical: bool = False,
    class_names: Mapping[int, str] | None = None,
    prefix: str = "",
    all_touched: bool = False,
    include_area_ha: bool = True,
    out_path: str | Path | None = None,
    overwrite: bool = True,
) -> gpd.GeoDataFrame:
    """Compute continuous or categorical zonal statistics per polygon zone.

    Extracts pixels window-by-window for each zone bounding box so overlapping
    polygons are computed independently and large rasters on disk are never
    loaded entirely into RAM.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input raster path or in-memory :class:`rsflow.io.RasterData`.
        Never mutated.
    zones : str | Path | geopandas.GeoDataFrame
        Polygon vector file path or ``GeoDataFrame``. Never mutated; the
        returned ``GeoDataFrame`` preserves the original CRS and index.
    band : int, optional
        1-based band index to summarize, by default ``1``.
    stats : Sequence[str], optional
        Statistic names for continuous mode (``categorical=False``). Supported:
        ``"count"``, ``"sum"``, ``"mean"``, ``"std"``, ``"min"``, ``"max"``,
        ``"median"``, ``"majority"``, and dynamic percentiles ``"p<0..100>"``
        (e.g., ``"p10"``, ``"p90"``).
    categorical : bool, optional
        If ``True``, requires an integer raster and computes per-class pixel
        counts and (for projected CRSs when ``include_area_ha=True``) areas in
        hectares, by default ``False``.
    class_names : Mapping[int, str] | None, optional
        Optional mapping from integer class code to human-readable label used
        in categorical column names (``{prefix}class_{label}_count`` /
        ``{prefix}class_{label}_ha``).
    prefix : str, optional
        Optional prefix prepended to all added output column names, by default
        ``""``.
    all_touched : bool, optional
        If ``True``, includes all pixels touched by zone geometries; if
        ``False``, only pixels whose center falls inside the polygon, by
        default ``False``.
    include_area_ha : bool, optional
        In categorical mode, adds per-class hectare area columns when the
        raster CRS is projected, by default ``True``.
    out_path : str | Path | None, optional
        If provided, writes the output ``GeoDataFrame`` via ``to_file``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    geopandas.GeoDataFrame
        Copy of ``zones`` (in its original CRS and index) with zonal statistic
        columns appended. In categorical mode, ``{prefix}majority`` stores the
        dominant integer class code using pandas nullable ``Int64`` (``<NA>``
        when a zone has no valid pixels).
    """
    if isinstance(band, bool) or not isinstance(band, int) or band < 1:
        msg = f"band must be a 1-based positive integer, got {band!r}."
        raise ValueError(msg)

    if out_path is not None and not overwrite and Path(out_path).exists():
        msg = f"Output file already exists and overwrite=False: {out_path}"
        raise FileExistsError(msg)

    parsed_stats: list[tuple[str, float | None]] = []
    if not categorical:
        parsed_stats = _parse_stats(stats)

    if isinstance(zones, gpd.GeoDataFrame):
        result_gdf = zones.copy()
    elif isinstance(zones, (str, Path)):
        result_gdf = gpd.read_file(zones)
    else:
        msg = (
            "Expected str, Path, or GeoDataFrame for zones, "
            f"got {type(zones).__name__}."
        )
        raise TypeError(msg)

    if isinstance(raster, RasterData):
        if band > raster.count:
            msg = (
                f"Band index {band} is out of bounds for raster with "
                f"{raster.count} bands."
            )
            raise ValueError(msg)
        band_dtype = raster.data.dtype
        raster_crs = raster.crs
        raster_transform = raster.transform
        if categorical and not np.issubdtype(band_dtype, np.integer):
            msg = (
                f"categorical=True requires an integer raster dtype, got {band_dtype}."
            )
            raise ValueError(msg)

        work_geoms = (
            result_gdf.geometry.to_crs(raster_crs)
            if len(result_gdf) > 0
            and result_gdf.crs is not None
            and raster_crs is not None
            and result_gdf.crs != raster_crs
            else result_gdf.geometry
        )
        zone_pixels = _extract_zone_values_from_rasterdata(
            raster,
            list(work_geoms),
            band=band,
            all_touched=all_touched,
        )
    elif isinstance(raster, (str, Path)):
        with rasterio.open(raster) as src:
            if band > src.count:
                msg = (
                    f"Band index {band} is out of bounds for raster with "
                    f"{src.count} bands."
                )
                raise ValueError(msg)
            band_dtype = np.dtype(src.dtypes[band - 1])
            raster_crs = src.crs
            raster_transform = src.transform
            if categorical and not np.issubdtype(band_dtype, np.integer):
                msg = (
                    f"categorical=True requires an integer raster dtype, "
                    f"got {band_dtype}."
                )
                raise ValueError(msg)

            work_geoms = (
                result_gdf.geometry.to_crs(raster_crs)
                if len(result_gdf) > 0
                and result_gdf.crs is not None
                and raster_crs is not None
                and result_gdf.crs != raster_crs
                else result_gdf.geometry
            )
            zone_pixels = _extract_zone_values_from_dataset(
                src,
                list(work_geoms),
                band=band,
                all_touched=all_touched,
            )
    else:
        msg = (
            "Expected str, Path, or RasterData for raster, "
            f"got {type(raster).__name__}."
        )
        raise TypeError(msg)

    if not categorical:
        stat_columns: dict[str, list[Any]] = {name: [] for name, _ in parsed_stats}
        for vals in zone_pixels:
            n = int(vals.size)
            if n == 0:
                for name, _ in parsed_stats:
                    stat_columns[name].append(0 if name == "count" else float("nan"))
                continue

            vals_f64 = vals.astype(np.float64, copy=False)
            for name, q in parsed_stats:
                if name == "count":
                    stat_columns[name].append(n)
                elif name == "sum":
                    stat_columns[name].append(float(np.sum(vals_f64)))
                elif name == "mean":
                    stat_columns[name].append(float(np.mean(vals_f64)))
                elif name == "std":
                    stat_columns[name].append(float(np.std(vals_f64)))
                elif name == "min":
                    stat_columns[name].append(float(np.min(vals_f64)))
                elif name == "max":
                    stat_columns[name].append(float(np.max(vals_f64)))
                elif name == "median":
                    stat_columns[name].append(float(np.median(vals_f64)))
                elif name == "majority":
                    uniq, cnts = np.unique(vals_f64, return_counts=True)
                    stat_columns[name].append(float(uniq[int(np.argmax(cnts))]))
                elif q is not None:
                    stat_columns[name].append(float(np.percentile(vals_f64, q)))

        for name, _ in parsed_stats:
            col = f"{prefix}{name}"
            col_dtype = "int64" if name == "count" else "float64"
            result_gdf[col] = pd.Series(
                stat_columns[name], index=result_gdf.index, dtype=col_dtype
            )
    else:
        per_zone_counts: list[dict[int, int]] = []
        total_counts: list[int] = []
        majorities: list[int | None] = []
        observed_classes: set[int] = set()

        for vals in zone_pixels:
            n = int(vals.size)
            total_counts.append(n)
            if n == 0:
                per_zone_counts.append({})
                majorities.append(None)
                continue
            uniq, cnts = np.unique(
                vals.astype(np.int64, copy=False), return_counts=True
            )
            cmap = {int(k): int(v) for k, v in zip(uniq, cnts, strict=True)}
            per_zone_counts.append(cmap)
            observed_classes.update(cmap.keys())
            majorities.append(int(uniq[int(np.argmax(cnts))]))

        if class_names is not None:
            observed_classes.update(int(k) for k in class_names)
        sorted_classes = sorted(observed_classes)

        pixel_area_ha = (
            _pixel_area_hectares(raster_crs, raster_transform)
            if include_area_ha
            else None
        )

        result_gdf[f"{prefix}count"] = pd.Series(
            total_counts, index=result_gdf.index, dtype="int64"
        )
        result_gdf[f"{prefix}majority"] = pd.Series(
            majorities, index=result_gdf.index, dtype="Int64"
        )

        for cls in sorted_classes:
            label = (
                _sanitize_class_label(str(class_names[cls]), cls)
                if class_names is not None and cls in class_names
                else str(cls)
            )
            cls_counts = [cmap.get(cls, 0) for cmap in per_zone_counts]
            result_gdf[f"{prefix}class_{label}_count"] = pd.Series(
                cls_counts, index=result_gdf.index, dtype="int64"
            )
            if pixel_area_ha is not None:
                cls_ha = [c * pixel_area_ha for c in cls_counts]
                result_gdf[f"{prefix}class_{label}_ha"] = pd.Series(
                    cls_ha, index=result_gdf.index, dtype="float64"
                )

    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        result_gdf.to_file(out)

    return result_gdf
