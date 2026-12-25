"""Vectorization utilities for converting categorical rasters to vector polygons."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.crs import CRS
from rasterio.features import shapes as rasterio_shapes
from shapely.geometry import shape as shapely_shape

from rsflow._internal import RasterInput, check_overwrite, get_pixel_area_ha
from rsflow.io.raster import RasterData, read_raster

_SHAPES_SUPPORTED_DTYPES = (np.uint8, np.int16, np.uint16, np.int32)


def _build_empty_gdf(
    *,
    value_col: str,
    label_col: str,
    include_label: bool,
    include_area_ha: bool,
    crs: CRS | None,
) -> gpd.GeoDataFrame:
    """Create an empty GeoDataFrame matching the requested output column schema."""
    columns: dict[str, Any] = {value_col: pd.Series(dtype="int64")}
    if include_label:
        columns[label_col] = pd.Series(dtype="object")
    if include_area_ha:
        columns["area_ha"] = pd.Series(dtype="float64")
    return gpd.GeoDataFrame(
        columns,
        geometry=gpd.GeoSeries([], crs=crs),
        crs=crs,
    )


def _save_vector_output(
    gdf: gpd.GeoDataFrame,
    out_path: str | Path | None,
    *,
    layer: str | None = None,
) -> None:
    """Write ``gdf`` to disk, creating parent directories when needed."""
    if out_path is None:
        return
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if layer is not None:
        gdf.to_file(dst, layer=layer)
    else:
        gdf.to_file(dst)


def _resolve_int_nodata(
    nodata: int | None,
    src_nodata: int | float | None,
) -> int | None:
    """Determine integer NoData sentinel from explicit argument or raster metadata."""
    if nodata is not None:
        return int(nodata)
    if src_nodata is None:
        return None
    if isinstance(src_nodata, (int, np.integer)) and not isinstance(src_nodata, bool):
        return int(src_nodata)
    if (
        isinstance(src_nodata, (float, np.floating))
        and math.isfinite(float(src_nodata))
        and float(src_nodata).is_integer()
    ):
        return int(src_nodata)
    return None


def polygonize_raster(
    raster: RasterInput,
    *,
    band: int = 1,
    connectivity: Literal[4, 8] = 4,
    nodata: int | None = None,
    classes: Sequence[int] | None = None,
    class_names: Mapping[int, str] | None = None,
    value_col: str = "class_id",
    label_col: str = "class_name",
    dissolve: bool = False,
    include_area_ha: bool = True,
    min_area_ha: float | None = None,
    simplify_tolerance: float | None = None,
    out_path: str | Path | None = None,
    layer: str | None = None,
    overwrite: bool = True,
) -> gpd.GeoDataFrame:
    """Convert a categorical integer raster band into vector polygons.

    Extracts connected raster regions via :func:`rasterio.features.shapes` and
    applies post-extraction operations in a deterministic order:

    1. Filter polygons with area ``< min_area_ha`` (before ``dissolve`` so
       small isolated polygons are removed rather than absorbed into
       ``MultiPolygon`` geometries).
    2. Dissolve polygons by ``value_col`` when ``dissolve=True``.
    3. Simplify geometries with topology preservation when
       ``simplify_tolerance`` is provided.
    4. Attach human-readable ``label_col`` when ``class_names`` is provided.
    5. Compute final ``area_ha`` on the post-processed geometries when
       ``include_area_ha=True`` and the raster uses a projected CRS.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input integer categorical raster (e.g., land-cover map, cluster map,
        thematic change output, or binary mask). Never mutated. When a path is
        given, only the requested ``band`` is read from disk.
    band : int, optional
        1-based band index to polygonize, by default ``1``.
    connectivity : {4, 8}, optional
        Pixel connectivity used to trace polygon boundaries (4-way orthogonal
        or 8-way including diagonals), by default ``4``.
    nodata : int | None, optional
        Integer NoData value to exclude from polygonization. Defaults to
        ``raster.nodata`` when available.
    classes : Sequence[int] | None, optional
        Optional subset of integer class codes to extract; all other values
        are ignored.
    class_names : Mapping[int, str] | None, optional
        Optional mapping from integer class code to string label added under
        ``label_col``. Unmapped codes default to ``str(code)``.
    value_col : str, optional
        Output integer class-code column name, by default ``"class_id"``.
    label_col : str, optional
        Output class-label column name used when ``class_names`` is provided,
        by default ``"class_name"``.
    dissolve : bool, optional
        If ``True``, merges all polygons sharing the same class code into one
        feature per class via ``GeoDataFrame.dissolve``, by default ``False``.
    include_area_ha : bool, optional
        If ``True`` and the raster CRS is projected, includes an ``"area_ha"``
        column computed on the final geometries, by default ``True``.
    min_area_ha : float | None, optional
        Optional minimum polygon area threshold in hectares (``>= 0.0``)
        applied before ``dissolve``. Requires a projected CRS.
    simplify_tolerance : float | None, optional
        Optional Douglas-Peucker simplification tolerance (``> 0.0``) in CRS
        units with ``preserve_topology=True``.
    out_path : str | Path | None, optional
        If provided, writes the output ``GeoDataFrame`` to disk (e.g.,
        ``.gpkg`` or ``.geojson``) via ``GeoDataFrame.to_file``.
    layer : str | None, optional
        Optional layer name forwarded to ``GeoDataFrame.to_file`` (useful for
        GeoPackage outputs).
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    geopandas.GeoDataFrame
        Polygon ``GeoDataFrame`` in the raster's CRS with ordered columns
        ``[value_col, (label_col), ("area_ha"), "geometry"]``. Returns a valid
        empty ``GeoDataFrame`` with the same schema and CRS if no valid
        polygons remain.
    """
    check_overwrite(out_path, overwrite)

    if isinstance(band, bool) or not isinstance(band, int) or band < 1:
        msg = f"band must be a 1-based positive integer, got {band!r}."
        raise ValueError(msg)

    if isinstance(connectivity, bool) or connectivity not in (4, 8):
        msg = f"connectivity must be 4 or 8, got {connectivity!r}."
        raise ValueError(msg)

    if nodata is not None and (isinstance(nodata, bool) or not isinstance(nodata, int)):
        msg = f"nodata must be an integer or None, got {nodata!r}."
        raise ValueError(msg)

    if min_area_ha is not None:
        if (
            isinstance(min_area_ha, bool)
            or not isinstance(min_area_ha, (int, float))
            or not math.isfinite(float(min_area_ha))
            or float(min_area_ha) < 0.0
        ):
            msg = f"min_area_ha must be a finite number >= 0.0, got {min_area_ha!r}."
            raise ValueError(msg)

    if simplify_tolerance is not None:
        if (
            isinstance(simplify_tolerance, bool)
            or not isinstance(simplify_tolerance, (int, float))
            or not math.isfinite(float(simplify_tolerance))
            or float(simplify_tolerance) <= 0.0
        ):
            msg = (
                "simplify_tolerance must be a finite number > 0.0, "
                f"got {simplify_tolerance!r}."
            )
            raise ValueError(msg)

    if not isinstance(value_col, str) or not value_col.strip():
        msg = f"value_col must be a non-empty string, got {value_col!r}."
        raise ValueError(msg)

    if class_names is not None:
        if not isinstance(label_col, str) or not label_col.strip():
            msg = f"label_col must be a non-empty string, got {label_col!r}."
            raise ValueError(msg)
        if label_col == value_col:
            msg = f"label_col ({label_col!r}) must differ from value_col."
            raise ValueError(msg)

    class_list: list[int] | None = None
    if classes is not None:
        if isinstance(classes, (str, bytes)):
            msg = "classes must be a sequence of integers, not str."
            raise TypeError(msg)
        raw_classes = list(classes)
        if not raw_classes:
            msg = "classes must contain at least one integer class code."
            raise ValueError(msg)
        class_list = []
        for cls in raw_classes:
            if isinstance(cls, bool) or not isinstance(cls, (int, np.integer)):
                msg = f"Each entry in classes must be an integer, got {cls!r}."
                raise ValueError(msg)
            class_list.append(int(cls))

    if isinstance(raster, RasterData):
        if band > raster.count:
            msg = (
                f"Band index {band} is out of bounds for raster with "
                f"{raster.count} bands."
            )
            raise ValueError(msg)
        band_slice = raster.data[band - 1]
        raster_crs = raster.crs
        raster_transform = raster.transform
        src_nodata = raster.nodata
    elif isinstance(raster, (str, Path)):
        try:
            loaded = read_raster(raster, bands=band)
        except IndexError as exc:
            msg = f"Band index {band} is out of bounds for raster {raster!r}."
            raise ValueError(msg) from exc
        band_slice = loaded.data[0]
        raster_crs = loaded.crs
        raster_transform = loaded.transform
        src_nodata = loaded.nodata
    else:
        msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
        raise TypeError(msg)

    if isinstance(band_slice, np.ma.MaskedArray):
        raw = np.asarray(band_slice.data)
        masked_invalid = np.array(np.ma.getmaskarray(band_slice), dtype=bool, copy=True)
    else:
        raw = np.asarray(band_slice)
        masked_invalid = np.zeros(raw.shape, dtype=bool)

    if not np.issubdtype(raw.dtype, np.integer):
        msg = (
            f"polygonize_raster requires an integer categorical raster dtype, "
            f"got {raw.dtype}. Convert or classify continuous float rasters first."
        )
        raise ValueError(msg)

    area_factor_ha = get_pixel_area_ha(raster_crs, (1.0, 1.0))
    is_projected = area_factor_ha is not None
    if min_area_ha is not None and not is_projected:
        msg = (
            "min_area_ha requires a projected CRS with linear horizontal units; "
            "got geographic or undefined CRS."
        )
        raise ValueError(msg)

    include_label = class_names is not None
    emit_area_ha = include_area_ha and is_projected

    effective_nodata = _resolve_int_nodata(nodata, src_nodata)
    valid_mask = ~masked_invalid
    if effective_nodata is not None:
        valid_mask &= raw != effective_nodata
    if class_list is not None:
        valid_mask &= np.isin(raw, class_list)

    if not np.any(valid_mask):
        empty_gdf = _build_empty_gdf(
            value_col=value_col,
            label_col=label_col,
            include_label=include_label,
            include_area_ha=emit_area_ha,
            crs=raster_crs,
        )
        _save_vector_output(empty_gdf, out_path, layer=layer)
        return empty_gdf

    if raw.dtype in _SHAPES_SUPPORTED_DTYPES:
        src_band = np.ascontiguousarray(raw)
    else:
        valid_vals = raw[valid_mask]
        i32 = np.iinfo(np.int32)
        vmin = int(valid_vals.min())
        vmax = int(valid_vals.max())
        if vmin < int(i32.min) or vmax > int(i32.max):
            msg = (
                f"Valid raster class values [{vmin}, {vmax}] exceed int32 range "
                "supported by rasterio.features.shapes."
            )
            raise ValueError(msg)
        src_band = np.ascontiguousarray(np.where(valid_mask, raw, 0).astype(np.int32))

    geoms: list[Any] = []
    vals: list[int] = []
    for geom_dict, val in rasterio_shapes(
        src_band,
        mask=valid_mask,
        connectivity=connectivity,
        transform=raster_transform,
    ):
        geoms.append(shapely_shape(geom_dict))
        vals.append(int(val))

    if not geoms:
        empty_gdf = _build_empty_gdf(
            value_col=value_col,
            label_col=label_col,
            include_label=include_label,
            include_area_ha=emit_area_ha,
            crs=raster_crs,
        )
        _save_vector_output(empty_gdf, out_path, layer=layer)
        return empty_gdf

    gdf = gpd.GeoDataFrame(
        {value_col: pd.Series(vals, dtype="int64")},
        geometry=geoms,
        crs=raster_crs,
    )

    # 1. Area threshold filtering BEFORE dissolve
    if min_area_ha is not None and area_factor_ha is not None:
        keep = (gdf.geometry.area * area_factor_ha) >= float(min_area_ha)
        gdf = gdf.loc[keep].copy()
        if gdf.empty:
            empty_gdf = _build_empty_gdf(
                value_col=value_col,
                label_col=label_col,
                include_label=include_label,
                include_area_ha=emit_area_ha,
                crs=raster_crs,
            )
            _save_vector_output(empty_gdf, out_path, layer=layer)
            return empty_gdf

    # 2. Dissolve polygons per class
    if dissolve:
        gdf = gdf.dissolve(by=value_col, as_index=False)
        gdf[value_col] = gdf[value_col].astype("int64")

    # 3. Topology-preserving simplification
    if simplify_tolerance is not None:
        gdf["geometry"] = gdf.geometry.simplify(
            float(simplify_tolerance), preserve_topology=True
        )

    # 4. Attach class labels
    if class_names is not None:
        gdf[label_col] = [
            str(class_names.get(int(v), str(int(v)))) for v in gdf[value_col]
        ]

    # 5. Compute final hectare areas on post-processed geometries
    if emit_area_ha and area_factor_ha is not None:
        gdf["area_ha"] = (gdf.geometry.area * area_factor_ha).astype("float64")

    # 6. Deterministic column order and clean index
    ordered_cols = [value_col]
    if include_label:
        ordered_cols.append(label_col)
    if emit_area_ha:
        ordered_cols.append("area_ha")
    ordered_cols.append("geometry")

    gdf = gdf[ordered_cols].reset_index(drop=True)
    _save_vector_output(gdf, out_path, layer=layer)
    return gdf
