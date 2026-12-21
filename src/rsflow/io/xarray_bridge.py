"""Optional lazy bridge between :class:`RasterData` and ``xarray.DataArray``."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from rasterio import Affine

from rsflow.io.raster import RasterData


def _require_xarray() -> tuple[Any, Any]:
    """Lazily import optional ``xarray`` and ``rioxarray`` dependencies."""
    try:
        import rioxarray
        import xarray as xr
    except ImportError as exc:
        msg = (
            "Optional dependencies 'xarray' and 'rioxarray' are required for "
            'xarray interoperability. Install them with: pip install "rsflow[xarray]"'
        )
        raise ImportError(msg) from exc
    return xr, rioxarray


def to_xarray(
    raster: RasterData,
    *,
    dims: tuple[str, str, str] = ("band", "y", "x"),
    band_names: Sequence[str] | None = None,
) -> Any:
    """Convert a :class:`RasterData` object into a georeferenced ``xarray.DataArray``.

    Parameters
    ----------
    raster : RasterData
        Source raster container.
    dims : tuple[str, str, str], optional
        Dimension names ordered as ``(band_dim, y_dim, x_dim)``, by default
        ``("band", "y", "x")``.
    band_names : Sequence[str] | None, optional
        Explicit band coordinate labels. If ``None``, uses ``raster.descriptions``
        when all entries are non-empty strings, otherwise 1-based integers
        ``[1, ..., count]``.

    Returns
    -------
    xarray.DataArray
        3D DataArray with pixel-center spatial coordinates and ``.rio`` metadata.
    """
    xr, _ = _require_xarray()

    if len(dims) != 3 or len(set(dims)) != 3 or any(not d for d in dims):
        msg = f"dims must be a 3-tuple of unique non-empty names, got {dims!r}."
        raise ValueError(msg)

    a, b, c, d, e, f = raster.transform[:6]
    if b != 0 or d != 0:
        msg = (
            "Cannot construct 1D x/y coordinates for a rotated or sheared "
            f"affine transform: {raster.transform!r}."
        )
        raise ValueError(msg)

    arr = raster.data
    if isinstance(arr, np.ma.MaskedArray):
        if raster.nodata is not None:
            arr = np.asarray(arr.filled(raster.nodata))
        elif np.issubdtype(arr.dtype, np.floating):
            arr = np.asarray(arr.filled(np.nan))
        else:
            arr = np.asarray(arr.filled())
    else:
        arr = np.asarray(arr)

    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]

    count, height, width = arr.shape
    x_coords = c + (np.arange(width, dtype=np.float64) + 0.5) * a
    y_coords = f + (np.arange(height, dtype=np.float64) + 0.5) * e

    band_coords: list[str] | list[int]
    if band_names is not None:
        if len(band_names) != count:
            msg = (
                f"Length of band_names ({len(band_names)}) must match "
                f"band count ({count})."
            )
            raise ValueError(msg)
        band_coords = [str(name) for name in band_names]
    elif len(raster.descriptions) == count and all(
        isinstance(desc, str) and len(desc) > 0 for desc in raster.descriptions
    ):
        band_coords = [str(desc) for desc in raster.descriptions]
    else:
        band_coords = list(range(1, count + 1))

    band_dim, y_dim, x_dim = dims
    da = xr.DataArray(
        arr,
        dims=dims,
        coords={
            band_dim: band_coords,
            y_dim: y_coords,
            x_dim: x_coords,
        },
    )
    da = da.rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim)
    da = da.rio.write_transform(raster.transform)
    if raster.crs is not None:
        da = da.rio.write_crs(raster.crs)
    if raster.nodata is not None:
        da = da.rio.write_nodata(raster.nodata)
    return da


def from_xarray(data_array: Any) -> RasterData:
    """Convert a 2D or 3D georeferenced ``xarray.DataArray`` into :class:`RasterData`.

    Parameters
    ----------
    data_array : xarray.DataArray
        Input 2D ``(y, x)`` or 3D ``(band, y, x)`` DataArray with valid
        ``rioxarray`` spatial metadata.

    Returns
    -------
    RasterData
        3D ``(count, height, width)`` raster container with standard GeoTIFF
        profile metadata.
    """
    xr, _ = _require_xarray()

    if not isinstance(data_array, xr.DataArray):
        msg = f"Expected an xarray.DataArray, got {type(data_array).__name__}."
        raise TypeError(msg)

    if data_array.ndim not in (2, 3):
        msg = (
            "DataArray must be 2D (y, x) or 3D (band, y, x), "
            f"got {data_array.ndim}D with dims {data_array.dims!r}."
        )
        raise ValueError(msg)

    try:
        x_dim = data_array.rio.x_dim
        y_dim = data_array.rio.y_dim
    except Exception as exc:
        msg = (
            "Could not determine spatial dimensions via .rio accessor. "
            "Ensure the DataArray has valid x/y dimensions."
        )
        raise ValueError(msg) from exc

    if x_dim not in data_array.dims or y_dim not in data_array.dims:
        msg = (
            f"Spatial dimensions ({y_dim!r}, {x_dim!r}) not found in "
            f"DataArray dims {data_array.dims!r}."
        )
        raise ValueError(msg)

    try:
        transform = data_array.rio.transform()
    except Exception as exc:
        msg = "Could not determine a valid affine transform from DataArray."
        raise ValueError(msg) from exc

    if not isinstance(transform, Affine) or any(
        math.isnan(float(v)) or math.isinf(float(v)) for v in transform[:6]
    ):
        msg = f"Invalid affine transform on DataArray: {transform!r}."
        raise ValueError(msg)

    a, b, _, d, e, _ = transform[:6]
    if (a == 0 and b == 0) or (d == 0 and e == 0):
        msg = f"Degenerate affine transform with zero scale: {transform!r}."
        raise ValueError(msg)

    descriptions: tuple[str | None, ...] = ()
    if data_array.ndim == 2:
        ordered = data_array.transpose(y_dim, x_dim)
        arr = np.asarray(ordered.values)[np.newaxis, :, :]
    else:
        non_spatial = [dim for dim in data_array.dims if dim not in (y_dim, x_dim)]
        if len(non_spatial) != 1:
            msg = (
                "Expected exactly one non-spatial band dimension in 3D DataArray, "
                f"got {non_spatial!r}."
            )
            raise ValueError(msg)
        band_dim = non_spatial[0]
        ordered = data_array.transpose(band_dim, y_dim, x_dim)
        arr = np.asarray(ordered.values)
        if band_dim in ordered.coords:
            band_vals = ordered.coords[band_dim].values.tolist()
            if band_vals and all(isinstance(v, str) and len(v) > 0 for v in band_vals):
                descriptions = tuple(band_vals)

    crs = data_array.rio.crs
    raw_nodata = data_array.rio.nodata
    nodata: int | float | None = (
        raw_nodata.item() if isinstance(raw_nodata, np.generic) else raw_nodata
    )

    profile: dict[str, Any] = {
        "driver": "GTiff",
        "dtype": str(arr.dtype),
        "nodata": nodata,
        "width": int(arr.shape[2]),
        "height": int(arr.shape[1]),
        "count": int(arr.shape[0]),
        "crs": crs,
        "transform": transform,
    }

    return RasterData(
        data=arr,
        profile=profile,
        crs=crs,
        transform=transform,
        nodata=nodata,
        descriptions=descriptions,
    )
