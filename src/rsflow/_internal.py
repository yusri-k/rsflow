"""Private shared internal helpers for rsflow submodules.

Not part of the public API; do not import directly in user code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

import numpy as np
from rasterio.crs import CRS

from rsflow.io.raster import RasterData, read_raster, write_cog, write_raster

RasterInput: TypeAlias = str | Path | RasterData


def load_raster(raster: RasterInput) -> RasterData:
    """Load a raster path or return an existing :class:`RasterData` instance."""
    if isinstance(raster, RasterData):
        return raster
    if isinstance(raster, (str, Path)):
        return read_raster(raster)
    msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
    raise TypeError(msg)


def check_overwrite(path: str | Path | None, overwrite: bool) -> Path | None:
    """Validate ``overwrite`` upfront and return resolved ``Path`` or ``None``."""
    if path is None:
        return None
    resolved = Path(path)
    if not overwrite and resolved.exists():
        msg = f"Output file already exists and overwrite=False: {path}"
        raise FileExistsError(msg)
    return resolved


def save_raster_output(
    raster: RasterData,
    out_path: str | Path | None,
    *,
    cog: bool = False,
    overwrite: bool = True,
) -> Path | None:
    """Save a :class:`RasterData` as GeoTIFF or COG when ``out_path`` is set."""
    if out_path is None:
        return None
    descriptions = (
        raster.descriptions if any(d is not None for d in raster.descriptions) else None
    )
    if cog:
        return write_cog(
            out_path,
            raster.data,
            raster.profile,
            nodata=raster.nodata,
            descriptions=descriptions,
            overwrite=overwrite,
        )
    return write_raster(
        out_path,
        raster.data,
        raster.profile,
        nodata=raster.nodata,
        descriptions=descriptions,
        overwrite=overwrite,
    )


def resolve_band_indices(
    raster: RasterData,
    bands: Sequence[int | str] | None,
) -> list[int]:
    """Resolve 1-based band indices or case-insensitive names to 0-based indices."""
    if bands is None:
        return list(range(raster.count))
    if isinstance(bands, (str, bytes)):
        msg = "bands must be a sequence of 1-based ints or band name strings, not str."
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


def extract_band_valid_mask(
    raster: RasterData,
    band_idx0: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a 2D ``float64`` band array and 2D boolean valid-pixel mask."""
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


def get_pixel_area_ha(
    crs: CRS | None,
    res: tuple[float, float],
) -> float | None:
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
    res_x, res_y = res
    return (abs(float(res_x) * float(res_y)) * (factor**2)) / 10_000.0
