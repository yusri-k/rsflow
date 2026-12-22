"""Multi-raster spatial grid alignment utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from rasterio.enums import Resampling
from rasterio.warp import reproject

from rsflow.io import RasterData, read_raster, write_raster

RasterInput: TypeAlias = str | Path | RasterData


def _load_raster(raster: RasterInput) -> RasterData:
    """Load a raster path or return an existing :class:`RasterData` instance."""
    if isinstance(raster, RasterData):
        return raster
    if isinstance(raster, (str, Path)):
        return read_raster(raster)
    msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
    raise TypeError(msg)


def _resolve_resampling(resampling: str | Resampling) -> Resampling:
    """Resolve a case-insensitive resampling name or enum into ``Resampling``."""
    if isinstance(resampling, Resampling):
        return resampling
    if isinstance(resampling, str):
        key = resampling.strip().lower()
        member = Resampling.__members__.get(key)
        if member is None:
            valid = ", ".join(sorted(Resampling.__members__))
            msg = f"Unknown resampling method {resampling!r}. Valid options: {valid}."
            raise ValueError(msg)
        return member
    msg = (
        "resampling must be a str or rasterio.enums.Resampling, "
        f"got {type(resampling).__name__}."
    )
    raise TypeError(msg)


def _is_nan(value: int | float | None) -> bool:
    """Return True if value is a floating-point NaN."""
    return isinstance(value, (float, np.floating)) and math.isnan(float(value))


def _nodata_equal(a: int | float | None, b: int | float | None) -> bool:
    """Compare two NoData values, treating two NaNs as equal."""
    if a is None or b is None:
        return a is b
    if _is_nan(a) and _is_nan(b):
        return True
    return bool(a == b)


def _validate_nodata_for_dtype(
    nodata: int | float | None,
    dtype: np.dtype[Any],
) -> None:
    """Validate that ``nodata`` can be represented safely by ``dtype``."""
    if nodata is None:
        return

    if np.issubdtype(dtype, np.integer):
        if _is_nan(nodata) or (
            isinstance(nodata, (float, np.floating)) and math.isinf(float(nodata))
        ):
            msg = (
                f"Cannot use non-finite nodata {nodata!r} with integer dtype "
                f"{dtype!s}. Specify a valid integer dst_nodata or cast the "
                "source raster to a floating-point dtype."
            )
            raise ValueError(msg)
        if isinstance(nodata, (float, np.floating)) and not float(nodata).is_integer():
            msg = (
                f"Cannot use non-integer nodata {nodata!r} with integer dtype "
                f"{dtype!s}."
            )
            raise ValueError(msg)
        info = np.iinfo(dtype)
        if nodata < info.min or nodata > info.max:
            msg = (
                f"nodata value {nodata!r} is out of range for dtype {dtype!s} "
                f"[{info.min}, {info.max}]."
            )
            raise ValueError(msg)


def _build_unique_out_path(
    out_dir: Path,
    source: RasterInput,
    index: int,
    used_names: set[str],
) -> Path:
    """Generate a unique aligned output filename inside ``out_dir``."""
    base_stem = (
        Path(source).stem if isinstance(source, (str, Path)) else f"raster_{index}"
    )
    candidate = f"{base_stem}_aligned.tif"
    suffix = 1
    while candidate in used_names:
        candidate = f"{base_stem}_{suffix}_aligned.tif"
        suffix += 1
    used_names.add(candidate)
    return out_dir / candidate


def align_to_reference(
    source: RasterInput,
    reference: RasterInput,
    *,
    resampling: str | Resampling = "bilinear",
    dst_nodata: int | float | None = None,
    out_path: str | Path | None = None,
    overwrite: bool = True,
) -> RasterData:
    """Align a raster to match the CRS, transform, and dimensions of a reference.

    Parameters
    ----------
    source : str | Path | RasterData
        Source raster to align.
    reference : str | Path | RasterData
        Reference raster defining the target grid (``crs``, ``transform``,
        ``height``, and ``width``).
    resampling : str | rasterio.enums.Resampling, optional
        Resampling method used during reprojection (case-insensitive string or
        ``Resampling`` enum), by default ``"bilinear"``.
    dst_nodata : int | float | None, optional
        NoData value for the aligned raster. Defaults to ``source.nodata``.
        Must be representable by ``source.data.dtype`` (for example, ``np.nan``
        raises :class:`ValueError` on integer rasters).
    out_path : str | Path | None, optional
        If provided, writes the aligned raster to this path via
        :func:`rsflow.io.write_raster`.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Aligned 3D raster with ``crs``, ``transform``, ``height``, and ``width``
        matching ``reference`` while preserving ``source.descriptions``.
    """
    resampling_enum = _resolve_resampling(resampling)
    src_raster = _load_raster(source)
    ref_raster = _load_raster(reference)

    if src_raster.crs is None:
        msg = "source raster must define a CRS before alignment."
        raise ValueError(msg)
    if ref_raster.crs is None:
        msg = "reference raster must define a CRS before alignment."
        raise ValueError(msg)

    effective_nodata = dst_nodata if dst_nodata is not None else src_raster.nodata
    _validate_nodata_for_dtype(effective_nodata, src_raster.data.dtype)

    same_grid = (
        src_raster.crs == ref_raster.crs
        and src_raster.transform == ref_raster.transform
        and src_raster.height == ref_raster.height
        and src_raster.width == ref_raster.width
    )
    same_nodata = dst_nodata is None or _nodata_equal(dst_nodata, src_raster.nodata)

    if same_grid and same_nodata:
        aligned_data: np.ndarray = src_raster.data.copy()
    else:
        if isinstance(src_raster.data, np.ma.MaskedArray):
            fill_val = (
                src_raster.nodata
                if src_raster.nodata is not None
                else (
                    effective_nodata
                    if effective_nodata is not None
                    else src_raster.data.fill_value
                )
            )
            src_array = np.asarray(src_raster.data.filled(fill_val))
            src_nodata_for_warp: int | float | None = (
                src_raster.nodata if src_raster.nodata is not None else fill_val
            )
        else:
            src_array = np.asarray(src_raster.data)
            src_nodata_for_warp = src_raster.nodata

        dst_shape = (src_raster.count, ref_raster.height, ref_raster.width)
        if effective_nodata is not None:
            dst_array = np.full(dst_shape, effective_nodata, dtype=src_array.dtype)
        else:
            dst_array = np.zeros(dst_shape, dtype=src_array.dtype)

        for band_idx in range(src_raster.count):
            reproject(
                source=src_array[band_idx],
                destination=dst_array[band_idx],
                src_transform=src_raster.transform,
                src_crs=src_raster.crs,
                src_nodata=src_nodata_for_warp,
                dst_transform=ref_raster.transform,
                dst_crs=ref_raster.crs,
                dst_nodata=effective_nodata,
                resampling=resampling_enum,
            )
        aligned_data = dst_array

    out_profile: dict[str, Any] = dict(src_raster.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        crs=ref_raster.crs,
        transform=ref_raster.transform,
        height=ref_raster.height,
        width=ref_raster.width,
        count=src_raster.count,
        dtype=str(aligned_data.dtype),
        nodata=effective_nodata,
    )

    result = RasterData(
        data=aligned_data,
        profile=out_profile,
        crs=ref_raster.crs,
        transform=ref_raster.transform,
        nodata=effective_nodata,
        descriptions=src_raster.descriptions,
    )

    if out_path is not None:
        write_raster(
            out_path,
            result.data,
            result.profile,
            nodata=result.nodata,
            descriptions=result.descriptions or None,
            overwrite=overwrite,
        )

    return result


def align_rasters(
    sources: Sequence[RasterInput],
    reference: RasterInput | None = None,
    *,
    resampling: str | Resampling | Sequence[str | Resampling] = "bilinear",
    dst_nodata: int | float | None = None,
    out_dir: str | Path | None = None,
    overwrite: bool = True,
) -> list[RasterData]:
    """Align a sequence of rasters onto a single common reference grid.

    Parameters
    ----------
    sources : Sequence[str | Path | RasterData]
        Non-empty sequence of rasters to align.
    reference : str | Path | RasterData | None, optional
        Target reference raster. If ``None``, ``sources[0]`` defines the
        reference grid.
    resampling : str | Resampling | Sequence[str | Resampling], optional
        Single resampling method applied to all rasters, or a sequence matching
        ``len(sources)`` for per-raster resampling (e.g. ``"bilinear"`` for
        reflectance bands and ``"nearest"`` for categorical masks).
    dst_nodata : int | float | None, optional
        Optional NoData value applied to aligned outputs. Defaults to each
        source raster's own ``nodata``.
    out_dir : str | Path | None, optional
        If provided, saves each aligned raster to a uniquely named GeoTIFF in
        this directory.
    overwrite : bool, optional
        Whether to overwrite existing files in ``out_dir``, by default ``True``.

    Returns
    -------
    list[RasterData]
        Aligned rasters sharing identical ``crs``, ``transform``, ``height``,
        and ``width`` with ``reference``.
    """
    if len(sources) == 0:
        msg = "sources must contain at least one raster."
        raise ValueError(msg)

    resampling_list: list[Resampling]
    if isinstance(resampling, (str, Resampling)):
        resolved = _resolve_resampling(resampling)
        resampling_list = [resolved] * len(sources)
    else:
        raw_seq = list(resampling)
        if len(raw_seq) != len(sources):
            msg = (
                f"Length of resampling ({len(raw_seq)}) must match "
                f"number of sources ({len(sources)})."
            )
            raise ValueError(msg)
        resampling_list = [_resolve_resampling(item) for item in raw_seq]

    ref_raster = _load_raster(sources[0] if reference is None else reference)
    out_dir_path = Path(out_dir) if out_dir is not None else None
    used_names: set[str] = set()

    aligned_list: list[RasterData] = []
    for idx, src in enumerate(sources):
        src_input: RasterInput = ref_raster if (reference is None and idx == 0) else src
        target_path = (
            _build_unique_out_path(out_dir_path, src, idx, used_names)
            if out_dir_path is not None
            else None
        )
        aligned = align_to_reference(
            src_input,
            ref_raster,
            resampling=resampling_list[idx],
            dst_nodata=dst_nodata,
            out_path=target_path,
            overwrite=overwrite,
        )
        aligned_list.append(aligned)

    return aligned_list
