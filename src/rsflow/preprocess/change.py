"""Multi-temporal change detection and radiometric histogram matching utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

from rsflow.io import RasterData, read_raster, write_raster
from rsflow.preprocess.align import align_to_reference

RasterInput: TypeAlias = str | Path | RasterData


def _load_raster(raster: RasterInput) -> RasterData:
    """Load a raster path or return an existing :class:`RasterData` instance."""
    if isinstance(raster, RasterData):
        return raster
    if isinstance(raster, (str, Path)):
        return read_raster(raster)
    msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
    raise TypeError(msg)


def _resolve_band_indices(
    raster: RasterData,
    bands: Sequence[int | str] | None,
) -> list[int]:
    """Resolve 1-based band indices or band names to 0-based indices."""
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


def hist_match(
    source: RasterInput,
    reference: RasterInput,
    *,
    bands: Sequence[int | str] | None = None,
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    overwrite: bool = True,
) -> RasterData:
    """Match the per-band empirical CDF of ``source`` to ``reference``.

    Radiometrically harmonizes multi-date scenes or adjacent tiles using exact
    NumPy empirical CDF interpolation. ``source`` and ``reference`` do not need
    to share the same spatial dimensions, CRS, or transform.

    Parameters
    ----------
    source : str | Path | RasterData
        Source raster to radiometrically adjust. Never mutated.
    reference : str | Path | RasterData
        Reference raster defining target per-band distributions. Never mutated.
    bands : Sequence[int | str] | None, optional
        Optional subset of 1-based band indices or case-insensitive band names
        to match from both ``source`` and ``reference``. If ``None``, all bands
        are matched (requires ``source.count == reference.count``).
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``source.nodata`` if defined, otherwise
        ``np.nan``.
    out_path : str | Path | None, optional
        If provided, writes the matched raster via
        :func:`rsflow.io.write_raster`.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Radiometrically matched 3D ``float32`` raster on ``source``'s grid.
    """
    src_raster = _load_raster(source)
    ref_raster = _load_raster(reference)

    if bands is not None:
        src_indices = _resolve_band_indices(src_raster, bands)
        ref_indices = _resolve_band_indices(ref_raster, bands)
    else:
        if src_raster.count != ref_raster.count:
            msg = (
                f"source ({src_raster.count} bands) and reference "
                f"({ref_raster.count} bands) must have the same band count "
                "when bands is None."
            )
            raise ValueError(msg)
        src_indices = list(range(src_raster.count))
        ref_indices = list(range(ref_raster.count))

    if nodata is not None:
        effective_nodata = float(nodata)
    elif src_raster.nodata is not None:
        effective_nodata = float(src_raster.nodata)
    else:
        effective_nodata = float("nan")
    nodata_f32 = np.float32(effective_nodata)

    n_out = len(src_indices)
    out_data = np.full(
        (n_out, src_raster.height, src_raster.width),
        nodata_f32,
        dtype=np.float32,
    )

    for out_i, (si, ri) in enumerate(zip(src_indices, ref_indices, strict=True)):
        src_f64, src_valid = _extract_band_valid(src_raster, si)
        ref_f64, ref_valid = _extract_band_valid(ref_raster, ri)

        if not np.any(ref_valid):
            msg = (
                f"Reference band {ri + 1} contains no valid pixels for "
                "histogram matching."
            )
            raise ValueError(msg)

        if not np.any(src_valid):
            continue

        valid_src = src_f64[src_valid]
        valid_ref = ref_f64[ref_valid]

        ref_vals, ref_counts = np.unique(valid_ref, return_counts=True)
        if ref_vals.size == 1:
            matched_valid = np.full(valid_src.shape, ref_vals[0], dtype=np.float64)
        else:
            _, src_inv, src_counts = np.unique(
                valid_src,
                return_inverse=True,
                return_counts=True,
            )
            src_cdf = np.cumsum(src_counts, dtype=np.float64) / float(valid_src.size)
            ref_cdf = np.cumsum(ref_counts, dtype=np.float64) / float(valid_ref.size)
            mapped_unique = np.interp(src_cdf, ref_cdf, ref_vals)
            matched_valid = mapped_unique[src_inv.ravel()]

        out_data[out_i, src_valid] = matched_valid.astype(np.float32)

    out_descriptions = tuple(
        src_raster.descriptions[si] if si < len(src_raster.descriptions) else None
        for si in src_indices
    )
    out_profile: dict[str, Any] = dict(src_raster.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        dtype="float32",
        count=n_out,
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
        descriptions=out_descriptions,
    )

    if out_path is not None:
        write_raster(
            out_path,
            result.data,
            result.profile,
            nodata=result.nodata,
            descriptions=(
                out_descriptions
                if any(d is not None for d in out_descriptions)
                else None
            ),
            overwrite=overwrite,
        )

    return result


def change_vector_analysis(
    t1: RasterInput,
    t2: RasterInput,
    *,
    bands: Sequence[int | str] | None = None,
    threshold: float | None = None,
    auto_align: bool = False,
    resampling: str = "bilinear",
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    overwrite: bool = True,
) -> RasterData:
    """Compute Change Vector Analysis (CVA) between two multi-band rasters.

    Computes Euclidean change ``magnitude`` across 2 or more bands, plus change
    direction ``angle`` in degrees ``[0.0, 360.0)`` when exactly 2 bands are
    analyzed (``0°`` = positive change in band 1, ``90°`` = positive change in
    band 2). Optionally appends a binary ``change_mask`` (``1.0`` where
    ``magnitude >= threshold``, ``0.0`` otherwise).

    Parameters
    ----------
    t1 : str | Path | RasterData
        Baseline (earlier) multi-band raster. Never mutated.
    t2 : str | Path | RasterData
        Target (later) multi-band raster. Never mutated.
    bands : Sequence[int | str] | None, optional
        Optional subset of 2 or more 1-based band indices or band names to
        compare from both ``t1`` and ``t2``.
    threshold : float | None, optional
        Non-negative magnitude threshold. When provided, appends a
        ``"change_mask"`` band (``1.0`` changed, ``0.0`` stable).
    auto_align : bool, optional
        If ``True`` and grids differ, aligns ``t2`` onto ``t1`` using
        :func:`rsflow.preprocess.align_to_reference`, by default ``False``.
    resampling : str, optional
        Resampling kernel forwarded to ``align_to_reference`` when
        ``auto_align=True``, by default ``"bilinear"``.
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``t1.nodata`` if defined, otherwise
        ``np.nan``.
    out_path : str | Path | None, optional
        If provided, writes the CVA raster via :func:`rsflow.io.write_raster`.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        3D ``float32`` raster with bands ``("magnitude", "angle")`` for 2-band
        inputs or ``("magnitude",)`` for >2 bands, plus optional
        ``"change_mask"``.
    """
    if threshold is not None and (not math.isfinite(threshold) or threshold < 0.0):
        msg = f"threshold must be a finite non-negative number, got {threshold!r}."
        raise ValueError(msg)

    r1 = _load_raster(t1)
    r2 = _load_raster(t2)

    same_grid = (
        r1.crs == r2.crs
        and r1.transform == r2.transform
        and r1.height == r2.height
        and r1.width == r2.width
    )
    if not same_grid:
        if auto_align:
            r2 = align_to_reference(r2, r1, resampling=resampling)
        else:
            msg = (
                "t1 and t2 grids do not match (crs, transform, height, and width "
                "must be identical). Pass auto_align=True or align them first "
                "using rsflow.preprocess.align_to_reference."
            )
            raise ValueError(msg)

    if bands is not None:
        idx1 = _resolve_band_indices(r1, bands)
        idx2 = _resolve_band_indices(r2, bands)
        if len(idx1) < 2:
            msg = f"Change Vector Analysis requires at least 2 bands, got {len(idx1)}."
            raise ValueError(msg)
    else:
        if r1.count != r2.count:
            msg = (
                f"t1 ({r1.count} bands) and t2 ({r2.count} bands) must have the "
                "same band count when bands is None."
            )
            raise ValueError(msg)
        if r1.count < 2:
            msg = f"Change Vector Analysis requires at least 2 bands, got {r1.count}."
            raise ValueError(msg)
        idx1 = list(range(r1.count))
        idx2 = list(range(r2.count))

    valid_mask = np.ones((r1.height, r1.width), dtype=bool)
    b1_list: list[np.ndarray] = []
    b2_list: list[np.ndarray] = []
    for i1, i2 in zip(idx1, idx2, strict=True):
        a1, v1 = _extract_band_valid(r1, i1)
        a2, v2 = _extract_band_valid(r2, i2)
        b1_list.append(a1)
        b2_list.append(a2)
        valid_mask &= v1 & v2

    arr1 = np.stack(b1_list, axis=0)
    arr2 = np.stack(b2_list, axis=0)
    delta = arr2 - arr1
    magnitude = np.sqrt(np.sum(delta**2, axis=0))

    if nodata is not None:
        effective_nodata = float(nodata)
    elif r1.nodata is not None:
        effective_nodata = float(r1.nodata)
    else:
        effective_nodata = float("nan")
    nodata_f32 = np.float32(effective_nodata)

    out_bands: list[np.ndarray] = []
    out_names: list[str] = []

    mag_f32 = magnitude.astype(np.float32)
    mag_f32[~valid_mask] = nodata_f32
    out_bands.append(mag_f32)
    out_names.append("magnitude")

    if len(idx1) == 2:
        angle = np.mod(np.rad2deg(np.arctan2(delta[1], delta[0])), 360.0)
        angle = np.where((magnitude == 0.0) | (angle >= 360.0), 0.0, angle)
        ang_f32 = angle.astype(np.float32)
        ang_f32 = np.where(ang_f32 >= np.float32(360.0), np.float32(0.0), ang_f32)
        ang_f32[~valid_mask] = nodata_f32
        out_bands.append(ang_f32)
        out_names.append("angle")

    if threshold is not None:
        mask_f32 = (magnitude >= float(threshold)).astype(np.float32)
        mask_f32[~valid_mask] = nodata_f32
        out_bands.append(mask_f32)
        out_names.append("change_mask")

    out_data = np.stack(out_bands, axis=0)
    out_profile: dict[str, Any] = dict(r1.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        dtype="float32",
        count=int(out_data.shape[0]),
        height=r1.height,
        width=r1.width,
        crs=r1.crs,
        transform=r1.transform,
        nodata=effective_nodata,
    )

    result = RasterData(
        data=out_data,
        profile=out_profile,
        crs=r1.crs,
        transform=r1.transform,
        nodata=effective_nodata,
        descriptions=tuple(out_names),
    )

    if out_path is not None:
        write_raster(
            out_path,
            result.data,
            result.profile,
            nodata=result.nodata,
            descriptions=result.descriptions,
            overwrite=overwrite,
        )

    return result
