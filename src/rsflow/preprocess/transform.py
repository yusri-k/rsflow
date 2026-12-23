"""Sensor-agnostic raster normalization and memory-safe windowed PCA."""

from __future__ import annotations

import contextlib
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import rasterio
import rasterio.shutil
from rasterio.windows import Window
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rsflow.io import RasterData, read_raster, write_raster

RasterInput: TypeAlias = str | Path | RasterData
NormMethod = Literal["zscore", "minmax", "percentile"]

_VALID_NORM_METHODS = frozenset({"zscore", "minmax", "percentile"})
_EPS = 1e-12


@dataclass
class PCAResult:
    """Results and fitted estimator from windowed Principal Component Analysis.

    Parameters
    ----------
    estimator : Any
        Fitted ``sklearn.decomposition.PCA`` or
        ``Pipeline([("scaler", StandardScaler()), ("pca", PCA(...))])``.
    n_components : int
        Number of retained principal components.
    feature_names : tuple[str, ...]
        Input raster band names.
    explained_variance_ratio : np.ndarray
        1D ``float64`` array of variance ratios explained by each component.
    cumulative_variance_ratio : np.ndarray
        1D ``float64`` cumulative sum of ``explained_variance_ratio``.
    components : np.ndarray
        2D ``float64`` loading matrix of shape ``(n_components, n_features)``.
    n_samples_fit : int
        Number of valid pixels sampled to fit PCA.
    raster : RasterData | None, optional
        In-memory ``float32`` PC raster when ``out_path is None``.
    out_path : Path | None, optional
        Output file path when ``out_path`` is provided.
    """

    estimator: Any
    n_components: int
    feature_names: tuple[str, ...]
    explained_variance_ratio: np.ndarray
    cumulative_variance_ratio: np.ndarray
    components: np.ndarray
    n_samples_fit: int
    raster: RasterData | None = None
    out_path: Path | None = None

    def summary(self) -> str:
        """Return a formatted multi-line variance summary for all components."""
        lines = [
            f"PCAResult (n_components={self.n_components}, "
            f"n_samples_fit={self.n_samples_fit})",
            f"  {'Component':<10s} {'Variance (%)':>14s} {'Cumulative (%)':>16s}",
        ]
        for idx in range(self.n_components):
            var_pct = float(self.explained_variance_ratio[idx]) * 100.0
            cum_pct = float(self.cumulative_variance_ratio[idx]) * 100.0
            lines.append(f"  {f'PC{idx + 1}':<10s} {var_pct:14.2f} {cum_pct:16.2f}")
        total_pct = (
            float(self.cumulative_variance_ratio[-1]) * 100.0
            if self.n_components > 0
            else 0.0
        )
        lines.append(f"Total variance explained: {total_pct:.2f}%")
        return "\n".join(lines)


def _load_raster(raster: RasterInput) -> RasterData:
    """Load a raster path or return an existing :class:`RasterData` instance."""
    if isinstance(raster, RasterData):
        return raster
    if isinstance(raster, (str, Path)):
        return read_raster(raster)
    msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
    raise TypeError(msg)


def _window_valid_mask(
    block: np.ndarray,
    src_nodata: int | float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw 3D block array and 2D boolean valid-pixel mask across all bands."""
    if isinstance(block, np.ma.MaskedArray):
        masked_any = np.any(np.ma.getmaskarray(block), axis=0)
        raw = np.asarray(block.data)
    else:
        raw = np.asarray(block)
        masked_any = np.zeros(raw.shape[1:], dtype=bool)

    valid = ~masked_any
    if np.issubdtype(raw.dtype, np.floating):
        valid &= np.all(np.isfinite(raw), axis=0)

    if src_nodata is not None and not (
        isinstance(src_nodata, (float, np.floating)) and math.isnan(float(src_nodata))
    ):
        valid &= ~np.any(raw == src_nodata, axis=0)

    return raw, valid


def _resolve_feature_names(
    descriptions: tuple[str | None, ...],
    count: int,
) -> tuple[str, ...]:
    """Derive feature names from descriptions or fallback to ``band_1..N``."""
    if len(descriptions) == count and all(
        isinstance(desc, str) and len(desc.strip()) > 0 for desc in descriptions
    ):
        return tuple(str(desc) for desc in descriptions)
    return tuple(f"band_{idx}" for idx in range(1, count + 1))


def _allocate_proportional_quotas(
    valid_counts: list[int],
    target_samples: int,
) -> list[int]:
    """Allocate proportional per-window quotas summing to ``target_samples``."""
    counts = np.asarray(valid_counts, dtype=np.int64)
    total = int(counts.sum())
    if target_samples >= total:
        return counts.tolist()

    exact = counts * (float(target_samples) / float(total))
    quotas = np.minimum(np.floor(exact).astype(np.int64), counts)
    remainder = int(target_samples - int(quotas.sum()))

    if remainder > 0:
        frac = exact - quotas
        eligible = np.flatnonzero(quotas < counts)
        order = eligible[np.argsort(-frac[eligible], kind="mergesort")]
        quotas[order[:remainder]] += 1

    return quotas.tolist()


def _convert_to_cog(
    src_tif: Path,
    dst_cog: Path,
    *,
    compress: str | None,
    blocksize: int = 512,
) -> None:
    """Convert an on-disk GeoTIFF to a Cloud-Optimized GeoTIFF."""
    cog_options: dict[str, Any] = {
        "BLOCKSIZE": blocksize,
        "OVERVIEW_RESAMPLING": "NEAREST",
        "BIGTIFF": "IF_SAFER",
    }
    if compress is not None:
        cog_options["COMPRESS"] = compress
    rasterio.shutil.copy(src_tif, dst_cog, driver="COG", **cog_options)


def normalize_raster(
    raster: RasterInput,
    *,
    method: NormMethod = "zscore",
    percentiles: tuple[float, float] = (2.0, 98.0),
    clip: bool = True,
    nodata: int | float | None = None,
    out_path: str | Path | None = None,
    overwrite: bool = True,
) -> RasterData:
    """Normalize each band of a raster independently using z-score, min-max, or stretch.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input raster stack. Never mutated.
    method : {"zscore", "minmax", "percentile"}, optional
        Per-band normalization strategy (case-insensitive), by default
        ``"zscore"``.
    percentiles : tuple[float, float], optional
        Lower and upper percentile bounds ``(low, high)`` with
        ``0.0 <= low < high <= 100.0`` when ``method="percentile"``, by default
        ``(2.0, 98.0)``.
    clip : bool, optional
        When ``method="percentile"``, clips valid outputs to ``[0.0, 1.0]`` if
        ``True``, by default ``True``.
    nodata : int | float | None, optional
        Output NoData value. Defaults to ``raster.nodata`` if defined, otherwise
        ``np.nan``.
    out_path : str | Path | None, optional
        If provided, writes the normalized raster via
        :func:`rsflow.io.write_raster`.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.

    Returns
    -------
    RasterData
        Normalized 3D ``float32`` raster with updated profile and preserved
        ``descriptions``.
    """
    method_key = method.strip().lower()
    if method_key not in _VALID_NORM_METHODS:
        valid = ", ".join(sorted(_VALID_NORM_METHODS))
        msg = f"Unknown normalization method {method!r}. Valid options: {valid}."
        raise ValueError(msg)

    p_low_pct, p_high_pct = 2.0, 98.0
    if method_key == "percentile":
        if len(percentiles) != 2:
            msg = f"percentiles must be a 2-tuple (low, high), got {percentiles!r}."
            raise ValueError(msg)
        p_low_pct, p_high_pct = float(percentiles[0]), float(percentiles[1])
        if (
            not (math.isfinite(p_low_pct) and math.isfinite(p_high_pct))
            or p_low_pct < 0.0
            or p_high_pct > 100.0
            or p_low_pct >= p_high_pct
        ):
            msg = (
                "percentiles must satisfy 0.0 <= low < high <= 100.0, "
                f"got {percentiles!r}."
            )
            raise ValueError(msg)

    src_raster = _load_raster(raster)

    if isinstance(src_raster.data, np.ma.MaskedArray):
        raw_3d = np.asarray(src_raster.data.data)
        mask_3d = np.array(np.ma.getmaskarray(src_raster.data), dtype=bool, copy=True)
    else:
        raw_3d = np.asarray(src_raster.data)
        mask_3d = np.zeros(raw_3d.shape, dtype=bool)

    src_nodata = src_raster.nodata
    has_concrete_nodata = src_nodata is not None and not (
        isinstance(src_nodata, (float, np.floating)) and math.isnan(float(src_nodata))
    )

    if nodata is not None:
        effective_nodata = float(nodata)
    elif src_nodata is not None:
        effective_nodata = float(src_nodata)
    else:
        effective_nodata = float("nan")
    nodata_f32 = np.float32(effective_nodata)

    out_data = np.full(src_raster.shape, nodata_f32, dtype=np.float32)

    for band_idx in range(src_raster.count):
        band_raw = raw_3d[band_idx]
        band_f64 = band_raw.astype(np.float64, copy=True)
        invalid = mask_3d[band_idx] | ~np.isfinite(band_f64)
        if has_concrete_nodata:
            invalid |= band_raw == src_nodata
        valid = ~invalid

        if not np.any(valid):
            continue

        valid_vals = band_f64[valid]
        if method_key == "zscore":
            mean = float(np.mean(valid_vals))
            std = float(np.std(valid_vals))
            norm = (
                np.zeros_like(valid_vals) if std < _EPS else (valid_vals - mean) / std
            )
        elif method_key == "minmax":
            vmin = float(np.min(valid_vals))
            vmax = float(np.max(valid_vals))
            span = vmax - vmin
            norm = (
                np.zeros_like(valid_vals) if span < _EPS else (valid_vals - vmin) / span
            )
        else:
            p_low, p_high = np.percentile(valid_vals, [p_low_pct, p_high_pct])
            span = float(p_high - p_low)
            if span < _EPS:
                norm = np.zeros_like(valid_vals)
            else:
                norm = (valid_vals - float(p_low)) / span
                if clip:
                    norm = np.clip(norm, 0.0, 1.0)

        out_data[band_idx, valid] = norm.astype(np.float32)

    out_profile: dict[str, Any] = dict(src_raster.profile)
    if not out_profile.get("tiled", False):
        out_profile.pop("blockxsize", None)
        out_profile.pop("blockysize", None)
    out_profile.update(
        driver="GTiff",
        dtype="float32",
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


def raster_pca(
    raster: RasterInput,
    n_components: int | float | None = None,
    *,
    standardize: bool = True,
    n_samples: int = 10_000,
    block_size: int = 512,
    nodata: float | None = -9999.0,
    out_path: str | Path | None = None,
    compress: str | None = "DEFLATE",
    cog: bool = False,
    overwrite: bool = True,
    random_state: int | None = 42,
) -> PCAResult:
    """Compute Principal Component Analysis (PCA) over a raster in memory-safe windows.

    Samples up to ``n_samples`` valid pixels proportionally across spatial
    windows, fits ``sklearn.decomposition.PCA`` (optionally preceded by
    ``StandardScaler``), and transforms the full scene block-by-block.

    Parameters
    ----------
    raster : str | Path | RasterData
        Multi-band input raster (must have at least 2 bands). Streamed per
        window when given a file path.
    n_components : int | float | None, optional
        Number of components (``1 <= int <= n_bands``), target cumulative
        variance ratio (``0.0 < float < 1.0``), or ``None`` to keep all bands.
    standardize : bool, optional
        If ``True``, wraps PCA in ``Pipeline([("scaler", StandardScaler()),
        ("pca", PCA(...))])`` (correlation-matrix PCA), by default ``True``.
    n_samples : int, optional
        Maximum valid pixels sampled across the raster to fit PCA (``>= 2``),
        by default ``10_000``.
    block_size : int, optional
        Window tile size in pixels (``>= 1``), by default ``512``.
    nodata : float | None, optional
        Output NoData value for ``float32`` PC bands (``np.nan`` if ``None``),
        by default ``-9999.0``.
    out_path : str | Path | None, optional
        If provided, streams PC bands directly to disk (and sets
        ``result.raster = None``). Otherwise returns an in-memory
        :class:`RasterData` in ``result.raster``.
    compress : str | None, optional
        Compression codec when writing ``out_path``, by default ``"DEFLATE"``.
    cog : bool, optional
        If ``True`` and ``out_path`` is provided, converts output to a
        Cloud-Optimized GeoTIFF on disk, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.
    random_state : int | None, optional
        Random seed for deterministic sampling and PCA solver, by default ``42``.

    Returns
    -------
    PCAResult
        Fitted PCA estimator, explained variance ratios, loadings, and output
        PC raster or file path.
    """
    if isinstance(n_samples, bool) or n_samples < 2:
        msg = f"n_samples must be an integer >= 2, got {n_samples!r}."
        raise ValueError(msg)
    if isinstance(block_size, bool) or block_size < 1:
        msg = f"block_size must be an integer >= 1, got {block_size!r}."
        raise ValueError(msg)
    if isinstance(n_components, bool):
        msg = "n_components must be an int, float in (0, 1), or None, not bool."
        raise ValueError(msg)
    if n_components is not None and not isinstance(n_components, (int, float)):
        msg = (
            "n_components must be an int, float in (0, 1), or None, "
            f"got {type(n_components).__name__}."
        )
        raise TypeError(msg)

    out_target = Path(out_path) if out_path is not None else None
    if out_target is not None and not overwrite and out_target.exists():
        msg = f"Destination file already exists and overwrite=False: {out_target}"
        raise FileExistsError(msg)

    effective_nodata = float("nan") if nodata is None else float(nodata)
    nodata_f32 = np.float32(effective_nodata)

    with contextlib.ExitStack() as stack:
        src_ds: Any | None = None
        src_mem: RasterData | None = None
        if isinstance(raster, RasterData):
            src_mem = raster
            count = raster.count
            height = raster.height
            width = raster.width
            crs = raster.crs
            transform = raster.transform
            src_nodata = raster.nodata
            descriptions = raster.descriptions
        elif isinstance(raster, (str, Path)):
            src_ds = stack.enter_context(rasterio.open(raster))
            count = int(src_ds.count)
            height = int(src_ds.height)
            width = int(src_ds.width)
            crs = src_ds.crs
            transform = src_ds.transform
            src_nodata = src_ds.nodata
            descriptions = tuple(src_ds.descriptions)
        else:
            msg = f"Expected str, Path, or RasterData, got {type(raster).__name__}."
            raise TypeError(msg)

        if count < 2:
            msg = f"PCA requires at least 2 input bands, got {count} band."
            raise ValueError(msg)

        if isinstance(n_components, int):
            if n_components < 1 or n_components > count:
                msg = (
                    f"Integer n_components must be in [1, {count}], got {n_components}."
                )
                raise ValueError(msg)
        elif isinstance(n_components, float) and (
            not math.isfinite(n_components) or not (0.0 < n_components < 1.0)
        ):
            msg = (
                "Float n_components (variance ratio) must be strictly in "
                f"(0.0, 1.0), got {n_components!r}."
            )
            raise ValueError(msg)

        feature_names = _resolve_feature_names(descriptions, count)

        windows: list[Window] = []
        for row_off in range(0, height, block_size):
            win_h = min(block_size, height - row_off)
            for col_off in range(0, width, block_size):
                win_w = min(block_size, width - col_off)
                windows.append(Window(col_off, row_off, win_w, win_h))

        def _read_window(win: Window) -> np.ndarray:
            if src_ds is not None:
                return np.asarray(src_ds.read(window=win))
            assert src_mem is not None
            r0, c0 = int(win.row_off), int(win.col_off)
            r1, c1 = r0 + int(win.height), c0 + int(win.width)
            return src_mem.data[:, r0:r1, c0:c1]

        # Pass 1: count valid pixels per window
        valid_counts: list[int] = []
        for win in windows:
            _, vmask = _window_valid_mask(_read_window(win), src_nodata)
            valid_counts.append(int(np.count_nonzero(vmask)))

        total_valid = sum(valid_counts)
        min_required = max(2, n_components) if isinstance(n_components, int) else 2
        if total_valid < min_required:
            msg = (
                f"Found only {total_valid} valid pixels, which is fewer than the "
                f"minimum required ({min_required}) to fit PCA."
            )
            raise ValueError(msg)

        # Pass 2: spatially proportional deterministic sampling
        target_samples = min(int(n_samples), total_valid)
        if target_samples < min_required:
            msg = (
                f"Sample count ({target_samples}) is smaller than required "
                f"n_components ({min_required})."
            )
            raise ValueError(msg)

        quotas = _allocate_proportional_quotas(valid_counts, target_samples)
        rng = np.random.default_rng(random_state)

        sample_chunks: list[np.ndarray] = []
        for win, quota in zip(windows, quotas, strict=True):
            if quota <= 0:
                continue
            raw_block, vmask = _window_valid_mask(_read_window(win), src_nodata)
            x_valid = np.asarray(raw_block[:, vmask].T, dtype=np.float64)
            if quota < x_valid.shape[0]:
                chosen = rng.choice(x_valid.shape[0], size=quota, replace=False)
                x_valid = x_valid[chosen]
            sample_chunks.append(x_valid)

        x_fit = np.ascontiguousarray(np.vstack(sample_chunks), dtype=np.float64)

        pca_est = PCA(n_components=n_components, random_state=random_state)
        model: Any = (
            Pipeline([("scaler", StandardScaler()), ("pca", pca_est)])
            if standardize
            else pca_est
        )
        model.fit(x_fit)

        fitted_pca = model.named_steps["pca"] if isinstance(model, Pipeline) else model
        n_out = int(fitted_pca.n_components_)
        evr = np.asarray(fitted_pca.explained_variance_ratio_, dtype=np.float64)
        cum_evr = np.cumsum(evr, dtype=np.float64)
        components = np.asarray(fitted_pca.components_, dtype=np.float64)
        pc_descriptions = tuple(f"PC{i}" for i in range(1, n_out + 1))

        dst_ds: Any | None = None
        write_path: Path | None = None
        out_array: np.ndarray | None = None

        if out_target is not None:
            out_target.parent.mkdir(parents=True, exist_ok=True)
            if cog:
                tmpdir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                write_path = tmpdir / "pca.tif"
                write_compress: str | None = None
            else:
                write_path = out_target
                write_compress = compress

            profile: dict[str, Any] = {
                "driver": "GTiff",
                "count": n_out,
                "height": height,
                "width": width,
                "dtype": "float32",
                "crs": crs,
                "transform": transform,
                "nodata": effective_nodata,
            }
            if write_compress is not None:
                profile["compress"] = write_compress

            dst_ds = stack.enter_context(rasterio.open(write_path, "w", **profile))
            for idx, desc in enumerate(pc_descriptions, start=1):
                dst_ds.set_band_description(idx, desc)
        else:
            out_array = np.full((n_out, height, width), nodata_f32, dtype=np.float32)

        for win in windows:
            raw_block, vmask = _window_valid_mask(_read_window(win), src_nodata)
            win_h, win_w = int(win.height), int(win.width)
            pc_win = np.full((n_out, win_h, win_w), nodata_f32, dtype=np.float32)

            if np.any(vmask):
                x_valid = np.ascontiguousarray(raw_block[:, vmask].T, dtype=np.float64)
                transformed = np.asarray(model.transform(x_valid), dtype=np.float32)
                pc_win[:, vmask] = transformed.T

            if dst_ds is not None:
                dst_ds.write(pc_win, window=win)
            else:
                assert out_array is not None
                r0, c0 = int(win.row_off), int(win.col_off)
                out_array[:, r0 : r0 + win_h, c0 : c0 + win_w] = pc_win

        if dst_ds is not None:
            dst_ds.close()
            if cog and write_path is not None and out_target is not None:
                _convert_to_cog(write_path, out_target, compress=compress)
            return PCAResult(
                estimator=model,
                n_components=n_out,
                feature_names=feature_names,
                explained_variance_ratio=evr,
                cumulative_variance_ratio=cum_evr,
                components=components,
                n_samples_fit=int(x_fit.shape[0]),
                raster=None,
                out_path=out_target,
            )

        assert out_array is not None
        out_profile: dict[str, Any] = {
            "driver": "GTiff",
            "count": n_out,
            "height": height,
            "width": width,
            "dtype": "float32",
            "crs": crs,
            "transform": transform,
            "nodata": effective_nodata,
        }
        out_raster = RasterData(
            data=out_array,
            profile=out_profile,
            crs=crs,
            transform=transform,
            nodata=effective_nodata,
            descriptions=pc_descriptions,
        )
        return PCAResult(
            estimator=model,
            n_components=n_out,
            feature_names=feature_names,
            explained_variance_ratio=evr,
            cumulative_variance_ratio=cum_evr,
            components=components,
            n_samples_fit=int(x_fit.shape[0]),
            raster=out_raster,
            out_path=None,
        )
