"""Memory-safe windowed unsupervised raster clustering with optional COG export."""

from __future__ import annotations

import contextlib
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import rasterio
import rasterio.shutil
from rasterio.windows import Window
from sklearn.base import clone
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rsflow.io import RasterData
from rsflow.ml.extract import RasterInput

ClusterAlgorithm = Literal["kmeans", "minibatch_kmeans"]


@dataclass
class ClusterResult:
    """Results and fitted model from unsupervised raster clustering.

    Parameters
    ----------
    estimator : Any
        Fitted scikit-learn clustering estimator (or ``Pipeline`` when
        ``standardize=True``).
    n_clusters : int
        Number of clusters.
    feature_names : tuple[str, ...]
        Input raster feature names.
    n_samples_fit : int
        Number of valid pixels sampled to fit the clusterer.
    inertia : float | None, optional
        Sum of squared distances to nearest cluster center if exposed by the
        final estimator via ``inertia_``, by default ``None``.
    cluster_counts : dict[int, int], optional
        Total valid pixel count per cluster ID across the entire raster.
    raster : RasterData | None, optional
        In-memory 1-band ``int32`` cluster raster when ``out_path is None``.
    out_path : Path | None, optional
        Written output file path when ``out_path`` is provided.
    """

    estimator: Any
    n_clusters: int
    feature_names: tuple[str, ...]
    n_samples_fit: int
    inertia: float | None = None
    cluster_counts: dict[int, int] = field(default_factory=dict)
    raster: RasterData | None = None
    out_path: Path | None = None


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


def unsupervised_cluster(
    raster: RasterInput,
    n_clusters: int = 5,
    *,
    algorithm: ClusterAlgorithm = "kmeans",
    estimator: Any = None,
    standardize: bool = True,
    n_samples: int = 10_000,
    block_size: int = 512,
    nodata: int = -9999,
    out_path: str | Path | None = None,
    compress: str | None = "DEFLATE",
    cog: bool = False,
    overwrite: bool = True,
    random_state: int | None = 42,
) -> ClusterResult:
    """Run memory-safe windowed unsupervised clustering on a multi-band raster.

    Uses a lightweight two-pass windowed sampling strategy (Pass 1 counts valid
    pixels per block; Pass 2 draws spatially proportional samples without
    replacement up to ``n_samples``), fits ``KMeans`` / ``MiniBatchKMeans`` (or
    a custom estimator), and predicts cluster IDs window-by-window.

    Parameters
    ----------
    raster : str | Path | RasterData
        Input feature raster stack. Streamed per window when given a file path.
    n_clusters : int, optional
        Number of clusters (must be ``>= 2`` when ``estimator is None``), by
        default ``5``.
    algorithm : {"kmeans", "minibatch_kmeans"}, optional
        Built-in clustering algorithm when ``estimator is None``, by default
        ``"kmeans"``.
    estimator : Any, optional
        Optional custom scikit-learn clusterer implementing ``fit`` and
        ``predict``. Cloned internally so the caller's instance is not mutated.
    standardize : bool, optional
        If ``True``, wraps the clusterer in ``Pipeline([("scaler",
        StandardScaler()), ("clusterer", ...)])``, by default ``True``.
    n_samples : int, optional
        Maximum number of valid pixels sampled across the raster to fit the
        clusterer (must be ``>= 2``), by default ``10_000``.
    block_size : int, optional
        Window tile size in pixels (must be ``>= 1``), by default ``512``.
    nodata : int, optional
        Integer NoData sentinel value for the ``int32`` cluster map, by default
        ``-9999``.
    out_path : str | Path | None, optional
        If provided, streams output directly to disk (and sets
        ``result.raster = None``). Otherwise returns an in-memory
        :class:`RasterData` in ``result.raster``.
    compress : str | None, optional
        Compression codec when writing ``out_path``, by default ``"DEFLATE"``.
    cog : bool, optional
        If ``True`` and ``out_path`` is set, converts the output to a
        Cloud-Optimized GeoTIFF on disk, by default ``False``.
    overwrite : bool, optional
        Whether to overwrite an existing file at ``out_path``, by default ``True``.
    random_state : int | None, optional
        Random seed for deterministic sampling and clustering, by default ``42``.

    Returns
    -------
    ClusterResult
        Fitted estimator, inertia, per-cluster pixel counts, and output raster
        or file path.
    """
    if isinstance(n_samples, bool) or n_samples < 2:
        msg = f"n_samples must be an integer >= 2, got {n_samples!r}."
        raise ValueError(msg)
    if isinstance(block_size, bool) or block_size < 1:
        msg = f"block_size must be an integer >= 1, got {block_size!r}."
        raise ValueError(msg)
    if isinstance(nodata, bool) or not isinstance(nodata, int):
        msg = f"nodata must be an int for int32 cluster maps, got {nodata!r}."
        raise ValueError(msg)

    base_est: Any
    if estimator is not None:
        if not (
            callable(getattr(estimator, "fit", None))
            and callable(getattr(estimator, "predict", None))
        ):
            msg = (
                "Custom estimator must implement both fit() and predict(), "
                f"got {type(estimator).__name__}."
            )
            raise TypeError(msg)
        base_est = clone(estimator)
        eff_n_clusters = int(getattr(base_est, "n_clusters", n_clusters))
        if eff_n_clusters < 2:
            msg = f"n_clusters must be >= 2, got {eff_n_clusters!r}."
            raise ValueError(msg)
    else:
        if isinstance(n_clusters, bool) or n_clusters < 2:
            msg = f"n_clusters must be an integer >= 2, got {n_clusters!r}."
            raise ValueError(msg)
        if algorithm == "kmeans":
            base_est = KMeans(
                n_clusters=n_clusters,
                n_init="auto",
                random_state=random_state,
            )
        elif algorithm == "minibatch_kmeans":
            base_est = MiniBatchKMeans(
                n_clusters=n_clusters,
                n_init="auto",
                random_state=random_state,
            )
        else:
            msg = (
                f"algorithm must be 'kmeans' or 'minibatch_kmeans', got {algorithm!r}."
            )
            raise ValueError(msg)
        eff_n_clusters = int(n_clusters)

    out_target = Path(out_path) if out_path is not None else None
    if out_target is not None and not overwrite and out_target.exists():
        msg = f"Destination file already exists and overwrite=False: {out_target}"
        raise FileExistsError(msg)

    model: Any = (
        Pipeline([("scaler", StandardScaler()), ("clusterer", base_est)])
        if standardize
        else base_est
    )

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
        if total_valid < eff_n_clusters:
            msg = (
                f"Found only {total_valid} valid pixels across the raster, "
                f"which is fewer than n_clusters={eff_n_clusters}."
            )
            raise ValueError(msg)

        # Pass 2: spatially proportional deterministic sampling
        target_samples = min(int(n_samples), total_valid)
        quotas = _allocate_proportional_quotas(valid_counts, target_samples)
        rng = np.random.default_rng(random_state)

        sample_chunks: list[np.ndarray] = []
        for win, quota in zip(windows, quotas, strict=True):
            if quota <= 0:
                continue
            raw_block, vmask = _window_valid_mask(_read_window(win), src_nodata)
            x_valid = raw_block[:, vmask].T
            x_dtype = np.float64 if x_valid.dtype == np.float64 else np.float32
            x_arr = np.asarray(x_valid, dtype=x_dtype)
            if quota < x_arr.shape[0]:
                chosen = rng.choice(x_arr.shape[0], size=quota, replace=False)
                x_arr = x_arr[chosen]
            sample_chunks.append(x_arr)

        x_fit = np.ascontiguousarray(np.vstack(sample_chunks))
        model.fit(x_fit)

        final_est = (
            model.named_steps["clusterer"]
            if isinstance(model, Pipeline) and "clusterer" in model.named_steps
            else (model.steps[-1][1] if isinstance(model, Pipeline) else model)
        )
        raw_inertia = getattr(final_est, "inertia_", None)
        inertia = float(raw_inertia) if raw_inertia is not None else None
        if hasattr(final_est, "cluster_centers_"):
            eff_n_clusters = int(len(final_est.cluster_centers_))

        cluster_counts: dict[int, int] = dict.fromkeys(range(eff_n_clusters), 0)

        dst_ds: Any | None = None
        write_path: Path | None = None
        out_array: np.ndarray | None = None

        if out_target is not None:
            out_target.parent.mkdir(parents=True, exist_ok=True)
            if cog:
                tmpdir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                write_path = tmpdir / "clusters.tif"
                write_compress: str | None = None
            else:
                write_path = out_target
                write_compress = compress

            profile: dict[str, Any] = {
                "driver": "GTiff",
                "count": 1,
                "height": height,
                "width": width,
                "dtype": "int32",
                "crs": crs,
                "transform": transform,
                "nodata": nodata,
            }
            if write_compress is not None:
                profile["compress"] = write_compress

            dst_ds = stack.enter_context(rasterio.open(write_path, "w", **profile))
            dst_ds.set_band_description(1, "cluster")
        else:
            out_array = np.full((1, height, width), nodata, dtype=np.int32)

        for win in windows:
            raw_block, vmask = _window_valid_mask(_read_window(win), src_nodata)
            win_h, win_w = int(win.height), int(win.width)
            pred_win = np.full((1, win_h, win_w), nodata, dtype=np.int32)

            if np.any(vmask):
                x_valid = raw_block[:, vmask].T
                x_dtype = np.float64 if x_valid.dtype == np.float64 else np.float32
                preds = np.asarray(
                    model.predict(np.ascontiguousarray(x_valid, dtype=x_dtype)),
                    dtype=np.int32,
                )
                pred_win[0, vmask] = preds
                uniq_ids, uniq_cnts = np.unique(preds, return_counts=True)
                for cid, cnt in zip(uniq_ids.tolist(), uniq_cnts.tolist(), strict=True):
                    cluster_counts[int(cid)] = cluster_counts.get(int(cid), 0) + int(
                        cnt
                    )

            if dst_ds is not None:
                dst_ds.write(pred_win, window=win)
            else:
                assert out_array is not None
                r0, c0 = int(win.row_off), int(win.col_off)
                out_array[:, r0 : r0 + win_h, c0 : c0 + win_w] = pred_win

        if dst_ds is not None:
            dst_ds.close()
            if cog and write_path is not None and out_target is not None:
                _convert_to_cog(write_path, out_target, compress=compress)
            return ClusterResult(
                estimator=model,
                n_clusters=eff_n_clusters,
                feature_names=feature_names,
                n_samples_fit=int(x_fit.shape[0]),
                inertia=inertia,
                cluster_counts=cluster_counts,
                raster=None,
                out_path=out_target,
            )

        assert out_array is not None
        out_profile: dict[str, Any] = {
            "driver": "GTiff",
            "count": 1,
            "height": height,
            "width": width,
            "dtype": "int32",
            "crs": crs,
            "transform": transform,
            "nodata": nodata,
        }
        out_raster = RasterData(
            data=out_array,
            profile=out_profile,
            crs=crs,
            transform=transform,
            nodata=nodata,
            descriptions=("cluster",),
        )
        return ClusterResult(
            estimator=model,
            n_clusters=eff_n_clusters,
            feature_names=feature_names,
            n_samples_fit=int(x_fit.shape[0]),
            inertia=inertia,
            cluster_counts=cluster_counts,
            raster=out_raster,
            out_path=None,
        )
