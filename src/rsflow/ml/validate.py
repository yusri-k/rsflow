"""Independent raster map validation against reference vector datasets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix

from rsflow.io import RasterData, read_raster
from rsflow.ml.cv import TaskType, compute_metrics
from rsflow.ml.extract import RasterInput, VectorInput, extract_samples


@dataclass
class ValidationResult:
    """Validation diagnostics comparing a predicted raster map against reference data.

    Parameters
    ----------
    task : {"classification", "regression"}
        Validation task type.
    n_samples : int
        Number of valid paired reference-map samples evaluated.
    metrics : dict[str, float]
        Aggregate accuracy or error metrics.
    y_true : np.ndarray
        1D array of ground-truth reference values.
    y_pred : np.ndarray
        1D array of extracted map prediction values.
    coords : np.ndarray
        2D array of shape ``(n_samples, 2)`` containing sample coordinates.
    labels : tuple[Any, ...] | None, optional
        Ordered class labels for classification tasks.
    confusion_matrix : np.ndarray | None, optional
        2D integer array of shape ``(K, K)`` where rows are reference classes
        and columns are predicted map classes.
    producers_accuracy : dict[Any, float] | None, optional
        Per-class producer's accuracy (recall) for classification tasks.
    users_accuracy : dict[Any, float] | None, optional
        Per-class user's accuracy (precision) for classification tasks.
    class_support : dict[Any, int] | None, optional
        Number of reference samples per class for classification tasks.
    """

    task: TaskType
    n_samples: int
    metrics: dict[str, float]
    y_true: np.ndarray
    y_pred: np.ndarray
    coords: np.ndarray
    labels: tuple[Any, ...] | None = None
    confusion_matrix: np.ndarray | None = None
    producers_accuracy: dict[Any, float] | None = None
    users_accuracy: dict[Any, float] | None = None
    class_support: dict[Any, int] | None = None

    def summary(self) -> str:
        """Return a formatted multi-line summary of validation metrics."""
        lines = [
            f"ValidationResult (task={self.task}, n_samples={self.n_samples})",
            "Metrics:",
        ]
        for key, val in self.metrics.items():
            lines.append(f"  {key:<18s}: {val:.4f}")

        if (
            self.task == "classification"
            and self.labels is not None
            and self.producers_accuracy is not None
            and self.users_accuracy is not None
            and self.class_support is not None
        ):
            lines.append("Per-class accuracy:")
            lines.append(
                f"  {'Class':<16s} {'PA (Recall)':>12s} "
                f"{'UA (Prec)':>12s} {'Support':>9s}"
            )
            for lbl in self.labels:
                pa = self.producers_accuracy[lbl]
                ua = self.users_accuracy[lbl]
                sup = self.class_support[lbl]
                lines.append(f"  {str(lbl):<16s} {pa:12.4f} {ua:12.4f} {sup:9d}")

        return "\n".join(lines)


def _load_single_band_map(map_raster: RasterInput, band: int) -> RasterData:
    """Load or slice a single 1-based band from ``map_raster`` without mutating it."""
    if isinstance(band, bool) or not isinstance(band, int) or band < 1:
        msg = f"band must be a 1-based positive integer, got {band!r}."
        raise ValueError(msg)

    if isinstance(map_raster, (str, Path)):
        return read_raster(map_raster, bands=band)

    if isinstance(map_raster, RasterData):
        if band > map_raster.count:
            msg = (
                f"Band index {band} is out of bounds for raster with "
                f"{map_raster.count} bands."
            )
            raise ValueError(msg)
        band_data = map_raster.data[band - 1 : band]
        desc = (
            (map_raster.descriptions[band - 1],)
            if band - 1 < len(map_raster.descriptions)
            else ()
        )
        profile = dict(map_raster.profile)
        profile["count"] = 1
        return RasterData(
            data=band_data,
            profile=profile,
            crs=map_raster.crs,
            transform=map_raster.transform,
            nodata=map_raster.nodata,
            descriptions=desc,
        )

    msg = f"Expected str, Path, or RasterData, got {type(map_raster).__name__}."
    raise TypeError(msg)


def validate_map(
    map_raster: RasterInput,
    reference_vector: VectorInput,
    target_col: str,
    *,
    task: Literal["auto", "classification", "regression"] = "auto",
    band: int = 1,
    code_to_class: Mapping[int, Any] | None = None,
    labels: Sequence[Any] | None = None,
    all_touched: bool = False,
    max_samples_per_geometry: int | None = None,
    random_state: int | None = None,
) -> ValidationResult:
    """Validate a predicted raster map against an independent reference vector layer.

    Supports both categorical land-cover maps (with confusion matrix, producer's
    accuracy, user's accuracy, OA, kappa, and F1) and continuous maps such as
    biomass/carbon (with R2, RMSE, MAE, Bias, and rRMSE%). Automatically
    reprojects ``reference_vector`` to ``map_raster.crs`` and excludes NoData.

    Parameters
    ----------
    map_raster : str | Path | RasterData
        Predicted raster map to evaluate.
    reference_vector : str | Path | geopandas.GeoDataFrame
        Independent reference point or polygon vector layer.
    target_col : str
        Column name in ``reference_vector`` holding ground-truth values.
    task : {"auto", "classification", "regression"}, optional
        Validation task type, by default ``"auto"``.
    band : int, optional
        1-based band index to validate from ``map_raster``, by default ``1``.
    code_to_class : Mapping[int, Any] | None, optional
        Optional mapping from integer raster pixel codes to reference class
        labels (for example ``model.code_to_class``).
    labels : Sequence[Any] | None, optional
        Optional ordered sequence of class labels for the confusion matrix.
    all_touched : bool, optional
        Passed to :func:`rsflow.ml.extract_samples`, by default ``False``.
    max_samples_per_geometry : int | None, optional
        Optional cap on samples extracted per reference geometry.
    random_state : int | None, optional
        Random seed used when ``max_samples_per_geometry`` is set.

    Returns
    -------
    ValidationResult
        Structured accuracy/error metrics and per-class diagnostics.
    """
    if task not in ("auto", "classification", "regression"):
        msg = f"task must be 'auto', 'classification', or 'regression', got {task!r}."
        raise ValueError(msg)

    map_1band = _load_single_band_map(map_raster, band=band)
    samples = extract_samples(
        map_1band,
        reference_vector,
        target_col,
        drop_nodata=True,
        all_touched=all_touched,
        max_samples_per_geometry=max_samples_per_geometry,
        random_state=random_state,
    )

    y_pred_raw = samples.X[:, 0]
    y_true_raw = samples.y

    resolved_task: TaskType
    if task == "auto":
        if code_to_class is not None or labels is not None:
            resolved_task = "classification"
        elif np.issubdtype(y_true_raw.dtype, np.floating):
            resolved_task = "regression"
        else:
            resolved_task = "classification"
    else:
        resolved_task = task

    if resolved_task == "classification":
        y_true = np.asarray(y_true_raw)
        if code_to_class is not None:
            if np.issubdtype(y_pred_raw.dtype, np.floating) and not np.all(
                np.equal(np.mod(y_pred_raw, 1.0), 0.0)
            ):
                msg = (
                    "Map raster contains non-integer pixel values that cannot "
                    "be mapped via code_to_class."
                )
                raise ValueError(msg)
            codes = np.rint(y_pred_raw).astype(np.int64)
            uniq_codes, inv = np.unique(codes, return_inverse=True)
            known_codes = set(code_to_class.keys())
            unknown = [int(c) for c in uniq_codes.tolist() if int(c) not in known_codes]
            if unknown:
                msg = (
                    f"Map raster contains pixel codes not present in code_to_class: "
                    f"{unknown!r}. Known codes: {sorted(known_codes)!r}."
                )
                raise ValueError(msg)
            mapped_uniq = np.array([code_to_class[int(c)] for c in uniq_codes.tolist()])
            y_pred = mapped_uniq[inv.ravel()]
        elif (
            np.issubdtype(y_true.dtype, np.integer)
            and y_true.dtype.kind != "b"
            and np.issubdtype(y_pred_raw.dtype, np.floating)
            and np.all(np.equal(np.mod(y_pred_raw, 1.0), 0.0))
        ):
            y_true = y_true.astype(np.int64)
            y_pred = np.rint(y_pred_raw).astype(np.int64)
        else:
            y_pred = np.asarray(y_pred_raw)

        metrics = compute_metrics(y_true, y_pred, task="classification")
        label_tuple: tuple[Any, ...] = (
            tuple(labels)
            if labels is not None
            else tuple(sorted(set(y_true.tolist()) | set(y_pred.tolist())))
        )

        cm = np.asarray(
            sklearn_confusion_matrix(y_true, y_pred, labels=list(label_tuple)),
            dtype=np.int64,
        )
        diag = np.diag(cm).astype(np.float64)
        row_sums = cm.sum(axis=1)
        col_sums = cm.sum(axis=0)
        safe_rows = np.where(row_sums > 0, row_sums, 1)
        safe_cols = np.where(col_sums > 0, col_sums, 1)
        pa_vals = np.where(row_sums > 0, diag / safe_rows, 0.0)
        ua_vals = np.where(col_sums > 0, diag / safe_cols, 0.0)

        producers_acc = {lbl: float(pa_vals[i]) for i, lbl in enumerate(label_tuple)}
        users_acc = {lbl: float(ua_vals[i]) for i, lbl in enumerate(label_tuple)}
        support = {lbl: int(row_sums[i]) for i, lbl in enumerate(label_tuple)}

        return ValidationResult(
            task="classification",
            n_samples=samples.n_samples,
            metrics=metrics,
            y_true=y_true,
            y_pred=y_pred,
            coords=samples.coords,
            labels=label_tuple,
            confusion_matrix=cm,
            producers_accuracy=producers_acc,
            users_accuracy=users_acc,
            class_support=support,
        )

    y_true_f = np.asarray(y_true_raw, dtype=np.float64)
    y_pred_f = np.asarray(y_pred_raw, dtype=np.float64)
    metrics = compute_metrics(y_true_f, y_pred_f, task="regression")
    bias = float(np.mean(y_pred_f - y_true_f))
    mean_true = float(np.mean(y_true_f))
    rrmse = (
        float(metrics["rmse"] / abs(mean_true) * 100.0)
        if abs(mean_true) > 1e-12
        else float("nan")
    )
    metrics["bias"] = bias
    metrics["rrmse"] = rrmse

    return ValidationResult(
        task="regression",
        n_samples=samples.n_samples,
        metrics=metrics,
        y_true=y_true_f,
        y_pred=y_pred_f,
        coords=samples.coords,
    )
