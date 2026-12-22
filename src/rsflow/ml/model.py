"""Spatial-aware model training and CV for raster classification and regression."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold

from rsflow.ml.cv import TaskType, auto_block_size, compute_metrics, spatial_block_cv
from rsflow.ml.extract import RasterInput, VectorInput, extract_samples

CVStrategy = Literal["spatial_block", "kfold"]


@dataclass
class RasterModel:
    """Fitted scikit-learn model paired with spatial metadata and CV diagnostics.

    Parameters
    ----------
    estimator : Any
        Fitted scikit-learn estimator trained on all valid extracted samples.
    task : {"classification", "regression"}
        Supervised learning task type.
    feature_names : tuple[str, ...]
        Input raster band/feature names.
    n_features : int
        Number of expected raster feature bands.
    classes : tuple[Any, ...] | None, optional
        Sorted unique target classes for classification tasks, by default ``None``.
    class_to_code : dict[Any, int] | None, optional
        Mapping from original class label to integer raster code.
    code_to_class : dict[int, Any] | None, optional
        Reverse mapping from integer raster code to original class label.
    cv_folds : list[dict[str, float]], optional
        Per-fold evaluation metric dictionaries.
    cv_summary : dict[str, float], optional
        Aggregated cross-validation summary with ``<metric>_mean``,
        ``<metric>_std``, and convenience alias ``<metric>`` equal to the mean.
    cv_strategy : str | None, optional
        Cross-validation strategy name (``"spatial_block"``, ``"kfold"``, or
        ``None``).
    block_size : float | None, optional
        Spatial block size used when ``cv_strategy == "spatial_block"``.
    """

    estimator: Any
    task: TaskType
    feature_names: tuple[str, ...]
    n_features: int
    classes: tuple[Any, ...] | None = None
    class_to_code: dict[Any, int] | None = None
    code_to_class: dict[int, Any] | None = None
    cv_folds: list[dict[str, float]] = field(default_factory=list)
    cv_summary: dict[str, float] = field(default_factory=dict)
    cv_strategy: str | None = None
    block_size: float | None = None


def _resolve_task_and_estimator(
    y: np.ndarray,
    estimator: Any,
    task: Literal["auto", "classification", "regression"],
    random_state: int | None,
) -> tuple[TaskType, Any]:
    """Infer task type and build default RandomForest estimator when needed."""
    if task not in ("auto", "classification", "regression"):
        msg = f"task must be 'auto', 'classification', or 'regression', got {task!r}."
        raise ValueError(msg)

    resolved_task: TaskType
    if estimator is not None:
        if task == "auto":
            if is_classifier(estimator):
                resolved_task = "classification"
            elif is_regressor(estimator):
                resolved_task = "regression"
            else:
                msg = (
                    "Could not infer task from estimator; pass "
                    "task='classification' or task='regression' explicitly."
                )
                raise ValueError(msg)
        else:
            resolved_task = task
        return resolved_task, estimator

    if task == "auto":
        if np.issubdtype(y.dtype, np.floating):
            resolved_task = "regression"
        else:
            resolved_task = "classification"
    else:
        resolved_task = task

    if resolved_task == "classification":
        default_est: Any = RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
        )
    else:
        default_est = RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
        )
    return resolved_task, default_est


def _encode_targets(
    y: np.ndarray,
    task: TaskType,
) -> tuple[
    np.ndarray,
    tuple[Any, ...] | None,
    dict[Any, int] | None,
    dict[int, Any] | None,
]:
    """Encode targets for fitting and build class-to-integer-code mappings."""
    if task == "regression":
        return np.asarray(y, dtype=np.float64), None, None, None

    y_arr = np.asarray(y)
    unique_vals = tuple(np.unique(y_arr).tolist())
    if len(unique_vals) < 2:
        msg = (
            "Classification requires at least 2 distinct target classes, "
            f"got {len(unique_vals)}."
        )
        raise ValueError(msg)

    if np.issubdtype(y_arr.dtype, np.integer) and y_arr.dtype.kind != "b":
        class_to_code = {int(cls): int(cls) for cls in unique_vals}
        code_to_class: dict[int, Any] = {int(cls): int(cls) for cls in unique_vals}
        y_encoded = y_arr.astype(np.int64)
        classes: tuple[Any, ...] = tuple(int(cls) for cls in unique_vals)
        return y_encoded, classes, class_to_code, code_to_class

    class_to_code = {cls: idx for idx, cls in enumerate(unique_vals)}
    code_to_class = {idx: cls for idx, cls in enumerate(unique_vals)}
    y_encoded = np.array([class_to_code[v] for v in y_arr.tolist()], dtype=np.int64)
    return y_encoded, unique_vals, class_to_code, code_to_class


def _summarize_cv_folds(cv_folds: list[dict[str, float]]) -> dict[str, float]:
    """Aggregate per-fold metrics into mean, std, and convenience aliases."""
    if not cv_folds:
        return {}
    summary: dict[str, float] = {}
    for metric_name in cv_folds[0]:
        values = np.asarray([fold[metric_name] for fold in cv_folds], dtype=np.float64)
        mean_val = float(np.mean(values))
        std_val = float(np.std(values))
        summary[metric_name] = mean_val
        summary[f"{metric_name}_mean"] = mean_val
        summary[f"{metric_name}_std"] = std_val
    return summary


def fit_from_vector(
    raster: RasterInput,
    vector: VectorInput,
    target_col: str,
    *,
    estimator: Any = None,
    task: Literal["auto", "classification", "regression"] = "auto",
    cv: CVStrategy | None = "spatial_block",
    n_splits: int = 5,
    block_size: float | None = None,
    all_touched: bool = False,
    max_samples_per_geometry: int | None = None,
    random_state: int | None = 42,
) -> RasterModel:
    """Extract training samples from vector geometries, run CV, and fit a model.

    Parameters
    ----------
    raster : str | Path | RasterData
        Feature raster stack.
    vector : str | Path | geopandas.GeoDataFrame
        Training vector layer containing geometries and ``target_col``.
    target_col : str
        Column name holding target labels or continuous values.
    estimator : Any, optional
        Scikit-learn estimator (or ``Pipeline``). Cloned internally so the
        caller's object is never mutated. Defaults to ``RandomForestClassifier``
        or ``RandomForestRegressor`` based on ``task``.
    task : {"auto", "classification", "regression"}, optional
        Learning task type, by default ``"auto"``.
    cv : {"spatial_block", "kfold"} | None, optional
        Cross-validation strategy, by default ``"spatial_block"``. Pass ``None``
        to skip cross-validation.
    n_splits : int, optional
        Number of cross-validation folds (must be ``>= 2`` when ``cv`` is set),
        by default ``5``.
    block_size : float | None, optional
        Spatial block side length in CRS units when ``cv="spatial_block"``.
        Automatically inferred from sample extent if ``None``.
    all_touched : bool, optional
        Passed to :func:`rsflow.ml.extract_samples`, by default ``False``.
    max_samples_per_geometry : int | None, optional
        Optional cap on extracted pixels per vector geometry, by default ``None``.
    random_state : int | None, optional
        Random seed for subsampling, K-fold shuffling, and default estimators,
        by default ``42``.

    Returns
    -------
    RasterModel
        Fitted model container with class mappings and cross-validation metrics.
    """
    if cv not in (None, "spatial_block", "kfold"):
        msg = f"cv must be 'spatial_block', 'kfold', or None, got {cv!r}."
        raise ValueError(msg)

    samples = extract_samples(
        raster,
        vector,
        target_col,
        drop_nodata=True,
        all_touched=all_touched,
        max_samples_per_geometry=max_samples_per_geometry,
        random_state=random_state,
    )

    resolved_task, base_estimator = _resolve_task_and_estimator(
        samples.y,
        estimator,
        task,
        random_state,
    )
    y_encoded, classes, class_to_code, code_to_class = _encode_targets(
        samples.y,
        resolved_task,
    )

    cv_folds: list[dict[str, float]] = []
    resolved_block_size: float | None = None

    if cv is not None:
        if cv == "spatial_block":
            resolved_block_size = (
                auto_block_size(samples.coords, n_splits=n_splits)
                if block_size is None
                else float(block_size)
            )
            splits = spatial_block_cv(
                samples.coords,
                y=y_encoded,
                block_size=resolved_block_size,
                n_splits=n_splits,
                task=resolved_task,
            )
        else:
            if isinstance(n_splits, bool) or n_splits < 2:
                msg = f"n_splits must be an integer >= 2, got {n_splits!r}."
                raise ValueError(msg)
            if resolved_task == "classification":
                kfold: StratifiedKFold | KFold = StratifiedKFold(
                    n_splits=n_splits,
                    shuffle=True,
                    random_state=random_state,
                )
                splits = [
                    (
                        np.asarray(tr, dtype=np.int64),
                        np.asarray(te, dtype=np.int64),
                    )
                    for tr, te in kfold.split(samples.X, y_encoded)
                ]
            else:
                kfold = KFold(
                    n_splits=n_splits,
                    shuffle=True,
                    random_state=random_state,
                )
                splits = [
                    (
                        np.asarray(tr, dtype=np.int64),
                        np.asarray(te, dtype=np.int64),
                    )
                    for tr, te in kfold.split(samples.X)
                ]

        for train_idx, test_idx in splits:
            fold_est = clone(base_estimator)
            fold_est.fit(samples.X[train_idx], y_encoded[train_idx])
            y_pred = fold_est.predict(samples.X[test_idx])
            cv_folds.append(
                compute_metrics(y_encoded[test_idx], y_pred, task=resolved_task)
            )

    final_estimator = clone(base_estimator)
    final_estimator.fit(samples.X, y_encoded)

    return RasterModel(
        estimator=final_estimator,
        task=resolved_task,
        feature_names=samples.feature_names,
        n_features=samples.n_features,
        classes=classes,
        class_to_code=class_to_code,
        code_to_class=code_to_class,
        cv_folds=cv_folds,
        cv_summary=_summarize_cv_folds(cv_folds),
        cv_strategy=cv,
        block_size=resolved_block_size,
    )
