"""Spatial block cross-validation splitters and evaluation metrics."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

TaskType = Literal["classification", "regression"]


def _validate_coords(coords: np.ndarray) -> np.ndarray:
    """Validate 2D ``(n_samples, 2)`` finite coordinate array."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        msg = f"coords must be a 2D array with shape (n_samples, 2), got {arr.shape}."
        raise ValueError(msg)
    if arr.shape[0] == 0:
        msg = "coords must contain at least one sample."
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "coords must contain only finite numeric values."
        raise ValueError(msg)
    return arr


def auto_block_size(coords: np.ndarray, n_splits: int = 5) -> float:
    """Compute a reasonable default spatial block size from coordinate extent."""
    arr = _validate_coords(coords)
    x_span = float(np.ptp(arr[:, 0]))
    y_span = float(np.ptp(arr[:, 1]))
    max_span = max(x_span, y_span)
    if max_span <= 0.0:
        msg = (
            "Cannot infer block_size automatically when all sample coordinates "
            "are identical."
        )
        raise ValueError(msg)
    return max_span / float(max(n_splits, 4))


def spatial_block_groups(coords: np.ndarray, block_size: float) -> np.ndarray:
    """Assign each sample coordinate to a discrete 2D spatial grid block ID.

    Parameters
    ----------
    coords : np.ndarray
        2D array of shape ``(n_samples, 2)`` containing ``(x, y)`` coordinates.
    block_size : float
        Positive side length of each square spatial block in CRS units.

    Returns
    -------
    np.ndarray
        1D integer array of unique contiguous block IDs ``0..(n_blocks - 1)``.
    """
    arr = _validate_coords(coords)
    if not math.isfinite(block_size) or block_size <= 0.0:
        msg = f"block_size must be a positive finite number, got {block_size!r}."
        raise ValueError(msg)

    x_min = float(np.min(arr[:, 0]))
    y_min = float(np.min(arr[:, 1]))
    bx = np.floor((arr[:, 0] - x_min) / float(block_size)).astype(np.int64)
    by = np.floor((arr[:, 1] - y_min) / float(block_size)).astype(np.int64)

    block_pairs = np.column_stack([bx, by])
    _, group_ids = np.unique(block_pairs, axis=0, return_inverse=True)
    return np.asarray(group_ids, dtype=np.int64).ravel()


def spatial_block_cv(
    coords: np.ndarray,
    *,
    y: np.ndarray | None = None,
    block_size: float | None = None,
    n_splits: int = 5,
    task: TaskType = "regression",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate spatial block cross-validation train/test index splits.

    Groups samples into non-overlapping square blocks so spatially adjacent
    pixels are never split across training and validation folds. For
    ``task="classification"`` with ``y`` provided, uses
    ``StratifiedGroupKFold`` when every class spans at least ``n_splits``
    spatial blocks, otherwise falls back safely to ``GroupKFold``.

    Parameters
    ----------
    coords : np.ndarray
        2D array of shape ``(n_samples, 2)`` containing sample coordinates.
    y : np.ndarray | None, optional
        1D target array used for stratification when ``task="classification"``.
    block_size : float | None, optional
        Side length of each spatial block. If ``None``, inferred automatically
        from the coordinate extent.
    n_splits : int, optional
        Number of cross-validation folds (must be ``>= 2``), by default ``5``.
    task : {"classification", "regression"}, optional
        Learning task type, by default ``"regression"``.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        List of ``(train_idx, test_idx)`` integer index arrays for each fold.
    """
    if task not in ("classification", "regression"):
        msg = f"task must be 'classification' or 'regression', got {task!r}."
        raise ValueError(msg)
    if isinstance(n_splits, bool) or n_splits < 2:
        msg = f"n_splits must be an integer >= 2, got {n_splits!r}."
        raise ValueError(msg)

    arr = _validate_coords(coords)
    if arr.shape[0] < n_splits:
        msg = (
            f"Number of samples ({arr.shape[0]}) is smaller than n_splits ({n_splits})."
        )
        raise ValueError(msg)

    y_arr: np.ndarray | None = None
    if y is not None:
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or y_arr.shape[0] != arr.shape[0]:
            msg = f"y must be 1D with length {arr.shape[0]}, got shape {y_arr.shape}."
            raise ValueError(msg)

    eff_block_size = (
        auto_block_size(arr, n_splits=n_splits)
        if block_size is None
        else float(block_size)
    )
    groups = spatial_block_groups(arr, eff_block_size)
    n_blocks = int(np.unique(groups).size)
    if n_blocks < n_splits:
        msg = (
            f"Only {n_blocks} spatial blocks were generated for "
            f"block_size={eff_block_size:g}, which is fewer than "
            f"n_splits={n_splits}. Use a smaller block_size or fewer n_splits."
        )
        raise ValueError(msg)

    use_stratified = False
    if task == "classification" and y_arr is not None:
        unique_classes = np.unique(y_arr)
        min_groups_per_class = min(
            int(np.unique(groups[y_arr == cls]).size) for cls in unique_classes
        )
        use_stratified = min_groups_per_class >= n_splits

    splitter: StratifiedGroupKFold | GroupKFold = (
        StratifiedGroupKFold(n_splits=n_splits)
        if use_stratified
        else GroupKFold(n_splits=n_splits)
    )
    return [
        (np.asarray(train_idx, dtype=np.int64), np.asarray(test_idx, dtype=np.int64))
        for train_idx, test_idx in splitter.split(arr, y_arr, groups)
    ]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    task: TaskType,
) -> dict[str, float]:
    """Compute standard remote sensing classification or regression metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth target values.
    y_pred : np.ndarray
        Model predicted values.
    task : {"classification", "regression"}
        Evaluation task type.

    Returns
    -------
    dict[str, float]
        For classification: ``overall_accuracy``, ``kappa``, ``f1_macro``,
        ``f1_weighted``. For regression: ``r2``, ``rmse``, ``mae``.
    """
    if task not in ("classification", "regression"):
        msg = f"Unknown task {task!r}. Expected 'classification' or 'regression'."
        raise ValueError(msg)

    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)

    if task == "classification":
        oa = float(accuracy_score(yt, yp))
        kappa = float(cohen_kappa_score(yt, yp))
        if math.isnan(kappa):
            kappa = 1.0 if np.array_equal(yt, yp) else 0.0
        f1_mac = float(f1_score(yt, yp, average="macro", zero_division=0))
        f1_w = float(f1_score(yt, yp, average="weighted", zero_division=0))
        return {
            "overall_accuracy": oa,
            "kappa": kappa,
            "f1_macro": f1_mac,
            "f1_weighted": f1_w,
        }

    r2 = float(r2_score(yt, yp))
    rmse = float(math.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    return {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
    }
