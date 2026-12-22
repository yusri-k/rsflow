# Spatial-Aware Machine Learning

The `rsflow.ml` module connects raster stacks and vector ground-truth layers to `scikit-learn` models with spatial cross-validation and memory-safe windowed inference.

## 1. Extracting Training Samples

`extract_samples` reads feature values at `Point`/`MultiPoint` (via vectorized `rasterio.transform.rowcol`) and `Polygon`/`MultiPolygon` (via `rasterio.features.rasterize`) geometries.

- Automatically reprojects the vector layer when its CRS differs from `raster.crs`.
- Drops pixels containing `nodata` or non-finite values when `drop_nodata=True`.
- Supports `max_samples_per_geometry` with deterministic `random_state` so large training polygons do not overwhelm smaller polygons.

```python
import rsflow as rf

samples = rf.ml.extract_samples(
    "s2_ready.tif",
    "carbon_plots.gpkg",
    target_col="agb_ton_ha",
    drop_nodata=True,
    max_samples_per_geometry=50,
    random_state=42,
)
print(samples.n_samples, samples.n_features, samples.feature_names)
```

---

## 2. Why Spatial Block Cross-Validation?

Remote sensing pixels exhibit strong spatial autocorrelation: neighboring pixels from the same forest stand or training polygon have nearly identical spectra. Standard random K-fold splits scatter adjacent pixels across both train and validation folds, causing **spatial data leakage** and overly optimistic accuracy estimates.

`spatial_block_cv` partitions sample coordinates into discrete square spatial blocks (`spatial_block_groups`) so all pixels within a block stay strictly in either the training fold or the validation fold:

- For **classification**, uses `StratifiedGroupKFold` when every class spans at least `n_splits` spatial blocks (falling back safely to `GroupKFold` otherwise).
- For **regression**, uses `GroupKFold`.

---

## 3. Training Models (`fit_from_vector`)

`fit_from_vector` combines sample extraction, cross-validation, metric computation (`compute_metrics`), and final fitting into a single call returning a [`RasterModel`](../api/ml.md).

- Supports any `scikit-learn` estimator or `Pipeline` (cloned internally so your estimator object is never mutated).
- Defaults to `RandomForestClassifier` or `RandomForestRegressor` when `estimator=None`, auto-detecting `"classification"` vs `"regression"` from `estimator` or target dtype (`task="auto"`).
- Automatically encodes string classification labels (e.g., `"forest"`, `"shrub"`, `"open"`) into contiguous integer raster codes while keeping `model.class_to_code` and `model.code_to_class`.

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(n_estimators=100, random_state=42)),
    ]
)

model = rf.ml.fit_from_vector(
    "s2_ready.tif",
    "carbon_plots.gpkg",
    target_col="agb_ton_ha",
    estimator=pipe,
    cv="spatial_block",
    n_splits=5,
    block_size=240.0,
    random_state=42,
)

print(model.cv_summary)
# {'r2': ..., 'r2_mean': ..., 'r2_std': ..., 'rmse': ..., 'mae': ...}
```

---

## 4. Memory-Safe Windowed Prediction (`predict_to_raster`)

When passed a raster file path, `predict_to_raster` streams the input window-by-window (`block_size × block_size`) via `rasterio.open` without loading the entire scene into RAM, skips all-NoData windows, and optionally writes:

- **`proba_path`** (classification only): multi-band `float32` class probabilities with band descriptions set to class names.
- **`uncertainty_path`**: single-band `float32` uncertainty raster:
  - **Classification:** `1.0 - max(proba)` in `[0.0, 1.0]`.
  - **Regression:** standard deviation across base estimators for ensembles exposing `estimators_` (such as `RandomForestRegressor`, `ExtraTreesRegressor`, or `BaggingRegressor`, including when wrapped in a `sklearn.pipeline.Pipeline`).
- **`cog=True`**: converts all written outputs on disk to Cloud-Optimized GeoTIFFs via GDAL's `COG` driver.

```python
rf.ml.predict_to_raster(
    model,
    "s2_ready.tif",
    "outputs/agb_cog.tif",
    block_size=512,
    uncertainty_path="outputs/agb_uncertainty_cog.tif",
    cog=True,
)
assert rf.io.is_cog("outputs/agb_cog.tif")
```
