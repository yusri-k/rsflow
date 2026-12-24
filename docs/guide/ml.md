# Spatial-Aware Machine Learning

The `rsflow.ml` module connects raster stacks and vector ground-truth layers to `scikit-learn` workflows with spatial cross-validation, memory-safe windowed inference, independent map validation, windowed unsupervised clustering, and C-speed post-classification cleanup.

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

!!! tip "Full `scikit-learn` interoperability"
    `RasterModel` wraps the underlying fitted `scikit-learn` object directly on `model.estimator`, so you can immediately serialize models with `joblib.dump(model, "model.joblib")`, inspect `feature_importances_`, or pass tuned `GridSearchCV` / `Pipeline` estimators straight into `fit_from_vector`.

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

---

## 5. Independent Map Validation (`validate_map`)

Validate any finished classification or continuous prediction raster against an independent reference point or polygon dataset (with automatic CRS reprojection and NoData filtering):

- **Classification maps:** Computes `overall_accuracy`, `kappa`, `f1_macro`, `f1_weighted`, a `(K, K)` confusion matrix (rows = reference, columns = map), and per-class producer's accuracy (recall), user's accuracy (precision), and support. Pass `code_to_class=model.code_to_class` to compare integer-coded rasters against string labels.
- **Regression maps:** Computes `r2`, `rmse`, `mae`, `bias` (mean error), and `rrmse` (relative RMSE %).

```python
val = rf.ml.validate_map(
    "outputs/landcover_cog.tif",
    "validation_plots.gpkg",
    target_col="land_cover",
    code_to_class=lc_model.code_to_class,
)
print(val.summary())
```

---

## 6. Unsupervised Clustering (`unsupervised_cluster`)

Cluster large multi-band rasters without labeled ground truth using `KMeans` or `MiniBatchKMeans`. A lightweight two-pass windowed sampling strategy draws up to `n_samples` spatially proportional valid pixels, optionally standardizes features (`standardize=True`), and predicts cluster IDs block-by-block—either in memory (`out_path=None`) or streamed directly to GeoTIFF / COG on disk.

```python
clusters = rf.ml.unsupervised_cluster(
    "s2_ready.tif",
    n_clusters=6,
    algorithm="minibatch_kmeans",
    standardize=True,
    n_samples=20_000,
    block_size=512,
    out_path="outputs/clusters_cog.tif",
    cog=True,
)
print(clusters.cluster_counts, clusters.inertia)
```

---

## 7. Post-Classification Cleanup (`sieve_classes`, `majority_filter`)

Classified land-cover maps often contain isolated single-pixel "salt-and-pepper" noise. `rsflow.ml` provides two C-speed vectorized categorical cleanup filters (requiring integer class maps):

- **`sieve_classes`**: Wraps GDAL's `rasterio.features.sieve` to remove connected patches smaller than `size` pixels (4- or 8-connectivity) while leaving NoData pixels untouched.
- **`majority_filter`**: Applies a separable `size × size` modal filter via `scipy.ndimage.convolve1d` with deterministic tie-breaking that preserves the center pixel's original class on ties, plus optional NoData preservation (`preserve_nodata=True`) or gap-filling (`preserve_nodata=False`).

```python
# 1. Remove isolated patches smaller than 10 pixels (8-way connectivity)
lc_sieved = rf.ml.sieve_classes(
    "outputs/landcover_cog.tif",
    size=10,
    connectivity=8,
)

# 2. Apply a 3x3 majority filter and export directly as a COG
lc_clean = rf.ml.majority_filter(
    lc_sieved,
    size=3,
    preserve_nodata=True,
    out_path="outputs/landcover_clean_cog.tif",
    cog=True,
)
```

!!! tip "Export cleaned maps as vector polygons"
    Once cleaned with `sieve_classes` / `majority_filter`, convert the integer map directly into a dissolved GeoPackage or GeoJSON layer using `rf.io.polygonize_raster(lc_clean, class_names=..., dissolve=True, out_path="outputs/landcover.gpkg")`.

