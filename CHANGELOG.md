# Changelog

All notable changes to `rsflow` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-23

Initial public release of `rsflow` — a lightweight, cloud-native Python toolkit
for remote sensing preprocessing and spatial-aware machine learning, built solely
on pre-built binary wheels (`numpy`, `scipy`, `rasterio`, `scikit-learn`, and
`geopandas`).

### Added

#### `rsflow.io` — GeoTIFF, COG & Optional `xarray` Bridge
- `RasterData`: Strict 3D `(count, height, width)` in-memory raster container
  with derived `count`, `height`, `width`, `shape`, `res`, and `bounds` properties.
- `read_raster`, `write_raster`, `write_cog`, `is_cog`: GeoTIFF and GDAL
  Cloud-Optimized GeoTIFF (COG) I/O supporting band subsets, windowed reads,
  masked arrays, GDAL virtual paths, and automatic parent directory creation.
- `to_xarray`, `from_xarray`: Lazy-imported optional `xarray`/`rioxarray` bridge
  installed via `pip install "rsflow[xarray]"`.

#### `rsflow.preprocess` — Vectorized Preprocessing & Spatial Analysis
- **Alignment:** `align_to_reference`, `align_rasters` for multi-resolution and
  multi-CRS grid harmonization with per-raster resampling kernels.
- **Cloud Masking & Scaling:** `apply_mask`, `mask_sentinel2_scl`,
  `mask_landsat_qa`, and `scale_reflectance` (Sentinel-2 L2A, PB04, Landsat C2
  presets, and custom scale/offset).
- **Topographic Correction:** `compute_slope_aspect`, `compute_illumination`,
  and `topo_correct` (`"cosine"`, `"c"`, `"minnaert"`, `"scs+c"`).
- **Universal Band Math:** Safe AST-evaluated `band_math` (no `eval()`) with
  expression chaining and callable support, plus `normalized_difference`.
- **Normalization & PCA:** Per-band `normalize_raster` (`"zscore"`, `"minmax"`,
  `"percentile"`) and memory-safe two-pass windowed `raster_pca` (`PCAResult`).
- **Multi-Temporal & Radiometric:** `hist_match` (exact empirical CDF matching),
  `change_vector_analysis` (2-band & N-band CVA), and `thematic_change`
  (`ThematicChangeResult` with pixel/hectare transition matrices and lookup codes).
- **Spatial Operations:** AOI `clip_raster` and multi-tile `mosaic_rasters`
  (`"first"`, `"last"`, `"min"`, `"max"`, `"mean"`, optional `match_hist=True`).
- **Stacking & Compositing:** `stack_rasters` and cloud-free `temporal_composite`
  (`"median"`, `"mean"`, `"min"`, `"max"`, `"std"`, `"percentile"`).
- **Zonal & Focal Statistics:** Overlap-accurate, window-based `zonal_stats`
  (continuous stats + dynamic percentiles and categorical hectare areas) and
  NoData-safe C-speed `focal_stats` (`"square"` / `"circle"` footprints).
- **Universal COG Export:** Consistent keyword-only `cog: bool = False` support
  across all raster-writing preprocessing functions.

#### `rsflow.ml` — Spatial-Aware Machine Learning
- **Sampling & Spatial CV:** `SampleData`, `extract_samples` (points & polygons
  with auto-reprojection and per-geometry subsampling), `spatial_block_groups`,
  `spatial_block_cv` (`StratifiedGroupKFold` / `GroupKFold`), and `compute_metrics`.
- **Training & Windowed Inference:** `RasterModel`, `fit_from_vector` (any
  `scikit-learn` estimator or `Pipeline`), and memory-safe block-wise
  `predict_to_raster` with `proba_path`, `uncertainty_path`, and `cog=True`.
- **Validation & Unsupervised Clustering:** `ValidationResult`, `validate_map`
  (confusion matrix, PA/UA, OA/Kappa/F1, R²/RMSE/MAE/bias/rRMSE), `ClusterResult`,
  and windowed `unsupervised_cluster` (`KMeans` / `MiniBatchKMeans`).
- **Post-Classification Cleanup:** C-speed vectorized `sieve_classes` and
  `majority_filter` with deterministic tie-breaking and COG export.

#### Documentation, Packaging & Demo
- MkDocs Material documentation site with automated `mkdocstrings` API reference
  deployed to GitHub Pages (`https://yusri-k.github.io/rsflow/`).
- Self-contained Google Colab quickstart notebook (`examples/quickstart_colab.ipynb`)
  showcasing the full `v0.1.0` forestry workflow.
- GitHub Actions CI (`ruff`, `mypy` with NumPy stubs, Python 3.10–3.12 test
  matrix, wheel/sdist build) and OIDC Trusted Publishing workflow for PyPI.
