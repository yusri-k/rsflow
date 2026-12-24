# rsflow

An ergonomic, lightweight Python toolkit for remote sensing preprocessing and spatial-aware machine learning, inspired by R's `RStoolbox`.

[![PyPI](https://img.shields.io/pypi/v/rsflow)](https://pypi.org/project/rsflow/)
[![CI](https://github.com/yusri-k/rsflow/actions/workflows/ci.yml/badge.svg)](https://github.com/yusri-k/rsflow/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-009688?logo=materialformkdocs&logoColor=white)](https://yusri-k.github.io/rsflow/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusri-k/rsflow/blob/main/examples/quickstart_colab.ipynb)

---

## Why `rsflow`?

- **Lightweight, pre-built wheels only** — Built on `numpy`, `scipy`, `rasterio`, `scikit-learn`, and `geopandas` with no PyTorch/TensorFlow bloat or brittle system GDAL compilation (`xarray`/`rioxarray` stay strictly optional).
- **End-to-end, sensor-agnostic preprocessing** — Composable vectorized utilities for multi-raster alignment, ROI clipping & mosaicking, layer stacking, cloud-free temporal compositing, cloud masking, reflectance scaling, topographic correction, safe AST band math, normalization/PCA, change detection (CVA & thematic matrices), and zonal/focal statistics.
- **Spatial-aware ML & memory-safe inference** — Built-in Spatial Block Cross-Validation prevents spatial data leakage, windowed inference and clustering handle large scenes without exhausting RAM, plus independent map validation and C-speed post-classification cleanup.
- **Cloud-native COG ready** — Consistent `cog=True` Cloud-Optimized GeoTIFF export across raster I/O, preprocessing utilities, and windowed ML outputs, with built-in `is_cog` verification.

## Key Features

| Module | Purpose | Public API |
| :--- | :--- | :--- |
| **`rsflow.io`** | GeoTIFF/COG I/O, raster polygonization & lazy `xarray` bridge | `RasterData`, `read_raster`, `write_raster`, `write_cog`, `is_cog`, `polygonize_raster`, `to_xarray`, `from_xarray` |
| **`rsflow.preprocess`** | Alignment, clipping, mosaicking, stacking, compositing, zonal & focal stats, masking, scaling, terrain correction, band math, normalization, PCA, CVA & thematic change | `align_to_reference`, `align_rasters`, `clip_raster`, `mosaic_rasters`, `stack_rasters`, `temporal_composite`, `zonal_stats`, `focal_stats`, `apply_mask`, `mask_sentinel2_scl`, `mask_landsat_qa`, `scale_reflectance`, `compute_slope_aspect`, `compute_illumination`, `topo_correct`, `band_math`, `normalized_difference`, `normalize_raster`, `PCAResult`, `raster_pca`, `hist_match`, `change_vector_analysis`, `ThematicChangeResult`, `thematic_change` |
| **`rsflow.ml`** | Sample extraction, Spatial Block CV, training, windowed prediction, map validation, clustering & post-classification cleanup | `SampleData`, `extract_samples`, `spatial_block_groups`, `spatial_block_cv`, `compute_metrics`, `RasterModel`, `fit_from_vector`, `predict_to_raster`, `ValidationResult`, `validate_map`, `ClusterResult`, `unsupervised_cluster`, `sieve_classes`, `majority_filter` |

## Installation

Install `rsflow` from PyPI:

```bash
pip install rsflow
```

With optional `xarray` / `rioxarray` interoperability:

```bash
pip install "rsflow[xarray]"
```

Or install the latest development version from GitHub:

```bash
pip install "git+https://github.com/yusri-k/rsflow.git"
```

For local development, testing, and building documentation:

```bash
git clone https://github.com/yusri-k/rsflow.git
cd rsflow
pip install -e ".[dev,xarray,docs]"
```

## Quickstart

```python
import rsflow as rf

# 1. Align multi-resolution inputs to a 10 m Sentinel-2 grid
s2, scl, dem = rf.preprocess.align_rasters(
    ["s2_10m.tif", "scl_20m.tif", "dem_30m.tif"],
    reference="s2_10m.tif",
    resampling=["bilinear", "nearest", "bilinear"],
)

# 2. Mask clouds/shadows, scale PB04 reflectance, and apply SCS+C terrain correction
s2_masked = rf.preprocess.mask_sentinel2_scl(s2, scl, nodata=0)
s2_sr = rf.preprocess.scale_reflectance(
    s2_masked, sensor="sentinel2_pb04", nodata=-9999.0
)
s2_ready = rf.preprocess.topo_correct(
    s2_sr,
    dem,
    sun_zenith=38.0,
    sun_azimuth=135.0,
    method="scs+c",
    out_path="s2_ready.tif",
)

# 3. Train a spatial-aware Random Forest regressor with Spatial Block CV
model = rf.ml.fit_from_vector(
    s2_ready,
    "carbon_plots.gpkg",
    target_col="agb_ton_ha",
    cv="spatial_block",
    n_splits=5,
    block_size=240.0,
)
print(model.cv_summary)

# 4. Stream windowed predictions + ensemble uncertainty directly to Cloud-Optimized GeoTIFFs
rf.ml.predict_to_raster(
    model,
    "s2_ready.tif",
    "agb_cog.tif",
    block_size=512,
    uncertainty_path="agb_uncertainty_cog.tif",
    cog=True,
)
assert rf.io.is_cog("agb_cog.tif")
```

## Interactive Demo & Documentation

- **Google Colab Demo:** Run the self-contained end-to-end forestry workflow in your browser via [examples/quickstart_colab.ipynb](https://colab.research.google.com/github/yusri-k/rsflow/blob/main/examples/quickstart_colab.ipynb) (no external downloads required).
- **Full Documentation & API Reference:** [https://yusri-k.github.io/rsflow/](https://yusri-k.github.io/rsflow/)

## License

MIT License — see [LICENSE](LICENSE) for details.
