# rsflow

**Lightweight, cloud-native Python toolkit for remote sensing preprocessing and spatial-aware machine learning**, inspired by R's `RStoolbox`.

[![PyPI](https://img.shields.io/pypi/v/rsflow)](https://pypi.org/project/rsflow/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusri-k/rsflow/blob/main/examples/quickstart_colab.ipynb)

```bash
pip install rsflow
```

---

## Core Modules

| Module | What It Does | Guide |
| :--- | :--- | :--- |
| **`rsflow.io`** | GeoTIFF & Cloud-Optimized GeoTIFF (COG) reading/writing, strict 3D `RasterData` container, categorical raster-to-vector polygonization (`polygonize_raster`), and lazy optional `xarray`/`rioxarray` bridge. | [I/O & COG Guide](guide/io.md) |
| **`rsflow.preprocess`** | Multi-raster alignment, AOI clipping & seamless mosaicking, layer stacking & cloud-free temporal compositing, Sentinel-2 SCL & Landsat C2 QA masking, reflectance scaling, vectorized topographic correction (`cosine`, `c`, `minnaert`, `scs+c`), safe AST band math, normalization & windowed PCA, radiometric histogram matching, Change Vector Analysis, thematic change matrices, zonal statistics, and NoData-safe focal texture statistics. | [Preprocessing Guide](guide/preprocess.md) |
| **`rsflow.ml`** | Vector sample extraction, Spatial Block Cross-Validation, `scikit-learn` training (`fit_from_vector`), memory-safe windowed raster inference with probabilities & uncertainty, independent map validation (`validate_map`), windowed unsupervised clustering (`unsupervised_cluster`), and C-speed post-classification cleanup (`sieve_classes`, `majority_filter`). | [Spatial ML Guide](guide/ml.md) |

## Design Principles

- **Lightweight pre-built wheels only** — Depends only on `numpy`, `scipy`, `rasterio`, `scikit-learn`, and `geopandas`; no deep-learning frameworks or system GDAL compilation required.
- **Spatial integrity by default** — Enforces grid/CRS consistency, prevents spatial cross-validation leakage via spatial blocking, and never mutates input arrays or profiles.
- **Cloud-native ready** — Consistent `cog=True` Cloud-Optimized GeoTIFF export across raster writers, preprocessing tools, and windowed ML inference.

!!! tip "Try it in your browser"
    Launch the self-contained Central Kalimantan forestry demo notebook in [Google Colab](https://colab.research.google.com/github/yusri-k/rsflow/blob/main/examples/quickstart_colab.ipynb), or jump to [Getting Started](getting-started.md).
