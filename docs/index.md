# rsflow

**Lightweight, cloud-native Python toolkit for remote sensing preprocessing and spatial-aware machine learning**, inspired by R's `RStoolbox`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusri-k/rsflow/blob/main/examples/quickstart_colab.ipynb)

---

## Core Modules

| Module | What It Does | Guide |
| :--- | :--- | :--- |
| **`rsflow.io`** | GeoTIFF & Cloud-Optimized GeoTIFF (COG) reading/writing, `RasterData` container, and lazy optional `xarray`/`rioxarray` bridge. | [I/O & COG Guide](guide/io.md) |
| **`rsflow.preprocess`** | Multi-raster alignment, Sentinel-2 SCL & Landsat C2 QA cloud masking, physical reflectance scaling, and vectorized topographic correction (`cosine`, `c`, `minnaert`, `scs+c`). | [Preprocessing Guide](guide/preprocess.md) |
| **`rsflow.ml`** | Vector sample extraction, Spatial Block Cross-Validation, scikit-learn model training, and memory-safe windowed raster inference with probabilities, uncertainty, and COG export. | [Spatial ML Guide](guide/ml.md) |

## Design Principles

- **Lightweight pre-built wheels only** — Depends only on `numpy`, `scipy`, `rasterio`, `scikit-learn`, and `geopandas`; no deep-learning frameworks or system GDAL compilation required.
- **Spatial integrity by default** — Enforces grid/CRS consistency, prevents spatial cross-validation leakage via spatial blocking, and never mutates input arrays or profiles.
- **Cloud-native ready** — Streams windowed predictions directly to disk and writes valid COGs with internal overviews.

!!! tip "Try it in your browser"
    Launch the self-contained Central Kalimantan forestry demo notebook in [Google Colab](https://colab.research.google.com/github/yusri-k/rsflow/blob/main/examples/quickstart_colab.ipynb), or jump to [Getting Started](getting-started.md).
