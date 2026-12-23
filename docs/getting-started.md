# Getting Started

## Installation

`rsflow` requires **Python 3.10+** and uses only pre-built binary wheels for its core dependencies (`numpy`, `scipy`, `rasterio`, `scikit-learn`, `geopandas`).

### Core package

```bash
pip install rsflow
```

### Optional `xarray` interoperability

`xarray` and `rioxarray` are lazy-imported optional extras:

```bash
pip install "rsflow[xarray]"
```

### Latest development version (GitHub)

```bash
pip install "git+https://github.com/yusri-k/rsflow.git"
```

### Development & documentation setup

```bash
git clone https://github.com/yusri-k/rsflow.git
cd rsflow
pip install -e ".[dev,xarray,docs]"
```

---

## The `RasterData` Container

All in-memory raster operations in `rsflow` exchange [`RasterData`](api/io.md) objects:

- `data`: 3D `np.ndarray` (or `np.ma.MaskedArray`) with shape `(count, height, width)`.
- `profile`: Rasterio-compatible metadata dictionary.
- `crs` & `transform`: Coordinate reference system (`rasterio.crs.CRS | None`) and affine geotransform (`rasterio.Affine`).
- `nodata` & `descriptions`: NoData sentinel value and per-band names tuple.
- Derived properties: `count`, `height`, `width`, `shape`, `res`, and `bounds`.

Most functions across `rsflow.preprocess` and `rsflow.ml` accept either a file path (`str | Path`) or a `RasterData` object directly.

---

## End-to-End Example

```python
import rsflow as rf

# 1. Align multi-resolution Sentinel-2, SCL, and DEM layers to the 10 m grid
s2, scl, dem = rf.preprocess.align_rasters(
    ["s2_10m.tif", "scl_20m.tif", "dem_30m.tif"],
    reference="s2_10m.tif",
    resampling=["bilinear", "nearest", "bilinear"],
)

# 2. Mask clouds/shadows, scale PB04 reflectance, and apply SCS+C terrain correction
s2_clean = rf.preprocess.mask_sentinel2_scl(s2, scl, nodata=0)
s2_sr = rf.preprocess.scale_reflectance(
    s2_clean, sensor="sentinel2_pb04", nodata=-9999.0
)
s2_ready = rf.preprocess.topo_correct(
    s2_sr,
    dem,
    sun_zenith=38.0,
    sun_azimuth=135.0,
    method="scs+c",
    out_path="s2_ready.tif",
)

# 3. Train a spatial-aware regression model using Spatial Block Cross-Validation
model = rf.ml.fit_from_vector(
    s2_ready,
    "carbon_plots.gpkg",
    target_col="agb_ton_ha",
    cv="spatial_block",
    n_splits=5,
    block_size=240.0,
)
print(model.cv_summary)

# 4. Run windowed inference and export outputs as Cloud-Optimized GeoTIFFs
rf.ml.predict_to_raster(
    model,
    "s2_ready.tif",
    "agb_cog.tif",
    block_size=512,
    uncertainty_path="agb_uncertainty_cog.tif",
    cog=True,
)
```
