# Preprocessing & Analysis

The `rsflow.preprocess` module provides a complete, vectorized preprocessing and spatial analysis toolkit: multi-sensor alignment, cloud/shadow masking, reflectance scaling, topographic correction, safe AST band math, normalization and windowed PCA, radiometric histogram matching, Change Vector Analysis and thematic change matrices, ROI clipping and mosaicking, layer stacking, cloud-free temporal compositing, zonal statistics, and focal texture statistics—all with consistent `cog=True` export support.

## Multi-Raster Alignment

Use `align_to_reference` for a single raster or `align_rasters` for a batch. When a source already shares the exact `crs`, `transform`, `height`, `width`, and `nodata` of the reference, `rsflow` copies the data directly without unnecessary re-interpolation.

```python
import rsflow as rf

s2, scl, dem = rf.preprocess.align_rasters(
    ["s2_10m.tif", "scl_20m.tif", "dem_30m.tif"],
    reference="s2_10m.tif",
    resampling=["bilinear", "nearest", "bilinear"],
    out_dir="aligned/",
)
```

!!! tip "Choosing `resampling`: `bilinear` vs `nearest`"
    - Use **`"bilinear"`** (or `"cubic"`) for continuous physical rasters such as surface reflectance bands and elevation (DEMs).
    - Always use **`"nearest"`** (or `"mode"`) for discrete/categorical layers such as Sentinel-2 `SCL`, Landsat `QA_PIXEL`, or land-cover maps so class codes and bitmasks are never corrupted by interpolation.

---

## Cloud & Shadow Masking

- **`apply_mask`**: Applies any custom 2D boolean mask (`True` = discard) across all bands without mutating the input. If no NoData value is defined (or a float/NaN NoData is applied to an integer raster), the array is safely promoted to `float32`.
- **`mask_sentinel2_scl`**: Masks Sentinel-2 L2A Scene Classification Layer invalid classes `(0, 1, 3, 8, 9, 10)` by default, with optional `mask_snow=True` (class `11`) and `mask_dark=True` (class `2`).
- **`mask_landsat_qa`**: Applies bitwise filtering on integer Landsat Collection 2 L2 `QA_PIXEL` bands (bit 0 Fill, bit 1 Dilated Cloud, bit 2 Cirrus, bit 3 Cloud, bit 4 Cloud Shadow, optional bit 5 Snow).

```python
# Sentinel-2 L2A SCL masking
s2_clean = rf.preprocess.mask_sentinel2_scl(
    s2,
    scl,
    mask_snow=False,
    mask_dark=False,
    nodata=0,
)

# Landsat Collection 2 QA_PIXEL bitmasking
l8_clean = rf.preprocess.mask_landsat_qa(
    "l8_sr.tif",
    "l8_qa_pixel.tif",
    mask_snow=True,
    nodata=0,
)
```

---

## Surface Reflectance Scaling

`scale_reflectance` converts raw digital numbers to `float32` physical reflectance (`DN * scale + offset`) while leaving NoData pixels unscaled and unclipped:

| Sensor Preset | `scale` | `offset` | Notes |
| :--- | :--- | :--- | :--- |
| `"sentinel2"` / `"sentinel2_l2a"` | `1e-4` | `0.0` | Sentinel-2 L2A (Processing Baseline < 04.00) |
| `"sentinel2_pb04"` / `"sentinel2_l2a_pb04"` | `1e-4` | `-0.1` | Sentinel-2 L2A (Processing Baseline >= 04.00) |
| `"landsat_c2"` / `"landsat_c2_sr"` | `2.75e-5` | `-0.2` | Landsat Collection 2 Level-2 Surface Reflectance |

```python
s2_sr = rf.preprocess.scale_reflectance(
    s2_clean,
    sensor="sentinel2_pb04",
    clip=(0.0, 1.0),
    nodata=-9999.0,
)

# Or supply custom parameters without a preset
custom_sr = rf.preprocess.scale_reflectance(
    "custom_dn.tif",
    scale=0.001,
    offset=0.0,
    clip=None,
)
```

---

## Topographic Correction

Terrain slopes alter observed reflectance depending on local solar incidence angle. `rsflow.preprocess` computes terrain derivatives (`compute_slope_aspect`), local illumination (`compute_illumination`), and applies vectorized per-band terrain correction (`topo_correct`).

!!! warning "Projected DEM required"
    The DEM must be single-band, use a projected CRS with linear units (e.g., UTM meters), and match the input raster's exact grid (`crs`, `transform`, `height`, `width`). Use `align_to_reference` first if needed.

### Supported Methods

| Method | Formulation | Characteristics |
| :--- | :--- | :--- |
| `"cosine"` | `L_h = L_t * (cos_sz / cos_i)` | Pure Lambertian model; simple, can over-correct steep shadowed backslopes. |
| `"c"` | `L_h = L_t * (cos_sz + c) / (cos_i + c)` | Adds empirical diffuse-skylight term `c = a / b` from linear regression `L_t = a + b * cos_i`. |
| `"minnaert"` | `L_h = L_t * (cos_sz / cos_i) ** k` | Fits non-Lambertian roughness constant `k` via log-linear regression. |
| `"scs+c"` *(default)* | `L_h = L_t * (cos(slope) * cos_sz + c) / (cos_i + c)` | Sun-Canopy-Sensor + C correction; well-suited for forested mountainous terrain. |

Valid pixels in deep shadow (`cos_i < min_cos_i`) retain their original reflectance to avoid division-by-zero blowups. You can also pass an optional 2D boolean `mask` to restrict empirical regression fitting (`c` or `k`) to a specific land-cover stratum (such as dense forest).

```python
s2_topo = rf.preprocess.topo_correct(
    s2_sr,
    dem,
    sun_zenith=38.0,
    sun_azimuth=135.0,
    method="scs+c",
    min_cos_i=0.05,
    out_path="s2_topo.tif",
)
```

---

## Flexible Band Math

Rather than locking users into a rigid list of hard-coded spectral indices, `rsflow.preprocess` provides universal vectorized band algebra via `band_math` and `normalized_difference`.

- **Safe AST evaluation (no `eval()`):** String expressions are parsed with `ast.parse(..., mode="eval")` and evaluated against a strict whitelist of numeric operators, comparisons, and NumPy math functions (`abs`, `sqrt`, `log`, `log10`, `log1p`, `exp`, `power`, `clip`, `minimum`, `maximum`, `where`, trigonometric functions, `floor`, `ceil`, `round`).
- **Automatic band namespace:** Bands are accessible by positional aliases (`b1`, `b2`, ...), valid identifier `raster.descriptions` (e.g., `B4`, `B8`, `HH`, `HV`), or custom `bands={alias: index_or_name}` mappings.
- **NoData & zero-division safety:** Division by zero, negative logarithms/roots, and NoData pixels inside `where(...)` cleanly propagate to `nodata` without spurious warnings.

```python
import rsflow as rf

# 1. Optical feature engineering with expression chaining + append=True
s2_features = rf.preprocess.band_math(
    s2_topo,
    {
        "ndvi": "(B8 - B4) / (B8 + B4)",
        "nbr": "(B8 - B11) / (B8 + B11)",
        "veg_mask": "where((ndvi > 0.3) & (B8 > 0.2), ndvi, 0.0)",
    },
    append=True,
    clip=(-1.0, 1.0),
)

# 2. Works seamlessly for SAR dual-pol rasters (HH, HV)
sar_features = rf.preprocess.band_math(
    "alos_palsar.tif",
    {
        "rvi": "4 * HV / (HH + HV)",
        "ratio_db": "10 * log10(HV / HH)",
    },
)

# 3. Quick normalized difference helper: (A - B) / (A + B)
nd = rf.preprocess.normalized_difference(
    s2_topo, "B8", "B4", name="NDVI", clip=(-1.0, 1.0)
)
```

---

## Normalization & PCA

`normalize_raster` and `raster_pca` provide sensor-agnostic per-band normalization and dimensionality reduction across optical, SAR, or mixed feature stacks.

- **`normalize_raster`**: Supports per-band `"zscore"`, `"minmax"`, and `"percentile"` (e.g., 2%–98% contrast stretch with optional `clip=True`) while preserving NoData pixels and safely handling constant bands.
- **`raster_pca`**: Uses two-pass proportional windowed sampling (`n_samples`, `block_size`), optional `StandardScaler` (`standardize=True`), and block-wise transformation to `float32` bands (`PC1`, `PC2`, ...)—supporting fixed component counts, variance-ratio thresholds (e.g., `n_components=0.95`), and direct GeoTIFF / COG export (`cog=True`).

```python
import rsflow as rf

# Per-band 2-98% percentile stretch
stretched = rf.preprocess.normalize_raster(
    s2_topo,
    method="percentile",
    percentiles=(2.0, 98.0),
    clip=True,
)

# Windowed PCA retaining 95% of variance, streamed directly to a COG
pca_res = rf.preprocess.raster_pca(
    "s2_ready.tif",
    n_components=0.95,
    standardize=True,
    n_samples=20_000,
    block_size=512,
    out_path="outputs/s2_pca_cog.tif",
    cog=True,
)
print(pca_res.summary())
```

---

## Multi-Temporal & Radiometric Matching

- **`hist_match`**: Performs exact empirical CDF matching per band to radiometrically harmonize multi-date scenes or adjacent tiles (the source and reference do not need to share the same dimensions, CRS, or transform).
- **`change_vector_analysis`**: Computes Change Vector Analysis (CVA) between two dates (`t1` and `t2`) across 2 or more bands—producing Euclidean `magnitude`, change direction `angle` in `[0°, 360°)` for 2-band comparisons, and an optional binary `change_mask` when `threshold` is given (with optional `auto_align=True`).

```python
import rsflow as rf

# 1. Radiometrically match t2 onto t1 before change detection
t2_matched = rf.preprocess.hist_match("s2_2025.tif", "s2_2020.tif")

# 2. 2-band Change Vector Analysis with automatic alignment and threshold mask
cva = rf.preprocess.change_vector_analysis(
    "s2_2020.tif",
    t2_matched,
    bands=("B4", "B8"),
    threshold=0.25,
    auto_align=True,
    out_path="outputs/cva_2020_2025.tif",
)
print(cva.descriptions)  # ('magnitude', 'angle', 'change_mask')
```

### Thematic Change Detection & Transition Matrices (`thematic_change`)

Compare two integer classification maps (`t1` → `t2`) to compute a vectorized `(K, K)` pixel transition matrix, automatic hectare area matrix for projected CRSs (`area_matrix_ha`), structured transition records, and a 2-band `int32` output raster (`("transition_code", "changed")`) with optional COG export:

```python
change = rf.preprocess.thematic_change(
    "landcover_2020.tif",
    "landcover_2025.tif",
    class_names={1: "Forest", 2: "Shrub", 3: "Open"},
    auto_align=True,  # aligns t2 via nearest resampling if grids differ
    out_path="outputs/thematic_change_cog.tif",
    cog=True,
)
print(change.summary())
print(change.code_to_transition)  # e.g. {103: (1, 3), ...}
```

---

## Spatial Clipping & Mosaicking

- **`clip_raster`**: Crops and/or masks a raster to an AOI vector (file path, `GeoDataFrame`, or `shapely` geometry) with automatic CRS reprojection, `crop=True`/`False`, `invert=True` (mask inside geometry), safe `float32` + `NaN` promotion for integer rasters without NoData, and optional COG export.
- **`mosaic_rasters`**: Combines multiple tiles across differing CRSs onto a unified grid with five overlap blending strategies (`"first"`, `"last"`, `"min"`, `"max"`, `"mean"`), optional radiometric harmonization (`match_hist=True`), and GeoTIFF / COG export.

```python
import rsflow as rf

# Seamless mosaic with histogram matching and COG output
mosaic = rf.preprocess.mosaic_rasters(
    ["tile_west.tif", "tile_east.tif"],
    method="mean",
    match_hist=True,
    out_path="outputs/mosaic_cog.tif",
    cog=True,
)

# Subset the mosaic to an AOI polygon (auto-reprojected to raster CRS)
clipped = rf.preprocess.clip_raster(
    mosaic,
    "study_area.gpkg",
    crop=True,
    out_path="outputs/study_area_cog.tif",
    cog=True,
)
```

---

## Layer Stacking & Temporal Compositing

- **`stack_rasters`**: Concatenates separate single- or multi-band layers (e.g., optical bands, DEM, spectral indices) along the band axis with optional `align=True`, mixed-dtype & NoData harmonization, custom `band_names`, and COG export.
- **`temporal_composite`**: Builds cloud-free multi-date composites per band (`"median"`, `"mean"`, `"min"`, `"max"`, `"std"`, or `"percentile"`) while ignoring NoData/cloud-masked pixels and keeping persistently cloudy pixels as NoData without NumPy all-NaN warnings.

```python
import rsflow as rf

# 1. Build a cloud-free seasonal median composite across cloud-masked dates
s2_comp = rf.preprocess.temporal_composite(
    ["s2_jan.tif", "s2_feb.tif", "s2_mar.tif", "s2_apr.tif"],
    method="median",
    align=True,
    out_path="outputs/s2_median_cog.tif",
    cog=True,
)

# 2. Stack spectral composite, DEM, and custom indices into one ML feature cube
feature_stack = rf.preprocess.stack_rasters(
    [s2_comp, "dem_30m.tif", "ndvi.tif"],
    align=True,
    resampling=["bilinear", "bilinear", "bilinear"],
    out_path="outputs/feature_stack_cog.tif",
    cog=True,
)
```

---

## Zonal Statistics (`zonal_stats`)

Summarize continuous rasters (such as biomass or carbon stock) or categorical land-cover maps per polygon zone directly into a `GeoDataFrame`, reading only each polygon's bounding-box window so overlapping polygons remain accurate and large rasters stay memory-safe:

- **Continuous mode (`categorical=False`):** Supports `"count"`, `"sum"`, `"mean"`, `"std"`, `"min"`, `"max"`, `"median"`, `"majority"`, and dynamic percentiles (`"p10"`, `"p50"`, `"p90"`, etc.) with optional `prefix`.
- **Categorical mode (`categorical=True`):** Computes per-class pixel counts and automatic hectare areas (`*_ha`) for projected CRSs, with optional human-readable `class_names` and direct GeoPackage export (`out_path`).

```python
import rsflow as rf

# 1. Continuous zonal summary: carbon stock per forest concession polygon
agb_summary = rf.preprocess.zonal_stats(
    "outputs/agb_cog.tif",
    "concessions.gpkg",
    stats=("count", "mean", "std", "p10", "p90"),
    prefix="agb_",
    out_path="outputs/concession_agb.gpkg",
)

# 2. Categorical zonal summary: land-cover area in hectares per administrative unit
lc_areas = rf.preprocess.zonal_stats(
    "outputs/landcover_clean_cog.tif",
    "districts.gpkg",
    categorical=True,
    class_names={1: "forest", 2: "shrub", 3: "open"},
    prefix="lc_",
)
print(lc_areas[["lc_count", "lc_majority", "lc_class_forest_ha"]])
```

---

## Focal Statistics & Local Texture (`focal_stats`)

Compute NoData-safe C-speed moving-window statistics (`"mean"`, `"std"`, `"var"`, `"min"`, `"max"`, `"range"`, `"sum"`, `"median"`) across square or circular footprints without NaN bleeding from clouds or borders:

- **Feature engineering (`append=True`):** Extract local texture layers (e.g., NIR 5×5 mean & standard deviation, or DEM local relief) and append them directly onto the input raster stack for ML modeling.
- **NoData gap-filling (`preserve_nodata=False`):** Fill small isolated NoData holes using valid neighborhood statistics while requiring at least `min_valid` valid neighbors.

```python
import rsflow as rf

# 1. Append 5x5 circular NIR texture features directly onto a multispectral stack
s2_texture = rf.preprocess.focal_stats(
    s2_topo,
    stats=("mean", "std", "range"),
    size=5,
    shape="circle",
    bands=["B8"],
    append=True,
    out_path="outputs/s2_texture_cog.tif",
    cog=True,
)
print(s2_texture.descriptions)
# ('B4', 'B8', 'B11', 'B8_mean_5x5', 'B8_std_5x5', 'B8_range_5x5')

# 2. Gap-fill isolated NoData holes using a 3x3 local median
dem_filled = rf.preprocess.focal_stats(
    "dem_with_holes.tif",
    stats="median",
    size=3,
    min_valid=3,
    preserve_nodata=False,
)
```







