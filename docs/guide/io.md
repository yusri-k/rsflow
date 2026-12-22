# I/O & Cloud-Optimized GeoTIFF

The `rsflow.io` module provides a lightweight GeoTIFF/COG I/O layer and an optional lazy bridge to `xarray`/`rioxarray`.

## Reading Rasters

`read_raster` always returns a 3D `(count, height, width)` [`RasterData`](../api/io.md) container, even when reading a single band. It passes paths directly to `rasterio.open`, so GDAL virtual paths (such as `/vsicurl/` or `/vsis3/`) work out of the box.

```python
from rasterio.windows import Window
import rsflow as rf

# Read all bands
r = rf.io.read_raster("scene.tif")
print(r.shape, r.res, r.bounds, r.descriptions)

# Read selected 1-based bands as a MaskedArray
nir_swir = rf.io.read_raster("scene.tif", bands=[2, 3], masked=True)

# Read a spatial window (transform, height, and width update automatically)
subset = rf.io.read_raster("scene.tif", window=Window(0, 0, 256, 256))
```

## Writing GeoTIFFs & COGs

`write_raster` accepts 2D `(height, width)` or 3D `(count, height, width)` arrays (including `MaskedArray`), automatically creates parent directories, and never mutates the caller's `profile`.

```python
# Standard compressed GeoTIFF
rf.io.write_raster(
    "outputs/result.tif",
    r.data,
    r.profile,
    nodata=-9999.0,
    descriptions=("B4", "B8", "B11"),
    compress="DEFLATE",
    overwrite=True,
)

# Cloud-Optimized GeoTIFF (COG) via write_cog or write_raster(..., cog=True)
cog_path = rf.io.write_cog(
    "outputs/result_cog.tif",
    r.data,
    r.profile,
    nodata=-9999.0,
    descriptions=("B4", "B8", "B11"),
    blocksize=512,
    overview_resampling="nearest",
)
assert rf.io.is_cog(cog_path) is True
```

!!! note "Memory-safe COG creation"
    Because GDAL's `COG` driver is CreateCopy-only, `write_cog` writes a temporary uncompressed GeoTIFF inside `tempfile.TemporaryDirectory()` and converts it on disk via `rasterio.shutil.copy(..., driver="COG")`, leaving no leftover temporary files.

## Optional `xarray` Interoperability

When `rsflow[xarray]` is installed, convert seamlessly between `RasterData` and georeferenced `xarray.DataArray` objects with pixel-center `x`/`y` coordinates and `.rio` CRS/transform/NoData metadata:

```python
da = rf.io.to_xarray(r)  # -> xarray.DataArray(band, y, x)
r_back = rf.io.from_xarray(da)  # -> RasterData (accepts 2D or 3D DataArray)
```

If `xarray` or `rioxarray` is not installed, `import rsflow` still succeeds; calling `to_xarray` or `from_xarray` raises an informative `ImportError` instructing `pip install "rsflow[xarray]"`.
