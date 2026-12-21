"""Shared pytest fixtures with small synthetic rasters for rsflow tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from rsflow.io import RasterData


@pytest.fixture()
def synthetic_raster_data() -> RasterData:
    """Create a 3-band 32x32 float32 RasterData in EPSG:32749 with 10 m pixels."""
    count, height, width = 3, 32, 32
    nodata = -9999.0
    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)
    descriptions = ("B4", "B8", "B11")

    rng = np.random.default_rng(42)
    data = rng.uniform(0.05, 0.85, size=(count, height, width)).astype(np.float32)
    data[:, :4, :4] = nodata
    data[1, 10:12, 15:18] = nodata

    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": nodata,
        "width": width,
        "height": height,
        "count": count,
        "crs": crs,
        "transform": transform,
    }
    return RasterData(
        data=data,
        profile=profile,
        crs=crs,
        transform=transform,
        nodata=nodata,
        descriptions=descriptions,
    )


@pytest.fixture()
def synthetic_tif_path(tmp_path: Path, synthetic_raster_data: RasterData) -> Path:
    """Write ``synthetic_raster_data`` to a standard GeoTIFF file."""
    tif_path = tmp_path / "synthetic.tif"
    with rasterio.open(tif_path, "w", **synthetic_raster_data.profile) as dst:
        dst.write(synthetic_raster_data.data)
        for idx, desc in enumerate(synthetic_raster_data.descriptions, start=1):
            if desc is not None:
                dst.set_band_description(idx, desc)
    return tif_path


@pytest.fixture()
def synthetic_large_tif_path(tmp_path: Path) -> Path:
    """Create a 256x256 2-band float32 GeoTIFF suitable for COG overview tests."""
    count, height, width = 2, 256, 256
    nodata = -9999.0
    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)

    rng = np.random.default_rng(7)
    data = rng.uniform(0.0, 1.0, size=(count, height, width)).astype(np.float32)
    data[:, :8, :8] = nodata

    tif_path = tmp_path / "synthetic_large.tif"
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": nodata,
        "width": width,
        "height": height,
        "count": count,
        "crs": crs,
        "transform": transform,
    }
    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(data)
        dst.set_band_description(1, "NIR")
        dst.set_band_description(2, "SWIR")
    return tif_path
