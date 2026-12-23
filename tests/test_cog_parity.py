"""Unit tests verifying cog=True output parity across rsflow.preprocess functions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import from_origin

from rsflow.io import RasterData, is_cog
from rsflow.preprocess import (
    align_rasters,
    align_to_reference,
    apply_mask,
    band_math,
    change_vector_analysis,
    hist_match,
    mask_landsat_qa,
    mask_sentinel2_scl,
    normalize_raster,
    normalized_difference,
    scale_reflectance,
    topo_correct,
)


def _make_raster(
    data: np.ndarray,
    *,
    res: float = 10.0,
    nodata: int | float | None = -9999.0,
    descriptions: tuple[str | None, ...] = (),
) -> RasterData:
    arr = data[np.newaxis, :, :] if data.ndim == 2 else data
    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, res, res)
    profile = {
        "driver": "GTiff",
        "dtype": str(arr.dtype),
        "nodata": nodata,
        "width": int(arr.shape[2]),
        "height": int(arr.shape[1]),
        "count": int(arr.shape[0]),
        "crs": crs,
        "transform": transform,
    }
    return RasterData(
        data=arr,
        profile=profile,
        crs=crs,
        transform=transform,
        nodata=nodata,
        descriptions=descriptions,
    )


def test_preprocess_cog_parity_all_functions(tmp_path: Path) -> None:
    """Verify cog=True produces valid COGs across all newly updated functions."""
    rng = np.random.default_rng(11)
    sr_arr = rng.uniform(0.1, 0.8, size=(2, 16, 16)).astype(np.float32)
    sr = _make_raster(sr_arr, res=10.0, nodata=-9999.0, descriptions=("B4", "B8"))

    sr_t2_arr = np.clip(sr_arr + 0.05, 0.0, 1.0).astype(np.float32)
    sr_t2 = _make_raster(sr_t2_arr, res=10.0, nodata=-9999.0, descriptions=("B4", "B8"))

    coarse = _make_raster(
        rng.uniform(0.1, 0.8, size=(2, 8, 8)).astype(np.float32),
        res=20.0,
        nodata=-9999.0,
        descriptions=("B4", "B8"),
    )

    # 1. align_to_reference & align_rasters
    p_align = tmp_path / "align_ref.tif"
    align_to_reference(coarse, sr, out_path=p_align, cog=True)
    assert is_cog(p_align)

    align_dir = tmp_path / "aligned_batch"
    align_rasters([sr, coarse], reference=sr, out_dir=align_dir, cog=True)
    batch_files = sorted(align_dir.glob("*.tif"))
    assert len(batch_files) == 2
    assert all(is_cog(fp) for fp in batch_files)

    # 2. topo_correct
    yy, xx = np.indices((16, 16), dtype=np.float32)
    dem = _make_raster(100.0 + 3.0 * xx + 2.0 * yy, res=10.0, nodata=-9999.0)
    p_topo = tmp_path / "topo.tif"
    topo_correct(sr, dem, sun_zenith=35.0, sun_azimuth=135.0, out_path=p_topo, cog=True)
    assert is_cog(p_topo)

    # 3. apply_mask, mask_sentinel2_scl, mask_landsat_qa, scale_reflectance
    inv_mask = np.zeros((16, 16), dtype=bool)
    inv_mask[:2, :2] = True
    p_mask = tmp_path / "apply_mask.tif"
    apply_mask(sr, inv_mask, out_path=p_mask, cog=True)
    assert is_cog(p_mask)

    scl = np.full((16, 16), 4, dtype=np.uint8)
    scl[0, 0] = 9
    p_scl = tmp_path / "mask_scl.tif"
    mask_sentinel2_scl(sr, scl, out_path=p_scl, cog=True)
    assert is_cog(p_scl)

    qa = np.zeros((16, 16), dtype=np.uint16)
    qa[0, 0] = 1 << 3
    p_qa = tmp_path / "mask_qa.tif"
    mask_landsat_qa(sr, qa, out_path=p_qa, cog=True)
    assert is_cog(p_qa)

    dn = _make_raster(
        np.full((2, 16, 16), 2500, dtype=np.uint16),
        res=10.0,
        nodata=0,
        descriptions=("B4", "B8"),
    )
    p_scale = tmp_path / "scale.tif"
    scale_reflectance(
        dn, sensor="sentinel2_pb04", nodata=-9999.0, out_path=p_scale, cog=True
    )
    assert is_cog(p_scale)

    # 4. band_math & normalized_difference
    p_bm = tmp_path / "band_math.tif"
    band_math(sr, {"ratio": "B8 / B4"}, out_path=p_bm, cog=True)
    assert is_cog(p_bm)

    p_nd = tmp_path / "ndvi.tif"
    normalized_difference(sr, "B8", "B4", name="NDVI", out_path=p_nd, cog=True)
    assert is_cog(p_nd)

    # 5. normalize_raster
    p_norm = tmp_path / "norm.tif"
    normalize_raster(sr, method="minmax", out_path=p_norm, cog=True)
    assert is_cog(p_norm)

    # 6. hist_match & change_vector_analysis
    p_hm = tmp_path / "hist_match.tif"
    hist_match(sr_t2, sr, out_path=p_hm, cog=True)
    assert is_cog(p_hm)

    p_cva = tmp_path / "cva.tif"
    change_vector_analysis(sr, sr_t2, threshold=0.05, out_path=p_cva, cog=True)
    assert is_cog(p_cva)
