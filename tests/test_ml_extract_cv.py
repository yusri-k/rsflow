"""Unit tests for rsflow.ml.extract and rsflow.ml.cv."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin, xy
from shapely.geometry import Point, box

import rsflow as rf
from rsflow.io import RasterData
from rsflow.ml import (
    SampleData,
    compute_metrics,
    extract_samples,
    spatial_block_cv,
    spatial_block_groups,
)


def _pixel_center(raster: RasterData, row: int, col: int) -> tuple[float, float]:
    x, y = xy(raster.transform, row, col, offset="center")
    return float(x), float(y)


def test_extract_samples_points_and_gpkg_with_reprojection(
    tmp_path: Path,
    synthetic_tif_path: Path,
    synthetic_raster_data: RasterData,
) -> None:
    """Extract Point samples from GeoDataFrame and GeoPackage with CRS reprojection."""
    # Pick 4 valid pixel centers (avoiding nodata at [:4, :4]) plus 1 nodata pixel
    coords_utm = [
        _pixel_center(synthetic_raster_data, 6, 6),
        _pixel_center(synthetic_raster_data, 8, 20),
        _pixel_center(synthetic_raster_data, 20, 8),
        _pixel_center(synthetic_raster_data, 25, 25),
        _pixel_center(synthetic_raster_data, 1, 1),  # nodata pixel
    ]
    gdf_utm = gpd.GeoDataFrame(
        {"landcover": ["forest", "water", "urban", "forest", "water"]},
        geometry=[Point(x, y) for x, y in coords_utm],
        crs=synthetic_raster_data.crs,
    )
    gdf_wgs84 = gdf_utm.to_crs(CRS.from_epsg(4326))
    gpkg_path = tmp_path / "points.gpkg"
    gdf_wgs84.to_file(gpkg_path, driver="GPKG")

    samples = extract_samples(
        synthetic_tif_path,
        gpkg_path,
        target_col="landcover",
        drop_nodata=True,
    )

    assert isinstance(samples, SampleData)
    assert samples.n_samples == 4
    assert samples.n_features == 3
    assert samples.feature_names == ("B4", "B8", "B11")
    assert samples.crs == synthetic_raster_data.crs
    assert samples.geometry_ids is not None
    assert samples.geometry_ids.tolist() == [0, 1, 2, 3]
    assert samples.y.tolist() == ["forest", "water", "urban", "forest"]
    np.testing.assert_allclose(samples.X[0], synthetic_raster_data.data[:, 6, 6])
    np.testing.assert_allclose(samples.coords[0], coords_utm[0], atol=1e-5)


def test_extract_samples_polygons_subsampling_and_default_feature_names(
    synthetic_raster_data: RasterData,
) -> None:
    """Extract Polygon samples via rasterize with deterministic max_samples cap."""
    # Build two 6x6 pixel boxes (36 pixels each) inside valid region
    x0, y0 = 400_000.0, 9_200_000.0
    poly1 = box(x0 + 60.0, y0 - 120.0, x0 + 120.0, y0 - 60.0)
    poly2 = box(x0 + 200.0, y0 - 260.0, x0 + 260.0, y0 - 200.0)
    gdf = gpd.GeoDataFrame(
        {"cls": [1, 2]},
        geometry=[poly1, poly2],
        crs=synthetic_raster_data.crs,
    )

    # Strip descriptions to verify fallback feature_names ("band_1", "band_2", ...)
    no_desc_raster = RasterData(
        data=synthetic_raster_data.data.copy(),
        profile=dict(synthetic_raster_data.profile),
        crs=synthetic_raster_data.crs,
        transform=synthetic_raster_data.transform,
        nodata=synthetic_raster_data.nodata,
        descriptions=(),
    )

    full = extract_samples(no_desc_raster, gdf, target_col="cls")
    assert full.feature_names == ("band_1", "band_2", "band_3")
    assert full.n_samples == 72

    capped_a = extract_samples(
        no_desc_raster,
        gdf,
        target_col="cls",
        max_samples_per_geometry=10,
        random_state=7,
    )
    capped_b = extract_samples(
        no_desc_raster,
        gdf,
        target_col="cls",
        max_samples_per_geometry=10,
        random_state=7,
    )
    assert capped_a.n_samples == 20
    assert capped_a.geometry_ids is not None
    assert int(np.sum(capped_a.geometry_ids == 0)) == 10
    assert int(np.sum(capped_a.geometry_ids == 1)) == 10
    np.testing.assert_array_equal(capped_a.X, capped_b.X)
    np.testing.assert_array_equal(capped_a.coords, capped_b.coords)


def test_extract_samples_validation_errors(
    synthetic_raster_data: RasterData,
) -> None:
    """Verify clear errors for missing target_col, empty vector, or all nodata."""
    x_nd, y_nd = _pixel_center(synthetic_raster_data, 1, 1)
    gdf_nodata = gpd.GeoDataFrame(
        {"label": [1]},
        geometry=[Point(x_nd, y_nd)],
        crs=synthetic_raster_data.crs,
    )

    with pytest.raises(ValueError, match="target_col"):
        extract_samples(synthetic_raster_data, gdf_nodata, target_col="missing")

    with pytest.raises(ValueError, match="No valid samples"):
        extract_samples(synthetic_raster_data, gdf_nodata, target_col="label")

    empty_gdf = gpd.GeoDataFrame(
        {"label": []},
        geometry=[],
        crs=synthetic_raster_data.crs,
    )
    with pytest.raises(ValueError, match="empty"):
        extract_samples(synthetic_raster_data, empty_gdf, target_col="label")

    with pytest.raises(ValueError, match="max_samples_per_geometry"):
        extract_samples(
            synthetic_raster_data,
            gdf_nodata,
            target_col="label",
            max_samples_per_geometry=0,
        )


def test_spatial_block_cv_zero_group_overlap() -> None:
    """Samples inside the same spatial block never split across train and test."""
    # Create a 10x10 grid of points spaced by 10 m -> 100 m x 100 m extent
    gx, gy = np.meshgrid(np.arange(0, 100, 10), np.arange(0, 100, 10))
    coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    y_cls = np.tile(np.array([0, 1]), coords.shape[0] // 2)

    block_size = 25.0
    groups = spatial_block_groups(coords, block_size=block_size)
    assert groups.ndim == 1
    assert np.unique(groups).size == 16  # 4x4 blocks

    splits_cls = spatial_block_cv(
        coords,
        y=y_cls,
        block_size=block_size,
        n_splits=4,
        task="classification",
    )
    assert len(splits_cls) == 4
    for train_idx, test_idx in splits_cls:
        train_groups = set(groups[train_idx].tolist())
        test_groups = set(groups[test_idx].tolist())
        assert train_groups.isdisjoint(test_groups)

    # Automatic block_size for regression
    splits_reg = spatial_block_cv(coords, n_splits=5, task="regression")
    assert len(splits_reg) == 5

    # Too large block_size produces fewer blocks than n_splits -> ValueError
    with pytest.raises(ValueError, match="fewer than n_splits"):
        spatial_block_cv(coords, block_size=1000.0, n_splits=5)


def test_compute_metrics_classification_and_regression() -> None:
    """Verify exact classification and regression metrics plus invalid task error."""
    y_true_cls = np.array([0, 0, 1, 1, 2, 2])
    y_pred_cls = np.array([0, 0, 1, 2, 2, 2])
    cls_metrics = compute_metrics(y_true_cls, y_pred_cls, task="classification")

    assert cls_metrics["overall_accuracy"] == pytest.approx(5.0 / 6.0)
    assert 0.0 < cls_metrics["kappa"] < 1.0
    assert 0.0 < cls_metrics["f1_macro"] < 1.0
    assert 0.0 < cls_metrics["f1_weighted"] < 1.0

    y_true_reg = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred_reg = np.array([1.5, 2.0, 2.5, 4.0])
    reg_metrics = compute_metrics(y_true_reg, y_pred_reg, task="regression")

    assert reg_metrics["mae"] == pytest.approx(0.25)
    assert reg_metrics["rmse"] == pytest.approx(np.sqrt(0.125))
    assert reg_metrics["r2"] == pytest.approx(0.9)

    with pytest.raises(ValueError, match="Unknown task"):
        compute_metrics(
            y_true_reg,
            y_pred_reg,
            task="clustering",  # type: ignore[arg-type]
        )


def test_ml_top_level_exports() -> None:
    expected = {
        "SampleData",
        "extract_samples",
        "spatial_block_groups",
        "spatial_block_cv",
        "compute_metrics",
        "RasterModel",
        "fit_from_vector",
        "predict_to_raster",
    }
    assert expected.issubset(set(rf.ml.__all__))
    # Also verify transform helper still works cleanly
    assert from_origin(0.0, 100.0, 10.0, 10.0) is not None
