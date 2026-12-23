"""Unit tests for rsflow.ml.validate (validate_map and ValidationResult)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin, xy
from shapely.geometry import Point, box

import rsflow as rf
from rsflow.io import RasterData, write_raster
from rsflow.ml import ValidationResult, validate_map


def _make_map_raster(
    data: np.ndarray,
    *,
    nodata: int | float | None = -9999,
    descriptions: tuple[str | None, ...] = ("prediction",),
) -> RasterData:
    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)
    profile = {
        "driver": "GTiff",
        "dtype": str(data.dtype),
        "nodata": nodata,
        "width": int(data.shape[2]),
        "height": int(data.shape[1]),
        "count": int(data.shape[0]),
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


def test_validate_map_classification_codes_points_and_crs_reprojection(
    tmp_path: Path,
) -> None:
    """Validate integer-coded map with code_to_class against EPSG:4326 string refs."""
    arr = np.full((1, 16, 16), 0, dtype=np.int32)
    arr[0, :, 8:] = 1
    arr[0, 8:, 8:] = 2
    arr[0, 0, 0] = -9999  # nodata pixel

    map_r = _make_map_raster(arr, nodata=-9999)
    map_path = write_raster(tmp_path / "lc_map.tif", map_r.data, map_r.profile)

    # 6 reference points in EPSG:4326 (1 deliberate misclassification + 1 nodata point)
    pts_rc = [(2, 2), (4, 4), (2, 10), (4, 12), (10, 10), (12, 12), (0, 0)]
    true_labels = ["forest", "forest", "water", "urban", "urban", "urban", "forest"]
    geoms = [
        Point(*[float(v) for v in xy(map_r.transform, r, c, offset="center")])
        for r, c in pts_rc
    ]
    ref_gdf = gpd.GeoDataFrame(
        {"ref_class": true_labels},
        geometry=geoms,
        crs=map_r.crs,
    ).to_crs(CRS.from_epsg(4326))

    code_to_class = {0: "forest", 1: "water", 2: "urban"}
    res = validate_map(
        map_path,
        ref_gdf,
        target_col="ref_class",
        code_to_class=code_to_class,
        labels=["forest", "water", "urban"],
    )

    assert isinstance(res, ValidationResult)
    assert res.task == "classification"
    assert res.n_samples == 6  # nodata point at (0, 0) dropped
    assert res.metrics["overall_accuracy"] == pytest.approx(5.0 / 6.0)
    assert res.metrics["kappa"] > 0.7
    assert res.labels == ("forest", "water", "urban")
    assert res.confusion_matrix is not None
    assert res.confusion_matrix.shape == (3, 3)
    assert int(res.confusion_matrix.sum()) == 6
    # forest: 2/2 PA, 2/2 UA; water: 1/1 PA, 1/2 UA; urban: 2/3 PA, 2/2 UA
    assert res.producers_accuracy == {
        "forest": pytest.approx(1.0),
        "water": pytest.approx(1.0),
        "urban": pytest.approx(2.0 / 3.0),
    }
    assert res.users_accuracy == {
        "forest": pytest.approx(1.0),
        "water": pytest.approx(0.5),
        "urban": pytest.approx(1.0),
    }
    assert res.class_support == {"forest": 2, "water": 1, "urban": 3}

    summary_text = res.summary()
    assert "classification" in summary_text
    assert "overall_accuracy" in summary_text
    assert "forest" in summary_text


def test_validate_map_classification_polygons_and_unknown_code() -> None:
    """Validate polygon refs with integer labels and reject unknown pixel codes."""
    arr = np.full((1, 16, 16), 10, dtype=np.int32)
    arr[0, 8:, :] = 20
    map_r = _make_map_raster(arr, nodata=-9999)

    x0, y0 = 400_000.0, 9_200_000.0
    poly1 = box(x0 + 10.0, y0 - 50.0, x0 + 50.0, y0 - 10.0)  # all class 10
    poly2 = box(x0 + 10.0, y0 - 130.0, x0 + 50.0, y0 - 90.0)  # all class 20
    gdf = gpd.GeoDataFrame({"cls": [10, 20]}, geometry=[poly1, poly2], crs=map_r.crs)

    res = validate_map(map_r, gdf, target_col="cls")
    assert res.task == "classification"
    assert res.n_samples == 32
    assert res.metrics["overall_accuracy"] == pytest.approx(1.0)
    assert res.metrics["kappa"] == pytest.approx(1.0)

    # Pixel code 20 missing from code_to_class -> ValueError
    with pytest.raises(ValueError, match="not present in code_to_class"):
        validate_map(map_r, gdf, target_col="cls", code_to_class={10: "forest"})


def test_validate_map_regression_bias_rrmse_and_multiband() -> None:
    """Validate continuous regression map (band=2) with known +5.0 bias."""
    true_vals = np.linspace(50.0, 150.0, 16 * 16, dtype=np.float32).reshape(16, 16)
    pred_band2 = true_vals + 5.0
    dummy_band1 = np.zeros((16, 16), dtype=np.float32)

    data = np.stack([dummy_band1, pred_band2], axis=0)
    data[:, 0, 0] = -9999.0
    map_r = _make_map_raster(data, nodata=-9999.0, descriptions=("aux", "agb"))

    pts = [(r, c) for r in range(2, 15, 2) for c in range(2, 15, 2)]
    geoms = [
        Point(*[float(v) for v in xy(map_r.transform, r, c, offset="center")])
        for r, c in pts
    ]
    ref_vals = np.array([float(true_vals[r, c]) for r, c in pts], dtype=np.float64)
    gdf = gpd.GeoDataFrame({"agb_ref": ref_vals}, geometry=geoms, crs=map_r.crs)

    res = validate_map(map_r, gdf, target_col="agb_ref", band=2)

    assert res.task == "regression"
    assert res.n_samples == len(pts)
    assert res.metrics["bias"] == pytest.approx(5.0, abs=1e-4)
    assert res.metrics["mae"] == pytest.approx(5.0, abs=1e-4)
    assert res.metrics["rmse"] == pytest.approx(5.0, abs=1e-4)
    assert res.metrics["r2"] > 0.95
    expected_rrmse = 5.0 / float(np.mean(ref_vals)) * 100.0
    assert res.metrics["rrmse"] == pytest.approx(expected_rrmse, abs=1e-3)
    assert res.confusion_matrix is None
    assert "bias" in res.summary()


def test_validate_map_errors() -> None:
    """Verify ValueError for out-of-range band and invalid task."""
    map_r = _make_map_raster(np.ones((1, 8, 8), dtype=np.int32))
    gdf = gpd.GeoDataFrame(
        {"cls": [1]},
        geometry=[Point(400_015.0, 9_199_985.0)],
        crs=map_r.crs,
    )

    with pytest.raises(ValueError, match="out of bounds"):
        validate_map(map_r, gdf, target_col="cls", band=2)

    with pytest.raises(ValueError, match="task must be"):
        validate_map(
            map_r,
            gdf,
            target_col="cls",
            task="clustering",  # type: ignore[arg-type]
        )


def test_ml_validate_exports() -> None:
    assert {"ValidationResult", "validate_map"}.issubset(set(rf.ml.__all__))
