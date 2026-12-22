"""End-to-end unit tests for rsflow.ml.model and rsflow.ml.predict."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin, xy
from shapely.geometry import Point
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rsflow.io import RasterData, is_cog, read_raster, write_raster
from rsflow.ml import RasterModel, fit_from_vector, predict_to_raster


def _build_synthetic_scene_64x64() -> tuple[RasterData, np.ndarray, np.ndarray]:
    """Build a 64x64 3-band synthetic raster with clear class & biomass patterns.

    Returns ``(raster, true_class_map, true_biomass_map)`` where pixels in
    ``[:24, :24]`` contain a full-window nodata corner and ``[50:54, 50:54]``
    contains an interior nodata patch.
    """
    height, width = 64, 64
    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)
    nodata = -9999.0

    rng = np.random.default_rng(101)
    rows, cols = np.mgrid[0:height, 0:width]

    # 3 distinct spectral regions repeating spatially so spatial blocks see all classes
    class_map = ((rows // 16 + cols // 16) % 3).astype(np.int32)
    b1 = np.zeros((height, width), dtype=np.float32)
    b2 = np.zeros((height, width), dtype=np.float32)
    b3 = np.zeros((height, width), dtype=np.float32)

    # Class 0 ("forest"): low red, high NIR, moderate SWIR
    m0 = class_map == 0
    b1[m0] = 0.08 + rng.normal(0.0, 0.01, size=int(np.sum(m0)))
    b2[m0] = 0.55 + rng.normal(0.0, 0.02, size=int(np.sum(m0)))
    b3[m0] = 0.20 + rng.normal(0.0, 0.01, size=int(np.sum(m0)))

    # Class 1 ("water"): very low across all bands
    m1 = class_map == 1
    b1[m1] = 0.04 + rng.normal(0.0, 0.005, size=int(np.sum(m1)))
    b2[m1] = 0.03 + rng.normal(0.0, 0.005, size=int(np.sum(m1)))
    b3[m1] = 0.02 + rng.normal(0.0, 0.005, size=int(np.sum(m1)))

    # Class 2 ("urban"): high red, moderate NIR, high SWIR
    m2 = class_map == 2
    b1[m2] = 0.35 + rng.normal(0.0, 0.02, size=int(np.sum(m2)))
    b2[m2] = 0.28 + rng.normal(0.0, 0.02, size=int(np.sum(m2)))
    b3[m2] = 0.48 + rng.normal(0.0, 0.02, size=int(np.sum(m2)))

    # Continuous biomass target strongly linked to NIR and SWIR
    biomass = (
        180.0 * b2 - 60.0 * b1 + 40.0 * b3 + rng.normal(0.0, 1.5, size=(height, width))
    ).astype(np.float32)

    data = np.stack([b1, b2, b3], axis=0)
    # Entire top-left 24x24 window is nodata + small interior nodata patch
    data[:, :24, :24] = nodata
    data[:, 50:54, 50:54] = nodata

    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": nodata,
        "width": width,
        "height": height,
        "count": 3,
        "crs": crs,
        "transform": transform,
    }
    raster = RasterData(
        data=data,
        profile=profile,
        crs=crs,
        transform=transform,
        nodata=nodata,
        descriptions=("RED", "NIR", "SWIR"),
    )
    return raster, class_map, biomass


def _sample_grid_points(
    raster: RasterData,
    class_map: np.ndarray,
    biomass_map: np.ndarray,
) -> gpd.GeoDataFrame:
    """Generate a regular grid of training points across the valid scene area."""
    label_names = {0: "forest", 1: "water", 2: "urban"}
    geoms = []
    str_labels = []
    int_labels = []
    biomass_vals = []

    for r in range(2, 63, 4):
        for c in range(2, 63, 4):
            if r < 24 and c < 24:
                continue
            if 50 <= r < 54 and 50 <= c < 54:
                continue
            px, py = xy(raster.transform, r, c, offset="center")
            cls_id = int(class_map[r, c])
            geoms.append(Point(float(px), float(py)))
            str_labels.append(label_names[cls_id])
            int_labels.append((cls_id + 1) * 10)  # 10, 20, 30
            biomass_vals.append(float(biomass_map[r, c]))

    return gpd.GeoDataFrame(
        {
            "lc_str": str_labels,
            "lc_int": np.asarray(int_labels, dtype=np.int32),
            "biomass": np.asarray(biomass_vals, dtype=np.float32),
        },
        geometry=geoms,
        crs=raster.crs,
    )


def test_fit_from_vector_classification_and_predict_windowed_cog(
    tmp_path: Path,
) -> None:
    """End-to-end string/int classification, CV modes, windowed prediction, and COG."""
    raster, class_map, biomass_map = _build_synthetic_scene_64x64()
    gdf = _sample_grid_points(raster, class_map, biomass_map)

    tif_path = write_raster(
        tmp_path / "scene_64.tif",
        raster.data,
        raster.profile,
        nodata=raster.nodata,
        descriptions=raster.descriptions,
    )

    # String-labeled classification with spatial_block CV
    user_clf = RandomForestClassifier(n_estimators=25, random_state=42)
    model = fit_from_vector(
        tif_path,
        gdf,
        target_col="lc_str",
        estimator=user_clf,
        cv="spatial_block",
        n_splits=4,
        block_size=160.0,
        random_state=42,
    )
    assert isinstance(model, RasterModel)
    assert model.task == "classification"
    assert model.classes == ("forest", "urban", "water")
    assert model.class_to_code == {"forest": 0, "urban": 1, "water": 2}
    assert model.code_to_class == {0: "forest", 1: "urban", 2: "water"}
    assert len(model.cv_folds) == 4
    assert model.cv_summary["overall_accuracy"] > 0.90
    assert "overall_accuracy_mean" in model.cv_summary
    assert "overall_accuracy_std" in model.cv_summary
    assert not hasattr(user_clf, "estimators_")  # caller estimator was cloned

    # Integer-labeled classification with kfold CV and cv=None
    model_int = fit_from_vector(
        raster,
        gdf,
        target_col="lc_int",
        estimator=RandomForestClassifier(n_estimators=15, random_state=0),
        cv="kfold",
        n_splits=3,
        random_state=0,
    )
    assert model_int.class_to_code == {10: 10, 20: 20, 30: 30}
    assert len(model_int.cv_folds) == 3

    model_nocv = fit_from_vector(
        raster,
        gdf,
        target_col="lc_str",
        estimator=RandomForestClassifier(n_estimators=10, random_state=0),
        cv=None,
    )
    assert model_nocv.cv_folds == []
    assert model_nocv.cv_summary == {}

    # Windowed prediction (block_size=24 doesn't divide 64) + proba/uncertainty/COG
    pred_path = tmp_path / "cls_out" / "pred_cog.tif"
    proba_path = tmp_path / "cls_out" / "proba_cog.tif"
    uncert_path = tmp_path / "cls_out" / "uncert_cog.tif"

    written = predict_to_raster(
        model,
        tif_path,
        pred_path,
        block_size=24,
        proba_path=proba_path,
        uncertainty_path=uncert_path,
        cog=True,
    )
    assert written == pred_path
    assert is_cog(pred_path) is True
    assert is_cog(proba_path) is True
    assert is_cog(uncert_path) is True

    pred_r = read_raster(pred_path)
    proba_r = read_raster(proba_path)
    uncert_r = read_raster(uncert_path)

    assert pred_r.data.dtype == np.int32
    assert pred_r.shape == (1, 64, 64)
    # Full-window nodata corner and interior nodata patch stay nodata
    assert np.all(pred_r.data[0, :24, :24] == -9999)
    assert np.all(pred_r.data[0, 50:54, 50:54] == -9999)

    valid_mask = np.ones((64, 64), dtype=bool)
    valid_mask[:24, :24] = False
    valid_mask[50:54, 50:54] = False

    # Verify predicted codes match model.code_to_class and recover true labels
    assert set(np.unique(pred_r.data[0][valid_mask]).tolist()).issubset({0, 1, 2})
    expected_codes = np.vectorize({0: 0, 1: 2, 2: 1}.get)(class_map)
    accuracy = float(np.mean(pred_r.data[0][valid_mask] == expected_codes[valid_mask]))
    assert accuracy > 0.95

    assert proba_r.shape == (3, 64, 64)
    assert proba_r.descriptions == ("forest", "urban", "water")
    proba_sum = np.sum(proba_r.data[:, valid_mask], axis=0)
    np.testing.assert_allclose(proba_sum, 1.0, atol=1e-4)

    assert uncert_r.shape == (1, 64, 64)
    valid_uncert = uncert_r.data[0][valid_mask]
    assert np.all((valid_uncert >= 0.0) & (valid_uncert <= 1.0))


def test_fit_from_vector_regression_pipeline_and_windowed_uncertainty(
    tmp_path: Path,
) -> None:
    """End-to-end regression with Pipeline, spatial CV, and ensemble uncertainty."""
    raster, class_map, biomass_map = _build_synthetic_scene_64x64()
    gdf = _sample_grid_points(raster, class_map, biomass_map)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("rf", RandomForestRegressor(n_estimators=25, random_state=42)),
        ]
    )
    model = fit_from_vector(
        raster,
        gdf,
        target_col="biomass",
        estimator=pipe,
        cv="spatial_block",
        n_splits=4,
        block_size=160.0,
        random_state=42,
    )

    assert model.task == "regression"
    assert model.classes is None
    assert model.cv_summary["r2"] > 0.7
    assert "rmse_mean" in model.cv_summary
    assert "mae_std" in model.cv_summary

    pred_path = tmp_path / "reg_pred.tif"
    uncert_path = tmp_path / "reg_uncert.tif"

    # Predict directly from in-memory RasterData with non-dividing block_size=24
    predict_to_raster(
        model,
        raster,
        pred_path,
        block_size=24,
        uncertainty_path=uncert_path,
    )

    pred_r = read_raster(pred_path)
    uncert_r = read_raster(uncert_path)

    assert pred_r.data.dtype == np.float32
    assert np.all(pred_r.data[0, :24, :24] == -9999.0)
    assert np.all(pred_r.data[0, 50:54, 50:54] == -9999.0)

    valid_mask = np.ones((64, 64), dtype=bool)
    valid_mask[:24, :24] = False
    valid_mask[50:54, 50:54] = False

    rmse = float(
        np.sqrt(np.mean((pred_r.data[0][valid_mask] - biomass_map[valid_mask]) ** 2))
    )
    assert rmse < 10.0

    valid_std = uncert_r.data[0][valid_mask]
    assert np.all(np.isfinite(valid_std))
    assert np.all(valid_std >= 0.0)
    assert np.all(uncert_r.data[0, :24, :24] == -9999.0)


def test_predict_to_raster_error_cases(tmp_path: Path) -> None:
    """Verify errors for band mismatch, overwrite=False, and invalid aux outputs."""
    raster, class_map, biomass_map = _build_synthetic_scene_64x64()
    gdf = _sample_grid_points(raster, class_map, biomass_map)

    lin_model = fit_from_vector(
        raster,
        gdf,
        target_col="biomass",
        estimator=LinearRegression(),
        cv=None,
    )

    # proba_path on regression model -> ValueError
    with pytest.raises(ValueError, match="classification models"):
        predict_to_raster(
            lin_model,
            raster,
            tmp_path / "p.tif",
            proba_path=tmp_path / "proba.tif",
        )

    # uncertainty_path on LinearRegression (no estimators_) -> TypeError
    with pytest.raises(TypeError, match="estimators_"):
        predict_to_raster(
            lin_model,
            raster,
            tmp_path / "p.tif",
            uncertainty_path=tmp_path / "u.tif",
        )

    # Band count mismatch -> ValueError
    two_band = RasterData(
        data=raster.data[:2].copy(),
        profile={**raster.profile, "count": 2},
        crs=raster.crs,
        transform=raster.transform,
        nodata=raster.nodata,
    )
    with pytest.raises(ValueError, match="expects 3 features"):
        predict_to_raster(lin_model, two_band, tmp_path / "mismatch.tif")

    # overwrite=False guard -> FileExistsError
    existing = tmp_path / "existing.tif"
    predict_to_raster(lin_model, raster, existing)
    with pytest.raises(FileExistsError):
        predict_to_raster(lin_model, raster, existing, overwrite=False)

    # Invalid block_size -> ValueError
    with pytest.raises(ValueError, match="block_size"):
        predict_to_raster(lin_model, raster, tmp_path / "bad.tif", block_size=0)
