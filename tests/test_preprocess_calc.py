"""Unit tests for rsflow.preprocess.calc (band_math and normalized_difference)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

import rsflow as rf
from rsflow.io import RasterData, read_raster
from rsflow.preprocess import band_math, normalized_difference


def _make_optical_raster() -> RasterData:
    """Create a 16x16 3-band optical raster (B4, B8, B11) with nodata & zero-sum."""
    rng = np.random.default_rng(77)
    b4 = rng.uniform(0.05, 0.25, size=(16, 16)).astype(np.float32)
    b8 = rng.uniform(0.25, 0.70, size=(16, 16)).astype(np.float32)
    b11 = rng.uniform(0.10, 0.40, size=(16, 16)).astype(np.float32)

    nodata = -9999.0
    # Inject nodata pixels in [0:2, 0:2]
    b4[:2, :2] = nodata
    b8[:2, :2] = nodata
    b11[:2, :2] = nodata
    # Inject exact zero-sum pixel (B8 + B4 == 0) at (3, 3) and negative value at (3, 4)
    b4[3, 3] = 0.0
    b8[3, 3] = 0.0
    b4[3, 4] = -0.25
    b8[3, 4] = 0.35

    data = np.stack([b4, b8, b11], axis=0)
    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, 10.0, 10.0)
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": nodata,
        "width": 16,
        "height": 16,
        "count": 3,
        "crs": crs,
        "transform": transform,
    }
    return RasterData(
        data=data,
        profile=profile,
        crs=crs,
        transform=transform,
        nodata=nodata,
        descriptions=("B4", "B8", "B11"),
    )


def _make_sar_raster() -> RasterData:
    """Create a 16x16 2-band SAR backscatter raster (HH, HV) with nodata."""
    rng = np.random.default_rng(88)
    hh = rng.uniform(0.08, 0.35, size=(16, 16)).astype(np.float32)
    hv = rng.uniform(0.02, 0.12, size=(16, 16)).astype(np.float32)
    nodata = -9999.0
    hh[0, 0] = nodata
    hv[0, 0] = nodata

    data = np.stack([hh, hv], axis=0)
    crs = CRS.from_epsg(32749)
    transform = from_origin(400_000.0, 9_200_000.0, 25.0, 25.0)
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "nodata": nodata,
        "width": 16,
        "height": 16,
        "count": 2,
        "crs": crs,
        "transform": transform,
    }
    return RasterData(
        data=data,
        profile=profile,
        crs=crs,
        transform=transform,
        nodata=nodata,
        descriptions=("HH", "HV"),
    )


def test_band_math_descriptions_optical_and_sar() -> None:
    """Evaluate band expressions referencing descriptions for optical and SAR."""
    opt = _make_optical_raster()
    res_opt = band_math(opt, {"veg_ratio": "(B8 - B4) / (B8 + B4)"})

    assert res_opt.data.dtype == np.float32
    assert res_opt.shape == (1, 16, 16)
    assert res_opt.descriptions == ("veg_ratio",)

    # Spot check a normal valid pixel
    b4_v, b8_v = float(opt.data[0, 5, 5]), float(opt.data[1, 5, 5])
    assert res_opt.data[0, 5, 5] == pytest.approx((b8_v - b4_v) / (b8_v + b4_v))
    # Nodata pixels and zero-division pixel (3, 3) both become nodata (-9999.0)
    assert np.all(res_opt.data[0, :2, :2] == -9999.0)
    assert res_opt.data[0, 3, 3] == -9999.0

    # SAR cross-pol ratio: 4 * HV / (HH + HV)
    sar = _make_sar_raster()
    res_sar = band_math(sar, {"rvi": "4 * HV / (HH + HV)"})
    hh_v, hv_v = float(sar.data[0, 4, 4]), float(sar.data[1, 4, 4])
    assert res_sar.data[0, 4, 4] == pytest.approx(4.0 * hv_v / (hh_v + hv_v))
    assert res_sar.data[0, 0, 0] == -9999.0


def test_band_math_positional_aliases_and_custom_bands() -> None:
    """Verify positional b1..bN aliases (empty descriptions) and custom bands map."""
    opt = _make_optical_raster()
    no_desc = RasterData(
        data=opt.data[:2].copy(),
        profile={**opt.profile, "count": 2},
        crs=opt.crs,
        transform=opt.transform,
        nodata=opt.nodata,
        descriptions=(None, None),
    )

    res_pos = band_math(no_desc, {"ratio": "(b2 - b1) / (b2 + b1)"})
    b1_v, b2_v = float(no_desc.data[0, 6, 6]), float(no_desc.data[1, 6, 6])
    assert res_pos.data[0, 6, 6] == pytest.approx((b2_v - b1_v) / (b2_v + b1_v))

    res_alias = band_math(
        opt,
        {"ratio": "(nir - red) / (nir + red)"},
        bands={"nir": 2, "red": "b4"},
    )
    np.testing.assert_allclose(res_alias.data[0, 6, 6], res_pos.data[0, 6, 6])


def test_band_math_chaining_functions_comparisons_and_where_nodata() -> None:
    """Verify chaining, math functions, chained compares, and where nodata safety."""
    opt = _make_optical_raster()
    res = band_math(
        opt,
        {
            "nd_veg": "(B8 - B4) / (B8 + B4)",
            "sqrt_b4": "sqrt(B4)",
            "log_b8": "log(B8)",
            "clipped_b8": "clip(B8, 0.3, 0.5)",
            "in_range": (
                "where((0.1 < B8 < 0.5) & (B4 < 0.2) | (B11 > 0.35), nd_veg, 0.0)"
            ),
            "where_nodata_check": "where(B8 > 0.2, B8, 0.0)",
            "const_band": "1.5",
        },
    )

    assert res.shape == (7, 16, 16)
    assert res.descriptions == (
        "nd_veg",
        "sqrt_b4",
        "log_b8",
        "clipped_b8",
        "in_range",
        "where_nodata_check",
        "const_band",
    )

    # sqrt of negative pixel at (3, 4) produces nodata (not NaN/inf)
    assert res.data[1, 3, 4] == -9999.0
    assert res.data[1, 5, 5] == pytest.approx(np.sqrt(opt.data[0, 5, 5]))
    assert res.data[2, 5, 5] == pytest.approx(np.log(opt.data[1, 5, 5]))

    # clip(B8, 0.3, 0.5) on valid pixels
    valid_b8 = opt.data[1, 4:, 4:]
    np.testing.assert_allclose(res.data[3, 4:, 4:], np.clip(valid_b8, 0.3, 0.5))

    # Critical nodata propagation inside where(...): nodata pixel must NOT turn into 0.0
    assert np.all(res.data[5, :2, :2] == -9999.0)
    # Chained in_range inherits invalid pixels from nd_veg at (3, 3) & [:2, :2]
    assert np.all(res.data[4, :2, :2] == -9999.0)
    assert res.data[4, 3, 3] == -9999.0
    # Scalar constant broadcasts across full 2D grid
    np.testing.assert_allclose(res.data[6], 1.5)


def test_band_math_callable_append_clip_and_out_path(tmp_path: Path) -> None:
    """Verify callable + string mix, append=True, clip, out_path, overwrite guard."""
    opt = _make_optical_raster()
    orig_copy = opt.data.copy()
    out_path = tmp_path / "calc" / "features.tif"

    res = band_math(
        opt,
        {
            "nd_str": "(B8 - B4) / (B8 + B4)",
            "diff_fn": lambda b: b["B8"] - b["B4"],
        },
        append=True,
        clip=(-1.0, 1.0),
        out_path=out_path,
    )

    # Source object must not be mutated
    np.testing.assert_array_equal(opt.data, orig_copy)
    assert res.shape == (5, 16, 16)
    assert res.descriptions == ("B4", "B8", "B11", "nd_str", "diff_fn")
    assert out_path.exists()

    # Check callable result & clip range on valid pixels
    assert res.data[4, 5, 5] == pytest.approx(opt.data[1, 5, 5] - opt.data[0, 5, 5])
    assert res.data[4, 0, 0] == -9999.0
    valid_nd = res.data[3][res.data[3] != -9999.0]
    assert np.all((valid_nd >= -1.0) & (valid_nd <= 1.0))

    reloaded = read_raster(out_path)
    assert reloaded.descriptions == res.descriptions
    np.testing.assert_allclose(reloaded.data, res.data, atol=1e-6)

    with pytest.raises(FileExistsError):
        band_math(
            opt,
            {"nd_str": "(B8 - B4) / (B8 + B4)"},
            out_path=out_path,
            overwrite=False,
        )


def test_normalized_difference_int_str_append_and_clip() -> None:
    """Verify normalized_difference with 1-based int, str names, append, and clip."""
    opt = _make_optical_raster()

    nd_int = normalized_difference(opt, 2, 1, name="nd_int")
    nd_str = normalized_difference(opt, "b8", "B4", name="nd_str", clip=(-1.0, 1.0))

    assert nd_int.shape == (1, 16, 16)
    assert nd_int.descriptions == ("nd_int",)
    assert nd_int.data[0, 3, 3] == -9999.0  # zero division -> nodata
    assert np.all(nd_int.data[0, :2, :2] == -9999.0)
    np.testing.assert_allclose(nd_int.data[0, 5:, 5:], nd_str.data[0, 5:, 5:])

    nd_appended = normalized_difference(opt, "B8", "B11", name="nbr_like", append=True)
    assert nd_appended.shape == (4, 16, 16)
    assert nd_appended.descriptions == ("B4", "B8", "B11", "nbr_like")


@pytest.mark.parametrize(
    "bad_expr",
    [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd')",
        "(B8).__class__",
        "B8[0]",
        "",
        "   ",
        "B8 + * B4",
        "UNKNOWN_BAND * 2",
        "B8 + 'text'",
    ],
)
def test_band_math_ast_security_and_syntax_rejection(bad_expr: str) -> None:
    """Unsafe AST constructs, calls, attributes, subscripts, and bad syntax fail."""
    opt = _make_optical_raster()
    with pytest.raises(ValueError):
        band_math(opt, {"bad": bad_expr})


def test_band_math_validation_errors() -> None:
    """Verify validation errors for empty expressions, clip, aliases, and shape."""
    opt = _make_optical_raster()

    with pytest.raises(ValueError, match="non-empty"):
        band_math(opt, {})

    with pytest.raises(ValueError, match="vmin < vmax"):
        band_math(opt, {"x": "B8"}, clip=(1.0, 0.0))

    with pytest.raises(ValueError, match="reserved math function"):
        band_math(opt, {"x": "B8"}, bands={"sqrt": 1})

    with pytest.raises(ValueError, match="valid Python identifier"):
        band_math(opt, {"x": "B8"}, bands={"1bad": 1})

    with pytest.raises(ValueError, match="shape"):
        band_math(opt, {"bad_shape": lambda b: np.zeros((4, 4), dtype=np.float32)})


def test_preprocess_calc_exports() -> None:
    assert {"band_math", "normalized_difference"}.issubset(set(rf.preprocess.__all__))
