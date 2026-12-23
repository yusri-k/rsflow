"""Remote sensing preprocessing utilities such as alignment and corrections."""

from rsflow.preprocess.align import align_rasters, align_to_reference
from rsflow.preprocess.calc import band_math, normalized_difference
from rsflow.preprocess.change import (
    ThematicChangeResult,
    change_vector_analysis,
    hist_match,
    thematic_change,
)
from rsflow.preprocess.composite import stack_rasters, temporal_composite
from rsflow.preprocess.focal import focal_stats
from rsflow.preprocess.mask import (
    apply_mask,
    mask_landsat_qa,
    mask_sentinel2_scl,
    scale_reflectance,
)
from rsflow.preprocess.spatial import clip_raster, mosaic_rasters
from rsflow.preprocess.topo import (
    compute_illumination,
    compute_slope_aspect,
    topo_correct,
)
from rsflow.preprocess.transform import PCAResult, normalize_raster, raster_pca
from rsflow.preprocess.zonal import zonal_stats

__all__ = [
    "align_to_reference",
    "align_rasters",
    "compute_slope_aspect",
    "compute_illumination",
    "topo_correct",
    "apply_mask",
    "mask_sentinel2_scl",
    "mask_landsat_qa",
    "scale_reflectance",
    "band_math",
    "normalized_difference",
    "normalize_raster",
    "PCAResult",
    "raster_pca",
    "hist_match",
    "change_vector_analysis",
    "ThematicChangeResult",
    "thematic_change",
    "clip_raster",
    "mosaic_rasters",
    "stack_rasters",
    "temporal_composite",
    "zonal_stats",
    "focal_stats",
]
