"""Spatial-aware machine learning utilities for remote sensing workflows."""

from rsflow.ml.cv import compute_metrics, spatial_block_cv, spatial_block_groups
from rsflow.ml.extract import SampleData, extract_samples
from rsflow.ml.model import RasterModel, fit_from_vector
from rsflow.ml.predict import predict_to_raster

__all__ = [
    "SampleData",
    "extract_samples",
    "spatial_block_groups",
    "spatial_block_cv",
    "compute_metrics",
    "RasterModel",
    "fit_from_vector",
    "predict_to_raster",
]
