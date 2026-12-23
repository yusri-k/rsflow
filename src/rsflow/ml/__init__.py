"""Spatial-aware machine learning utilities for remote sensing workflows."""

from rsflow.ml.cluster import ClusterResult, unsupervised_cluster
from rsflow.ml.cv import compute_metrics, spatial_block_cv, spatial_block_groups
from rsflow.ml.extract import SampleData, extract_samples
from rsflow.ml.model import RasterModel, fit_from_vector
from rsflow.ml.postprocess import majority_filter, sieve_classes
from rsflow.ml.predict import predict_to_raster
from rsflow.ml.validate import ValidationResult, validate_map

__all__ = [
    "SampleData",
    "extract_samples",
    "spatial_block_groups",
    "spatial_block_cv",
    "compute_metrics",
    "RasterModel",
    "fit_from_vector",
    "predict_to_raster",
    "ValidationResult",
    "validate_map",
    "ClusterResult",
    "unsupervised_cluster",
    "sieve_classes",
    "majority_filter",
]
