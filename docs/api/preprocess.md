# `rsflow.preprocess`

Multi-raster alignment, clipping, mosaicking, stacking, cloud-free compositing, cloud/shadow masking, reflectance scaling, topographic correction, safe AST band math, normalization, windowed PCA, radiometric matching, change detection (CVA & thematic), zonal statistics, and focal texture statistics.

::: rsflow.preprocess
    options:
      members:
        - align_to_reference
        - align_rasters
        - apply_mask
        - mask_sentinel2_scl
        - mask_landsat_qa
        - scale_reflectance
        - compute_slope_aspect
        - compute_illumination
        - topo_correct
        - band_math
        - normalized_difference
        - normalize_raster
        - PCAResult
        - raster_pca
        - hist_match
        - change_vector_analysis
        - ThematicChangeResult
        - thematic_change
        - clip_raster
        - mosaic_rasters
        - stack_rasters
        - temporal_composite
        - zonal_stats
        - focal_stats
