"""PhysTG-4DGS unified configuration for Neural 3D Video / DyNeRF (6 scenes, 1352x1014).

Self-contained configuration (no _base_ inheritance), 3k coarse + 14k fine, strict zero test-leakage:
  - Physical imaging decoupling: training-only zero-mean per-camera affine color compensation
    (`cam_color_comp=True`) and fine-only SH3 with gentle L2 regularization (`sh_fine_only=True,
    sh_rest_reg=0.005`), preserving opacity and SH deformation residuals for flames and speculars.
  - Balanced DSSIM supervision (`lambda_dssim=0.05`), higher Gaussian cap (`max_gaussians=280000`),
    and wide-channel HexPlane (`output_coordinate_dim=32, T=150`).
  - Asymmetric positive-only scale guard (`max_ds_delta=0.5, max_ds_positive_only=True`),
    near-camera footprint guard (`dynerf_guard_max_footprint=64.0`), and bounded robust spatial
    bounding box (`grid_bounds_max_expansion=1.5, grid_bounds_clamp_to_init=True`).
"""

ModelHiddenParams = dict(
    kplanes_config=dict(
        grid_dimensions=2,
        input_coordinate_dim=4,
        output_coordinate_dim=32,
        resolution=[64, 64, 64, 150],
    ),
    multires=[1, 2],
    defor_depth=0,
    net_width=128,
    plane_tv_weight=0.0002,
    time_smoothness_weight=0.001,
    l1_time_planes=0.0001,
    no_do=False,
    no_dshs=False,
    no_ds=False,
    empty_voxel=False,
    render_process=False,
    static_mlp=False,
    max_ds_delta=0.5,
    max_ds_positive_only=True,
)

OptimizationParams = dict(
    dataloader=False,
    coarse_iterations=3000,
    iterations=14000,
    batch_size=2,
    densify_until_iter=10000,
    opacity_reset_interval=60000,
    opacity_threshold_coarse=0.005,
    opacity_threshold_fine_init=0.005,
    opacity_threshold_fine_after=0.005,
    deformation_lr_init=8e-5,
    deformation_lr_final=8e-6,
    grid_lr_init=8e-4,
    grid_lr_final=8e-5,
    deformation_grad_clip=1.0,
    max_gaussians=280000,
    robust_grid_bounds=True,
    grid_bounds_max_expansion=1.5,
    grid_bounds_clamp_to_init=True,
    track_weight=0.01,
    static_weight=0.0,
    cam_color_comp=True,
    cam_color_lr=0.002,
    cam_color_reg=0.01,
    sh_fine_only=True,
    sh_rest_reg=0.005,
    lambda_dssim=0.05,
)

PipelineParams = dict(
    dynerf_guard_max_footprint=64.0,
)
