"""PhysTG-4DGS unified configuration for CMU Panoptic Sports (6 scenes, 640x360).

Self-contained configuration (no _base_ inheritance), 3k coarse + 14k fine, strict zero test-leakage:
  - Physical imaging decoupling: raw distorted sensor rendering, fine-only L2-regularized SH2,
    training-only zero-mean per-camera affine color compensation, 6-parameter global shared radial
    vignetting, and coarse/fine convex-hull floating fog pruning.
  - Deformation stabilization: C2-smooth asymmetric positive-only scale guard (m=0.5), wide-channel
    HexPlane (dim=32, T=75) with deformation gradient clipping (1.0), and unbiased uniform
    multi-view triangulated trajectory guidance (track_weight=0.01, K=4).
"""

ModelParams = dict(
    sh_degree=2,
    white_background=False,
    panoptic_camera_model="raw_distorted_v3",
    panoptic_world_scale=0.01,
)

ModelHiddenParams = dict(
    zero_init_deform=True,
    field_use_spatial_lr_scale=True,
    max_ds_delta=0.5,
    max_ds_positive_only=True,
    no_do=True,
    no_dshs=True,
    defor_depth=0,
    net_width=128,
    kplanes_config=dict(
        grid_dimensions=2,
        input_coordinate_dim=4,
        output_coordinate_dim=32,
        resolution=[64, 64, 64, 75],
    ),
    multires=[1, 2],
    plane_tv_weight=0.0002,
    time_smoothness_weight=0.001,
    l1_time_planes=0.0001,
    shared_vignette=True,
)

OptimizationParams = dict(
    coarse_iterations=3000,
    iterations=14000,
    batch_size=4,
    dataloader=False,
    zerostamp_init=False,
    position_lr_init=0.00016,
    position_lr_final=0.0000016,
    position_lr_max_steps=14000,
    deformation_lr_init=0.00016,
    deformation_lr_final=0.000016,
    grid_lr_init=0.0016,
    grid_lr_final=0.00016,
    scaling_lr=0.005,
    deformation_grad_clip=1.0,
    densify_from_iter=500,
    densify_until_iter=10000,
    densification_interval=100,
    pruning_from_iter=500,
    pruning_interval=100,
    prune_min_gaussians=0,
    opacity_threshold_coarse=0.005,
    opacity_threshold_fine_init=0.005,
    opacity_threshold_fine_after=0.005,
    opacity_reset_interval=60000,
    lambda_dssim=0.2,
    max_gaussians=360000,
    oversize_radius_px=120,
    oversize_min_cameras=2,
    oversize_world_fraction=0.05,
    max_world_scale_fraction=0.08,
    opacity_reg=0.0,
    prune_until_iter=14000,
    robust_grid_bounds=False,
    track_weight=0.01,
    static_weight=0.0,
    track_dyn_fraction=0.0,
    track_dyn_motion_ratio=0.004,
    track_dyn_weight=0.008,
    track_dyn_weight_end=0.001,
    track_bg_weight=0.003,
    track_dyn_delta=0.25,
    track_assoc_k=4,
    defog_interval=500,
    defog_from_iter=1000,
    defog_until_iter=9500,
    defog_min_mvs_dist=0.35,
    defog_min_scale=0.03,
    defog_max_opacity=0.20,
    defog_hull_margin=0.20,
    sh_fine_only=True,
    sh_rest_reg=0.02,
    cam_color_comp=True,
    cam_color_lr=0.002,
    cam_color_reg=0.01,
    vignette_lr=0.002,
    vignette_reg=0.0005,
)
