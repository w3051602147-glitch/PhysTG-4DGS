"""PhysTG-4DGS unified configuration for HyperNeRF VRig (4 scenes, 536x960).

Self-contained configuration (no _base_ inheritance), 3k coarse + 14k fine, strict zero test-leakage:
  - Raw distorted sensor-space rendering (`hyper_camera_model="raw_distorted_v3"`).
  - Asymmetric positive-only scale guard (`max_ds_delta=0.5, max_ds_positive_only=True`) and
    wide-channel HexPlane (`output_coordinate_dim=32`) with training-timestamp-adaptive temporal
    resolution (`adaptive_time_res_ratio=0.30, min=75, max=160`).
  - Balanced DSSIM supervision (`lambda_dssim=0.05`), robust bounding-box shrinking, unregularized
    degree-3 SH, and training-frame-only auxiliary trajectory supervision (`track_weight=0.01`).
"""

ModelParams = dict(
    hyper_camera_model="raw_distorted_v3",
    render_process=False,
)

ModelHiddenParams = dict(
    zero_init_deform=True,
    max_ds_delta=0.5,
    max_ds_positive_only=True,
    kplanes_config=dict(
        grid_dimensions=2,
        input_coordinate_dim=4,
        output_coordinate_dim=32,
        resolution=[64, 64, 64, 75],
    ),
    adaptive_time_res_ratio=0.30,
    adaptive_time_res_min=75,
    adaptive_time_res_max=160,
    multires=[1, 2],
    defor_depth=1,
    net_width=128,
    plane_tv_weight=0.0002,
    time_smoothness_weight=0.001,
    l1_time_planes=0.0001,
)

OptimizationParams = dict(
    coarse_iterations=3000,
    iterations=14000,
    batch_size=2,
    dataloader=False,
    zerostamp_init=False,
    densify_until_iter=10000,
    opacity_reset_interval=300000,
    deformation_lr_init=8e-5,
    deformation_lr_final=8e-6,
    grid_lr_init=8e-4,
    grid_lr_final=8e-5,
    deformation_grad_clip=1.0,
    max_gaussians=200000,
    robust_grid_bounds=True,
    track_weight=0.01,
    static_weight=0.0,
    lambda_dssim=0.05,
)
