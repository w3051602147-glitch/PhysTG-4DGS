#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import math
import torch
import torch.nn.functional as F
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

_OBSERVATION_GRID_CACHE = {}


def _to_observation_image(rendered_image, viewpoint_camera):
    if isinstance(viewpoint_camera, dict):
        grid = viewpoint_camera.get("observation_grid")
        signature = viewpoint_camera.get("projection_signature")
    else:
        grid = getattr(viewpoint_camera, "observation_grid", None)
        signature = getattr(viewpoint_camera, "projection_signature", None)
    if grid is None:
        return rendered_image
    key = (signature, rendered_image.device)
    cached = _OBSERVATION_GRID_CACHE.get(key)
    if cached is None:
        cached = grid.to(device=rendered_image.device, dtype=rendered_image.dtype, non_blocking=True)
        _OBSERVATION_GRID_CACHE[key] = cached
    return F.grid_sample(
        rendered_image.unsqueeze(0), cached.unsqueeze(0),
        mode="bilinear", padding_mode="border", align_corners=True,
    ).squeeze(0)


def render(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor,
           scaling_modifier=1.0, override_color=None, stage="fine", cam_type=None):
    """Render the scene. Background tensor (bg_color) must be on GPU."""
    dynerf_max_footprint = getattr(pipe, "dynerf_guard_max_footprint", 0.0) or 0.0
    dynerf_guard = cam_type == "dynerf" and dynerf_max_footprint > 0

    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    means3D = pc.get_xyz
    if cam_type != "PanopticSports":
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
        raster_settings = GaussianRasterizationSettings(
            image_height=int(viewpoint_camera.image_height),
            image_width=int(viewpoint_camera.image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=bg_color,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform.cuda(),
            projmatrix=viewpoint_camera.full_proj_transform.cuda(),
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center.cuda(),
            prefiltered=False,
            debug=getattr(pipe, "debug", False),
        )
        time = torch.tensor(viewpoint_camera.time).to(means3D.device).repeat(means3D.shape[0], 1)
    else:
        raster_settings = viewpoint_camera["camera"]._replace(
            sh_degree=pc.active_sh_degree,
            debug=getattr(pipe, "debug", False),
        )
        time = torch.tensor(viewpoint_camera["time"]).to(means3D.device).repeat(means3D.shape[0], 1)

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    means2D = screenspace_points
    opacity = pc._opacity
    shs = pc.get_features

    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python and not dynerf_guard:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc._scaling
        rotations = pc._rotation

    if "coarse" in stage:
        means3D_final, scales_final, rotations_final, opacity_final, shs_final = means3D, scales, rotations, opacity, shs
    elif "fine" in stage:
        means3D_final, scales_final, rotations_final, opacity_final, shs_final = pc._deformation(
            means3D, scales, rotations, opacity, shs, time
        )
    else:
        raise NotImplementedError

    scales_final = pc.scaling_activation(scales_final)
    rotations_final = pc.rotation_activation(rotations_final)
    opacity = pc.opacity_activation(opacity_final)

    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = pc.get_xyz - viewpoint_camera.camera_center.cuda().repeat(pc.get_features.shape[0], 1)
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
    else:
        colors_precomp = override_color

    guard_mask = None
    guard_diagnostics = {}
    if dynerf_guard:
        from utils.dynerf_render_guard import valid_dynerf_gaussians
        guard_mask, guard_diagnostics = valid_dynerf_gaussians(
            means3D_final, scales_final * scaling_modifier, rotations_final,
            raster_settings, viewpoint_camera.znear, dynerf_max_footprint,
        )
        finite_appearance = torch.isfinite(opacity).all(-1)
        if colors_precomp is None:
            finite_appearance &= torch.isfinite(shs_final).flatten(1).all(-1)
        else:
            finite_appearance &= torch.isfinite(colors_precomp).all(-1)
        guard_mask &= finite_appearance

    def selected(value):
        return value[guard_mask] if value is not None and guard_mask is not None else value

    if guard_mask is not None and not bool(guard_mask.any()):
        zero = means2D.sum() * 0
        for value in (means3D_final, scales_final, opacity, shs_final):
            zero = zero + torch.nan_to_num(value.reshape(-1)[:1], nan=0., posinf=0., neginf=0.).sum() * 0
        rendered_image = raster_settings.bg[:, None, None].expand(
            3, raster_settings.image_height, raster_settings.image_width
        ) + zero
        radii = torch.empty(0, device=means3D_final.device, dtype=torch.int32)
        depth = means3D_final.new_zeros(1, raster_settings.image_height, raster_settings.image_width) + zero
    else:
        rendered_image, radii, depth = rasterizer(
            means3D=selected(means3D_final),
            means2D=selected(means2D),
            shs=selected(shs_final) if colors_precomp is None else None,
            colors_precomp=selected(colors_precomp),
            opacities=selected(opacity),
            scales=selected(scales_final),
            rotations=selected(rotations_final),
            cov3D_precomp=selected(cov3D_precomp),
        )
    if guard_mask is not None:
        full_radii = torch.zeros(means3D_final.shape[0], device=radii.device, dtype=radii.dtype)
        full_radii[guard_mask] = radii
        radii = full_radii

    virtual_render = rendered_image
    rendered_image = _to_observation_image(virtual_render, viewpoint_camera)
    vig = getattr(pc, "_shared_vignette", None)
    if vig is not None:
        rendered_image = vig.apply(rendered_image, viewpoint_camera)
    if isinstance(viewpoint_camera, dict) and viewpoint_camera.get("observation_grid") is not None:
        depth = _to_observation_image(depth, viewpoint_camera)

    return {
        "render": rendered_image,
        "means3D": means3D_final,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        "depth": depth,
        "virtual_render": virtual_render,
        "geometry_guard_mask": guard_mask,
        "geometry_guard_diagnostics": guard_diagnostics,
    }
