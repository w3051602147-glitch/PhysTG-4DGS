"""Per-view protection against extreme near-camera DyNeRF splats."""
import math

import torch

from utils.general_utils import build_rotation


@torch.no_grad()
def valid_dynerf_gaussians(xyz, scales, rotations, camera, near, max_footprint):
    """Keep ordinary large surfaces and reject extreme, near-plane-crossing splats."""
    w2c = camera.viewmatrix.T
    local = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    depth = local[:, 2]
    # Each column is a standard-deviation axis in camera space.
    axes = (w2c[:3, :3] @ build_rotation(rotations)) * scales[:, None, :]
    depth_axes = axes[:, 2]
    support_sigma = 3.0
    spans_near_plane = depth - support_sigma * depth_axes.norm(dim=-1) <= near

    # Match the rasterizer's bounded perspective Jacobian near the image edges.
    safe_depth = depth.clamp_min(near)[:, None]
    slope_x = (local[:, 0:1] / safe_depth).clamp(-1.3 * camera.tanfovx, 1.3 * camera.tanfovx)
    slope_y = (local[:, 1:2] / safe_depth).clamp(-1.3 * camera.tanfovy, 1.3 * camera.tanfovy)
    focal_x = camera.image_width / (2 * camera.tanfovx)
    focal_y = camera.image_height / (2 * camera.tanfovy)
    du = (focal_x / safe_depth) * (axes[:, 0] - slope_x * depth_axes)
    dv = (focal_y / safe_depth) * (axes[:, 1] - slope_y * depth_axes)
    a, b, c = du.square().sum(-1), (du * dv).sum(-1), dv.square().sum(-1)
    largest_eigenvalue = 0.5 * (a + c + ((a - c).square() + 4 * b.square()).sqrt())
    radius = support_sigma * largest_eigenvalue.clamp_min(0).sqrt()
    radius_limit = max_footprint * math.hypot(camera.image_width, camera.image_height)
    oversized_near = (depth > near) & spans_near_plane & (radius > radius_limit)
    finite = torch.isfinite(local).all(-1) & torch.isfinite(radius) & (scales > 0).all(-1)
    return finite & ~oversized_near, {"oversized_near": oversized_near, "radius": radius}
