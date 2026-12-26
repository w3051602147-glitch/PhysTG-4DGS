"""Shared HyperNeRF calibration and image-domain camera transforms.

``rectified_v2`` remaps observations to a centered pinhole image.
``raw_distorted_v3`` keeps observations untouched and supplies a differentiable
map from a centered virtual pinhole render to the original distorted pixels.
"""
import json
from pathlib import Path

import cv2
import numpy as np

CAMERA_MODEL = "rectified_v2"
RAW_CAMERA_MODEL = "raw_distorted_v3"


def calibration(dataset, name, factor=4):
    value = json.loads((Path(dataset) / "camera" / (name + ".json")).read_text())
    focal = value["focal_length"] / factor
    k = np.array([[focal, value["skew"] / factor, value["principal_point"][0] / factor],
                  [0, focal * value["pixel_aspect_ratio"], value["principal_point"][1] / factor],
                  [0, 0, 1]], dtype=np.float32)
    radial, tangent = value["radial_distortion"], value["tangential_distortion"]
    distortion = np.array([radial[0], radial[1], tangent[0], tangent[1], radial[2]])
    ext = np.eye(4, dtype=np.float32)
    ext[:3, :3] = np.asarray(value["orientation"], np.float32)
    ext[:3, 3] = -ext[:3, :3] @ np.asarray(value["position"], np.float32)
    return k, distortion, ext


def rectified_intrinsics(k, height, width):
    return np.array([[k[0, 0], 0, (width - 1) / 2.],
                     [0, k[1, 1], (height - 1) / 2.], [0, 0, 1]], np.float32)


def rectify(image, k, distortion, interpolation=cv2.INTER_LINEAR):
    height, width = image.shape[:2]
    target = rectified_intrinsics(k, height, width)
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    x, y = (u - target[0, 2]) / target[0, 0], (v - target[1, 2]) / target[1, 1]
    r2 = x*x + y*y
    k1, k2, p1, p2, k3 = distortion
    radial = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2
    xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
    yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
    map_x = (k[0, 0]*xd + k[0, 1]*yd + k[0, 2]).astype(np.float32)
    map_y = (k[1, 1]*yd + k[1, 2]).astype(np.float32)
    valid = ((map_x >= 0) & (map_x <= width-1) & (map_y >= 0) & (map_y <= height-1))
    output = cv2.remap(image, map_x, map_y, interpolation, borderMode=cv2.BORDER_CONSTANT)
    return output, target, valid


def raw_observation_projection(k, distortion, height, width, margin=2.0, alignment=16):
    """Build a full-coverage pinhole render and raw-pixel sampling grid.

    The virtual camera keeps the calibrated fx/fy, centers the optical axis and
    expands its canvas to contain every undistorted ray from the raw image.  The
    returned grid uses PyTorch ``grid_sample(..., align_corners=True)``
    coordinates and therefore maps a pinhole render back to untouched RGB.
    """
    k = np.asarray(k, dtype=np.float64)
    distortion = np.asarray(distortion, dtype=np.float64)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64),
                       np.arange(height, dtype=np.float64))
    yd = (v - k[1, 2]) / k[1, 1]
    xd = (u - k[0, 2] - k[0, 1] * yd) / k[0, 0]
    x, y = xd.copy(), yd.copy()
    k1, k2, p1, p2, k3 = distortion
    for _ in range(12):
        r2 = x*x + y*y
        radial = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2
        radial_slope = k1 + 2*k2*r2 + 3*k3*r2*r2
        dr_dx, dr_dy = 2*x*radial_slope, 2*y*radial_slope
        error_x = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x) - xd
        error_y = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y - yd
        j00 = radial + x*dr_dx + 2*p1*y + 6*p2*x
        j01 = x*dr_dy + 2*p1*x + 2*p2*y
        j10 = y*dr_dx + 2*p1*x + 2*p2*y
        j11 = radial + y*dr_dy + 6*p1*y + 2*p2*x
        determinant = j00*j11 - j01*j10
        if np.any(np.abs(determinant) < 1e-12):
            raise ValueError("singular distortion Jacobian")
        step_x = (j11*error_x - j01*error_y) / determinant
        step_y = (-j10*error_x + j00*error_y) / determinant
        x -= step_x
        y -= step_y

    r2 = x*x + y*y
    radial = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2
    check_x = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
    check_y = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
    residual = np.sqrt((check_x-xd)**2 + (check_y-yd)**2)
    if not np.isfinite(residual).all() or float(residual.max()) > 1e-5:
        raise ValueError("distortion inversion did not converge: max normalized residual={}".format(
            float(residual.max())))

    half_x = float(np.max(np.abs(k[0, 0] * x))) + margin
    half_y = float(np.max(np.abs(k[1, 1] * y))) + margin
    render_width = max(width, int(np.ceil(2*half_x + 1)))
    render_height = max(height, int(np.ceil(2*half_y + 1)))
    if alignment > 1:
        render_width = int(np.ceil(render_width / alignment) * alignment)
        render_height = int(np.ceil(render_height / alignment) * alignment)
    target = np.array([[k[0, 0], 0, (render_width-1)/2.],
                       [0, k[1, 1], (render_height-1)/2.],
                       [0, 0, 1]], dtype=np.float32)
    sample_x = k[0, 0]*x + target[0, 2]
    sample_y = k[1, 1]*y + target[1, 2]
    grid = np.stack((2*sample_x/(render_width-1)-1,
                     2*sample_y/(render_height-1)-1), axis=-1).astype(np.float32)
    if float(np.abs(grid).max()) > 1 + 1e-6:
        raise ValueError("virtual pinhole canvas does not cover every raw pixel")
    diagnostics = dict(
        observation_size=[int(width), int(height)],
        render_size=[render_width, render_height],
        render_intrinsics=target.tolist(),
        grid_min=grid.reshape(-1, 2).min(axis=0).tolist(),
        grid_max=grid.reshape(-1, 2).max(axis=0).tolist(),
        max_inverse_residual_normalized=float(residual.max()),
    )
    signature = (
        RAW_CAMERA_MODEL, height, width, render_height, render_width,
        *np.round(k.reshape(-1), 7).tolist(),
        *np.round(distortion, 7).tolist(),
    )
    return target, grid, signature, diagnostics


def project_rectified(points, k, ext):
    local = np.asarray(points) @ ext[:3, :3].T + ext[:3, 3]
    projected = local @ k.T
    return projected[..., :2] / np.maximum(projected[..., 2:3], 1e-8), local[..., 2]
