"""Shared physical radial lens vignetting model (camera-ID-agnostic, zero test-leakage)."""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn


_VIGNETTE_BASIS_CACHE = {}
VIGNETTE_MODES = ("optical_angle", "sensor_iso")


def extract_sensor_intrinsics(cam, height, width):
    """Extract physical sensor (fx, fy, cx, cy) in observation pixel coordinates."""
    K = None
    if isinstance(cam, dict):
        K = cam.get("source_intrinsics")
        if K is None:
            K = cam.get("intrinsics")
    else:
        K = getattr(cam, "source_intrinsics", None)
        if K is None:
            K = getattr(cam, "intrinsics", None)
    if K is not None:
        if isinstance(K, torch.Tensor):
            K = K.detach().cpu().tolist()
        fx = float(K[0][0])
        fy = float(K[1][1])
        cx = float(K[0][2])
        cy = float(K[1][2])
        if fx > 1e-6 and fy > 1e-6:
            return fx, fy, cx, cy
    fovx = getattr(cam, "FoVx", None) if not isinstance(cam, dict) else cam.get("FoVx")
    fovy = getattr(cam, "FoVy", None) if not isinstance(cam, dict) else cam.get("FoVy")
    if fovx is not None and fovy is not None:
        fx = float(width) / (2.0 * math.tan(float(fovx) * 0.5))
        fy = float(height) / (2.0 * math.tan(float(fovy) * 0.5))
        return fx, fy, float(width) * 0.5, float(height) * 0.5
    f = float(max(height, width))
    return f, f, float(width) * 0.5, float(height) * 0.5


def _get_centered_radial_basis(height, width, fx, fy, cx, cy, mode, device, dtype):
    key = (
        str(mode), int(height), int(width),
        round(float(fx), 4), round(float(fy), 4),
        round(float(cx), 4), round(float(cy), 4),
        str(device), str(dtype),
    )
    cached = _VIGNETTE_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    ys = torch.arange(height, device=device, dtype=torch.float32)
    xs = torch.arange(width, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    if mode == "sensor_iso":
        diag2 = (float(width) * 0.5) ** 2 + (float(height) * 0.5) ** 2
        r2 = ((xx - cx).pow(2) + (yy - cy).pow(2)) / max(diag2, 1.0)
    else:
        r2 = ((xx - cx) / fx).pow(2) + ((yy - cy) / fy).pow(2)
    r4 = r2.pow(2)
    phi1 = (r2 - r2.mean()).unsqueeze(0).to(dtype=dtype)
    phi2 = (r4 - r4.mean()).unsqueeze(0).to(dtype=dtype)
    _VIGNETTE_BASIS_CACHE[key] = (phi1, phi2)
    return phi1, phi2


class SharedLensVignette(nn.Module):
    """Global camera-agnostic radial lens vignetting V(r^2) = exp(v1*(r^2-mean) + v2*(r^4-mean)).

    Uses only 6 global parameters (RGB x [v1, v2]) shared across all cameras, learned purely
    from training views and applied identically to novel test cameras via their physical sensor
    intrinsics (zero camera-ID dependence, zero test-leakage).
    """

    def __init__(self, max_log_vignette=0.35, mode="optical_angle"):
        super().__init__()
        if mode not in VIGNETTE_MODES:
            raise ValueError(f"Unsupported vignette mode {mode!r}; expected one of {VIGNETTE_MODES}")
        self.coeffs = nn.Parameter(torch.zeros((3, 2), dtype=torch.float32))
        self.register_buffer("mode_id", torch.tensor(VIGNETTE_MODES.index(mode), dtype=torch.long))
        self.max_log_vignette = float(max_log_vignette)

    @property
    def mode(self):
        idx = int(self.mode_id.item())
        return VIGNETTE_MODES[idx] if 0 <= idx < len(VIGNETTE_MODES) else "optical_angle"

    def log_vignette_map(self, height, width, cam, device=None, dtype=None):
        if device is None:
            device = self.coeffs.device
        if dtype is None:
            dtype = self.coeffs.dtype
        fx, fy, cx, cy = extract_sensor_intrinsics(cam, height, width)
        phi1, phi2 = _get_centered_radial_basis(height, width, fx, fy, cx, cy, self.mode, device, dtype)
        c = self.coeffs.to(device=device, dtype=dtype)
        log_v = c[:, 0].view(3, 1, 1) * phi1 + c[:, 1].view(3, 1, 1) * phi2
        return log_v.clamp(-self.max_log_vignette, self.max_log_vignette)

    def apply(self, image, cam):
        if image.ndim != 3 or image.shape[0] != 3:
            return image
        _, h, w = image.shape
        log_v = self.log_vignette_map(h, w, cam, device=image.device, dtype=image.dtype)
        return image * torch.exp(log_v)

    def reg_loss(self):
        return self.coeffs.pow(2).mean()

    @torch.no_grad()
    def summary_stats(self):
        c = self.coeffs.detach().cpu()
        return dict(
            mode=self.mode,
            v1_rgb=[round(float(x), 5) for x in c[:, 0].tolist()],
            v2_rgb=[round(float(x), 5) for x in c[:, 1].tolist()],
            coeffs_rms=float(c.pow(2).mean().sqrt().item()),
        )

    @torch.no_grad()
    def save_audit_json(self, path):
        Path(path).write_text(json.dumps(self.summary_stats(), indent=2), encoding="utf-8")
