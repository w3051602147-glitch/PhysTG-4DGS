"""Strictly train-only zero-mean per-camera affine color compensation (zero test-time overhead)."""
import json
import os
from pathlib import Path

import torch
import torch.nn as nn


def extract_camera_key(cam):
    """Extract a stable training-camera identifier shared across timestamps."""
    if isinstance(cam, dict):
        if "camera_id" in cam:
            return int(cam["camera_id"])
        if "cam_id" in cam:
            return int(cam["cam_id"])
        if "image_name" in cam:
            return str(cam["image_name"]).rsplit("_", 1)[0]
    if hasattr(cam, "camera_id") and getattr(cam, "camera_id") is not None:
        return getattr(cam, "camera_id")
    # For Camera objects (e.g. DyNeRF), FourDGSdataset sets colmap_id=index per frame,
    # whereas image_name encodes "<camera>_<frame>" (e.g. "cam01_0000").
    image_name = getattr(cam, "image_name", None)
    if image_name is not None:
        name_str = str(image_name)
        if "_" in name_str:
            return name_str.rsplit("_", 1)[0]
    if hasattr(cam, "colmap_id"):
        return int(cam.colmap_id)
    if image_name is not None:
        return str(image_name)
    return None


def _extract_train_camera_keys_fast(train_cams):
    """Collect unique physical camera keys without triggering lazy disk image loads on DyNeRF."""
    if getattr(train_cams, "dataset_type", None) == "dynerf":
        inner = getattr(train_cams, "dataset", None)
        image_paths = getattr(inner, "image_paths", None)
        if image_paths is not None:
            keys = []
            seen = set()
            for ip in image_paths:
                k = os.path.basename(os.path.dirname(os.path.dirname(str(ip))))
                if k and k not in seen:
                    seen.add(k)
                    keys.append(k)
            return keys
    keys = []
    seen = set()
    for cam in train_cams:
        k = extract_camera_key(cam)
        if k is not None and k not in seen:
            seen.add(k)
            keys.append(k)
    return keys


class TrainCameraColorCompensator(nn.Module):
    """Zero-mean per-training-camera RGB affine compensation.

    Absorbs persistent per-camera exposure/white-balance differences among training cameras
    so canonical Gaussian DC/SH colors stay anchored to the radiometric mean of training views.
    Never used at test/render time (identity transform at test time).
    """

    def __init__(
        self,
        train_cams,
        device,
        lr=0.002,
        max_log_gain=0.30,
        max_bias=0.12,
    ):
        super().__init__()
        keys = _extract_train_camera_keys_fast(train_cams)
        self.camera_keys = sorted(keys, key=lambda x: str(x))
        self.key_to_idx = {k: i for i, k in enumerate(self.camera_keys)}
        self.max_log_gain = float(max_log_gain)
        self.max_bias = float(max_bias)
        self.enabled = len(self.camera_keys) >= 2
        if self.enabled:
            self.log_gain = nn.Parameter(torch.zeros((len(self.camera_keys), 3), dtype=torch.float32, device=device))
            self.bias = nn.Parameter(torch.zeros((len(self.camera_keys), 3), dtype=torch.float32, device=device))
            self.optimizer = torch.optim.Adam([self.log_gain, self.bias], lr=float(lr))
        else:
            self.log_gain = None
            self.bias = None
            self.optimizer = None

    def centered_params(self):
        c_log_gain = self.log_gain - self.log_gain.mean(dim=0, keepdim=True)
        c_bias = self.bias - self.bias.mean(dim=0, keepdim=True)
        return c_log_gain, c_bias

    def apply(self, image, cam):
        if not self.enabled:
            return image
        key = extract_camera_key(cam)
        if key not in self.key_to_idx:
            raise KeyError(f"Camera key {key!r} is not in registered training cameras")
        idx = self.key_to_idx[key]
        c_log_gain, c_bias = self.centered_params()
        gain = torch.exp(c_log_gain[idx].clamp(-self.max_log_gain, self.max_log_gain))
        bias = c_bias[idx].clamp(-self.max_bias, self.max_bias)
        return image * gain[:, None, None] + bias[:, None, None]

    def reg_loss(self):
        if not self.enabled:
            return torch.tensor(0.0)
        c_log_gain, c_bias = self.centered_params()
        return c_log_gain.pow(2).mean() + c_bias.pow(2).mean()

    @torch.no_grad()
    def summary_stats(self):
        if not self.enabled:
            return {}
        c_log_gain, c_bias = self.centered_params()
        gain = torch.exp(c_log_gain.clamp(-self.max_log_gain, self.max_log_gain))
        bias = c_bias.clamp(-self.max_bias, self.max_bias)
        return dict(
            num_train_cams=len(self.camera_keys),
            gain_std=float(gain.std().item()),
            gain_min=float(gain.min().item()),
            gain_max=float(gain.max().item()),
            bias_std=float(bias.std().item()),
            bias_min=float(bias.min().item()),
            bias_max=float(bias.max().item()),
        )

    @torch.no_grad()
    def save_audit_json(self, path):
        if not self.enabled:
            return
        c_log_gain, c_bias = self.centered_params()
        gain = torch.exp(c_log_gain.clamp(-self.max_log_gain, self.max_log_gain)).cpu().tolist()
        bias = c_bias.clamp(-self.max_bias, self.max_bias).cpu().tolist()
        payload = dict(
            stats=self.summary_stats(),
            per_camera={
                str(k): dict(gain=[round(x, 5) for x in gain[i]], bias=[round(x, 5) for x in bias[i]])
                for i, k in enumerate(self.camera_keys)
            },
        )
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
