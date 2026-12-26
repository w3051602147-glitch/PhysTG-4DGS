"""Unified training-only trajectory and static-background auxiliary losses (TG-4DGS Paradigm B)."""
import json
from pathlib import Path

import numpy as np
import torch

from scene.reliable_motion import ReliableMotionPrior, confidence_huber, validate_train_only_frame_ids
from utils.dynerf_geometry import dynerf_split_camera_names, validate_dynerf_motion_prior
from utils.hyper_geometry import CAMERA_MODEL as HYPER_CAMERA_MODEL
from utils.panoptic_geometry import panoptic_split_camera_names, validate_panoptic_motion_prior


def validate_hypernerf_motion_prior(path, source_path):
    """Validate strict train-only frame coverage, camera model, and timestamps for HyperNeRF."""
    root = Path(source_path)
    dataset_json = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    meta_json = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    train_ids = dataset_json["train_ids"]
    max_warp = max(meta_json[fid]["warp_id"] for fid in dataset_json["ids"])
    expected_times = np.asarray(
        sorted({meta_json[fid]["warp_id"] / max_warp for fid in train_ids}), dtype=np.float32
    )

    with np.load(path, allow_pickle=False) as track_file:
        for field in (
            "points_world", "geometric_confidence", "visible", "model_times",
            "source_camera", "reference_index", "camera_model", "frame_ids",
        ):
            if field not in track_file:
                raise ValueError("HyperNeRF motion prior is missing field: " + field)
        if str(track_file["camera_model"].item()) != HYPER_CAMERA_MODEL:
            raise ValueError("HyperNeRF motion prior camera_model must be " + HYPER_CAMERA_MODEL)
        prior_frame_ids = np.asarray(track_file["frame_ids"]).astype(str).reshape(-1).tolist()
        validate_train_only_frame_ids(train_ids, prior_frame_ids)
        track_times = np.asarray(track_file["model_times"], dtype=np.float32)
        if track_times.shape != expected_times.shape or not np.allclose(track_times, expected_times, atol=1e-6, rtol=0):
            raise ValueError("HyperNeRF motion prior model_times must match training warp_id/max(warp_id)")
    return train_ids, expected_times


class AuxiliaryTrackLoss:
    """Dataset-agnostic TG-4DGS Paradigm B auxiliary track supervision (zero inference overhead)."""

    def __init__(
        self,
        path,
        dataset_type,
        source_path,
        device,
        track_weight=0.01,
        static_weight=0.0,
        world_scale=1.0,
        expected_times=None,
        dyn_fraction=0.0,
        dyn_motion_ratio=0.004,
        dyn_weight=0.0,
        dyn_weight_end=-1.0,
        bg_weight=0.0,
        dyn_delta=0.25,
        assoc_k=8,
    ):
        self.dataset_type = str(dataset_type)
        self.track_weight = float(track_weight)
        self.static_weight = float(static_weight)
        self.dyn_fraction = float(dyn_fraction)
        self.dyn_motion_ratio = float(dyn_motion_ratio)
        self.dyn_weight = float(dyn_weight)
        self.dyn_weight_end = float(dyn_weight_end)
        self.bg_weight = float(bg_weight)
        self.dyn_delta = float(dyn_delta)
        self.assoc_k = int(assoc_k)
        if not np.isfinite(self.track_weight) or self.track_weight < 0:
            raise ValueError("track_weight must be finite and nonnegative")
        if not np.isfinite(self.static_weight) or self.static_weight < 0:
            raise ValueError("static_weight must be finite and nonnegative")
        if not np.isfinite(self.dyn_fraction) or not (0.0 <= self.dyn_fraction <= 1.0):
            raise ValueError("dyn_fraction must be in [0, 1]")
        if not np.isfinite(self.dyn_motion_ratio) or self.dyn_motion_ratio <= 0:
            raise ValueError("dyn_motion_ratio must be finite and positive")
        if any(not np.isfinite(w) or w < 0 for w in (self.dyn_weight, self.bg_weight)):
            raise ValueError("dyn_weight and bg_weight must be finite and nonnegative")
        if not np.isfinite(self.dyn_delta) or self.dyn_delta <= 0:
            raise ValueError("dyn_delta must be finite and positive")
        if self.assoc_k < 1:
            raise ValueError("assoc_k must be >= 1")

        self.training_cameras = None
        self.heldout_camera = None
        self.heldout_cameras = None
        self.train_ids = None
        self.expected_times = None

        if self.dataset_type == "dynerf":
            self.training_cameras, self.heldout_camera = dynerf_split_camera_names(source_path)
            times = (
                np.arange(300, dtype=np.float32) / 300
                if expected_times is None
                else np.asarray(expected_times, dtype=np.float32)
            )
            validate_dynerf_motion_prior(path, self.training_cameras, self.heldout_camera, times)
            self.expected_times = times
        elif self.dataset_type == "PanopticSports":
            self.training_cameras, self.heldout_cameras = panoptic_split_camera_names(source_path)
            if expected_times is None:
                raise ValueError("PanopticSports AuxiliaryTrackLoss requires expected_times")
            times = np.asarray(expected_times, dtype=np.float32)
            validate_panoptic_motion_prior(
                path, self.training_cameras, self.heldout_cameras,
                times, expected_world_scale=world_scale,
            )
            self.expected_times = times
        elif self.dataset_type == "nerfies":
            self.train_ids, self.expected_times = validate_hypernerf_motion_prior(path, source_path)
        else:
            raise ValueError("Unsupported dataset_type for AuxiliaryTrackLoss: " + self.dataset_type)

        with np.load(path, allow_pickle=False) as data:
            ref = int(data["reference_index"].item())
            reference_points = data["points_world"][ref, data["geometric_confidence"][ref] > 0]
        if not len(reference_points):
            raise ValueError(f"{self.dataset_type} prior has no reference-frame support")
        span = np.quantile(reference_points, 0.95, axis=0) - np.quantile(reference_points, 0.05, axis=0)
        self.scene_scale = float(np.linalg.norm(span))
        if not np.isfinite(self.scene_scale) or self.scene_scale <= 1e-6:
            raise ValueError(f"{self.dataset_type} prior has degenerate reference scale")

        self.prior = ReliableMotionPrior().to(device)
        self.prior.load_tracks(path, 0.02 * self.scene_scale, 0.01 * self.scene_scale, k=self.assoc_k)
        self.reference_time = float(self.prior.times[ref])
        self.generator = torch.Generator(device=device).manual_seed(6666)
        valid_q = self.prior.quality > 0.05
        track_disp = (self.prior.points - self.prior.reference_points[None]).norm(dim=-1)
        self.track_max_disp = torch.where(valid_q, track_disp, torch.zeros_like(track_disp)).max(dim=0).values
        self.dyn_pool = None
        self.bg_pool = None
        self.static_tracks = None
        if self.static_weight > 0:
            quality = self.prior.quality
            displacement = (self.prior.points - self.prior.reference_points[None]).norm(dim=-1)
            stationary = torch.exp(-0.5 * (displacement / (0.0025 * self.scene_scale)).square())
            supported = (quality > 0.05).float().mean(0)
            weighted_vote = (quality * stationary).sum(0) / quality.sum(0).clamp_min(1e-8)
            self.static_tracks = (weighted_vote * supported).clamp(0, 1)

    def reference_positions(self, gaussians, indices):
        xyz = gaussians.get_xyz[indices]
        return gaussians._deformation(
            xyz, gaussians._scaling[indices], gaussians._rotation[indices],
            gaussians._opacity[indices], gaussians.get_features[indices],
            xyz.new_full((len(xyz), 1), self.reference_time),
        )[0]

    @torch.no_grad()
    def refresh(self, gaussians, iteration):
        count = len(gaussians.get_xyz)
        if len(self.prior.anchors) != count or iteration % 200 == 1:
            references = [
                self.reference_positions(gaussians, slice(start, start + 32768))
                for start in range(0, count, 32768)
            ]
            self.prior.associate(torch.cat(references))
            if self.dyn_fraction > 0:
                weights = self.prior.base * self.prior.agreement
                weight_sum = weights.sum(dim=-1)
                supported = weight_sum > 1e-6
                gauss_motion = (weights * self.track_max_disp[self.prior.indices]).sum(dim=-1) / weight_sum.clamp_min(1e-8)
                is_dyn = supported & (gauss_motion >= self.dyn_motion_ratio * self.scene_scale)
                self.dyn_pool = torch.nonzero(is_dyn, as_tuple=False).flatten()
                self.bg_pool = torch.nonzero(~is_dyn, as_tuple=False).flatten()

    def sample(self, gaussians):
        xyz = gaussians.get_xyz
        sample_n = min(4096, len(xyz))
        if self.dyn_fraction > 0 and self.dyn_pool is not None and len(self.dyn_pool) > 0:
            target_dyn = int(round(sample_n * self.dyn_fraction))
            n_dyn = min(target_dyn, len(self.dyn_pool))
            n_bg = min(sample_n - n_dyn, len(self.bg_pool)) if self.bg_pool is not None else 0
            parts = []
            if n_dyn > 0:
                sel_dyn = torch.randint(0, len(self.dyn_pool), (n_dyn,), device=xyz.device, generator=self.generator)
                parts.append(self.dyn_pool[sel_dyn])
            if n_bg > 0:
                sel_bg = torch.randint(0, len(self.bg_pool), (n_bg,), device=xyz.device, generator=self.generator)
                parts.append(self.bg_pool[sel_bg])
            indices = torch.cat(parts, dim=0)
            return indices, self.reference_positions(gaussians, indices), n_dyn
        indices = torch.randperm(len(xyz), device=xyz.device, generator=self.generator)[:sample_n]
        return indices, self.reference_positions(gaussians, indices)

    def current_dyn_weight(self, progress=None):
        base = self.dyn_weight if self.dyn_weight > 0 else self.track_weight
        if self.dyn_weight_end >= 0.0 and progress is not None:
            p = float(np.clip(progress, 0.0, 1.0))
            return self.dyn_weight_end + 0.5 * (base - self.dyn_weight_end) * (1.0 + float(np.cos(np.pi * p)))
        return base

    def loss(self, means3d, time, sample, progress=None):
        if len(sample) == 3:
            indices, reference, n_dyn = sample
        else:
            indices, reference = sample
            n_dyn = 0
        target, confidence = self.prior.targets(time, indices)
        radius = self.prior.radius
        predicted = (means3d[indices] - reference) / radius
        target_norm = target / radius
        if self.dyn_fraction > 0 and n_dyn > 0:
            dyn_w = self.current_dyn_weight(progress)
            bg_w = self.bg_weight if self.bg_weight > 0 else (0.5 * self.track_weight)
            if dyn_w > 0.0:
                track = dyn_w * confidence_huber(
                    predicted[:n_dyn], target_norm[:n_dyn], confidence[:n_dyn], delta=self.dyn_delta
                )
            else:
                track = predicted.new_zeros(())
            if n_dyn < len(indices):
                track = track + bg_w * confidence_huber(
                    predicted[n_dyn:], target_norm[n_dyn:], confidence[n_dyn:], delta=0.125
                )
        else:
            track = self.track_weight * confidence_huber(predicted, target_norm, confidence, delta=0.125)
        static = predicted.new_zeros(())
        if self.static_tracks is not None:
            ids = self.prior.indices[indices]
            base = self.prior.base[indices]
            support = base * self.prior.agreement[indices] * self.static_tracks[ids]
            static_confidence = support.sum(-1, keepdim=True) / base.sum(-1, keepdim=True).clamp_min(1e-8)
            static_confidence = static_confidence * base.max(-1, keepdim=True).values * confidence
            static = self.static_weight * confidence_huber(
                predicted, torch.zeros_like(predicted), static_confidence, delta=0.125
            )
        return track, static
