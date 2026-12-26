"""Unified robust HexPlane AABB fitting from training views and confident tracks (TG-4DGS Paradigm B)."""
from pathlib import Path

import numpy as np
import torch


TRACK_CONFIDENCE = 0.05
VISIBILITY_COVERAGE = 0.99


def _weighted_quantile_sorted(values, weights, quantile):
    cumulative = weights.cumsum(0)
    total = cumulative[-1]
    if not bool(total > 0):
        raise ValueError("No opacity support in a training view")
    index = torch.searchsorted(cumulative, quantile * total)
    return values[index.clamp_max(len(values) - 1)]


def _collect_coverage_weights(xyz, opacity, train_cameras, auxiliary, visible_in_camera, dataset_type, max_views):
    coverage_weights = {}
    visible = torch.zeros(len(xyz), device=xyz.device, dtype=torch.bool)

    if dataset_type == "dynerf":
        source = train_cameras.dataset
        for index, (path, time) in enumerate(zip(source.image_paths, source.image_times)):
            if abs(time - auxiliary.reference_time) > 1e-6:
                continue
            name = Path(path).parents[1].name
            if name in coverage_weights:
                raise ValueError(f"Duplicate reference frame for training camera {name}")
            mask = visible_in_camera(train_cameras[index])
            coverage_weights[name] = opacity * mask
            visible |= mask
        if set(coverage_weights) != set(auxiliary.training_cameras) or not bool(visible.any()):
            raise ValueError("Grid bounds require visible reference geometry in the validated training split")
    elif dataset_type == "PanopticSports":
        for view in train_cameras:
            if abs(float(view["time"]) - auxiliary.reference_time) > 1e-6:
                continue
            name = str(view["image_name"]).rsplit("_", 1)[0]
            if name in coverage_weights:
                raise ValueError("Duplicate reference frame for training camera " + name)
            mask = visible_in_camera(view)
            coverage_weights[name] = opacity * mask
            visible |= mask
        if set(coverage_weights) != set(auxiliary.training_cameras) or not bool(visible.any()):
            raise ValueError("Grid bounds require visible reference geometry in all training cameras")
    elif dataset_type == "nerfies":
        total_views = len(train_cameras)
        if total_views == 0:
            raise ValueError("HyperNeRF grid bounds require training views")
        if total_views <= max_views:
            sample_indices = list(range(total_views))
        else:
            sample_indices = sorted(set(np.linspace(0, total_views - 1, max_views, dtype=int).tolist()))
        for idx in sample_indices:
            view = train_cameras[idx]
            name = str(getattr(view, "image_name", idx))
            mask = visible_in_camera(view)
            if bool((opacity * mask).sum() > 0):
                coverage_weights[name] = opacity * mask
                visible |= mask
        if not coverage_weights or not bool(visible.any()):
            raise ValueError("Grid bounds require visible coarse geometry in training views")
    else:
        raise ValueError("Unsupported dataset_type for fit_robust_grid_bounds: " + str(dataset_type))

    return coverage_weights, visible


@torch.no_grad()
def fit_robust_grid_bounds(gaussians, train_cameras, auxiliary, visible_in_camera, dataset_type, max_views=64, max_expansion=0.0, clamp_to_init=False):
    """Fit a robust HexPlane box from visible coarse Gaussians and confident training tracks."""
    xyz = gaussians.get_xyz.detach()
    opacity = gaussians.get_opacity.detach().reshape(-1)
    if not bool(torch.isfinite(xyz).all() & torch.isfinite(opacity).all()):
        raise ValueError("Non-finite coarse Gaussians cannot define grid bounds")

    coverage_weights, visible = _collect_coverage_weights(
        xyz, opacity, train_cameras, auxiliary, visible_in_camera, dataset_type, max_views
    )

    prior = auxiliary.prior
    tracks = prior.points[prior.quality >= TRACK_CONFIDENCE]
    if not len(tracks):
        raise ValueError("No confident training track observations to fit the deformation grid")

    old_high, old_low = gaussians._deformation.get_aabb
    old_low, old_high = old_low.clone(), old_high.clone()
    old_inside = ((xyz >= old_low) & (xyz <= old_high)).all(dim=-1)

    q = xyz.new_tensor([0.005, 0.995])
    if clamp_to_init and bool((visible & old_inside).any()):
        gaussian_limits = torch.quantile(xyz[visible & old_inside], q, dim=0)
    else:
        gaussian_limits = torch.quantile(xyz[visible], q, dim=0)
    track_limits = torch.stack([torch.quantile(axis, q) for axis in tracks.unbind(1)], dim=1)
    low = torch.minimum(gaussian_limits[0], track_limits[0])
    high = torch.maximum(gaussian_limits[1], track_limits[1])
    center = (low + high) * 0.5
    half_extent = 0.55 * (high - low).clamp_min(0.1 * auxiliary.scene_scale)

    distance = ((xyz - center).abs() / half_extent).amax(dim=-1)
    ordered, order = distance.sort()
    factors = [
        _weighted_quantile_sorted(ordered, weight[order], VISIBILITY_COVERAGE)
        for weight in coverage_weights.values()
    ]
    expansion = torch.stack(factors).max().clamp_min(1.0)
    if bool(expansion > 1):
        expansion *= 1.001
    raw_expansion = float(expansion)
    bounded = bool(clamp_to_init or (max_expansion and float(max_expansion) > 0.0))
    if max_expansion and float(max_expansion) > 0.0:
        expansion = expansion.clamp_max(float(max_expansion))
    new_low = center - half_extent * expansion
    new_high = center + half_extent * expansion
    if clamp_to_init:
        clamped_low = torch.maximum(new_low, old_low)
        clamped_high = torch.minimum(new_high, old_high)
        valid_axis = clamped_high > clamped_low
        new_low = torch.where(valid_axis, clamped_low, old_low)
        new_high = torch.where(valid_axis, clamped_high, old_high)

    new_inside = ((xyz >= new_low) & (xyz <= new_high)).all(dim=-1)
    coverage = {
        name: {
            "rasterized_gaussians": int((weight > 0).sum().item()),
            "before": float(weight[old_inside].sum() / weight.sum()),
            "after": float(weight[new_inside].sum() / weight.sum()),
        }
        for name, weight in coverage_weights.items()
    }
    worst_after = min(view["after"] for view in coverage.values())
    if not bounded and worst_after < VISIBILITY_COVERAGE - 1e-5:
        raise RuntimeError("Fitted grid did not meet its per-view coverage target")

    current_high, current_low = gaussians._deformation.get_aabb
    current_high.copy_(new_high)
    current_low.copy_(new_low)
    old_span = old_high - old_low
    new_span = new_high - new_low

    summary = {
        "dataset_type": dataset_type,
        "reference_time": auxiliary.reference_time,
        "sampled_training_views": len(coverage_weights),
        "coarse_gaussians": len(xyz),
        "rasterized_coarse_gaussians": int(visible.sum().item()),
        "confident_track_observations": len(tracks),
        "track_confidence_threshold": TRACK_CONFIDENCE,
        "opacity_coverage_target": VISIBILITY_COVERAGE,
        "coverage_expansion": float(expansion),
        "raw_coverage_expansion": raw_expansion,
        "max_expansion_cap": float(max_expansion or 0.0),
        "clamp_to_init": bool(clamp_to_init),
        "before": {"min": old_low.tolist(), "max": old_high.tolist(), "span": old_span.tolist()},
        "after": {"min": new_low.tolist(), "max": new_high.tolist(), "span": new_span.tolist()},
        "relative_span_xyz": (new_span / old_span).tolist(),
        "worst_view_coverage_before": min(v["before"] for v in coverage.values()),
        "worst_view_coverage_after": worst_after,
    }
    if dataset_type == "dynerf":
        summary["heldout_camera"] = auxiliary.heldout_camera
        summary["training_camera_opacity_coverage"] = coverage
    elif dataset_type == "PanopticSports":
        summary["heldout_cameras"] = auxiliary.heldout_cameras
        summary["training_camera_opacity_coverage"] = coverage
    return summary
