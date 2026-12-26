"""Train-only multi-view 2D-ray triangulation refiner for Panoptic TAPIP3D tracks.

Eliminates monocular ray-depth drift caused by static reference-frame depth broadcast
by triangulating 2D viewing rays across all calibrated training cameras that observe
the same reference-frame surface patch, gating frame confidence by multi-view ray
convergence, and preserving full uniform static background tracks.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.panoptic_geometry import (
    PANOPTIC_CAMERA_MODEL,
    panoptic_split_camera_names,
    validate_panoptic_motion_prior,
)


DEFAULT_DATA_ROOT = ROOT / "data" / "panoptic"


def _batched_triangulate_cluster(
    pts_sub,
    vis_sub,
    conf_sub,
    cam_centers_sub,
    d_ref_sub,
    ref_idx,
    p_ref,
    scale_ratio=1.0,
    huber_delta=0.025,
    inlier_max_error=0.04,
    sigma_match=0.015,
    sigma_err=0.025,
    min_inlier_cams=2,
    min_parallax_ratio=0.02,
    max_step_jump=0.20,
    max_interp_glitch=0.10,
    smooth_temporal=True,
):
    """Vectorized multi-ray Huber-IRLS triangulation over all T frames for one 3D anchor.

    Args:
        pts_sub: (T, K, 3) float64 world positions from K distinct training cameras.
        vis_sub: (T, K) bool visibility.
        conf_sub: (T, K) float64 per-camera confidence.
        cam_centers_sub: (K, 3) float64 camera centers in scaled world units.
        d_ref_sub: (K,) float64 anchor distances at reference_index.
        ref_idx: int reference frame index.
        p_ref: (3,) float64 anchor 3D position at reference_index.

    Returns:
        out_pts: (T, 3) float32
        out_vis: (T,) bool
        out_conf: (T,) float32
        ray_err_med: (T,) float32 (NaN where invalid)
    """
    t_len, k_cams = pts_sub.shape[:2]
    huber_delta = float(huber_delta) * scale_ratio
    inlier_max_error = float(inlier_max_error) * scale_ratio
    sigma_match = float(sigma_match) * scale_ratio
    sigma_err = float(sigma_err) * scale_ratio
    min_depth = 0.2 * scale_ratio
    max_disp_bound = 3.0 * scale_ratio

    out_pts = np.broadcast_to(p_ref[None, :], (t_len, 3)).astype(np.float64).copy()
    out_vis = np.zeros(t_len, dtype=bool)
    out_conf = np.zeros(t_len, dtype=np.float64)
    ray_err_med = np.full(t_len, np.nan, dtype=np.float64)

    # Exact reference frame anchor
    ref_valid_c = vis_sub[ref_idx] & (conf_sub[ref_idx] > 0.15)
    out_pts[ref_idx] = p_ref
    out_vis[ref_idx] = True
    out_conf[ref_idx] = float(np.mean(conf_sub[ref_idx, ref_valid_c])) if ref_valid_c.any() else 0.8
    ray_err_med[ref_idx] = 0.0

    if k_cams < min_inlier_cams:
        return (
            out_pts.astype(np.float32),
            out_vis,
            out_conf.astype(np.float32),
            ray_err_med.astype(np.float32),
        )

    # Ray directions: strictly invariant to monocular depth drift along each camera ray
    O = cam_centers_sub[None, :, :]  # (1, K, 3)
    vec = pts_sub - O  # (T, K, 3)
    norms = np.linalg.norm(vec, axis=-1)  # (T, K)
    obs_ok = vis_sub & (conf_sub > 0.15) & (norms > min_depth) & np.isfinite(norms)
    dirs = vec / np.maximum(norms[..., None], 1e-8)  # (T, K, 3)

    w_spatial = np.exp(-0.5 * (d_ref_sub / max(sigma_match, 1e-6)) ** 2)  # (K,)
    w0 = np.where(obs_ok, conf_sub * w_spatial[None, :], 0.0)  # (T, K)

    # Select candidate frames with at least min_inlier_cams active observations (excluding ref_idx)
    cand_mask = (obs_ok.sum(axis=1) >= min_inlier_cams)
    cand_mask[ref_idx] = False
    cand_t = np.nonzero(cand_mask)[0]
    if len(cand_t) == 0:
        return (
            out_pts.astype(np.float32),
            out_vis,
            out_conf.astype(np.float32),
            ray_err_med.astype(np.float32),
        )

    dirs_c = dirs[cand_t]  # (Tc, K, 3)
    ok_c = obs_ok[cand_t]  # (Tc, K)
    w0_c = w0[cand_t]  # (Tc, K)
    conf_c = conf_sub[cand_t]  # (Tc, K)
    tc = len(cand_t)

    # Projection matrices P_k = I - r_k r_k^T
    I3 = np.eye(3, dtype=np.float64)[None, None, :, :]
    P = I3 - dirs_c[:, :, :, None] * dirs_c[:, :, None, :]  # (Tc, K, 3, 3)
    Po = np.einsum("tkij,kj->tki", P, cam_centers_sub)  # (Tc, K, 3)
    ridge = 1e-9 * np.eye(3, dtype=np.float64)[None, :, :]

    w = w0_c.copy()
    X = np.zeros((tc, 3), dtype=np.float64)
    for _ in range(4):
        A = np.einsum("tk,tkij->tij", w, P) + ridge
        b = np.einsum("tk,tki->ti", w, Po)
        X = np.linalg.solve(A, b)
        diff = X[:, None, :] - O  # (Tc, K, 3)
        proj = np.sum(diff * dirs_c, axis=-1, keepdims=True) * dirs_c
        perp = np.linalg.norm(diff - proj, axis=-1)  # (Tc, K)
        huber = np.where(perp <= huber_delta, 1.0, huber_delta / np.maximum(perp, 1e-8))
        w = w0_c * huber

    # Final trimmed refit strictly on inlier rays (perp <= inlier_max_error)
    inliers = ok_c & (perp <= inlier_max_error)
    k_in = inliers.sum(axis=1)  # (Tc,)
    good = k_in >= min_inlier_cams
    if good.any():
        w_in = np.where(inliers, w0_c, 0.0)
        A_in = np.einsum("tk,tkij->tij", w_in, P) + ridge
        b_in = np.einsum("tk,tki->ti", w_in, Po)
        w_sum = w_in.sum(axis=1)
        eigs = np.linalg.eigvalsh(A_in)  # ascending (Tc, 3)
        good &= (w_sum > 1e-8) & (eigs[:, 0] >= min_parallax_ratio * w_sum)

        X_in = np.linalg.solve(A_in, b_in)
        diff_in = X_in[:, None, :] - O
        depth_along = np.sum(diff_in * dirs_c, axis=-1)  # (Tc, K)
        # Must be in front of every inlier camera and within physical scene radius
        in_front = np.all(np.where(inliers, depth_along > min_depth, True), axis=1)
        within_bound = np.linalg.norm(X_in - p_ref[None, :], axis=-1) <= max_disp_bound
        good &= in_front & within_bound & np.isfinite(X_in).all(axis=1)

        proj_in = depth_along[..., None] * dirs_c
        perp_in = np.linalg.norm(diff_in - proj_in, axis=-1)

        for local_i in np.nonzero(good)[0]:
            t_frame = int(cand_t[local_i])
            inl = inliers[local_i]
            e_m = float(np.median(perp_in[local_i, inl]))
            if e_m > inlier_max_error:
                continue
            c_flow = float(np.mean(conf_c[local_i, inl]))
            support_factor = min(1.0, float(k_in[local_i]) / 3.0)
            conv_factor = float(np.exp(-0.5 * (e_m / max(sigma_err, 1e-6)) ** 2))
            out_pts[t_frame] = X_in[local_i]
            out_vis[t_frame] = True
            out_conf[t_frame] = c_flow * support_factor * conv_factor
            ray_err_med[t_frame] = e_m

    # Temporal single-frame glitch rejection
    jump_lim = float(max_step_jump) * scale_ratio
    glitch_lim = float(max_interp_glitch) * scale_ratio
    for t in range(1, t_len - 1):
        if t == ref_idx or not out_vis[t]:
            continue
        if out_vis[t - 1] and out_vis[t + 1]:
            mid = 0.5 * (out_pts[t - 1] + out_pts[t + 1])
            if np.linalg.norm(out_pts[t] - mid) > glitch_lim:
                out_vis[t] = False
                out_conf[t] = 0.0
                out_pts[t] = p_ref
                ray_err_med[t] = np.nan
    # Reject isolated large jumps from adjacent valid frames
    valid_ts = np.nonzero(out_vis)[0]
    if len(valid_ts) >= 2:
        for idx_pos, t in enumerate(valid_ts):
            if t == ref_idx:
                continue
            dists = []
            if idx_pos > 0 and (t - valid_ts[idx_pos - 1]) <= 2:
                dists.append(float(np.linalg.norm(out_pts[t] - out_pts[valid_ts[idx_pos - 1]])))
            if idx_pos + 1 < len(valid_ts) and (valid_ts[idx_pos + 1] - t) <= 2:
                dists.append(float(np.linalg.norm(out_pts[t] - out_pts[valid_ts[idx_pos + 1]])))
            if dists and min(dists) > jump_lim:
                out_vis[t] = False
                out_conf[t] = 0.0
                out_pts[t] = p_ref
                ray_err_med[t] = np.nan

    # Gentle 3-tap temporal smoothing [0.2, 0.6, 0.2] on consecutive valid triplets
    if smooth_temporal:
        smoothed = out_pts.copy()
        for t in range(1, t_len - 1):
            if t == ref_idx:
                continue
            if out_vis[t - 1] and out_vis[t] and out_vis[t + 1]:
                smoothed[t] = 0.2 * out_pts[t - 1] + 0.6 * out_pts[t] + 0.2 * out_pts[t + 1]
        out_pts = smoothed

    return (
        out_pts.astype(np.float32),
        out_vis,
        out_conf.astype(np.float32),
        ray_err_med.astype(np.float32),
    )


def triangulate_tracks_multiview(
    pts_world,
    visible,
    confidence,
    source_camera,
    source_camera_names,
    cam_centers,
    reference_index,
    world_scale=0.01,
    dyn_threshold=0.03,
    voxel_size=0.02,
    match_radius=0.025,
    huber_delta=0.025,
    inlier_max_error=0.04,
    sigma_match=0.015,
    sigma_err=0.025,
    min_inlier_cams=2,
    min_valid_frames=10,
    min_refined_disp=0.02,
    smooth_temporal=True,
):
    """Cluster dynamic foreground tracks at reference_index and triangulate across train views."""
    scale_ratio = float(world_scale) / 0.01
    pts64 = np.asarray(pts_world, dtype=np.float64)
    vis_b = np.asarray(visible, dtype=bool)
    conf64 = np.asarray(confidence, dtype=np.float64)
    cams = np.asarray(source_camera, dtype=np.int64)
    cam_names = np.asarray(source_camera_names).astype(str)
    ref_idx = int(reference_index)

    disp = np.linalg.norm(pts64 - pts64[ref_idx:ref_idx + 1], axis=-1)
    max_disp = np.where(vis_b & (conf64 > 0), disp, 0.0).max(axis=0)
    dyn_idx = np.nonzero(max_disp >= float(dyn_threshold) * scale_ratio)[0]

    if len(dyn_idx) == 0:
        empty_t = pts64.shape[0]
        return (
            np.empty((empty_t, 0, 3), dtype=np.float32),
            np.empty((empty_t, 0), dtype=bool),
            np.empty((empty_t, 0), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=cam_names.dtype),
            dict(clusters_total=0, clusters_kept=0),
        )

    ref_dyn = pts64[ref_idx, dyn_idx]
    cam_dyn = cams[dyn_idx]
    mean_conf_dyn = conf64[:, dyn_idx].mean(axis=0)

    # Deterministic voxel clustering at reference_index: pick highest-confidence representative per voxel
    vox = float(voxel_size) * scale_ratio
    voxel_keys = np.floor(ref_dyn / max(vox, 1e-6)).astype(np.int64)
    order = np.argsort(-mean_conf_dyn, kind="mergesort")
    sorted_keys = voxel_keys[order]
    _, first_pos = np.unique(sorted_keys, axis=0, return_index=True)
    rep_local = np.sort(order[first_pos])

    tree = cKDTree(ref_dyn)
    r_match = float(match_radius) * scale_ratio
    neighbors_list = tree.query_ball_point(ref_dyn[rep_local], r=r_match)

    t_len = pts64.shape[0]
    out_pts_list = []
    out_vis_list = []
    out_conf_list = []
    out_cam_list = []
    out_name_list = []
    all_ray_errs = []
    cam_counts = []

    for c_i, local_anchor in enumerate(rep_local):
        p_ref = ref_dyn[local_anchor]
        nbrs = neighbors_list[c_i]
        by_cam = {}
        for j in nbrs:
            c_id = int(cam_dyn[j])
            if c_id not in cam_centers:
                continue
            dist = float(np.linalg.norm(ref_dyn[j] - p_ref))
            if c_id not in by_cam or dist < by_cam[c_id][0]:
                by_cam[c_id] = (dist, int(dyn_idx[j]))
        cam_counts.append(len(by_cam))
        if len(by_cam) < min_inlier_cams:
            continue

        sel_cams = sorted(by_cam.keys())
        d_ref_sub = np.asarray([by_cam[c][0] for c in sel_cams], dtype=np.float64)
        g_ids = np.asarray([by_cam[c][1] for c in sel_cams], dtype=np.int64)
        centers_sub = np.asarray([cam_centers[c] for c in sel_cams], dtype=np.float64)

        tr_pts, tr_vis, tr_conf, tr_err = _batched_triangulate_cluster(
            pts_sub=pts64[:, g_ids, :],
            vis_sub=vis_b[:, g_ids],
            conf_sub=conf64[:, g_ids],
            cam_centers_sub=centers_sub,
            d_ref_sub=d_ref_sub,
            ref_idx=ref_idx,
            p_ref=p_ref,
            scale_ratio=scale_ratio,
            huber_delta=huber_delta,
            inlier_max_error=inlier_max_error,
            sigma_match=sigma_match,
            sigma_err=sigma_err,
            min_inlier_cams=min_inlier_cams,
            smooth_temporal=smooth_temporal,
        )

        valid_count = int(tr_vis.sum())
        if valid_count < int(min_valid_frames):
            continue
        refined_disp = np.linalg.norm(tr_pts - tr_pts[ref_idx:ref_idx + 1], axis=-1)
        max_ref_disp = float(np.where(tr_vis & (tr_conf > 0), refined_disp, 0.0).max())
        if max_ref_disp < float(min_refined_disp) * scale_ratio:
            continue

        anchor_g = int(dyn_idx[local_anchor])
        out_pts_list.append(tr_pts)
        out_vis_list.append(tr_vis)
        out_conf_list.append(tr_conf)
        out_cam_list.append(int(cams[anchor_g]))
        out_name_list.append(str(cam_names[anchor_g]))
        finite_err = tr_err[np.isfinite(tr_err) & (np.arange(t_len) != ref_idx)]
        if len(finite_err) > 0:
            all_ray_errs.append(finite_err)

    if not out_pts_list:
        return (
            np.empty((t_len, 0, 3), dtype=np.float32),
            np.empty((t_len, 0), dtype=bool),
            np.empty((t_len, 0), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=cam_names.dtype),
            dict(clusters_total=int(len(rep_local)), clusters_kept=0),
        )

    out_pts = np.stack(out_pts_list, axis=1)  # (T, N_dyn, 3)
    out_vis = np.stack(out_vis_list, axis=1)  # (T, N_dyn)
    out_conf = np.stack(out_conf_list, axis=1)  # (T, N_dyn)
    out_cams = np.asarray(out_cam_list, dtype=np.int64)
    out_names = np.asarray(out_name_list)
    cat_errs = np.concatenate(all_ray_errs) if all_ray_errs else np.asarray([0.0])

    stats = dict(
        dyn_input_tracks=int(len(dyn_idx)),
        clusters_total=int(len(rep_local)),
        clusters_kept=int(out_pts.shape[1]),
        median_matched_cams=float(np.median(cam_counts)) if cam_counts else 0.0,
        triangulated_valid_fraction=float(out_vis.mean()),
        triangulated_conf_mean=float(out_conf.mean()),
        triangulated_conf_nonzero_mean=float(out_conf[out_conf > 0].mean()) if (out_conf > 0).any() else 0.0,
        inlier_ray_err_median_m=float(np.median(cat_errs)),
        inlier_ray_err_p90_m=float(np.quantile(cat_errs, 0.90)),
    )
    return out_pts, out_vis, out_conf, out_cams, out_names, stats


def load_train_camera_centers(dataset, reference_index=74, world_scale=0.01):
    """Load calibrated camera centers strictly from train_meta.json."""
    dataset = Path(dataset)
    train_cams, test_cams = panoptic_split_camera_names(dataset)
    train_ids = {int(c.rsplit("_", 1)[1]) for c in train_cams}
    test_ids = {int(c.rsplit("_", 1)[1]) for c in test_cams}
    meta = json.loads((dataset / "train_meta.json").read_text(encoding="utf-8"))
    centers = {}
    for cid, w2c_raw in zip(meta["cam_id"][reference_index], meta["w2c"][reference_index]):
        cid = int(cid)
        if cid in test_ids:
            raise ValueError("train_meta.json contains held-out test camera {}".format(cid))
        if cid not in train_ids:
            continue
        w2c = np.asarray(w2c_raw, dtype=np.float64).copy()
        w2c[:3, 3] *= float(world_scale)
        centers[cid] = np.linalg.inv(w2c)[:3, 3]
    if set(centers.keys()) != train_ids:
        raise ValueError("train camera center set does not match camera_split.json")
    return centers


def refine_and_merge(
    dataset,
    fg_tracks_path,
    output_path,
    bg_tracks_path=None,
    dyn_threshold=0.03,
    bg_static_threshold=0.04,
    voxel_size=0.02,
    match_radius=0.025,
    huber_delta=0.025,
    inlier_max_error=0.04,
    sigma_match=0.015,
    sigma_err=0.025,
    min_inlier_cams=2,
    smooth_temporal=True,
):
    t0 = time.time()
    dataset = Path(dataset).resolve()
    fg_tracks_path = Path(fg_tracks_path).resolve()
    output_path = Path(output_path).resolve()
    train_cams, test_cams = panoptic_split_camera_names(dataset)

    with np.load(fg_tracks_path, allow_pickle=False) as fg_data:
        model_times = np.asarray(fg_data["model_times"], dtype=np.float32)
        world_scale = float(np.asarray(fg_data["world_scale"]).item()) if "world_scale" in fg_data else 0.01
        ref_idx = int(np.asarray(fg_data["reference_index"]).item())
        frame_ids = np.asarray(fg_data["frame_ids"])
        frame_camera_names = np.asarray(fg_data["frame_camera_names"])
        fg_pts = np.asarray(fg_data["points_world"], dtype=np.float32)
        fg_vis = np.asarray(fg_data["visible"], dtype=bool)
        fg_conf = np.asarray(fg_data["geometric_confidence"], dtype=np.float32)
        fg_cams = np.asarray(fg_data["source_camera"], dtype=np.int64)
        fg_names = np.asarray(fg_data["source_camera_names"]).astype(str)

    validate_panoptic_motion_prior(
        fg_tracks_path, train_cams, test_cams, model_times, expected_world_scale=world_scale
    )

    cam_centers = load_train_camera_centers(dataset, reference_index=ref_idx, world_scale=world_scale)
    dyn_pts, dyn_vis, dyn_conf, dyn_cams, dyn_names, tri_stats = triangulate_tracks_multiview(
        pts_world=fg_pts,
        visible=fg_vis,
        confidence=fg_conf,
        source_camera=fg_cams,
        source_camera_names=fg_names,
        cam_centers=cam_centers,
        reference_index=ref_idx,
        world_scale=world_scale,
        dyn_threshold=dyn_threshold,
        voxel_size=voxel_size,
        match_radius=match_radius,
        huber_delta=huber_delta,
        inlier_max_error=inlier_max_error,
        sigma_match=sigma_match,
        sigma_err=sigma_err,
        min_inlier_cams=min_inlier_cams,
        smooth_temporal=smooth_temporal,
    )

    bg_src = Path(bg_tracks_path).resolve() if bg_tracks_path is not None else fg_tracks_path
    if bg_tracks_path is not None:
        validate_panoptic_motion_prior(
            bg_src, train_cams, test_cams, model_times, expected_world_scale=world_scale
        )
    with np.load(bg_src, allow_pickle=False) as bg_data:
        bg_pts = np.asarray(bg_data["points_world"], dtype=np.float32)
        bg_vis = np.asarray(bg_data["visible"], dtype=bool)
        bg_conf = np.asarray(bg_data["geometric_confidence"], dtype=np.float32)
        bg_cams = np.asarray(bg_data["source_camera"], dtype=np.int64)
        bg_names = np.asarray(bg_data["source_camera_names"]).astype(str)

    scale_ratio = world_scale / 0.01
    bg_disp = np.linalg.norm(bg_pts - bg_pts[ref_idx:ref_idx + 1], axis=-1)
    bg_max_disp = np.where(bg_vis & (bg_conf > 0), bg_disp, 0.0).max(axis=0)
    keep_bg = bg_max_disp < float(bg_static_threshold) * scale_ratio

    pts_merged = np.concatenate([bg_pts[:, keep_bg, :], dyn_pts], axis=1).astype(np.float32)
    vis_merged = np.concatenate([bg_vis[:, keep_bg], dyn_vis], axis=1).astype(bool)
    conf_merged = np.concatenate([bg_conf[:, keep_bg], dyn_conf], axis=1).astype(np.float32)
    cams_merged = np.concatenate([bg_cams[keep_bg], dyn_cams], axis=0).astype(np.int64)
    names_merged = np.concatenate([bg_names[keep_bg], dyn_names], axis=0)

    if not np.isfinite(pts_merged).all() or not np.isfinite(conf_merged).all():
        raise ValueError("Refined merged tracks contain non-finite values")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        points_world=pts_merged,
        visible=vis_merged,
        quality_weight=vis_merged.astype(np.float32),
        geometric_confidence=conf_merged,
        model_times=model_times,
        reference_index=np.int32(ref_idx),
        source_camera=cams_merged,
        source_camera_names=names_merged,
        frame_ids=frame_ids,
        frame_camera_names=frame_camera_names,
        query_frames=np.full(pts_merged.shape[1], ref_idx, dtype=np.int32),
        reference_component=np.full(pts_merged.shape[1], -1, dtype=np.int64),
        camera_model=np.asarray(PANOPTIC_CAMERA_MODEL),
        world_scale=np.float32(world_scale),
        confidence_version=np.int32(2),
    )

    validate_panoptic_motion_prior(
        output_path, train_cams, test_cams, model_times, expected_world_scale=world_scale
    )

    report = dict(
        scene=dataset.name,
        fg_tracks=str(fg_tracks_path),
        bg_tracks=str(bg_src),
        output=str(output_path),
        elapsed_seconds=round(time.time() - t0, 2),
        world_scale=world_scale,
        reference_index=ref_idx,
        bg_static_tracks_kept=int(keep_bg.sum()),
        dyn_triangulated_tracks=int(dyn_pts.shape[1]),
        total_tracks=int(pts_merged.shape[1]),
        triangulation=tri_stats,
        RGB_policy="train_meta.json cameras only; test_meta.json and test RGB are never opened",
    )
    with open(output_path.with_suffix(".json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--fg-tracks", type=Path, required=True)
    parser.add_argument("--bg-tracks", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dyn-threshold", type=float, default=0.03)
    parser.add_argument("--bg-static-threshold", type=float, default=0.04)
    parser.add_argument("--voxel-size", type=float, default=0.02)
    parser.add_argument("--match-radius", type=float, default=0.025)
    parser.add_argument("--huber-delta", type=float, default=0.025)
    parser.add_argument("--inlier-max-error", type=float, default=0.04)
    parser.add_argument("--sigma-match", type=float, default=0.015)
    parser.add_argument("--sigma-err", type=float, default=0.025)
    parser.add_argument("--min-inlier-cams", type=int, default=2)
    parser.add_argument("--no-smooth", action="store_true")
    args = parser.parse_args()

    dataset = args.dataset if args.dataset is not None else (args.data_root / args.scene)
    refine_and_merge(
        dataset=dataset,
        fg_tracks_path=args.fg_tracks,
        output_path=args.output,
        bg_tracks_path=args.bg_tracks,
        dyn_threshold=args.dyn_threshold,
        bg_static_threshold=args.bg_static_threshold,
        voxel_size=args.voxel_size,
        match_radius=args.match_radius,
        huber_delta=args.huber_delta,
        inlier_max_error=args.inlier_max_error,
        sigma_match=args.sigma_match,
        sigma_err=args.sigma_err,
        min_inlier_cams=args.min_inlier_cams,
        smooth_temporal=not args.no_smooth,
    )


if __name__ == "__main__":
    main()
