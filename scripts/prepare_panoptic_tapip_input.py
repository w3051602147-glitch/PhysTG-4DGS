"""Prepare one train-camera RGB-D sequence for TAPIP3D (scene-agnostic Panoptic)."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from plyfile import PlyData
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.panoptic_geometry import (
    PANOPTIC_CAMERA_MODEL,
    load_panoptic_calibrations,
    rectified_camera,
    rectify_panoptic_image,
    zbuffer_world_points,
    panoptic_initialization_paths,
)


def read_colmap_dense_depth(path):
    content = Path(path).read_bytes().split(b"&", 3)
    if len(content) != 4:
        raise ValueError("invalid COLMAP dense depth header: {}".format(path))
    width, height, channels = map(int, content[:3])
    values = np.frombuffer(content[3], dtype=np.float32)
    if values.size != width * height * channels:
        raise ValueError("COLMAP dense depth payload size differs from its header")
    depth = values.reshape(height, width, channels)
    return depth[..., 0] if channels == 1 else depth


def load_colmap_reference_depth(dataset, filename, camera_id, source_k, metadata_w2c,
                                target_k, height, width, world_scale=1.0):
    loader_path = ROOT / "scene/colmap_loader.py"
    spec = importlib.util.spec_from_file_location("panoptic_dense_colmap_loader", loader_path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    _, colmap_root, initialization = panoptic_initialization_paths(dataset)
    dense_root = colmap_root / "dense"
    depth_path = dense_root / "stereo/depth_maps" / (Path(filename).name + ".geometric.bin")
    if not depth_path.is_file():
        return None
    images = loader.read_extrinsics_binary(str(dense_root / "sparse/images.bin"))
    cameras = loader.read_intrinsics_binary(str(dense_root / "sparse/cameras.bin"))
    matches = [image for image in images.values() if Path(image.name).name == Path(filename).name]
    if len(matches) != 1:
        raise ValueError("COLMAP dense model is missing reference image {}".format(filename))
    image = matches[0]
    camera = cameras[image.camera_id]
    colmap_w2c = np.eye(4, dtype=np.float64)
    colmap_w2c[:3, :3] = loader.qvec2rotmat(image.qvec)
    colmap_w2c[:3, 3] = image.tvec
    if not np.allclose(colmap_w2c, metadata_w2c, rtol=0, atol=1e-4):
        raise ValueError("COLMAP dense depth pose and training metadata pose disagree")

    if camera.model == "PINHOLE":
        fx, fy, cx, cy = camera.params
    elif camera.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
        focal, cx, cy = camera.params[:3]
        fx = fy = focal
    else:
        raise ValueError("unsupported COLMAP dense camera model {}".format(camera.model))
    original_k = np.asarray([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    source_scale = np.diag([width / camera.width, height / camera.height, 1.0])
    if initialization is None and not np.allclose(source_scale @ original_k, source_k, rtol=0, atol=0.25):
        raise ValueError("COLMAP dense intrinsics and Panoptic camera calibration disagree")

    dense_depth = read_colmap_dense_depth(depth_path)
    if dense_depth.ndim != 2:
        raise ValueError("expected a single-channel COLMAP geometric depth map")
    dense_height, dense_width = dense_depth.shape
    dense_scale = np.diag([dense_width / camera.width, dense_height / camera.height, 1.0])
    dense_k = dense_scale @ original_k
    valid = np.isfinite(dense_depth) & (dense_depth > 0.01)
    if valid.mean() < 0.01:
        raise ValueError("COLMAP geometric depth map has insufficient valid pixels")
    y, x = np.nonzero(valid)
    z = dense_depth[y, x].astype(np.float32)
    pixels = np.stack([x, y, np.ones_like(x)], axis=1).astype(np.float32)
    camera_points = (pixels @ np.linalg.inv(dense_k).T).astype(np.float32) * z[:, None]
    camera_to_world = np.linalg.inv(colmap_w2c)
    world = (camera_points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]) * float(world_scale)
    scaled_w2c = metadata_w2c.copy()
    scaled_w2c[:3, 3] *= float(world_scale)
    depth, fill_distance, measured = zbuffer_world_points(
        world, target_k, scaled_w2c, height, width
    )
    return depth, fill_distance, measured, dict(
        colmap_model=camera.model,
        colmap_camera_resolution=[int(camera.width), int(camera.height)],
        dense_depth_resolution=[int(dense_width), int(dense_height)],
        dense_depth_valid_fraction=float(valid.mean()),
        projected_rectified_depth_coverage=float(measured.mean()),
        depth_map=str(depth_path),
    )


def load_rendered_depth(depth_dir, camera_name, frame_count, height, width):
    depth_dir = Path(depth_dir)
    npy_path = depth_dir / (camera_name + ".npy")
    npz_path = depth_dir / (camera_name + ".npz")
    if npy_path.is_file():
        arr = np.load(npy_path).astype(np.float32)
    elif npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as d:
            arr = np.asarray(d["depths"], dtype=np.float32)
    else:
        raise FileNotFoundError("missing rendered depth for {} in {}".format(camera_name, depth_dir))
    if arr.ndim == 2:
        if arr.shape != (height, width):
            raise ValueError("rendered depth shape mismatch for {}".format(camera_name))
        measured = np.isfinite(arr) & (arr > 0.01)
        if not measured.any():
            raise ValueError("rendered depth has no positive pixels for {}".format(camera_name))
        dist, nearest = distance_transform_edt(~measured, return_indices=True)
        filled = arr[tuple(nearest)].astype(np.float32)
        return (np.broadcast_to(filled, (frame_count, height, width)).copy(),
                dist.astype(np.float32), measured, "rendered_reference_depth")
    if arr.ndim == 3 and arr.shape == (frame_count, height, width):
        depths = np.empty_like(arr, dtype=np.float32)
        fills = np.empty_like(arr, dtype=np.float32)
        measured_all = np.empty(arr.shape, dtype=bool)
        for t in range(frame_count):
            frame = arr[t]
            m = np.isfinite(frame) & (frame > 0.01)
            if not m.any():
                raise ValueError("rendered depth frame {} empty for {}".format(t, camera_name))
            dist, nearest = distance_transform_edt(~m, return_indices=True)
            depths[t] = frame[tuple(nearest)]
            fills[t] = dist.astype(np.float32)
            measured_all[t] = m
        return depths, fills, measured_all, "rendered_dynamic_perframe_depth"
    raise ValueError("unexpected rendered depth shape {} for {}".format(arr.shape, camera_name))



def _fps_2d(candidates_xy, n_select, initial_idx=0, seed_xy=None):
    """Deterministic 2D farthest-point sampling on (M, 2) pixel coordinates."""
    m = int(len(candidates_xy))
    n_select = int(n_select)
    if m == 0 or n_select <= 0:
        return np.empty((0, 2), dtype=np.float32)
    pts = np.asarray(candidates_xy, dtype=np.float32)
    if m <= n_select:
        return pts.copy()
    selected = np.empty(n_select, dtype=np.int64)
    if seed_xy is not None and len(seed_xy) > 0:
        seed = np.asarray(seed_xy, dtype=np.float32)
        min_d2 = np.full(m, np.inf, dtype=np.float32)
        # Chunked distance computation to stay cache-friendly
        for s in seed:
            d2 = (pts[:, 0] - s[0]) ** 2 + (pts[:, 1] - s[1]) ** 2
            np.minimum(min_d2, d2, out=min_d2)
        cur = int(np.argmax(min_d2))
    else:
        cur = int(max(0, min(m - 1, initial_idx)))
        min_d2 = np.full(m, np.inf, dtype=np.float32)
    for k in range(n_select):
        selected[k] = cur
        d2 = (pts[:, 0] - pts[cur, 0]) ** 2 + (pts[:, 1] - pts[cur, 1]) ** 2
        np.minimum(min_d2, d2, out=min_d2)
        min_d2[cur] = -1.0
        cur = int(np.argmax(min_d2))
    return pts[selected]


def select_motion_guided_pixels(
    video,
    reference_index,
    ref_depth,
    ref_fill,
    ref_measured,
    grid_size=32,
    fg_fraction=0.7,
    fg_diff_threshold=14.0,
    bleed_max_depth=0.15,
    apply_debleed=True,
):
    """Train-only temporal-median-diff + anti-bleed-through foreground query seeding.

    Returns:
        pixels: (grid_size**2, 2) float32 [x, y] query coordinates.
        ref_depth_out: (H, W) float32 reference depth (optionally de-bled inside foreground).
        info: dict with diagnostic counts.
    """
    t_len, height, width = video.shape[:3]
    total_queries = int(grid_size) * int(grid_size)
    fg_fraction = float(np.clip(fg_fraction, 0.0, 0.95))
    if fg_fraction <= 0.0 or total_queries <= 4:
        gx = np.linspace(1, width - 2, grid_size)
        gy = np.linspace(1, height - 2, grid_size)
        pixels = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2).astype(np.float32)
        return pixels, ref_depth.copy(), dict(
            query_mode="uniform",
            fg_query_count=0,
            bg_query_count=int(len(pixels)),
            fg_snapped_measured_count=0,
            fg_candidate_tier1_count=0,
            debleed_pixel_count=0,
        )

    bg_grid = max(2, int(round(np.sqrt(max(1.0, total_queries * (1.0 - fg_fraction))))))
    bg_grid = min(bg_grid, int(grid_size) - 1)
    bx = np.linspace(1, width - 2, bg_grid)
    by = np.linspace(1, height - 2, bg_grid)
    bg_pixels = np.stack(np.meshgrid(bx, by), axis=-1).reshape(-1, 2).astype(np.float32)
    n_bg = int(len(bg_pixels))
    n_fg = total_queries - n_bg

    # Train-only temporal median background across ~30 strided frames of THIS camera
    stride = max(1, t_len // 30)
    sample_idxs = sorted(set(list(range(0, t_len, stride)) + [int(reference_index)]))
    bg_rgb = np.median(video[sample_idxs], axis=0).astype(np.float32)
    ref_rgb = video[int(reference_index)].astype(np.float32)
    diff = np.mean(np.abs(ref_rgb - bg_rgb), axis=-1)
    diff_smooth = cv2.GaussianBlur(diff, (5, 5), 1.0)

    # Anti-bleed-through detection: closer foreground points define local_min in 5x5
    local_min = cv2.erode(ref_depth.astype(np.float32), np.ones((5, 5), np.uint8))
    bleed = ref_depth.astype(np.float32) - local_min
    bleed_thresh = float(max(bleed_max_depth, 1e-6))

    ref_depth_out = ref_depth.astype(np.float32, copy=True)
    debleed_count = 0
    if apply_debleed:
        # Use sharp un-blurred diff so static background outside silhouette is never modified
        debleed_mask = (diff >= float(fg_diff_threshold)) & (bleed > bleed_thresh)
        debleed_count = int(debleed_mask.sum())
        if debleed_count > 0:
            ref_depth_out[debleed_mask] = local_min[debleed_mask]

    valid_border = np.zeros((height, width), dtype=bool)
    valid_border[1:height - 1, 1:width - 1] = True

    used = np.zeros((height, width), dtype=bool)
    bg_int = np.rint(bg_pixels).astype(np.int32)
    used[np.clip(bg_int[:, 1], 0, height - 1), np.clip(bg_int[:, 0], 0, width - 1)] = True

    fg_primary = (diff_smooth >= float(fg_diff_threshold)) & valid_border
    tier1 = fg_primary & (ref_fill <= 2.5) & (bleed <= bleed_thresh) & (~used)
    tier2 = fg_primary & (ref_fill <= 6.0) & (bleed <= 2.0 * bleed_thresh) & (~tier1) & (~used)
    tier3 = (
        (diff_smooth >= 0.6 * float(fg_diff_threshold))
        & valid_border
        & (ref_fill <= 6.0)
        & (bleed <= 2.0 * bleed_thresh)
        & (~tier1)
        & (~tier2)
        & (~used)
    )
    tier1_count = int(tier1.sum())

    meas_clean = fg_primary & ref_measured & (bleed <= bleed_thresh)
    fg_selected = []
    snapped_count = 0

    def _collect_from_mask(mask, need, allow_snap=True):
        nonlocal snapped_count
        if need <= 0:
            return
        ys, xs = np.where(mask & (~used))
        if len(xs) == 0:
            return
        cand_xy = np.stack([xs, ys], axis=1).astype(np.float32)
        seed = np.concatenate(fg_selected, axis=0) if fg_selected else None
        init_idx = int(np.argmax(diff_smooth[ys, xs]))
        chosen = _fps_2d(cand_xy, need, initial_idx=init_idx, seed_xy=seed)
        if allow_snap:
            for i in range(len(chosen)):
                x0, y0 = int(chosen[i, 0]), int(chosen[i, 1])
                if meas_clean[y0, x0] and not used[y0, x0]:
                    used[y0, x0] = True
                    snapped_count += 1
                    continue
                snapped = False
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        nx, ny = x0 + dx, y0 + dy
                        if 1 <= nx < width - 1 and 1 <= ny < height - 1:
                            if meas_clean[ny, nx] and not used[ny, nx]:
                                chosen[i, 0] = float(nx)
                                chosen[i, 1] = float(ny)
                                used[ny, nx] = True
                                snapped_count += 1
                                snapped = True
                                break
                    if snapped:
                        break
                if not snapped:
                    used[y0, x0] = True
        else:
            for i in range(len(chosen)):
                x0, y0 = int(chosen[i, 0]), int(chosen[i, 1])
                used[y0, x0] = True
        fg_selected.append(chosen)

    for mask, allow_snap in ((tier1, True), (tier2, True), (tier3, False)):
        cur_n = sum(len(a) for a in fg_selected)
        if cur_n >= n_fg:
            break
        _collect_from_mask(mask, n_fg - cur_n, allow_snap=allow_snap)

    # Ultimate fallback for static/nearly-empty cameras: fill remaining slots from uniform grid
    cur_n = sum(len(a) for a in fg_selected)
    if cur_n < n_fg:
        gx = np.linspace(1, width - 2, grid_size)
        gy = np.linspace(1, height - 2, grid_size)
        u_grid = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2).astype(np.float32)
        u_int = np.rint(u_grid).astype(np.int32)
        keep = ~used[np.clip(u_int[:, 1], 0, height - 1), np.clip(u_int[:, 0], 0, width - 1)]
        avail = u_grid[keep]
        seed = np.concatenate(fg_selected, axis=0) if fg_selected else bg_pixels
        extra = _fps_2d(avail, n_fg - cur_n, seed_xy=seed)
        if len(extra) > 0:
            fg_selected.append(extra)
            ex_int = np.rint(extra).astype(np.int32)
            used[np.clip(ex_int[:, 1], 0, height - 1), np.clip(ex_int[:, 0], 0, width - 1)] = True
        cur_n = sum(len(a) for a in fg_selected)

    if cur_n < n_fg:
        _collect_from_mask(valid_border, n_fg - cur_n, allow_snap=False)

    fg_pixels = np.concatenate(fg_selected, axis=0) if fg_selected else np.empty((0, 2), dtype=np.float32)
    pixels = np.concatenate([fg_pixels, bg_pixels], axis=0).astype(np.float32)
    if len(pixels) != total_queries:
        raise RuntimeError(f"Expected {total_queries} motion-guided pixels, got {len(pixels)}")

    info = dict(
        query_mode="motion_guided",
        fg_fraction=float(fg_fraction),
        fg_diff_threshold=float(fg_diff_threshold),
        bleed_max_depth=float(bleed_thresh),
        fg_query_count=int(len(fg_pixels)),
        bg_query_count=int(n_bg),
        fg_snapped_measured_count=int(snapped_count),
        fg_candidate_tier1_count=int(tier1_count),
        debleed_pixel_count=int(debleed_count),
    )
    return pixels, ref_depth_out, info


def prepare(dataset, camera_name, output, reference_index=74, grid_size=32,
            world_scale=0.01, depth_dir=None, query_mode="uniform",
            fg_fraction=0.7, fg_diff_threshold=14.0, bleed_max_depth=0.15):
    dataset = Path(dataset)
    output = Path(output)
    world_scale = float(world_scale)
    if world_scale <= 0 or not np.isfinite(world_scale):
        raise ValueError("world_scale must be finite and positive")
    if output.exists():
        raise FileExistsError(str(output))
    meta = json.loads((dataset / "train_meta.json").read_text(encoding="utf-8"))
    camera_id = int(camera_name.rsplit("_", 1)[1])
    calibration = load_panoptic_calibrations(dataset)[camera_id]
    width, height = int(meta["w"]), int(meta["h"])
    source_k, distortion, target_k, _ = rectified_camera(calibration, width, height)

    frame_names = []
    intrinsics = []
    extrinsics = []
    reference_w2c_raw = None
    for names, camera_ids, ks, w2cs in zip(meta["fn"], meta["cam_id"], meta["k"], meta["w2c"]):
        matches = [index for index, value in enumerate(camera_ids) if int(value) == camera_id]
        if len(matches) != 1:
            raise ValueError("training metadata must contain each requested camera exactly once per frame")
        index = matches[0]
        if not np.allclose(np.asarray(ks[index]), np.asarray(calibration["K"]), rtol=0, atol=0.1):
            raise ValueError("training metadata K differs from camera_params.json")
        frame_names.append(names[index])
        intrinsics.append(target_k)
        w2c = np.asarray(w2cs[index], dtype=np.float64).copy()
        if len(frame_names) - 1 == reference_index:
            reference_w2c_raw = w2c.copy()
        w2c[:3, 3] *= world_scale
        extrinsics.append(w2c.astype(np.float32))
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    extrinsics = np.asarray(extrinsics, dtype=np.float32)
    if not 0 <= reference_index < len(frame_names):
        raise ValueError("reference frame index is out of range")
    if not np.allclose(extrinsics, extrinsics[0], atol=1e-5, rtol=0):
        raise ValueError("Panoptic camera pose changes over time; per-frame depth reprojection is required")

    initialization_ply, _, initialization = panoptic_initialization_paths(dataset)
    vertices = PlyData.read(str(initialization_ply))["vertex"]
    points = np.stack([vertices[axis] for axis in ("x", "y", "z")], axis=1).astype(np.float32) * world_scale
    if reference_w2c_raw is None:
        raise ValueError("could not find the selected reference camera pose")
    reference_w2c_scaled = reference_w2c_raw.copy()
    reference_w2c_scaled[:3, 3] *= world_scale

    sparse_depth, sparse_fill, sparse_measured = zbuffer_world_points(
        points, target_k, reference_w2c_scaled, height, width
    )
    dense_info = None
    if depth_dir is not None:
        depths, fill_arr, measured_arr, depth_source = load_rendered_depth(
            depth_dir, camera_name, len(frame_names), height, width
        )
        if fill_arr.ndim == 2:
            ref_depth = depths[reference_index]
            ref_fill = fill_arr
            ref_measured = measured_arr
            fill_distance_seq = np.broadcast_to(ref_fill, (len(frame_names), height, width)).astype(np.float32)
            measured_seq = np.broadcast_to(ref_measured, (len(frame_names), height, width))
        else:
            ref_depth = depths[reference_index]
            ref_fill = fill_arr[reference_index]
            ref_measured = measured_arr[reference_index]
            fill_distance_seq = fill_arr.astype(np.float32)
            measured_seq = measured_arr
    else:
        colmap_result = load_colmap_reference_depth(
            dataset, frame_names[reference_index], camera_id,
            np.asarray(calibration["K"], dtype=np.float32),
            reference_w2c_raw, target_k, height, width, world_scale=world_scale,
        )
        if colmap_result is not None:
            ref_depth, ref_fill, ref_measured, dense_info = colmap_result
            depth_source = "colmap_reference_geometric_depth"
        else:
            ref_depth, ref_fill, ref_measured = sparse_depth, sparse_fill, sparse_measured
            depth_source = "initialization_pointcloud_zbuffer"
        depths = None
        fill_distance_seq = np.broadcast_to(ref_fill, (len(frame_names), height, width)).astype(np.float32)
        measured_seq = np.broadcast_to(ref_measured, (len(frame_names), height, width))

    videos = []
    for name in frame_names:
        path = dataset / "ims" / name
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(str(path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        videos.append(rectify_panoptic_image(rgb, source_k, distortion, target_k))
    video = np.stack(videos).astype(np.uint8)

    if query_mode == "motion_guided":
        # Express bleed threshold in the same world_scale units as ref_depth (default 0.15 m when world_scale=0.01)
        scaled_bleed = float(bleed_max_depth) * (world_scale / 0.01)
        apply_debleed = (depth_source == "initialization_pointcloud_zbuffer")
        pixels, ref_depth, seeding_info = select_motion_guided_pixels(
            video=video,
            reference_index=reference_index,
            ref_depth=ref_depth,
            ref_fill=ref_fill,
            ref_measured=ref_measured,
            grid_size=grid_size,
            fg_fraction=fg_fraction,
            fg_diff_threshold=fg_diff_threshold,
            bleed_max_depth=scaled_bleed,
            apply_debleed=apply_debleed,
        )
    elif query_mode == "uniform":
        grid_x = np.linspace(1, width - 2, grid_size)
        grid_y = np.linspace(1, height - 2, grid_size)
        pixels = np.stack(np.meshgrid(grid_x, grid_y), axis=-1).reshape(-1, 2)
        seeding_info = dict(query_mode="uniform", fg_query_count=0, bg_query_count=int(len(pixels)))
    else:
        raise ValueError("unsupported query_mode: {}".format(query_mode))

    if depths is None:
        depths = np.broadcast_to(ref_depth, (len(frame_names), height, width)).copy()
    integer_pixels = np.rint(pixels).astype(np.int32)
    query_depth = ref_depth[integer_pixels[:, 1], integer_pixels[:, 0]]
    rays = np.concatenate((pixels, np.ones((len(pixels), 1), np.float32)), axis=1)
    camera_points = (rays @ np.linalg.inv(target_k).T) * query_depth[:, None]
    camera_points_h = np.concatenate((camera_points, np.ones((len(pixels), 1), np.float32)), axis=1)
    camera_to_world = np.linalg.inv(extrinsics[reference_index])
    world_points = camera_points_h @ camera_to_world.T
    query_points = np.concatenate((np.full((len(pixels), 1), reference_index, np.float32),
                                   world_points[:, :3]), axis=1)
    query_fill_distance = ref_fill[integer_pixels[:, 1], integer_pixels[:, 0]]

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        video=video,
        depths=depths.astype(np.float32),
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        query_point=query_points.astype(np.float32),
        query_fill_distance=query_fill_distance.astype(np.float32),
        fill_distance=fill_distance_seq,
        depth_measured=measured_seq,
        frame_names=np.asarray(frame_names),
        frame_ids=np.asarray([Path(name).stem for name in frame_names]),
        model_times=(np.arange(len(frame_names), dtype=np.float32) / len(frame_names)),
        camera_name=np.asarray(camera_name),
        camera_names=np.full(len(frame_names), camera_name),
        reference_index=np.int32(reference_index),
        camera_model=np.asarray(PANOPTIC_CAMERA_MODEL),
        world_scale=np.float32(world_scale),
        depth_source=np.asarray(depth_source),
    )
    report = dict(
        camera_name=camera_name,
        camera_id=camera_id,
        frame_count=len(frame_names),
        image_shape=list(video.shape[1:]),
        point_count=len(points),
        reference_index=reference_index,
        world_scale=world_scale,
        query_count=len(query_points),
        reference_depth_coverage=float(ref_measured.mean()),
        sparse_pointcloud_depth_coverage=float(sparse_measured.mean()),
        query_fill_distance_median=float(np.median(query_fill_distance)),
        query_fill_distance_p90=float(np.quantile(query_fill_distance, 0.9)),
        rgb_policy="train_meta.json cameras only",
        initialization_point_cloud=str(initialization_ply),
        initialization_includes_test_rgb=bool(initialization and initialization.get("includes_test_rgb")),
        depth_source=depth_source,
        dense_depth=dense_info,
        camera_model=PANOPTIC_CAMERA_MODEL,
        seeding=seeding_info,
    )
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-index", type=int, default=74)
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--world-scale", type=float, default=0.01)
    parser.add_argument("--depth-dir", type=Path, default=None)
    parser.add_argument("--query-mode", choices=("uniform", "motion_guided"), default="uniform")
    parser.add_argument("--fg-fraction", type=float, default=0.7)
    parser.add_argument("--fg-diff-threshold", type=float, default=14.0)
    parser.add_argument("--bleed-max-depth", type=float, default=0.15)
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, args.camera, args.output,
                             args.reference_index, args.grid_size,
                             args.world_scale, args.depth_dir,
                             args.query_mode, args.fg_fraction,
                             args.fg_diff_threshold, args.bleed_max_depth), indent=2))
