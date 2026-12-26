"""Aggregate train-camera TAPIP tracks with temporal and cross-view confidence."""
import argparse
import json
import tempfile
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.dynerf_geometry import DYNERF_CAMERA_MODEL


def normalize_result(coords, visible, frame_count):
    coords = np.asarray(coords, dtype=np.float32)
    visible = np.asarray(visible, dtype=bool)
    if coords.ndim == 4 and coords.shape[0] == 1:
        coords = coords[0]
    elif coords.ndim == 4 and coords.shape[1] == 1:
        coords = coords[:, 0]
    if visible.ndim == 3 and visible.shape[0] == 1:
        visible = visible[0]
    elif visible.ndim == 3 and visible.shape[1] == 1:
        visible = visible[:, 0]
    if coords.ndim != 3 or coords.shape[0] != frame_count or coords.shape[-1] != 3:
        raise ValueError("TAPIP coords must normalize to [T, M, 3]")
    if visible.shape != coords.shape[:2]:
        raise ValueError("TAPIP visibility shape does not match coordinates")
    finite = np.isfinite(coords).all(axis=-1)
    visible &= finite
    return np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0), visible


def project_world(points, intrinsics, world_to_camera):
    camera_points = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    projected = camera_points @ intrinsics.T
    uv = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-8)
    return uv, camera_points[:, 2]


def flow_confidence(first, second, start, expected):
    if not len(start):
        return np.empty(0, dtype=np.float32)
    options = dict(
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .01),
    )
    start = np.ascontiguousarray(start, dtype=np.float32).reshape(-1, 1, 2)
    end, status, _ = cv2.calcOpticalFlowPyrLK(first, second, start, None, **options)
    if end is None or status is None:
        return np.zeros(len(start), dtype=np.float32)
    backward, reverse_status, _ = cv2.calcOpticalFlowPyrLK(second, first, end, None, **options)
    if backward is None or reverse_status is None:
        return np.zeros(len(start), dtype=np.float32)
    reprojection_error = np.linalg.norm(end[:, 0] - expected, axis=-1)
    cycle_error = np.linalg.norm(backward[:, 0] - start[:, 0], axis=-1)
    valid = (status[:, 0].astype(bool) & reverse_status[:, 0].astype(bool)
             & np.isfinite(reprojection_error) & np.isfinite(cycle_error)
             & (reprojection_error <= 12) & (cycle_error <= 2))
    score = np.exp(-.5*(reprojection_error/4)**2 - .5*(cycle_error/1.)**2)
    return np.where(valid, score, 0).astype(np.float32)


def per_camera_confidence(video, depths, fill_distance, intrinsics, extrinsics,
                          coords, visible):
    frame_count, height, width = video.shape[:3]
    projected = np.empty((frame_count, coords.shape[1], 2), dtype=np.float32)
    camera_depth = np.empty((frame_count, coords.shape[1]), dtype=np.float32)
    for frame in range(frame_count):
        projected[frame], camera_depth[frame] = project_world(
            coords[frame], intrinsics[frame], extrinsics[frame])
    inside = (visible & (camera_depth > .01)
              & (projected[..., 0] >= 4) & (projected[..., 0] < width-4)
              & (projected[..., 1] >= 4) & (projected[..., 1] < height-4))

    grayscale = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in video]
    evidence = np.zeros(visible.shape, dtype=np.float32)
    opportunities = np.zeros(visible.shape, dtype=np.float32)
    for frame in range(frame_count-1):
        opportunities[frame] += 1
        opportunities[frame+1] += 1
        ids = np.flatnonzero(inside[frame] & inside[frame+1])
        if not len(ids):
            continue
        score = flow_confidence(
            grayscale[frame], grayscale[frame+1],
            projected[frame, ids], projected[frame+1, ids])
        evidence[frame, ids] += score
        evidence[frame+1, ids] += score
    evidence /= np.maximum(opportunities, 1)

    px = np.rint(np.nan_to_num(projected, nan=0, posinf=0, neginf=0)).astype(np.int32)
    px[..., 0] = np.clip(px[..., 0], 0, width-1)
    px[..., 1] = np.clip(px[..., 1], 0, height-1)
    fill = fill_distance[np.arange(frame_count)[:, None], px[..., 1], px[..., 0]]
    depth_support = .5 * np.exp(-.5*(fill/8.)**2)
    # The PLY depth is approximate; fill distance expresses how far each sample
    # lies from an actually projected point-cloud pixel.
    confidence = evidence * depth_support * inside
    return confidence.astype(np.float32), projected, camera_depth


def mutual_reference_pairs(points_a, points_b, confidence_a, confidence_b, radius):
    ids_a = np.flatnonzero(confidence_a > 0)
    ids_b = np.flatnonzero(confidence_b > 0)
    if not len(ids_a) or not len(ids_b):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    distance_ab, nearest_b = cKDTree(points_b[ids_b]).query(points_a[ids_a])
    _, nearest_a = cKDTree(points_a[ids_a]).query(points_b[ids_b])
    keep = (distance_ab <= radius) & (nearest_a[nearest_b] == np.arange(len(ids_a)))
    return ids_a[keep], ids_b[nearest_b[keep]]


def cross_view_confidence(cameras, scene_scale, match_radius_fraction=.02,
                          motion_tolerance_fraction=.01):
    reference = 0
    tolerance = max(scene_scale * motion_tolerance_fraction, 1e-6)
    radius = max(scene_scale * match_radius_fraction, 1e-6)
    sums = [np.zeros(cam["visible"].shape, dtype=np.float32) for cam in cameras]
    counts = [np.zeros(cam["visible"].shape, dtype=np.float32) for cam in cameras]
    matched = [np.zeros(cam["visible"].shape[1], dtype=bool) for cam in cameras]
    pair_count = 0

    for first in range(len(cameras)):
        a = cameras[first]
        for second in range(first+1, len(cameras)):
            b = cameras[second]
            ids_a, ids_b = mutual_reference_pairs(
                a["coords"][reference], b["coords"][reference],
                a["confidence"][reference], b["confidence"][reference], radius)
            if not len(ids_a):
                continue
            pair_count += len(ids_a)
            matched[first][ids_a] = True
            matched[second][ids_b] = True
            for frame in range(len(a["times"])):
                observed = ((a["confidence"][frame, ids_a] > 0)
                            & (b["confidence"][frame, ids_b] > 0))
                local_a, local_b = ids_a[observed], ids_b[observed]
                if not len(local_a):
                    continue
                displacement_a = a["coords"][frame, local_a] - a["coords"][reference, local_a]
                displacement_b = b["coords"][frame, local_b] - b["coords"][reference, local_b]
                motion_error = np.linalg.norm(displacement_a - displacement_b, axis=-1)

                uv_a, z_a = project_world(a["coords"][frame, local_a],
                                           a["intrinsics"][frame], a["extrinsics"][frame])
                uv_b_in_a, z_b_in_a = project_world(b["coords"][frame, local_b],
                                                    a["intrinsics"][frame], a["extrinsics"][frame])
                uv_b, z_b = project_world(b["coords"][frame, local_b],
                                          b["intrinsics"][frame], b["extrinsics"][frame])
                uv_a_in_b, z_a_in_b = project_world(a["coords"][frame, local_a],
                                                    b["intrinsics"][frame], b["extrinsics"][frame])
                reprojection_error = np.maximum(
                    np.linalg.norm(uv_a-uv_b_in_a, axis=-1),
                    np.linalg.norm(uv_b-uv_a_in_b, axis=-1))
                valid = ((motion_error <= tolerance) & (reprojection_error <= 12)
                         & (z_a > .01) & (z_b > .01)
                         & (z_b_in_a > .01) & (z_a_in_b > .01))
                score = np.exp(-.5*(motion_error/tolerance)**2
                               - .5*(reprojection_error/4.)**2)
                score = np.where(valid, score, 0).astype(np.float32)
                sums[first][frame, local_a] += score
                sums[second][frame, local_b] += score
                counts[first][frame, local_a] += 1
                counts[second][frame, local_b] += 1

    factors = []
    for index, cam in enumerate(cameras):
        factor = np.full(cam["visible"].shape, .5, dtype=np.float32)
        has_evidence = counts[index] > 0
        factor[has_evidence] = sums[index][has_evidence] / counts[index][has_evidence]
        # Tracks without a cross-view match retain conservative temporal support.
        factor[:, ~matched[index]] = .5
        factors.append(factor)
    return factors, pair_count


def load_input(path, result_path, expected_times):
    with np.load(path, allow_pickle=False) as data:
        required = ("video", "depths", "fill_distance", "intrinsics", "extrinsics",
                    "model_times", "frame_ids", "camera_names", "camera_model")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError("{} is missing input fields: {}".format(path.name, ", ".join(missing)))
        camera_model = str(data["camera_model"].item())
        if camera_model != DYNERF_CAMERA_MODEL:
            raise ValueError("{} has a non-DyNeRF camera model".format(path.name))
        video = np.asarray(data["video"], dtype=np.uint8)
        depths = np.asarray(data["depths"], dtype=np.float32)
        fill = np.asarray(data["fill_distance"], dtype=np.float32)
        intrinsics = np.asarray(data["intrinsics"], dtype=np.float32)
        extrinsics = np.asarray(data["extrinsics"], dtype=np.float32)
        times = np.asarray(data["model_times"], dtype=np.float32)
        frame_ids = np.asarray(data["frame_ids"]).astype(str)
        camera_names = np.asarray(data["camera_names"]).astype(str)
    frame_count, height, width = video.shape[:3]
    camera_name = path.stem
    if (video.ndim != 4 or video.shape[-1] != 3 or depths.shape != (frame_count, height, width)
            or fill.shape != depths.shape or intrinsics.shape != (frame_count, 3, 3)
            or extrinsics.shape != (frame_count, 4, 4) or times.shape != (frame_count,)
            or frame_ids.shape != (frame_count,) or camera_names.shape != (frame_count,)
            or not np.array_equal(camera_names, np.full(frame_count, camera_name))
            or not np.allclose(times, expected_times, atol=1e-6, rtol=0)):
        raise ValueError("{} has inconsistent frames, cameras or geometry".format(path.name))
    with np.load(result_path, allow_pickle=False) as data:
        required = ("coords", "visibs")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError("{} is missing TAPIP fields: {}".format(result_path.name, ", ".join(missing)))
        if "frame_count" in data:
            result_frame_count = int(data["frame_count"].item())
        elif "video" in data:
            result_frame_count = int(data["video"].shape[0])
        else:
            raise ValueError("{} must record frame_count or contain video".format(result_path.name))
        if "camera_model" in data and str(data["camera_model"].item()) != DYNERF_CAMERA_MODEL:
            raise ValueError("TAPIP result camera model differs for {}".format(camera_name))
        if result_frame_count != frame_count:
            raise ValueError("TAPIP result frame count differs for {}".format(camera_name))
        coords, visible = normalize_result(data["coords"], data["visibs"], frame_count)
        queries = np.asarray(data["query_points"], dtype=np.float32) if "query_points" in data else None
    if coords.shape[1] == 0:
        raise ValueError("TAPIP returned no tracks for {}".format(camera_name))
    if queries is None:
        query_frames = np.zeros(coords.shape[1], dtype=np.int32)
    else:
        queries = np.squeeze(queries)
        if queries.ndim == 1:
            queries = queries[None]
        if queries.ndim != 2 or queries.shape != (coords.shape[1], 4):
            raise ValueError("TAPIP query_points have an unexpected shape for {}".format(camera_name))
        query_frames = np.rint(queries[:, 0]).astype(np.int32)
    if not np.isfinite(depths).all() or not np.isfinite(fill).all() or not np.isfinite(coords).all():
        raise ValueError("{} contains non-finite input or track values".format(camera_name))
    return dict(name=camera_name, video=video, depths=depths, fill=fill,
                intrinsics=intrinsics, extrinsics=extrinsics, times=times,
                frame_ids=frame_ids, coords=coords, visible=visible,
                query_frames=query_frames)


def aggregate(input_dir, result_dir, output_path, match_radius_fraction=.02,
              motion_tolerance_fraction=.01):
    input_dir, result_dir, output_path = map(Path, (input_dir, result_dir, output_path))
    output_path = output_path.resolve()
    report_path = output_path.with_suffix(".json")
    if output_path.exists() or report_path.exists():
        raise FileExistsError(str(output_path if output_path.exists() else report_path))
    manifest_path = input_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("camera_model") != DYNERF_CAMERA_MODEL or manifest.get("test_rgb_decoded") is not False:
        raise ValueError("input manifest is not a train-only DyNeRF preparation")
    heldout = str(manifest["excluded_test_camera"])
    camera_names = [str(item["camera"]) for item in manifest["train_cameras"]]
    if not camera_names or len(camera_names) != len(set(camera_names)) or heldout in camera_names:
        raise ValueError("manifest contains an invalid train/test camera split")
    expected_inputs = {name + ".npz" for name in camera_names}
    actual_inputs = {path.name for path in input_dir.glob("*.npz")}
    if actual_inputs != expected_inputs:
        raise ValueError("TAPIP input files must exactly match training cameras; missing={}, extra={}".format(
            sorted(expected_inputs-actual_inputs), sorted(actual_inputs-expected_inputs)))
    result_paths = list(result_dir.rglob("*.result.npz"))
    result_by_name = {}
    for path in result_paths:
        name = path.name[:-len(".result.npz")]
        if name in result_by_name:
            raise ValueError("multiple TAPIP results found for {}".format(name))
        result_by_name[name] = path
    if heldout in result_by_name:
        raise ValueError("TAPIP result directory contains held-out camera {}".format(heldout))
    missing_results = sorted(set(camera_names) - set(result_by_name))
    if missing_results:
        raise FileNotFoundError("missing TAPIP results for {}".format(missing_results))

    frame_count = int(manifest["frame_count"])
    expected_times = np.arange(frame_count, dtype=np.float32) / float(frame_count)
    cameras = [load_input(input_dir / (name + ".npz"), result_by_name[name], expected_times)
               for name in camera_names]
    frame_ids = cameras[0]["frame_ids"]
    if any(not np.array_equal(cam["frame_ids"], frame_ids) for cam in cameras[1:]):
        raise ValueError("training camera frame IDs are not aligned")
    reference = np.concatenate([
        cam["coords"][0, cam["visible"][0]] for cam in cameras if cam["visible"][0].any()
    ], axis=0)
    if not len(reference):
        raise ValueError("no visible TAPIP tracks at the reference frame")
    span = np.quantile(reference, .95, axis=0) - np.quantile(reference, .05, axis=0)
    scene_scale = max(float(np.linalg.norm(span)), 1e-6)

    for cam in cameras:
        confidence, projected, camera_depth = per_camera_confidence(
            cam["video"], cam["depths"], cam["fill"], cam["intrinsics"],
            cam["extrinsics"], cam["coords"], cam["visible"])
        cam["confidence"] = confidence
        cam["projected"] = projected
        cam["camera_depth"] = camera_depth
    stereo_factors, mutual_pairs = cross_view_confidence(
        cameras, scene_scale, match_radius_fraction, motion_tolerance_fraction)
    for cam, stereo in zip(cameras, stereo_factors):
        cam["confidence"] *= stereo

    points = np.concatenate([cam["coords"] for cam in cameras], axis=1)
    visible = np.concatenate([cam["visible"] for cam in cameras], axis=1)
    confidence = np.concatenate([cam["confidence"] for cam in cameras], axis=1)
    source_camera = np.concatenate([
        np.full(cam["coords"].shape[1], index, dtype=np.int32)
        for index, cam in enumerate(cameras)
    ])
    source_camera_names = np.concatenate([
        np.full(cam["coords"].shape[1], cam["name"])
        for cam in cameras
    ])
    query_frames = np.concatenate([cam["query_frames"] for cam in cameras]).astype(np.int32)
    report = dict(
        camera_model=DYNERF_CAMERA_MODEL,
        confidence_version=4,
        rgb_policy="training cameras only",
        validation_rgb_used=False,
        excluded_test_camera=heldout,
        train_cameras=camera_names,
        frame_count=frame_count,
        frame_ids=frame_ids.tolist(),
        reference_index=0,
        reference_time=float(expected_times[0]),
        scene_scale=scene_scale,
        track_count=int(points.shape[1]),
        geometric_confidence_mean=float(confidence.mean()),
        geometric_confidence_nonzero_fraction=float((confidence > 0).mean()),
        same_camera_confidence="TAPIP visibility, projected LK forward-backward consistency, and static-PLY depth support",
        cross_camera_confidence="mutual reference-frame 3D neighbors gated by temporal displacement and bidirectional reprojection consistency",
        mutual_cross_camera_track_pairs=int(mutual_pairs),
        depth_is_approximate=True,
        tracks_are_averaged_across_cameras=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dynerf-tracks-", dir=output_path.parent) as staging:
        staging = Path(staging)
        staged_npz = staging / output_path.name
        staged_json = staging / report_path.name
        np.savez_compressed(
            staged_npz,
            points_world=points,
            visible=visible,
            quality_weight=confidence,
            geometric_confidence=confidence,
            model_times=expected_times,
            frame_ids=frame_ids,
            reference_index=np.int32(0),
            source_camera=source_camera,
            source_camera_names=source_camera_names,
            query_frames=query_frames,
            reference_component=np.full(points.shape[1], -1, dtype=np.int64),
            camera_model=np.asarray(DYNERF_CAMERA_MODEL),
            excluded_test_camera=np.asarray(heldout),
            rgb_policy=np.asarray("training cameras only"),
            validation_rgb_used=np.bool_(False),
            confidence_version=np.int32(4),
        )
        staged_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if output_path.exists() or report_path.exists():
            raise FileExistsError(str(output_path if output_path.exists() else report_path))
        staged_npz.rename(output_path)
        staged_json.rename(report_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True,
                        help="TAPIP inference output root, searched recursively")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--match-radius-fraction", type=float, default=.02)
    parser.add_argument("--motion-tolerance-fraction", type=float, default=.01)
    args = parser.parse_args()
    report = aggregate(args.input_dir, args.result_dir, args.output,
                       args.match_radius_fraction, args.motion_tolerance_fraction)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
