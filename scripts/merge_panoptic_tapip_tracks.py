"""Merge per-camera TAPIP results without averaging conflicting views (scene-agnostic Panoptic)."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.panoptic_geometry import PANOPTIC_CAMERA_MODEL


def flow_confidence(first, second, start, expected):
    if not len(start):
        return np.empty(0, np.float32)
    options = dict(
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
    )
    initial = np.ascontiguousarray(start, np.float32).reshape(-1, 1, 2)
    end, forward_ok, _ = cv2.calcOpticalFlowPyrLK(first, second, initial, None, **options)
    if end is None or forward_ok is None:
        return np.zeros(len(start), np.float32)
    back, backward_ok, _ = cv2.calcOpticalFlowPyrLK(second, first, end, None, **options)
    if back is None or backward_ok is None:
        return np.zeros(len(start), np.float32)
    residual = np.linalg.norm(end[:, 0] - expected, axis=-1)
    round_trip = np.linalg.norm(back[:, 0] - start, axis=-1)
    accepted = (forward_ok[:, 0].astype(bool) & backward_ok[:, 0].astype(bool)
                & np.isfinite(residual) & np.isfinite(round_trip)
                & (residual <= 20) & (round_trip <= 3))
    score = np.exp(-0.5 * (residual / 6) ** 2 - 0.5 * (round_trip / 1.5) ** 2)
    return np.where(accepted, score, 0).astype(np.float32)


def normalize(coords, visible, frame_count):
    coords = np.asarray(coords, dtype=np.float32)
    visible = np.asarray(visible, dtype=bool)
    if coords.ndim == 4 and coords.shape[0] == 1:
        coords = coords[0]
    if visible.ndim == 3 and visible.shape[0] == 1:
        visible = visible[0]
    if coords.ndim == 2 and frame_count == 1:
        coords = coords[None]
    if visible.ndim == 1 and frame_count == 1:
        visible = visible[None]
    if coords.ndim != 3 or coords.shape[0] != frame_count or coords.shape[-1] != 3:
        raise ValueError("TAPIP coords must have shape [T, M, 3]")
    if visible.shape != coords.shape[:2]:
        raise ValueError("TAPIP visibility shape does not match coordinates")
    visible &= np.isfinite(coords).all(axis=-1)
    return np.nan_to_num(coords, nan=0, posinf=0, neginf=0), visible


def merge(input_dir, result_dir, dataset, output, reference_index=74):
    input_dir, result_dir, dataset, output = map(Path, (input_dir, result_dir, dataset, output))
    if output.exists():
        raise FileExistsError(str(output))
    train_meta = json.loads((dataset / "train_meta.json").read_text(encoding="utf-8"))
    split = json.loads((dataset / "camera_split.json").read_text(encoding="utf-8"))
    expected_cameras = set(split["train_camera_names"])
    inputs = sorted(input_dir.glob("*.npz"))
    if {path.stem for path in inputs} != expected_cameras:
        raise ValueError("TAPIP input cameras must exactly match the training cameras in camera_split.json")
    all_points, all_visible, all_confidence, all_sources, all_names = [], [], [], [], []
    reference_frame_ids = None
    reference_world_scale = None
    frame_count = len(train_meta["fn"])
    if frame_count < 2 or not 0 <= reference_index < frame_count:
        raise ValueError("Panoptic tracks must cover at least 2 ordered frames with valid reference_index")
    model_times = np.arange(frame_count, dtype=np.float32) / frame_count
    camera_reports = []

    for input_path in inputs:
        camera_name = input_path.stem
        result_path = result_dir / (camera_name + ".result.npz")
        if not result_path.is_file():
            raise FileNotFoundError(str(result_path))
        with np.load(input_path, allow_pickle=False) as source:
            video = np.asarray(source["video"], dtype=np.uint8)
            intrinsics = np.asarray(source["intrinsics"], dtype=np.float32)
            extrinsics = np.asarray(source["extrinsics"], dtype=np.float32)
            query = np.asarray(source["query_point"], dtype=np.float32)
            query_fill = np.asarray(source["query_fill_distance"], dtype=np.float32)
            frame_names = np.asarray(source["frame_names"]).astype(str)
            camera_id = int(source["camera_name"].item().rsplit("_", 1)[1])
            camera_model = str(source["camera_model"].item())
            world_scale = float(source["world_scale"].item()) if "world_scale" in source else 1.0
        if camera_model != PANOPTIC_CAMERA_MODEL:
            raise ValueError("all TAPIP inputs must use " + PANOPTIC_CAMERA_MODEL)
        if reference_world_scale is None:
            reference_world_scale = world_scale
        elif not np.isclose(world_scale, reference_world_scale, rtol=1e-4, atol=1e-6):
            raise ValueError("all TAPIP inputs must share the same world_scale")
        frame_ids = np.asarray([Path(name).stem.rsplit("_", 1)[-1] for name in frame_names])
        if reference_frame_ids is None:
            reference_frame_ids = frame_ids
        elif not np.array_equal(reference_frame_ids, frame_ids):
            raise ValueError("all training cameras must use the same ordered frames")
        with np.load(result_path, allow_pickle=False) as result:
            coords, visible = normalize(result["coords"], result["visibs"], len(video))
            if "query_points" in result and not np.allclose(result["query_points"], query, atol=1e-5, rtol=0):
                raise ValueError("TAPIP query points differ from the prepared input")
        if coords.shape[1] != len(query):
            raise ValueError("TAPIP track count differs from query count for {}".format(camera_name))

        camera_points = np.einsum("tij,tmj->tmi", extrinsics[:, :3, :3], coords)
        camera_points += extrinsics[:, None, :3, 3]
        projected = np.einsum("tij,tmj->tmi", intrinsics, camera_points)
        depth = camera_points[..., 2]
        uv = projected[..., :2] / np.maximum(projected[..., 2:3], 1e-8)
        inside = (visible & (depth > 0.01)
                  & (uv[..., 0] >= 4) & (uv[..., 0] < video.shape[2] - 4)
                  & (uv[..., 1] >= 4) & (uv[..., 1] < video.shape[1] - 4))
        gray = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in video]
        evidence = np.zeros(visible.shape, dtype=np.float32)
        counts = np.zeros(visible.shape, dtype=np.float32)
        for frame in range(len(video) - 1):
            eligible = inside[frame] & inside[frame + 1]
            ids = np.flatnonzero(eligible)
            counts[frame, ids] += 1
            counts[frame + 1, ids] += 1
            scores = flow_confidence(gray[frame], gray[frame + 1],
                                     uv[frame, ids], uv[frame + 1, ids])
            evidence[frame, ids] += scores
            evidence[frame + 1, ids] += scores
        flow_score = evidence / np.maximum(counts, 1)
        depth_score = np.exp(-0.5 * (query_fill[None] / 16.0) ** 2)
        confidence = (flow_score * depth_score * inside).astype(np.float32)

        all_points.append(coords)
        all_visible.append(visible)
        all_confidence.append(confidence)
        all_sources.append(np.full(len(query), camera_id, dtype=np.int64))
        all_names.append(np.full(len(query), camera_name))
        camera_reports.append(dict(
            camera=camera_name,
            tracks=int(len(query)),
            visible_fraction=float(visible.mean()),
            projected_fraction=float(inside.mean()),
            optical_flow_confidence_mean=float(flow_score.mean()),
            geometric_confidence_nonzero_fraction=float((confidence > 0).mean()),
            anchor_depth_support_median_pixels=float(np.median(query_fill)),
        ))

    points = np.concatenate(all_points, axis=1)
    visible = np.concatenate(all_visible, axis=1)
    confidence = np.concatenate(all_confidence, axis=1)
    source_camera = np.concatenate(all_sources)
    source_camera_names = np.concatenate(all_names)
    if not np.isfinite(points).all() or not np.isfinite(confidence).all():
        raise ValueError("merged tracks contain non-finite values")
    frame_camera_names = np.full(len(reference_frame_ids), "train-cameras")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        points_world=points,
        visible=visible,
        quality_weight=visible.astype(np.float32),
        geometric_confidence=confidence,
        model_times=model_times,
        reference_index=np.int32(reference_index),
        source_camera=source_camera,
        source_camera_names=source_camera_names,
        frame_ids=reference_frame_ids,
        frame_camera_names=frame_camera_names,
        query_frames=np.full(points.shape[1], reference_index, dtype=np.int32),
        reference_component=np.full(points.shape[1], -1, dtype=np.int64),
        camera_model=np.asarray(PANOPTIC_CAMERA_MODEL),
        world_scale=np.float32(reference_world_scale),
        confidence_version=np.int32(1),
    )
    report = dict(
        scene=dataset.name,
        camera_model=PANOPTIC_CAMERA_MODEL,
        world_scale=float(reference_world_scale),
        confidence_version=1,
        frame_count=int(len(model_times)),
        reference_index=int(reference_index),
        track_count=int(points.shape[1]),
        source_cameras=sorted(expected_cameras),
        confidence_mean=float(confidence.mean()),
        confidence_nonzero_fraction=float((confidence > 0).mean()),
        confidence_source="TAPIP visibility, calibrated source-camera reprojection, per-frame train-RGB optical-flow forward/backward consistency, and reference depth support",
        RGB_policy="training cameras from train_meta.json only; test_meta.json and test RGB are never opened",
        cross_view_policy="retain camera observations separately; no cross-view trajectory averaging",
        cameras=camera_reports,
    )
    output.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "cameras"},
                     ensure_ascii=False, indent=2))
    print("Saved train-only Panoptic motion prior to {}".format(output.resolve()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-index", type=int, default=74)
    args = parser.parse_args()
    merge(args.input_dir, args.result_dir, args.dataset, args.output, args.reference_index)


if __name__ == "__main__":
    main()
