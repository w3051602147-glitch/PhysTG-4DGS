"""Create confidence-weighted motion tracks from train-only TAPIP observations."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.hyper_geometry import CAMERA_MODEL, project_rectified


def normalize_tracks(coords, visible, frame_count):
    coords = np.asarray(coords, dtype=np.float32)
    visible = np.asarray(visible, dtype=bool)
    if coords.ndim == 4 and coords.shape[0] == 1:
        coords = coords[0]
    if visible.ndim == 3 and visible.shape[0] == 1:
        visible = visible[0]
    if coords.ndim == 2 and frame_count == 1 and coords.shape[-1] == 3:
        coords = coords[None]
    if visible.ndim == 1 and frame_count == 1:
        visible = visible[None]
    if coords.ndim != 3 or coords.shape[0] != frame_count or coords.shape[-1] != 3:
        raise ValueError("TAPIP coords must have shape [T, M, 3]")
    if visible.shape != coords.shape[:2]:
        raise ValueError("TAPIP visibility shape does not match coordinates")
    valid = np.isfinite(coords).all(axis=-1)
    visible &= valid
    coords = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
    return coords, visible


def flow_confidence(first, second, start, expected):
    if not len(start):
        return np.empty(0, np.float32)
    args = dict(winSize=(21, 21), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .01))
    initial = np.ascontiguousarray(start, np.float32).reshape(-1, 1, 2)
    end, ok, _ = cv2.calcOpticalFlowPyrLK(first, second, initial, None, **args)
    if end is None or ok is None:
        return np.zeros(len(start), np.float32)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(second, first, end, None, **args)
    if back is None or reverse is None:
        return np.zeros(len(start), np.float32)
    residual = np.linalg.norm(end[:, 0] - expected, axis=-1)
    fb = np.linalg.norm(back[:, 0] - start, axis=-1)
    good = (ok[:, 0].astype(bool) & reverse[:, 0].astype(bool)
            & np.isfinite(residual) & np.isfinite(fb) & (residual <= 12) & (fb <= 2))
    confidence = np.exp(-.5*(residual/4)**2 - .5*(fb/1.)**2)
    return np.where(good, confidence, 0).astype(np.float32)


def prepare(input_path, result_path, output_path):
    input_path, result_path, output_path = map(Path, (input_path, result_path, output_path))
    if output_path.exists():
        raise FileExistsError(str(output_path))
    with np.load(input_path, allow_pickle=False) as source:
        video = np.asarray(source["video"], dtype=np.uint8)
        depths = np.asarray(source["depths"], dtype=np.float32)
        fill = np.asarray(source["fill_distance"], dtype=np.float32)
        intrinsics = np.asarray(source["intrinsics"], dtype=np.float32)
        extrinsics = np.asarray(source["extrinsics"], dtype=np.float32)
        times = np.asarray(source["model_times"], dtype=np.float32)
        frame_ids = np.asarray(source["frame_ids"])
        camera_names = np.asarray(source["camera_names"])
        camera_model = str(source["camera_model"].item())
    if camera_model != CAMERA_MODEL:
        raise ValueError("train-only TAPIP inputs must use rectified_v2 geometry")
    frame_count, height, width = video.shape[:3]
    if (depths.shape != (frame_count, height, width) or fill.shape != depths.shape
            or intrinsics.shape != (frame_count, 3, 3)
            or extrinsics.shape != (frame_count, 4, 4)
            or times.shape != (frame_count,) or frame_ids.shape != (frame_count,)
            or camera_names.shape != (frame_count,) or np.any(np.diff(times) <= 0)):
        raise ValueError("train-only TAPIP input metadata has inconsistent shapes or times")

    with np.load(result_path, allow_pickle=False) as tracked:
        if "coords" not in tracked or "visibs" not in tracked or "video" not in tracked:
            raise ValueError("TAPIP result must include coords, visibs and video")
        if int(tracked["video"].shape[0]) != frame_count:
            raise ValueError("TAPIP result frame count differs from train-only input")
        coords, visible = normalize_tracks(tracked["coords"], tracked["visibs"], frame_count)
        query_points = np.asarray(tracked["query_points"], dtype=np.float32) if "query_points" in tracked else None
    track_count = coords.shape[1]
    if query_points is not None:
        query_points = np.squeeze(query_points)
        if query_points.ndim == 1:
            query_points = query_points[None]
        if query_points.ndim != 2 or query_points.shape[0] != track_count:
            query_points = None

    uv, z = [], []
    for index in range(frame_count):
        xy, depth = project_rectified(coords[index], intrinsics[index], extrinsics[index])
        uv.append(xy)
        z.append(depth)
    uv, z = np.asarray(uv), np.asarray(z)
    inside = ((uv[..., 0] >= 4) & (uv[..., 0] < width-4)
              & (uv[..., 1] >= 4) & (uv[..., 1] < height-4)
              & (z > .01) & visible)

    grayscale = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in video]
    evidence = np.zeros((frame_count, track_count), dtype=np.float32)
    count = np.zeros_like(evidence)
    camera_frames = {}
    for index, camera in enumerate(camera_names.tolist()):
        camera_frames.setdefault(str(camera), []).append(index)
    for indices in camera_frames.values():
        for left, right in zip(indices[:-1], indices[1:]):
            good = inside[left] & inside[right]
            track_ids = np.flatnonzero(good)
            confidence = flow_confidence(
                grayscale[left], grayscale[right], uv[left, good], uv[right, good])
            evidence[left, track_ids] += confidence
            evidence[right, track_ids] += confidence
            count[left] += 1
            count[right] += 1
    evidence /= np.maximum(count, 1)

    safe_uv = np.nan_to_num(uv, nan=0.0, posinf=0.0, neginf=0.0)
    safe_uv[..., 0] = np.clip(safe_uv[..., 0], 0, width-1)
    safe_uv[..., 1] = np.clip(safe_uv[..., 1], 0, height-1)
    rounded = np.rint(safe_uv).astype(np.int32)
    fill_distance = fill[np.arange(frame_count)[:, None], rounded[..., 1], rounded[..., 0]]
    depth_confidence = .5 * np.exp(-.5*(fill_distance/8.)**2)
    quality = (evidence * depth_confidence * inside).astype(np.float32)

    query_frames = (np.rint(query_points[:, 0]).astype(np.int32)
                    if query_points is not None and query_points.shape[1] >= 1
                    else np.zeros(track_count, dtype=np.int32))
    source_camera_names = np.full(track_count, str(camera_names[0]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        points_world=coords,
        visible=visible,
        quality_weight=visible.astype(np.float32),
        geometric_confidence=quality,
        model_times=times,
        reference_index=np.int32(0),
        source_camera=np.zeros(track_count, dtype=np.int32),
        source_camera_names=source_camera_names,
        frame_ids=frame_ids,
        frame_camera_names=camera_names,
        query_frames=query_frames,
        reference_component=np.full(track_count, -1, dtype=np.int64),
        camera_model=np.asarray(CAMERA_MODEL),
        confidence_version=np.int32(3),
    )
    report = dict(
        camera_model=CAMERA_MODEL,
        confidence_version=3,
        confidence_shape=list(quality.shape),
        confidence_mean=float(quality.mean()),
        nonzero_fraction=float((quality > 0).mean()),
        rgb_policy="train_ids only",
        validation_rgb_used=False,
        confidence_source="same-camera temporal optical-flow consistency plus static-PLY depth support",
        stereo_confidence_used=False,
        frame_ids=frame_ids.tolist(),
        camera_names=camera_names.tolist(),
        tracks=track_count,
    )
    output_path.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("frame_ids", "camera_names")}, ensure_ascii=False, indent=2))
    print("Saved train-only motion prior to {}".format(output_path.resolve()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.input, args.result, args.output)


if __name__ == "__main__":
    main()
