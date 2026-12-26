"""Build one calibrated TAPIP3D sequence from HyperNeRF train_ids only."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from plyfile import PlyData

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.hyper_geometry import calibration, rectify, CAMERA_MODEL


def select_training_observations(dataset):
    split = json.loads((dataset / "dataset.json").read_text(encoding="utf-8"))
    metadata = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
    all_ids = set(split["ids"])
    train_ids = list(split["train_ids"])
    validation_ids = set(split["val_ids"])
    if len(train_ids) != len(set(train_ids)) or not set(train_ids) <= all_ids:
        raise ValueError("train_ids must be unique members of dataset ids")
    if set(train_ids) & validation_ids:
        raise ValueError("train_ids and val_ids overlap")
    if not train_ids:
        raise ValueError("dataset has no training observations")

    max_warp = max(float(metadata[name]["warp_id"]) for name in split["ids"])
    if max_warp <= 0:
        raise ValueError("HyperNeRF max warp_id must be positive")
    observations = []
    for name in train_ids:
        camera_name = str(metadata[name]["camera_id"])
        observations.append((float(metadata[name]["warp_id"]), name, camera_name))
    observations.sort(key=lambda item: (item[0], item[1]))
    warp_ids = np.asarray([item[0] for item in observations], dtype=np.float64)
    if np.any(np.diff(warp_ids) <= 0):
        raise ValueError("train_ids must provide one observation at each strictly increasing warp_id")
    model_times = (warp_ids / max_warp).astype(np.float32)
    return split, observations, model_times


def zbuffer(points, k, ext, height, width):
    local = points @ ext[:3, :3].T + ext[:3, 3]
    pixels = local @ k.T
    safe_depth = np.where(local[:, 2:3] > .01, local[:, 2:3], 1.0)
    projected = pixels[:, :2] / safe_depth
    valid = ((local[:, 2] > .01) & (projected[:, 0] >= 0) & (projected[:, 0] < width)
             & (projected[:, 1] >= 0) & (projected[:, 1] < height))
    xy = np.rint(np.clip(projected, [0, 0], [width-1, height-1])).astype(np.int32)
    depth = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(depth, xy[valid, 1] * width + xy[valid, 0], local[valid, 2])
    depth = depth.reshape(height, width)
    measured = np.isfinite(depth)
    if not measured.any():
        raise ValueError("point cloud has no visible points in a training view")
    distance, indices = distance_transform_edt(~measured, return_indices=True)
    filled = depth[tuple(indices)]
    return filled, distance.astype(np.float16), float(measured.mean())


def prepare(dataset, output, image_scale=4):
    dataset = Path(dataset).resolve()
    output = Path(output).resolve()
    split, observations, model_times = select_training_observations(dataset)
    ply_path = dataset / "points3D_downsample2.ply"
    if ply_path.is_file():
        vertices = PlyData.read(str(ply_path))["vertex"]
        points = np.stack([vertices[axis] for axis in ("x", "y", "z")], axis=1).astype(np.float32)
        depth_source = "points3D_downsample2.ply z-buffer; approximate dynamic depth"
    else:
        points_path = dataset / "points.npy"
        if not points_path.is_file():
            raise FileNotFoundError("expected points3D_downsample2.ply or points.npy in {}".format(dataset))
        points = np.asarray(np.load(points_path), dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("points.npy must be a finite [N, 3] point array")
        depth_source = "points.npy z-buffer in camera world coordinates; approximate dynamic depth"

    output.mkdir(parents=True, exist_ok=True)
    input_path = output / "train_views.npz"
    report_path = output / "preparation.json"
    if input_path.exists() or report_path.exists():
        raise FileExistsError(str(input_path if input_path.exists() else report_path))

    videos, depths, supports, intrinsics, extrinsics = [], [], [], [], []
    coverage = []
    for _, name, _ in observations:
        rgb_path = dataset / "rgb" / ("{}x".format(image_scale)) / (name + ".png")
        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(str(rgb_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        k, distortion, ext = calibration(dataset, name, factor=image_scale)
        rectified, rectified_k, _ = rectify(rgb, k, distortion)
        height, width = rectified.shape[:2]
        depth, fill_distance, measured_fraction = zbuffer(
            points, rectified_k, ext, height, width)
        videos.append(rectified)
        depths.append(depth)
        supports.append(fill_distance)
        intrinsics.append(rectified_k)
        extrinsics.append(ext)
        coverage.append(measured_fraction)

    frame_ids = np.asarray([item[1] for item in observations])
    camera_names = np.asarray([item[2] for item in observations])
    np.savez_compressed(
        input_path,
        video=np.stack(videos).astype(np.uint8),
        depths=np.stack(depths).astype(np.float32),
        fill_distance=np.stack(supports).astype(np.float16),
        intrinsics=np.stack(intrinsics).astype(np.float32),
        extrinsics=np.stack(extrinsics).astype(np.float32),
        model_times=model_times,
        warp_ids=np.asarray([item[0] for item in observations], dtype=np.float32),
        frame_ids=frame_ids,
        camera_names=camera_names,
        camera_model=np.asarray(CAMERA_MODEL),
    )
    report = dict(
        camera_model=CAMERA_MODEL,
        observation_policy="train_ids RGB only",
        validation_rgb_read=False,
        frames=len(observations),
        frame_ids=frame_ids.tolist(),
        camera_names=camera_names.tolist(),
        model_times=model_times.tolist(),
        rgb_resolution=list(videos[0].shape[:2]),
        depth_source=depth_source,
        image_scale=image_scale,
        sparse_depth_coverage_mean=float(np.mean(coverage)),
        excluded_validation_images=len(split["val_ids"]),
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("frame_ids", "camera_names", "model_times")},
                     ensure_ascii=False, indent=2))
    print("Saved train-only TAPIP input to {}".format(input_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-scale", type=int, choices=(1, 2, 4, 8, 16), default=4)
    args = parser.parse_args()
    prepare(args.dataset, args.output, image_scale=args.image_scale)


if __name__ == "__main__":
    main()
