"""Build per-training-camera TAPIP RGB-D inputs for Neural 3D Video (DyNeRF)."""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.dynerf_geometry import DYNERF_CAMERA_MODEL

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def numeric_frame_paths(image_dir, frame_count):
    paths = [path for path in image_dir.iterdir()
             if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    indexed = {}
    for path in paths:
        if not re.fullmatch(r"\d+", path.stem):
            raise ValueError("DyNeRF frame names must have numeric stems: {}".format(path))
        index = int(path.stem)
        if index in indexed:
            raise ValueError("duplicate DyNeRF frame index {} in {}".format(index, image_dir))
        indexed[index] = path
    expected = set(range(frame_count))
    if set(indexed) != expected:
        missing = sorted(expected - set(indexed))
        unexpected = sorted(set(indexed) - expected)
        raise ValueError("{} must contain frames 0..{}; missing={}, unexpected={}".format(
            image_dir, frame_count - 1, missing[:8], unexpected[:8]))
    return [indexed[index] for index in range(frame_count)]


def load_camera_records(dataset, frame_count, eval_index):
    video_paths = sorted(dataset.glob("cam*.mp4"), key=lambda path: path.name)
    poses_bounds = np.load(dataset / "poses_bounds.npy")
    if poses_bounds.ndim != 2 or poses_bounds.shape[1] != 17:
        raise ValueError("poses_bounds.npy must have shape [cameras, 17]")
    if len(video_paths) != len(poses_bounds):
        raise ValueError("sorted cam*.mp4 count ({}) differs from poses_bounds camera count ({})".format(
            len(video_paths), len(poses_bounds)))
    if not 0 <= eval_index < len(video_paths):
        raise ValueError("eval-index {} is outside the {}-camera sequence".format(
            eval_index, len(video_paths)))

    poses = poses_bounds[:, :-2].reshape(-1, 3, 5)
    records = []
    for index, video_path in enumerate(video_paths):
        camera_name = video_path.stem
        image_dir = dataset / camera_name / "images"
        if not image_dir.is_dir():
            raise FileNotFoundError("missing extracted image directory {}".format(image_dir))
        frames = numeric_frame_paths(image_dir, frame_count)
        records.append(dict(
            index=index,
            name=camera_name,
            frames=frames,
            pose=poses[index],
            is_test=index == eval_index,
        ))
    return records


def camera_geometry(pose, width, height):
    source_height, source_width, focal = map(float, pose[:, -1])
    if min(source_height, source_width, focal) <= 0 or min(width, height) <= 1:
        raise ValueError("invalid DyNeRF image or focal dimensions")

    # Match the LLFF-to-4DGS pose conversion used by Neural3D_NDC_Dataset.
    pose_c2w = np.concatenate((pose[:, 1:2], -pose[:, :1], pose[:, 2:4]), axis=1)
    camera_rotation = -pose_c2w[:, :3]
    camera_rotation[:, 0] *= -1
    camera_translation = -pose_c2w[:, 3].dot(camera_rotation)
    world_to_camera = np.eye(4, dtype=np.float32)
    world_to_camera[:3, :3] = camera_rotation.T
    world_to_camera[:3, 3] = camera_translation

    fx = focal * (width - 1) / (source_width - 1)
    fy = focal * (height - 1) / (source_height - 1)
    intrinsics = np.asarray([
        [fx, 0, (width - 1) / 2],
        [0, fy, (height - 1) / 2],
        [0, 0, 1],
    ], dtype=np.float32)
    return intrinsics, world_to_camera


def zbuffer_world_points(points, intrinsics, world_to_camera, height, width):
    from scipy.ndimage import distance_transform_edt

    camera_points = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    homogeneous = camera_points @ intrinsics.T
    depth = camera_points[:, 2]
    uv = homogeneous[:, :2] / np.maximum(homogeneous[:, 2:3], 1e-8)
    pixels = np.rint(uv).astype(np.int32)
    valid = ((depth > 0.01) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
             & (pixels[:, 1] >= 0) & (pixels[:, 1] < height))
    zbuffer = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(zbuffer, pixels[valid, 1] * width + pixels[valid, 0], depth[valid])
    zbuffer = zbuffer.reshape(height, width)
    measured = np.isfinite(zbuffer)
    if not measured.any():
        raise ValueError("points3D_downsample2.ply has no visible points in a training camera")
    fill_distance, nearest = distance_transform_edt(~measured, return_indices=True)
    filled = zbuffer[tuple(nearest)]
    return filled.astype(np.float32), fill_distance.astype(np.float32), float(measured.mean())


def load_point_cloud(path):
    from plyfile import PlyData

    vertex = PlyData.read(str(path))["vertex"]
    points = np.stack([vertex[axis] for axis in ("x", "y", "z")], axis=1).astype(np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("{} must contain finite xyz vertices".format(path))
    return points


def build_inputs(dataset, output, eval_index=0, frame_count=300,
                 width=512, height=384, point_cloud=None):
    dataset = Path(dataset).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(str(output))
    if frame_count < 2 or width < 2 or height < 2:
        raise ValueError("frame count and output dimensions must be at least 2")

    records = load_camera_records(dataset, frame_count, eval_index)
    train_records = [record for record in records if not record["is_test"]]
    if not train_records:
        raise ValueError("the selected split contains no training cameras")
    if point_cloud is None:
        point_cloud = load_point_cloud(dataset / "points3D_downsample2.ply")
    point_cloud = np.asarray(point_cloud, dtype=np.float32)
    if point_cloud.ndim != 2 or point_cloud.shape[1] != 3 or not np.isfinite(point_cloud).all():
        raise ValueError("point_cloud must be a finite [N, 3] array")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".{}-".format(output.name), dir=output.parent) as staging:
        staging = Path(staging)
        reports = []
        times = np.arange(frame_count, dtype=np.float32) / float(frame_count)
        for record in train_records:
            intrinsics, world_to_camera = camera_geometry(record["pose"], width, height)
            depths, fill_distance, measured_fraction = zbuffer_world_points(
                point_cloud, intrinsics, world_to_camera, height, width)

            frames = []
            source_size = None
            for image_path in record["frames"]:
                bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError("could not decode training RGB {}".format(image_path))
                source_height, source_width = bgr.shape[:2]
                if source_size is None:
                    source_size = (source_width, source_height)
                    pose_height, pose_width = record["pose"][:, -1][:2]
                    if abs(source_width / source_height - pose_width / pose_height) > 1e-3:
                        raise ValueError("{} aspect ratio disagrees with poses_bounds.npy".format(image_path))
                elif (source_width, source_height) != source_size:
                    raise ValueError("{} resolution changes within camera sequence".format(image_path))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
                frames.append(resized)

            video = np.stack(frames).astype(np.uint8)
            camera_intrinsics = np.broadcast_to(
                intrinsics, (frame_count, 3, 3)).copy()
            camera_extrinsics = np.broadcast_to(
                world_to_camera, (frame_count, 4, 4)).copy()
            depth_sequence = np.broadcast_to(
                depths, (frame_count, height, width)).copy()
            fill_sequence = np.broadcast_to(
                fill_distance, (frame_count, height, width)).copy()
            camera_names = np.full(frame_count, record["name"])
            frame_ids = np.asarray([path.stem for path in record["frames"]])
            output_path = staging / (record["name"] + ".npz")
            np.savez_compressed(
                output_path,
                video=video,
                depths=depth_sequence,
                fill_distance=fill_sequence,
                intrinsics=camera_intrinsics,
                extrinsics=camera_extrinsics,
                model_times=times,
                frame_ids=frame_ids,
                camera_names=camera_names,
                camera_model=np.asarray(DYNERF_CAMERA_MODEL),
                rgb_policy=np.asarray("training cameras only"),
            )
            reports.append(dict(
                camera=record["name"],
                frame_count=frame_count,
                rgb_resolution=[width, height],
                depth_measured_fraction=measured_fraction,
                input_file=output_path.name,
            ))

        manifest = dict(
            dataset=str(dataset),
            camera_model=DYNERF_CAMERA_MODEL,
            camera_order="sorted cam*.mp4, matching Neural3D_NDC_Dataset",
            eval_index=eval_index,
            excluded_test_camera=records[eval_index]["name"],
            excluded_test_rgb_count=frame_count,
            rgb_policy="TAPIP inputs contain only non-test camera RGB",
            test_rgb_decoded=False,
            depth_source="points3D_downsample2.ply z-buffer; nearest-filled and approximate for dynamic content",
            time_definition="frame_index / frame_count",
            frame_count=frame_count,
            model_times=[float(times[0]), float(times[-1])],
            expected_tapip_resolution_factor=1,
            tapip_input_resolution=[width, height],
            train_cameras=reports,
        )
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if output.exists():
            raise FileExistsError(str(output))
        staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-index", type=int, default=0,
                        help="0-based held-out camera index in sorted cam*.mp4 order")
    parser.add_argument("--frame-count", type=int, default=300)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=384)
    args = parser.parse_args()
    manifest = build_inputs(args.dataset, args.output, args.eval_index,
                            args.frame_count, args.width, args.height)
    print(json.dumps({key: manifest[key] for key in (
        "camera_model", "excluded_test_camera", "train_cameras",
        "tapip_input_resolution", "depth_source")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
