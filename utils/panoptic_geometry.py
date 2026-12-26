import json
from pathlib import Path

import cv2
import numpy as np
import torch


PANOPTIC_CAMERA_MODEL = "rectified_v2"
PANOPTIC_RAW_CAMERA_MODEL = "raw_distorted_v3"
PANOPTIC_CALIBRATED_CAMERA_MODELS = (PANOPTIC_CAMERA_MODEL, PANOPTIC_RAW_CAMERA_MODEL)


def panoptic_initialization_paths(scene_path):
    """Resolve explicit initialization provenance, retaining older CMU layouts."""
    root = Path(scene_path).resolve()
    manifest_path = root / "initialization.json"
    if not manifest_path.is_file():
        alt_manifest = root / "initialization_train27.json"
        if not alt_manifest.is_file():
            return root / "points3D_train.ply", root / "colmap_init_hr", None
        manifest_path = alt_manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def member(key, default_rel=None):
        raw_val = manifest.get(key, default_rel)
        if raw_val is None:
            raise KeyError(key)
        value = Path(raw_val)
        target = (root / value).resolve()
        if value.is_absolute() or root not in target.parents:
            raise ValueError("CMU initialization paths must stay inside the dataset: " + key)
        return target

    cloud = member("point_cloud")
    colmap_root = member("colmap_root", "colmap_init_hr")
    return cloud, colmap_root, manifest


def panoptic_split_camera_names(scene_path):
    root = Path(scene_path)
    split = json.loads((root / "camera_split.json").read_text(encoding="utf-8"))
    train_names = sorted(str(name) for name in split["train_camera_names"])
    test_names = sorted(str(name) for name in split["test_camera_names"])
    if not train_names or not test_names or (set(train_names) & set(test_names)):
        raise ValueError("camera_split.json must define nonempty disjoint train/test camera lists")
    return train_names, test_names


def validate_panoptic_motion_prior(path, expected_train_cameras, expected_test_cameras,
                                   expected_times, expected_world_scale=None):
    with np.load(path, allow_pickle=False) as track_file:
        for field in ("points_world", "geometric_confidence", "visible", "model_times",
                      "source_camera", "source_camera_names", "reference_index", "camera_model"):
            if field not in track_file:
                raise ValueError("Panoptic motion prior is missing field: " + field)
        if str(track_file["camera_model"].item()) != PANOPTIC_CAMERA_MODEL:
            raise ValueError("Panoptic motion prior camera_model must be " + PANOPTIC_CAMERA_MODEL)
        track_times = np.asarray(track_file["model_times"], dtype=np.float32)
        expected_times = np.asarray(expected_times, dtype=np.float32)
        if track_times.shape != expected_times.shape or not np.allclose(track_times, expected_times, atol=1e-6, rtol=0):
            raise ValueError("Panoptic motion-prior times must match the training timestamps")
        track_cameras = set(np.asarray(track_file["source_camera_names"]).astype(str).tolist())
        expected_train = set(expected_train_cameras)
        expected_test = set(expected_test_cameras)
        if track_cameras & expected_test:
            raise ValueError("Panoptic motion prior contains held-out test cameras: " + str(sorted(track_cameras & expected_test)))
        if track_cameras != expected_train:
            raise ValueError("Panoptic TAPIP tracks must contain exactly the training cameras")
        if expected_world_scale is not None:
            prior_scale = float(np.asarray(track_file["world_scale"]).item()) if "world_scale" in track_file else 1.0
            if not np.isclose(prior_scale, float(expected_world_scale), rtol=1e-4, atol=1e-6):
                raise ValueError(
                    "Panoptic motion-prior world_scale ({}) disagrees with dataset panoptic_world_scale ({})".format(
                        prior_scale, expected_world_scale
                    )
                )


def raw_panoptic_camera(camera, width, height):
    """Keep source pixels and map a full-coverage pinhole render back to them."""
    from utils.hyper_geometry import raw_observation_projection

    source_k = np.asarray(camera["K"], dtype=np.float32)
    distortion = np.asarray(camera["distCoef"], dtype=np.float32)
    intrinsics, grid, signature, diagnostics = raw_observation_projection(
        source_k, distortion, height, width
    )
    return (source_k, distortion, intrinsics, torch.from_numpy(grid),
            ("panoptic",) + signature, diagnostics)


def load_panoptic_calibrations(scene_path):
    path = Path(scene_path) / "camera_params.json"
    calibration = json.loads(path.read_text(encoding="utf-8"))
    return {int(camera["camera_id"]): camera for camera in calibration["cameras"]}


def rectified_camera(camera, width, height):
    source_k = np.asarray(camera["K"], dtype=np.float64)
    distortion = np.asarray(camera["distCoef"], dtype=np.float64)
    size = (int(width), int(height))
    new_k, _ = cv2.getOptimalNewCameraMatrix(source_k, distortion, size, 0.0, size)
    map_x, map_y = cv2.initUndistortRectifyMap(
        source_k, distortion, None, new_k, size, cv2.CV_32FC1
    )
    valid = ((map_x >= 0) & (map_x < width - 1) &
             (map_y >= 0) & (map_y < height - 1))
    return source_k.astype(np.float32), distortion.astype(np.float32), new_k.astype(np.float32), valid


def rectify_panoptic_image(image, source_k, distortion, target_k):
    return cv2.undistort(image, source_k, distortion, None, target_k)


def load_panoptic_ground_truth(view):
    path = Path(view["ground_truth_path"])
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(str(path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if view.get("camera_model") == PANOPTIC_CAMERA_MODEL:
        image = rectify_panoptic_image(
            image, view["source_intrinsics"], view["distortion"], view["intrinsics"]
        )
    return torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0


def project_world(points, intrinsics, world_to_camera):
    points = np.asarray(points, dtype=np.float32)
    camera_points = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    projected = camera_points @ intrinsics.T
    uv = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-8)
    return uv, camera_points[:, 2]


def zbuffer_world_points(points, intrinsics, world_to_camera, height, width, min_depth=0.2):
    from scipy.ndimage import distance_transform_edt

    uv, depth = project_world(points, intrinsics, world_to_camera)
    finite = np.isfinite(depth) & np.isfinite(uv).all(axis=-1) & (depth > float(min_depth))
    pixels = np.zeros_like(uv, dtype=np.int32)
    pixels[finite] = np.rint(uv[finite]).astype(np.int32)
    valid = (finite & (pixels[:, 0] >= 0) & (pixels[:, 0] < width) &
             (pixels[:, 1] >= 0) & (pixels[:, 1] < height))
    zbuffer = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(zbuffer, pixels[valid, 1] * width + pixels[valid, 0], depth[valid])
    zbuffer = zbuffer.reshape(height, width)
    measured = np.isfinite(zbuffer)
    if not measured.any():
        raise ValueError("training point cloud has no visible points in a Panoptic camera")
    distance, nearest = distance_transform_edt(~measured, return_indices=True)
    return zbuffer[tuple(nearest)], distance.astype(np.float32), measured
