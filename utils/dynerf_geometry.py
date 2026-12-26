"""Camera and train-only motion-prior contracts for Neural 3D Video."""
from pathlib import Path

import numpy as np


DYNERF_CAMERA_MODEL = "dynerf_pinhole_v1"


def dynerf_camera_names(dataset_path):
    names = sorted(path.stem for path in Path(dataset_path).glob("cam*.mp4"))
    if not names:
        raise ValueError("DyNeRF camera order requires cam*.mp4 files")
    return names


def dynerf_split_camera_names(dataset_path, eval_index=0):
    names = dynerf_camera_names(dataset_path)
    if not 0 <= eval_index < len(names):
        raise ValueError("DyNeRF eval camera index is out of range")
    return names[:eval_index] + names[eval_index + 1:], names[eval_index]


def validate_dynerf_motion_prior(path, train_camera_names, heldout_camera_name,
                                expected_times):
    train_camera_names = list(map(str, train_camera_names))
    expected_cameras = sorted(set(train_camera_names))
    expected_times = np.asarray(expected_times, dtype=np.float32)
    if (not expected_cameras or len(expected_cameras) != len(train_camera_names)
            or heldout_camera_name in expected_cameras):
        raise ValueError("invalid DyNeRF train/test camera split")
    if (expected_times.ndim != 1 or not len(expected_times)
            or not np.isfinite(expected_times).all() or np.any(np.diff(expected_times) <= 0)):
        raise ValueError("DyNeRF training timestamps must be a finite increasing vector")

    with np.load(path, allow_pickle=False) as data:
        required = (
            "points_world", "visible", "quality_weight", "geometric_confidence", "model_times",
            "frame_ids", "reference_index", "camera_model", "source_camera",
            "source_camera_names", "excluded_test_camera", "rgb_policy",
            "validation_rgb_used",
        )
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError("DyNeRF motion prior is missing: " + ", ".join(missing))
        if str(data["camera_model"].item()) != DYNERF_CAMERA_MODEL:
            raise ValueError("DyNeRF motion prior camera model does not match the renderer")
        if str(data["excluded_test_camera"].item()) != str(heldout_camera_name):
            raise ValueError("DyNeRF motion prior was prepared with a different held-out camera")
        if bool(data["validation_rgb_used"].item()):
            raise ValueError("DyNeRF motion prior reports validation RGB use")
        if "training" not in str(data["rgb_policy"].item()).lower():
            raise ValueError("DyNeRF motion prior does not declare a train-only RGB policy")

        points = np.asarray(data["points_world"], dtype=np.float32)
        visible = np.asarray(data["visible"], dtype=bool)
        quality = np.asarray(data["quality_weight"], dtype=np.float32)
        confidence = np.asarray(data["geometric_confidence"], dtype=np.float32)
        times = np.asarray(data["model_times"], dtype=np.float32)
        frame_ids = np.asarray(data["frame_ids"]).astype(str).reshape(-1)
        source_ids = np.asarray(data["source_camera"], dtype=np.int64).reshape(-1)
        source_names = np.asarray(data["source_camera_names"]).astype(str).reshape(-1)
        reference_index = int(data["reference_index"].item())

    if (points.ndim != 3 or points.shape[-1] != 3 or not points.shape[1]
            or visible.shape != points.shape[:2] or quality.shape != points.shape[:2]
            or confidence.shape != points.shape[:2]
            or times.shape != (points.shape[0],) or len(frame_ids) != len(times)
            or source_ids.shape != (points.shape[1],) or source_names.shape != source_ids.shape
            or not 0 <= reference_index < len(times)):
        raise ValueError("DyNeRF motion prior arrays have inconsistent shapes")
    if reference_index != 0:
        raise ValueError("DyNeRF train-only tracks must use frame 0 as their reference geometry")
    if (not np.isfinite(points).all() or not np.isfinite(quality).all()
            or not np.isfinite(confidence).all()
            or np.any(quality < 0) or np.any(quality > 1)
            or not np.isfinite(times).all() or np.any(confidence < 0)
            or np.any(confidence > 1) or np.any(confidence[~visible] != 0)
            or np.any(quality[~visible] != 0)
            or not np.allclose(quality, confidence, atol=1e-7, rtol=0)
            or np.any(np.diff(times) <= 0)):
        raise ValueError("DyNeRF motion prior contains invalid or inconsistent confidence values")
    if times.shape != expected_times.shape or not np.allclose(times, expected_times, atol=1e-6, rtol=0):
        raise ValueError("DyNeRF motion-prior timestamps do not match training frames")
    try:
        frame_numbers = np.asarray([int(value) for value in frame_ids], dtype=np.int64)
    except ValueError as error:
        raise ValueError("DyNeRF prior frame_ids must be numeric frame indices") from error
    if not np.array_equal(frame_numbers, np.arange(len(times))):
        raise ValueError("DyNeRF prior frame_ids must cover training frames in order")

    if set(source_names.tolist()) != set(expected_cameras):
        raise ValueError("DyNeRF prior source cameras must equal the training camera set")
    if np.any(source_ids < 0) or np.any(source_ids >= len(expected_cameras)):
        raise ValueError("DyNeRF prior source_camera index is out of range")
    if not np.array_equal(np.asarray(expected_cameras)[source_ids], source_names):
        raise ValueError("DyNeRF prior source_camera indices disagree with source_camera_names")
    if confidence.max(initial=0) <= 0:
        raise ValueError("DyNeRF motion prior has no nonzero geometric confidence")
