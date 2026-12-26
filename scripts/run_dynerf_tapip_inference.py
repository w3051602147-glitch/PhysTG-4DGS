"""Run TAPIP once over the prepared DyNeRF training-camera inputs."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAPIP_ROOT = ROOT / "track" / "TAPIP3D-main"


def write_status(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--tapip-root", type=Path, default=DEFAULT_TAPIP_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--num-iters", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    result_dir = args.result_dir.resolve()
    tapip_root = args.tapip_root.resolve()
    checkpoint = (args.checkpoint if args.checkpoint is not None else (tapip_root / "checkpoints" / "tapip3d_final.pth")).resolve()
    for path in (input_dir / "manifest.json", tapip_root / "inference.py", checkpoint):
        if not path.is_file():
            raise FileNotFoundError(str(path))
    if not torch.cuda.is_available():
        raise RuntimeError("TAPIP inference requires CUDA")

    manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("test_rgb_decoded") is not False:
        raise ValueError("TAPIP inputs are not certified as train-camera only")
    expected_names = [item["camera"] for item in manifest["train_cameras"]]
    inputs = sorted(input_dir.glob("*.npz"))
    if [path.stem for path in inputs] != expected_names:
        raise ValueError("TAPIP input files do not exactly match the train-camera manifest")

    sys.path.insert(0, str(tapip_root))
    spec = importlib.util.spec_from_file_location("tapip_inference_entry", tapip_root / "inference.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    from utils.inference_utils import inference, load_model

    model = load_model(str(checkpoint)).to("cuda").eval()
    inference_resolution = tuple(map(int, model.image_size))
    if inference_resolution != (384, 512):
        raise ValueError("TAPIP checkpoint resolution {} differs from prepared RGB-D inputs".format(
            inference_resolution))
    model.set_image_size(inference_resolution)
    result_dir.mkdir(parents=True, exist_ok=True)
    status_path = result_dir / "status.json"
    status = dict(status="running", complete=[], current=None, total=len(inputs))
    write_status(status_path, status)

    for ordinal, input_path in enumerate(inputs, 1):
        result_path = result_dir / (input_path.stem + ".result.npz")
        if result_path.exists() and args.resume:
            with np.load(result_path, allow_pickle=False) as result:
                if int(result["frame_count"].item()) != int(manifest["frame_count"]):
                    raise ValueError("existing result has the wrong frame count: {}".format(result_path))
            status["complete"].append(input_path.stem)
            continue
        if result_path.exists():
            raise FileExistsError(str(result_path))

        status["current"] = input_path.stem
        write_status(status_path, status)
        started = time.time()
        with np.load(input_path, allow_pickle=False) as data:
            if str(data["camera_model"].item()) != "dynerf_pinhole_v1":
                raise ValueError("wrong camera model in {}".format(input_path.name))
            if "depths" not in data or "intrinsics" not in data or "extrinsics" not in data:
                raise ValueError("{} is missing prepared geometry".format(input_path.name))
            if "query_point" in data:
                raise ValueError("query points must be generated from this camera's frame-0 depth")
            frame_count = int(data["video"].shape[0])
            if frame_count != int(manifest["frame_count"]):
                raise ValueError("frame count mismatch in {}".format(input_path.name))

        resolution = tuple(map(int, model.image_size))
        video, depths, intrinsics, extrinsics, query_points, _ = entry.prepare_inputs(
            str(input_path), resolution, support_grid_size=0,
            num_threads=8, device="cuda")
        if video.shape[0] != frame_count or not len(query_points):
            raise ValueError("TAPIP prepared no valid frame-0 queries for {}".format(input_path.name))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            coords, visible = inference(
                model=model,
                video=video,
                depths=depths,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                query_point=query_points,
                num_iters=args.num_iters,
                grid_size=0,
                vis_threshold=0.9,
            )
        coords = coords.detach().float().cpu().numpy()
        visible = visible.detach().cpu().numpy().astype(bool)
        query_points = query_points.detach().float().cpu().numpy()
        if coords.ndim == 4 and coords.shape[0] == 1:
            coords = coords[0]
        if visible.ndim == 3 and visible.shape[0] == 1:
            visible = visible[0]
        if query_points.ndim == 3 and query_points.shape[0] == 1:
            query_points = query_points[0]
        if (coords.ndim != 3 or coords.shape[0] != frame_count or coords.shape[-1] != 3
                or visible.shape != coords.shape[:2] or query_points.shape != (coords.shape[1], 4)):
            raise ValueError("unexpected TAPIP result dimensions for {}".format(input_path.name))

        temporary = result_path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream, coords=coords, visibs=visible, query_points=query_points,
                frame_count=np.int32(frame_count), camera_name=np.asarray(input_path.stem),
                camera_model=np.asarray("dynerf_pinhole_v1"),
                resolution=np.asarray([resolution[1], resolution[0]], np.int32),
            )
        temporary.replace(result_path)
        status["complete"].append(input_path.stem)
        status["current"] = None
        write_status(status_path, status)
        print("[{}/{}] {} tracks={} visible={:.3f} elapsed={:.1f}s".format(
            ordinal, len(inputs), input_path.stem, coords.shape[1], float(visible.mean()),
            time.time() - started), flush=True)
        del video, depths, intrinsics, extrinsics, query_points, coords, visible
        torch.cuda.empty_cache()

    status.update(status="completed", current=None)
    write_status(status_path, status)


if __name__ == "__main__":
    main()
