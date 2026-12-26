"""Run TAPIP3D on per-camera, train-only Panoptic sequences."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAPIP_ROOT = ROOT / "track" / "TAPIP3D-main"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--tapip-root", type=Path, default=DEFAULT_TAPIP_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--camera", action="append", default=[])
    parser.add_argument("--num-iters", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    tapip_root = args.tapip_root.resolve()
    sys.path.insert(0, str(tapip_root))
    from utils.inference_utils import inference, load_model

    if not torch.cuda.is_available():
        raise RuntimeError("TAPIP inference requires CUDA")
    checkpoint = (args.checkpoint if args.checkpoint is not None else (tapip_root / "checkpoints" / "tapip3d_final.pth")).resolve()
    model = load_model(str(checkpoint)).to("cuda").eval()
    model.set_eval_mode("raw")
    args.result_dir.mkdir(parents=True, exist_ok=True)
    inputs = sorted(args.input_dir.glob("*.npz"))
    if args.camera:
        requested = set(args.camera)
        inputs = [path for path in inputs if path.stem in requested]
        found = {path.stem for path in inputs}
        if found != requested:
            raise FileNotFoundError("missing camera inputs: {}".format(sorted(requested - found)))
    if not inputs:
        raise FileNotFoundError("no per-camera TAPIP input NPZ files found")

    for ordinal, input_path in enumerate(inputs, 1):
        result_path = args.result_dir / (input_path.stem + ".result.npz")
        if result_path.exists() and args.resume:
            print("[{}/{}] reuse {}".format(ordinal, len(inputs), result_path), flush=True)
            continue
        if result_path.exists():
            raise FileExistsError(str(result_path))
        print("[{}/{}] TAPIP {}".format(ordinal, len(inputs), input_path.stem), flush=True)
        with np.load(input_path, allow_pickle=False) as data:
            video = np.asarray(data["video"], dtype=np.uint8)
            depths = np.asarray(data["depths"], dtype=np.float32)
            intrinsics = np.asarray(data["intrinsics"], dtype=np.float32)
            extrinsics = np.asarray(data["extrinsics"], dtype=np.float32)
            query_point = np.asarray(data["query_point"], dtype=np.float32)
            camera_model = str(data["camera_model"].item())
        if camera_model != "rectified_v2":
            raise ValueError("TAPIP input camera_model must be rectified_v2")
        if (video.ndim != 4 or video.shape[-1] != 3 or video.shape[1] <= 0 or video.shape[2] <= 0
                or depths.shape != video.shape[:3] or intrinsics.shape != (len(video), 3, 3)
                or extrinsics.shape != (len(video), 4, 4) or query_point.ndim != 2
                or query_point.shape[1] != 4 or not len(query_point)):
            raise ValueError("invalid TAPIP input shapes for {}".format(input_path.name))
        device = torch.device("cuda")
        video_tensor = torch.from_numpy(video).permute(0, 3, 1, 2).to(device=device).float().div_(255)
        depth_tensor = torch.from_numpy(depths).to(device=device)
        intrinsics_tensor = torch.from_numpy(intrinsics).to(device=device)
        extrinsics_tensor = torch.from_numpy(extrinsics).to(device=device)
        query_tensor = torch.from_numpy(query_point).to(device=device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            coords, visible = inference(
                model=model,
                video=video_tensor,
                depths=depth_tensor,
                intrinsics=intrinsics_tensor,
                extrinsics=extrinsics_tensor,
                query_point=query_tensor,
                num_iters=args.num_iters,
                grid_size=0,
                vis_threshold=0.9,
            )
        coords_np = coords.detach().float().cpu().numpy()
        visible_np = visible.detach().cpu().numpy().astype(bool)
        if coords_np.ndim == 2:
            coords_np = coords_np[None]
        if visible_np.ndim == 1:
            visible_np = visible_np[None]
        if coords_np.shape != (len(video), len(query_point), 3) or visible_np.shape != coords_np.shape[:2]:
            raise ValueError("TAPIP returned unexpected output shapes {} and {}".format(
                coords_np.shape, visible_np.shape))
        np.savez_compressed(
            result_path,
            coords=coords_np,
            visibs=visible_np,
            query_points=query_point,
            camera_name=input_path.stem,
            resolution=np.asarray([video.shape[2], video.shape[1]], np.int32),
        )
        print("saved {} visible_fraction={:.4f}".format(
            result_path, float(visible_np.mean())), flush=True)
        del video_tensor, depth_tensor, intrinsics_tensor, extrinsics_tensor, query_tensor
        del coords, visible, coords_np, visible_np
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
