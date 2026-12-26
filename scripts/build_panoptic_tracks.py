"""Scene-agnostic train-only TAPIP3D motion prior builder for CMU Panoptic."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.panoptic_geometry import panoptic_split_camera_names


DEFAULT_DATA_ROOT = ROOT / "data" / "panoptic"
DEFAULT_TAPIP_ROOT = ROOT / "track" / "TAPIP3D-main"
DEFAULT_TAPIP_PYTHON = Path(sys.executable)
DEFAULT_TAPIP_CKPT = DEFAULT_TAPIP_ROOT / "checkpoints" / "tapip3d_final.pth"


def run_cmd(cmd):
    print("[CMD]", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([str(c) for c in cmd], cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError("Command failed ({}): {}".format(proc.returncode, cmd))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-index", type=int, default=74)
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--world-scale", type=float, default=0.01)
    parser.add_argument("--depth-dir", type=Path, default=None)
    parser.add_argument("--tapip-python", type=Path, default=DEFAULT_TAPIP_PYTHON)
    parser.add_argument("--tapip-root", type=Path, default=DEFAULT_TAPIP_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_TAPIP_CKPT)
    parser.add_argument("--num-iters", type=int, default=6)
    parser.add_argument("--query-mode", choices=("uniform", "motion_guided"), default="uniform")
    parser.add_argument("--fg-fraction", type=float, default=0.7)
    parser.add_argument("--fg-diff-threshold", type=float, default=14.0)
    parser.add_argument("--bleed-max-depth", type=float, default=0.15)
    parser.add_argument("--cleanup-work", action="store_true")
    args = parser.parse_args()

    dataset = args.dataset if args.dataset is not None else (args.data_root / args.scene)
    dataset = dataset.resolve()
    train_cameras, _ = panoptic_split_camera_names(dataset)

    work_dir = args.work_dir.resolve()
    input_dir = work_dir / "inputs"
    result_dir = work_dir / "results"
    input_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[1/3] Preparing {len(train_cameras)} train-camera TAPIP inputs for {dataset.name} (scale={args.world_scale})...", flush=True)
    for cam in train_cameras:
        out_npz = input_dir / (cam + ".npz")
        if out_npz.is_file():
            continue
        cmd = [
            sys.executable, "-B", "scripts/prepare_panoptic_tapip_input.py",
            "--dataset", str(dataset),
            "--camera", cam,
            "--output", str(out_npz),
            "--reference-index", str(args.reference_index),
            "--grid-size", str(args.grid_size),
            "--world-scale", str(args.world_scale),
            "--query-mode", str(args.query_mode),
            "--fg-fraction", str(args.fg_fraction),
            "--fg-diff-threshold", str(args.fg_diff_threshold),
            "--bleed-max-depth", str(args.bleed_max_depth),
        ]
        if args.depth_dir is not None:
            cmd += ["--depth-dir", str(args.depth_dir.resolve())]
        run_cmd(cmd)

    print(f"[2/3] Running TAPIP3D inference ({len(train_cameras)} cameras)...", flush=True)
    run_cmd([
        args.tapip_python, "-B", "scripts/run_panoptic_tapip_inference.py",
        "--input-dir", str(input_dir),
        "--result-dir", str(result_dir),
        "--tapip-root", str(args.tapip_root.resolve()),
        "--checkpoint", str(args.checkpoint.resolve()),
        "--num-iters", str(args.num_iters),
        "--resume",
    ])

    print("[3/3] Merging per-camera tracks & computing train-only optical-flow confidence...", flush=True)
    output = args.output.resolve()
    if output.exists():
        output.unlink()
    run_cmd([
        sys.executable, "-B", "scripts/merge_panoptic_tapip_tracks.py",
        "--input-dir", str(input_dir),
        "--result-dir", str(result_dir),
        "--dataset", str(dataset),
        "--output", str(output),
        "--reference-index", str(args.reference_index),
    ])
    print(f"Done in {time.time() - t0:.1f}s -> {output}", flush=True)
    if args.cleanup_work:
        shutil.rmtree(work_dir, ignore_errors=True)
        print("Cleaned up intermediate work dir:", work_dir, flush=True)


if __name__ == "__main__":
    main()
