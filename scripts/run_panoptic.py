"""Scene-agnostic CMU Panoptic Paradigm B runner, config freezer, and region-aware evaluator."""
import argparse
import json
from pathlib import Path
from pprint import pformat
import subprocess
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DATA_ROOT = ROOT / "data" / "panoptic"
DEFAULT_TRAIN_PYTHON = Path(sys.executable)


def resolve_panoptic_config(scene_name, explicit_config=None):
    if explicit_config is not None:
        return Path(explicit_config).resolve()
    scene_cfg = ROOT / "arguments" / "panoptic" / "scenes" / f"{scene_name.lower()}.py"
    if scene_cfg.is_file():
        return scene_cfg
    return ROOT / "arguments" / "panoptic" / "default.py"


def freeze_experiment_config(config_path, destination):
    """Flatten _base_ inheritance so copied configs are self-contained."""
    from mmcv import Config
    config = Config.fromfile(str(config_path))._cfg_dict.to_dict()
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_text(
        "\n\n".join(key + " = " + pformat(value, width=100) for key, value in config.items()) + "\n",
        encoding="utf-8",
    )
    return config


def evaluate_panoptic_regions(model_dir, dataset_dir, iteration):
    """Compute per-camera and high-temporal-variation foreground PSNR on rendered test frames."""
    model_dir = Path(model_dir)
    dataset_dir = Path(dataset_dir)
    test_meta = json.loads((dataset_dir / "test_meta.json").read_text(encoding="utf-8"))
    split = json.loads((dataset_dir / "camera_split.json").read_text(encoding="utf-8"))
    id_to_name = {int(cid): name for cid, name in zip(split["test_camera_ids"], split["test_camera_names"])}

    method_dir = model_dir / "test" / ("ours_" + str(iteration))
    render_files = sorted((method_dir / "renders").glob("*.png"))
    gt_files = sorted((method_dir / "gt").glob("*.png"))
    if not render_files or len(render_files) != len(gt_files):
        raise ValueError("Mismatched render/GT PNG counts in " + str(method_dir))

    n_frames = len(test_meta["fn"])
    n_cams = len(test_meta["cam_id"][0])
    if len(render_files) != n_frames * n_cams:
        raise ValueError("Expected {} test renders, found {}".format(n_frames * n_cams, len(render_files)))

    per_cam_gts = {cid: [] for cid in test_meta["cam_id"][0]}
    per_cam_rends = {cid: [] for cid in test_meta["cam_id"][0]}
    idx = 0
    for t in range(n_frames):
        for c in range(n_cams):
            cid = int(test_meta["cam_id"][t][c])
            gt = np.asarray(Image.open(gt_files[idx]).convert("RGB"), dtype=np.float32) / 255.0
            rd = np.asarray(Image.open(render_files[idx]).convert("RGB"), dtype=np.float32) / 255.0
            per_cam_gts[cid].append(gt)
            per_cam_rends[cid].append(rd)
            idx += 1

    per_camera = {}
    all_full_mse, all_high_mse, all_low_mse, high_fracs = [], [], [], []
    for cid in sorted(per_cam_gts):
        gts = np.stack(per_cam_gts[cid], axis=0)
        rds = np.stack(per_cam_rends[cid], axis=0)
        med = np.median(gts, axis=0, keepdims=True)
        diff = np.abs(gts - med).mean(axis=-1)
        temporal_max = diff.max(axis=0)
        high_mask = diff > 0.08
        low_mask = ~high_mask
        mse_map = ((rds - gts) ** 2).mean(axis=-1)
        full_psnr = float(-10.0 * np.log10(max(float(mse_map.mean()), 1e-12)))
        high_psnr = float(-10.0 * np.log10(max(float(mse_map[high_mask].mean()), 1e-12))) if high_mask.any() else None
        low_psnr = float(-10.0 * np.log10(max(float(mse_map[low_mask].mean()), 1e-12))) if low_mask.any() else None
        all_full_mse.append(float(mse_map.mean()))
        if high_mask.any():
            all_high_mse.append(float(mse_map[high_mask].mean()))
        if low_mask.any():
            all_low_mse.append(float(mse_map[low_mask].mean()))
        high_fracs.append(float(high_mask.mean()))
        per_camera[id_to_name.get(cid, str(cid))] = dict(
            camera_id=cid,
            full_psnr=round(full_psnr, 4),
            high_motion_psnr=round(high_psnr, 4) if high_psnr is not None else None,
            low_motion_psnr=round(low_psnr, 4) if low_psnr is not None else None,
            high_motion_pixel_fraction=round(float(high_mask.mean()), 5),
            dynamic_envelope_fraction=round(float((temporal_max > 0.08).mean()), 5),
        )

    summary = dict(
        scene=dataset_dir.name,
        iteration=int(iteration),
        per_camera=per_camera,
        mean_full_psnr_from_mse=round(float(-10.0 * np.log10(max(float(np.mean(all_full_mse)), 1e-12))), 4),
        mean_high_motion_psnr=round(float(-10.0 * np.log10(max(float(np.mean(all_high_mse)), 1e-12))), 4) if all_high_mse else None,
        mean_low_motion_psnr=round(float(-10.0 * np.log10(max(float(np.mean(all_low_mse)), 1e-12))), 4) if all_low_mse else None,
        mean_high_motion_fraction=round(float(np.mean(high_fracs)), 5),
    )
    (model_dir / "region_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_cmd(cmd, log_path=None):
    print("[CMD]", " ".join(str(c) for c in cmd), flush=True)
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run([str(c) for c in cmd], stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT))
    else:
        proc = subprocess.run([str(c) for c in cmd], cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError("Command failed with code {}: {}".format(proc.returncode, cmd))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, default=None, help="Train-only Panoptic TAPIP prior NPZ")
    parser.add_argument("--train-python", type=Path, default=DEFAULT_TRAIN_PYTHON)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--extra-train-args", nargs="*", default=[])
    args = parser.parse_args()

    if args.dataset is None:
        if not args.scene:
            raise ValueError("Provide either --dataset or --scene")
        dataset = args.data_root / args.scene
    else:
        dataset = args.dataset
    dataset = dataset.resolve()
    if not (dataset / "train_meta.json").is_file():
        raise FileNotFoundError("Missing train_meta.json in " + str(dataset))

    config_path = resolve_panoptic_config(dataset.name, args.config)
    output = args.output.resolve()
    model_dir = output / "model"
    output.mkdir(parents=True, exist_ok=True)
    frozen_cfg = output / "experiment_config.py"
    cfg_dict = freeze_experiment_config(config_path, frozen_cfg)
    fine_iters = int(cfg_dict.get("OptimizationParams", {}).get("iterations", 14000))

    t0 = time.time()
    if not args.skip_train:
        cmd = [
            args.train_python, "-B", "train.py",
            "-s", str(dataset),
            "--configs", str(frozen_cfg),
            "--model_path", str(model_dir),
            "--port", "0",
        ]
        if args.tracks is not None:
            cmd += ["--auxiliary_tracks", str(args.tracks.resolve())]
        cmd += list(args.extra_train_args)
        run_cmd(cmd, output / "train.log")

    if not args.skip_render:
        run_cmd([
            args.train_python, "-B", "render.py",
            "--model_path", str(model_dir),
            "--iteration", str(fine_iters),
            "--skip_train", "--skip_video",
        ], output / "render.log")

    run_cmd([args.train_python, "-B", "metrics.py", "-m", str(model_dir)], output / "metrics.log")

    region_summary = evaluate_panoptic_regions(model_dir, dataset, fine_iters)
    results = json.loads((model_dir / "results.json").read_text(encoding="utf-8"))
    summary = dict(
        scene=dataset.name,
        dataset=str(dataset),
        config=str(config_path),
        tracks=str(args.tracks) if args.tracks else None,
        iteration=fine_iters,
        elapsed_seconds=round(time.time() - t0, 2),
        metrics=results.get("ours_" + str(fine_iters), results),
        region_metrics=region_summary,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
