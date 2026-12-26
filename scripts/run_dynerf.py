"""Unified TG-4DGS Paradigm B runner for DyNeRF (auto-selects universal or per-scene override config)."""
import argparse
import csv
import json
from pathlib import Path
from pprint import pformat
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.dynerf_geometry import dynerf_split_camera_names, validate_dynerf_motion_prior

DEFAULT_DATA_ROOT = ROOT / "data" / "dynerf"
SCENES = ("coffee_martini", "cook_spinach", "cut_roasted_beef", "flame_salmon_1", "flame_steak", "sear_steak")


def resolve_dynerf_config(scene_name, explicit_config=None):
    if explicit_config is not None:
        return Path(explicit_config).resolve()
    scene_cfg = ROOT / "arguments" / "dynerf" / "scenes" / f"{scene_name}.py"
    if scene_cfg.is_file():
        return scene_cfg
    return ROOT / "arguments" / "dynerf" / "default.py"


def resolve_dynerf_tracks(scene_name, tracks_dir=None):
    if tracks_dir is not None:
        cand = Path(tracks_dir) / f"{scene_name}_tracks_train_only.npz"
        if cand.is_file():
            return cand
        cand2 = Path(tracks_dir) / scene_name / "tracks_train_only.npz"
        if cand2.is_file():
            return cand2
    default_track = ROOT / "output" / "dynerf_paradigm_b" / "tracks" / f"{scene_name}_tracks_train_only.npz"
    if default_track.is_file():
        return default_track
    raise FileNotFoundError(f"Could not find train-only tracks for DyNeRF scene {scene_name}; pass --tracks or --tracks-dir")


def freeze_config(config_path, destination):
    from mmcv import Config
    cfg = Config.fromfile(str(config_path))._cfg_dict.to_dict()
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_text(
        "\n\n".join(k + " = " + pformat(v, width=100) for k, v in cfg.items()) + "\n",
        encoding="utf-8",
    )
    return cfg


def run_cmd(cmd, log_path=None):
    print("[CMD]", " ".join(str(c) for c in cmd), flush=True)
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run([str(c) for c in cmd], stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT))
    else:
        proc = subprocess.run([str(c) for c in cmd], cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {cmd}")


def run_scene(scene, data_root, out_root, tracks=None, tracks_dir=None, config=None, extra_train_args=()):
    import numpy as np

    dataset = (data_root / scene).resolve()
    tracks_path = Path(tracks).resolve() if tracks is not None else resolve_dynerf_tracks(scene, tracks_dir)
    train_cams, heldout = dynerf_split_camera_names(dataset)
    validate_dynerf_motion_prior(tracks_path, train_cams, heldout, np.arange(300, dtype=np.float32) / 300)

    cfg_path = resolve_dynerf_config(scene, config)
    run_dir = out_root / scene
    model_dir = run_dir / "model"
    frozen_cfg = run_dir / "experiment_config.py"
    cfg_dict = freeze_config(cfg_path, frozen_cfg)
    fine_iters = int(cfg_dict.get("OptimizationParams", {}).get("iterations", 14000))

    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        t0 = time.time()
        py = sys.executable
        run_cmd([
            py, "-B", "train.py",
            "-s", str(dataset),
            "--model_path", str(model_dir),
            "--configs", str(frozen_cfg),
            "--eval", "--white_background", "--port", "0", "--seed", "6666",
            "--test_iterations", "-1",
            "--save_iterations", str(fine_iters),
            "--checkpoint_iterations", str(fine_iters),
            "--auxiliary_tracks", str(tracks_path),
            *list(extra_train_args),
        ], run_dir / "train.log")

        run_cmd([
            py, "-B", "scripts/evaluate_dynerf_ablation.py",
            "--dataset", str(dataset),
            "--model", str(model_dir),
            "--iteration", str(fine_iters),
        ], run_dir / "render.log")

        run_cmd([py, "-B", "metrics.py", "--model_paths", str(model_dir)], run_dir / "metrics.log")

        res = json.loads((model_dir / "results.json").read_text(encoding="utf-8"))[f"ours_{fine_iters}"]
        regions = json.loads((model_dir / "ablation_regions.json").read_text(encoding="utf-8"))
        fs = json.loads((model_dir / "fine_schedule.json").read_text(encoding="utf-8"))
        summary = dict(
            scene=scene,
            dataset=str(dataset),
            config=str(cfg_path),
            tracks=str(tracks_path),
            iteration=fine_iters,
            elapsed_seconds=round(time.time() - t0, 1),
            gaussians=fs.get("gaussian_count"),
            metrics=res,
            regions=regions.get("regions"),
        )
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        print(f"[REUSE] {summary_path}", flush=True)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", default=list(SCENES))
    parser.add_argument("--tracks", type=Path, default=None, help="Explicit track NPZ (single-scene runs)")
    parser.add_argument("--tracks-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None, help="Optional global override config")
    parser.add_argument("--extra-train-args", nargs="*", default=[])
    args = parser.parse_args()

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene in args.scenes:
        s = run_scene(
            scene, args.data_root, out_root,
            tracks=args.tracks if len(args.scenes) == 1 else None,
            tracks_dir=args.tracks_dir, config=args.config,
            extra_train_args=args.extra_train_args,
        )
        m = s["metrics"]
        rows.append(dict(
            scene=scene,
            gaussians=s["gaussians"],
            elapsed_seconds=s["elapsed_seconds"],
            PSNR=m["PSNR"],
            SSIM=m["SSIM"],
            MS_SSIM=m["MS-SSIM"],
            LPIPS_vgg=m["LPIPS-vgg"],
            LPIPS_alex=m["LPIPS-alex"],
        ))
        mean_m = {k: round(sum(r[k] for r in rows) / len(rows), 5) for k in ("PSNR", "SSIM", "MS_SSIM", "LPIPS_vgg", "LPIPS_alex")}
        (out_root / "summary.json").write_text(json.dumps(dict(scenes_completed=len(rows), rows=rows, mean=mean_m), indent=2), encoding="utf-8")
        with (out_root / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[DYNERF DONE] {scene}: PSNR={m['PSNR']:.2f} SSIM={m['SSIM']:.4f} | mean={mean_m['PSNR']:.2f}", flush=True)


if __name__ == "__main__":
    main()
