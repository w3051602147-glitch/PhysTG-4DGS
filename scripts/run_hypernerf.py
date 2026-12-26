"""Unified TG-4DGS Paradigm B runner for HyperNeRF VRig (all 4 scenes)."""
import argparse
import json
from pathlib import Path
from pprint import pformat
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "data" / "hypernerf" / "vrig"
DEFAULT_SCENES = ("3dprinter", "banana", "broom2", "chicken")

DEFAULT_TRACKS = {
    "3dprinter": ROOT / "output/hypernerf_paradigm_b/tracks/3dprinter_tracks_reliable.npz",
    "banana": ROOT / "output/hypernerf_paradigm_b/tracks/banana_tracks_reliable.npz",
    "broom2": ROOT / "output/hypernerf_paradigm_b/tracks/broom2_tracks_reliable.npz",
    "chicken": ROOT / "output/hypernerf_paradigm_b/tracks/chicken_tracks_reliable.npz",
}


def resolve_hypernerf_config(scene_name, explicit_config=None):
    if explicit_config is not None:
        return Path(explicit_config).resolve()
    scene_cfg = ROOT / "arguments" / "hypernerf" / "scenes" / f"{scene_name}.py"
    if scene_cfg.is_file():
        return scene_cfg
    return ROOT / "arguments" / "hypernerf" / "default.py"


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT / "output/hypernerf_paradigm_b")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES))
    parser.add_argument("--tracks", type=Path, default=None, help="Explicit track NPZ (single-scene runs)")
    parser.add_argument("--extra-train-args", nargs="*", default=[])
    args = parser.parse_args()

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    rows = []
    for scene in args.scenes:
        dataset = (args.data_root / scene).resolve()
        tracks = args.tracks.resolve() if (args.tracks is not None and len(args.scenes) == 1) else DEFAULT_TRACKS[scene]
        if not dataset.is_dir():
            raise FileNotFoundError(f"Missing HyperNeRF dataset: {dataset}")
        if not tracks.is_file():
            raise FileNotFoundError(f"Missing train-only tracks for {scene}: {tracks}")

        cfg_path = resolve_hypernerf_config(scene, args.config)
        run_dir = out_root / f"{scene}_B_raw_v3"
        model_dir = run_dir / "model"
        frozen_cfg = run_dir / "experiment_config.py"
        cfg_dict = freeze_config(cfg_path, frozen_cfg)
        fine_iters = int(cfg_dict.get("OptimizationParams", {}).get("iterations", 14000))

        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            t0 = time.time()
            run_cmd([
                py, "-B", "train.py",
                "-s", str(dataset),
                "--configs", str(frozen_cfg),
                "--model_path", str(model_dir),
                "--auxiliary_tracks", str(tracks),
                "--port", "0",
                "--test_iterations", "-1",
                *list(args.extra_train_args),
            ], run_dir / "train.log")

            run_cmd([
                py, "-B", "render.py",
                "--model_path", str(model_dir),
                "--iteration", str(fine_iters),
                "--skip_train", "--skip_video",
            ], run_dir / "render.log")

            run_cmd([py, "-B", "metrics.py", "-m", str(model_dir)], run_dir / "metrics.log")

            res = json.loads((model_dir / "results.json").read_text(encoding="utf-8"))
            m = res.get(f"ours_{fine_iters}", res[list(res.keys())[0]])
            fs = json.loads((model_dir / "fine_schedule.json").read_text(encoding="utf-8"))
            gb_path = model_dir / "grid_bounds.json"
            gb = json.loads(gb_path.read_text(encoding="utf-8")) if gb_path.is_file() else None
            scene_summary = dict(
                scene=scene,
                dataset=str(dataset),
                config=str(cfg_path),
                tracks=str(tracks),
                iteration=fine_iters,
                elapsed_seconds=round(time.time() - t0, 1),
                gaussians=fs.get("gaussian_count"),
                metrics=m,
                grid_bounds_span_ratios=gb.get("relative_span_xyz") if gb else None,
            )
            summary_path.write_text(json.dumps(scene_summary, indent=2), encoding="utf-8")
        else:
            print(f"[REUSE] {scene} already finished", flush=True)
            scene_summary = json.loads(summary_path.read_text(encoding="utf-8"))

        m = scene_summary["metrics"]
        rows.append(dict(
            scene=scene,
            gaussians=scene_summary["gaussians"],
            elapsed_seconds=scene_summary["elapsed_seconds"],
            PSNR=m["PSNR"],
            SSIM=m["SSIM"],
            MS_SSIM=m["MS-SSIM"],
            LPIPS_vgg=m["LPIPS-vgg"],
            LPIPS_alex=m["LPIPS-alex"],
            LPIPS_vgg_norm=m["LPIPS-vgg-normalized"],
            LPIPS_alex_norm=m["LPIPS-alex-normalized"],
            grid_bounds_span_ratios=scene_summary.get("grid_bounds_span_ratios"),
        ))
        mean_b = {
            k: round(sum(r[k] for r in rows) / len(rows), 5)
            for k in ("PSNR", "SSIM", "MS_SSIM", "LPIPS_vgg", "LPIPS_alex", "LPIPS_vgg_norm", "LPIPS_alex_norm")
        }
        (out_root / "all4_summary.json").write_text(
            json.dumps(dict(scenes_completed=len(rows), rows=rows, mean_paradigm_B=mean_b), indent=2),
            encoding="utf-8",
        )
        print(f"[HYPERNERF DONE] {scene}: PSNR={m['PSNR']:.2f} SSIM={m['SSIM']:.4f} | mean={mean_b['PSNR']:.2f}", flush=True)


if __name__ == "__main__":
    main()
