"""Resumable batch runner for all 6 CMU Panoptic scenes using the locked Plan C + Dir B + MVTri + Defog pipeline."""
import argparse
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENES = ("Boxes", "Basketball", "Football", "Juggle", "Softball", "Tennis")
CANONICAL_ORDER = ("Basketball", "Boxes", "Football", "Juggle", "Softball", "Tennis")
DEFAULT_DATA_ROOT = ROOT / "data" / "panoptic"


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def run_cmd(cmd, log_file=None):
    cmd_str = " ".join(str(c) for c in cmd)
    log(f"[CMD] {cmd_str}")
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(f"\n[{ts()}] [CMD] {cmd_str}\n")
            lf.flush()
            proc = subprocess.run([str(c) for c in cmd], cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run([str(c) for c in cmd], cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {cmd_str}")


def write_summary(out_root, rows_by_scene, failures):
    ordered_rows = [rows_by_scene[s] for s in CANONICAL_ORDER if s in rows_by_scene]
    mean_metrics = {}
    if ordered_rows:
        for k in ("PSNR", "MSE_PSNR", "SSIM", "MS_SSIM", "LPIPS_vgg", "LPIPS_alex", "high_motion_psnr", "low_motion_psnr"):
            vals = [r[k] for r in ordered_rows if r.get(k) is not None]
            if vals:
                mean_metrics[k] = round(sum(vals) / len(vals), 5)
    payload = dict(
        pipeline="PlanC + MotionGuided(fg70) + MultiViewRayTriangulation(mvtri) + CosineAnneal + InteriorDefog",
        updated_at=ts(),
        scenes_completed=len(ordered_rows),
        scenes_failed=list(failures.keys()),
        failures=failures,
        mean=mean_metrics,
        rows=ordered_rows,
    )
    summary_file = out_root / "all6_mvtri_defog_summary.json"
    tmp_file = out_root / "all6_mvtri_defog_summary.json.tmp"
    with open(tmp_file, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
    tmp_file.replace(summary_file)
    return summary_file, mean_metrics


def load_row_from_summary(scene, run_dir, elapsed_seconds):
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    m = summary["metrics"]
    rm = summary["region_metrics"]
    per_cam = {c: rm["per_camera"][c]["full_psnr"] for c in sorted(rm["per_camera"].keys())}
    per_cam_hm = {c: rm["per_camera"][c]["high_motion_psnr"] for c in sorted(rm["per_camera"].keys())}
    return dict(
        scene=scene,
        run_dir=str(run_dir),
        elapsed_seconds=round(float(elapsed_seconds), 1),
        train_eval_seconds=round(float(summary.get("elapsed_seconds", 0.0)), 1),
        PSNR=round(float(m["PSNR"]), 5),
        MSE_PSNR=round(float(rm["mean_full_psnr_from_mse"]), 5),
        SSIM=round(float(m["SSIM"]), 5),
        MS_SSIM=round(float(m["MS-SSIM"]), 5),
        LPIPS_vgg=round(float(m["LPIPS-vgg"]), 5),
        LPIPS_alex=round(float(m["LPIPS-alex"]), 5),
        high_motion_psnr=round(float(rm["mean_high_motion_psnr"]), 5),
        low_motion_psnr=round(float(rm["mean_low_motion_psnr"]), 5),
        per_camera=per_cam,
        per_camera_high_motion=per_cam_hm,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT / "output/panoptic_paradigm_b")
    parser.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES))
    args = parser.parse_args()

    out_root = args.output_root.resolve()
    tracks_dir = out_root / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    rows_by_scene = {}
    failures = {}

    # Preload any already completed scenes (e.g. Tennis)
    for s in CANONICAL_ORDER:
        rdir = out_root / f"{s}_B_mvs_planC_mvtri_defog"
        if (rdir / "summary.json").is_file():
            rows_by_scene[s] = load_row_from_summary(s, rdir, elapsed_seconds=0.0)
            log(f"[PRELOADED] {s}: PSNR={rows_by_scene[s]['PSNR']:.2f} dB, SSIM={rows_by_scene[s]['SSIM']:.4f}")
    write_summary(out_root, rows_by_scene, failures)

    log(f"Starting batch run for scenes: {args.scenes}")
    for scene in args.scenes:
        t0 = time.time()
        dataset = (args.data_root / scene).resolve()
        bg_tracks = tracks_dir / f"{scene}_mvs_meter.npz"
        fg_tracks = tracks_dir / f"{scene}_mvs_meter_fg70.npz"
        mv_tracks = tracks_dir / f"{scene}_mvs_meter_mvtri.npz"
        work_dir = out_root / f"{scene}_tapip_fg70_work"
        run_dir = out_root / f"{scene}_B_mvs_planC_mvtri_defog"
        scene_log = out_root / f"{scene}_mvtri_defog_pipeline.log"

        try:
            if (run_dir / "summary.json").is_file():
                log(f"[SKIP DONE] {scene} already has {run_dir / 'summary.json'}")
                if scene not in rows_by_scene:
                    rows_by_scene[scene] = load_row_from_summary(scene, run_dir, 0.0)
                    write_summary(out_root, rows_by_scene, failures)
                continue

            log(f"================ SCENE START: {scene} ================")
            # Step 1: Motion-guided TAPIP3D track build (fg70)
            if not fg_tracks.is_file():
                log(f"[{scene} 1/3] Building motion-guided TAPIP3D tracks -> {fg_tracks.name}")
                run_cmd([
                    py, "-u", "scripts/build_panoptic_tracks.py",
                    "--dataset", str(dataset),
                    "--work-dir", str(work_dir),
                    "--output", str(fg_tracks),
                    "--world-scale", "0.01",
                    "--query-mode", "motion_guided",
                    "--fg-fraction", "0.7",
                    "--fg-diff-threshold", "14.0",
                    "--bleed-max-depth", "0.15",
                    "--cleanup-work",
                ], log_file=scene_log)
            else:
                log(f"[{scene} 1/3] Reusing existing {fg_tracks.name}")

            # Step 2: Train-only multi-view 2D-ray triangulation + full bg merge (mvtri)
            if not mv_tracks.is_file():
                log(f"[{scene} 2/3] Refining multi-view triangulated tracks -> {mv_tracks.name}")
                run_cmd([
                    py, "-u", "scripts/refine_panoptic_tracks_multiview.py",
                    "--dataset", str(dataset),
                    "--fg-tracks", str(fg_tracks),
                    "--bg-tracks", str(bg_tracks),
                    "--output", str(mv_tracks),
                ], log_file=scene_log)
            else:
                log(f"[{scene} 2/3] Reusing existing {mv_tracks.name}")

            # Step 3: Full 14k training + 600-frame rendering + official metrics + region_metrics
            log(f"[{scene} 3/3] Training & evaluating -> {run_dir.name}")
            run_cmd([
                py, "-u", "scripts/run_panoptic.py",
                "--dataset", str(dataset),
                "--output", str(run_dir),
                "--tracks", str(mv_tracks),
            ], log_file=scene_log)

            elapsed = time.time() - t0
            row = load_row_from_summary(scene, run_dir, elapsed)
            rows_by_scene[scene] = row
            summary_file, mean_m = write_summary(out_root, rows_by_scene, failures)
            log(
                f"[SCENE DONE] {scene} ({elapsed/60:.1f} min): "
                f"PSNR={row['PSNR']:.2f} MSE-PSNR={row['MSE_PSNR']:.2f} SSIM={row['SSIM']:.4f} "
                f"LPIPS-vgg={row['LPIPS_vgg']:.4f} HM={row['high_motion_psnr']:.2f} "
                f"| cams={row['per_camera']} | running_mean({len(rows_by_scene)})={mean_m.get('PSNR', 0):.2f}"
            )
        except Exception as exc:
            err_tb = traceback.format_exc()
            failures[scene] = f"{type(exc).__name__}: {exc}"
            log(f"[SCENE FAILED] {scene}: {exc}\n{err_tb}")
            write_summary(out_root, rows_by_scene, failures)

    summary_file, mean_m = write_summary(out_root, rows_by_scene, failures)
    log(f"================ BATCH COMPLETE: {len(rows_by_scene)}/6 done, {len(failures)} failed ================")
    log(f"Mean metrics: {json.dumps(mean_m)}")
    log(f"Summary saved: {summary_file}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
