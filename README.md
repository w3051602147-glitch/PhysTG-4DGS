# PhysTG-4DGS

**PhysTG-4DGS: Physical Imaging Decoupling and Trajectory-Guided 4D Gaussian Splatting for High-Fidelity Real-World Dynamic Scene Reconstruction**

Built on [4DGaussians](https://github.com/hustvl/4DGaussians) and [TAPIP3D](https://tapip3d.github.io/), PhysTG-4DGS preserves the compact canonical-space storage and real-time rasterization backbone of 4D-GS while integrating three complementary, regime-aware mechanisms under strict zero test-information leakage:

1. **Physical Imaging Decoupling & Raw Distorted-Sensor Rendering**: Raw distorted-sensor-space rendering (`gaussian_renderer/__init__.py`, `utils/panoptic_geometry.py`, `utils/hyper_geometry.py`), training-only zero-mean per-camera affine color compensation (`utils/camera_color_comp.py`), 6-parameter cross-view shared physical radial vignetting (`utils/shared_vignette.py`), two-stage $L_2$-regularized spherical harmonics, balanced DSSIM supervision, and training convex-hull floating fog pruning (`utils/defog_pruner.py`).
2. **Anti-Tearing Spatiotemporal Deformation Stabilization**: $C^2$-smooth asymmetric positive-only scale guard (`scene/deformation.py`), 32-D wide-channel HexPlane with variable-length adaptive temporal resolution scaling (`scene/gaussian_model.py`), and a bounded robust spatial bounding box (`scene/grid_bounds.py`).
3. **Training-Only 3D Trajectory Prior & Unbiased Auxiliary Supervision**: Anti-depth-bleeding foreground sampling (`scripts/prepare_panoptic_tapip_input.py`), pure-CPU multi-view 2D ray triangulation refinement (`scripts/refine_panoptic_tracks_multiview.py`), and fixed-denominator confidence-weighted Huber auxiliary supervision (`scene/auxiliary_tracks.py`, `scene/reliable_motion.py`) disabled completely at test time.

## Repository Structure

```text
PhysTG-4DGS/
├── train.py / render.py / metrics.py     # Core training, rendering, and evaluation entrypoints
├── arguments/
│   ├── __init__.py                       # Parameter definitions
│   ├── panoptic/default.py               # Unified CMU Panoptic Sports config (6 scenes)
│   ├── dynerf/default.py                 # Unified Neural 3D Video (DyNeRF) config (6 scenes)
│   └── hypernerf/default.py              # Unified HyperNeRF VRig config (4 scenes)
├── gaussian_renderer/                    # Differentiable rasterization & raw distorted resampling
├── scene/                                # Canonical Gaussians, HexPlane, deformation, bounds, tracks
├── utils/                                # Imaging decoupling, geometry guards, defogger, losses
├── lpipsPyTorch/                         # LPIPS evaluation module
└── scripts/                              # Train-only track builders & per-benchmark runners
```

## Environment Setup

- **4D-GS / PhysTG-4DGS environment** (training, rendering, evaluation): Python 3.8+, PyTorch (CUDA), OpenCV, `requirements.txt`, plus CUDA extensions `simple_knn` and `diff_gaussian_rasterization` (with depth output; see `.gitmodules`).
- **TAPIP3D environment** (offline train-only trajectory extraction): Install [TAPIP3D](https://tapip3d.github.io/) and place `tapip3d_final.pth` at `track/TAPIP3D-main/checkpoints/tapip3d_final.pth` (or pass `--checkpoint`).

## Unified Per-Benchmark Configurations

All experiments run 3000 coarse + 14,000 fine iterations with strictly unified per-dataset configs:

| Benchmark | Config | Key Enabled Mechanisms |
| :--- | :--- | :--- |
| **CMU Panoptic Sports** (6 scenes, 640×360) | [arguments/panoptic/default.py](arguments/panoptic/default.py) | Raw distorted rendering, zero-mean color comp., 6-param shared vignetting, fine-only reg. SH2, asym. scale guard, 32-D HexPlane ($T=75$), hull defog, MV-triangulated train-only tracks ($K=4$) |
| **Neural 3D Video / DyNeRF** (6 scenes, 1352×1014) | [arguments/dynerf/default.py](arguments/dynerf/default.py) | Pinhole + 64× footprint guard, zero-mean color comp., fine-only reg. SH3, asym. scale guard, 32-D HexPlane ($T=150$), 1.5× bounded robust BBox, DSSIM 0.05, train-only tracks ($K=8$) |
| **HyperNeRF VRig** (4 scenes, 536×960) | [arguments/hypernerf/default.py](arguments/hypernerf/default.py) | Raw distorted rendering, unreg. SH3, asym. scale guard, 32-D HexPlane (adaptive $T \in [75, 160]$), robust BBox shrink, DSSIM 0.05, train-frame tracks ($K=8$) |

## Running Experiments

### 1. CMU Panoptic Sports
```bash
# End-to-end (motion-guided train-only tracks -> multi-view 2D ray triangulation -> train/render/eval)
python -B scripts/run_panoptic_all6_mvtri_defog.py --data-root <PANOPTIC_ROOT> --output-root output/panoptic_phystg

# Single scene with precomputed tracks
python -B scripts/run_panoptic.py --dataset <PANOPTIC_ROOT>/Basketball --tracks <TRACKS_NPZ> --output output/panoptic_phystg/Basketball
```

### 2. Neural 3D Video (DyNeRF)
```bash
# Optional: extract video frames and build train-only TAPIP3D tracks
python -B scripts/preprocess_dynerf.py --datadir <DYNERF_ROOT>/coffee_martini
python -B scripts/prepare_dynerf_train_tapip_inputs.py --dataset <DYNERF_ROOT>/coffee_martini --output output/prep_coffee/inputs
python -B scripts/run_dynerf_tapip_inference.py --input-dir output/prep_coffee/inputs --result-dir output/prep_coffee/results --checkpoint <TAPIP_CKPT>
python -B scripts/prepare_dynerf_train_only_tracks.py --input-dir output/prep_coffee/inputs --result-dir output/prep_coffee/results --output output/prep_coffee/tracks_train_only.npz

# Train, render held-out cam00, and evaluate
python -B scripts/run_dynerf.py --data-root <DYNERF_ROOT> --scenes coffee_martini --tracks output/prep_coffee/tracks_train_only.npz --output-root output/dynerf_phystg
```

### 3. HyperNeRF VRig
```bash
# Optional: build train-frame-only TAPIP3D tracks
python -B scripts/prepare_train_tapip_inputs.py --dataset <HYPERNERF_ROOT>/broom2 --output output/prep_broom2/inputs
python -B track/TAPIP3D-main/inference.py --input_path output/prep_broom2/inputs/train_views.npz --checkpoint <TAPIP_CKPT> --output_dir output/prep_broom2/results --resolution_factor 1
python -B scripts/prepare_train_only_tracks.py --input output/prep_broom2/inputs/train_views.npz --result <RESULT_NPZ> --output output/prep_broom2/broom2_tracks_reliable.npz

# Train, render validation split, and evaluate
python -B scripts/run_hypernerf.py --data-root <HYPERNERF_ROOT> --scenes broom2 --tracks output/prep_broom2/broom2_tracks_reliable.npz --output-root output/hypernerf_phystg
```

### Standalone Rendering & Metrics
```bash
python -B render.py --model_path <MODEL_DIR> --iteration 14000 --skip_train --skip_video
python -B metrics.py --model_paths <MODEL_DIR>
```
