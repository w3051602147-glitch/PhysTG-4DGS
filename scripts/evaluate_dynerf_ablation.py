"""Render a DyNeRF holdout from calibration, then score the saved frames."""
import argparse
import ast
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from argparse import Namespace
from arguments import ModelHiddenParams, PipelineParams
from gaussian_renderer import render
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from utils.dynerf_geometry import dynerf_split_camera_names
from utils.graphics_utils import focal2fov


def png_paths(folder):
    paths = sorted(folder.glob('*.png'))
    if len(paths) != 300:
        raise ValueError(f'{folder} contains {len(paths)} frames; expected 300')
    return paths


def read_cfg(path):
    expression = ast.parse(path.read_text(encoding='utf-8-sig'), mode='eval').body
    return Namespace(**{key.arg: ast.literal_eval(key.value) for key in expression.keywords})


@torch.inference_mode()
def render_holdout(dataset, model, iteration, frame_limit=300):
    params = read_cfg(model / 'cfg_args')
    train_cameras, heldout = dynerf_split_camera_names(dataset)
    poses = np.load(dataset / 'poses_bounds.npy')[:, :15].reshape(-1, 3, 5)
    if len(poses) != len(train_cameras) + 1:
        raise ValueError('camera and calibration counts differ')
    plan = Path(dataset) / heldout / 'images'
    heldout_frames = png_paths(plan)[:frame_limit]
    pose = poses[0]
    rotation = -np.concatenate((pose[:, 1:2], -pose[:, :1], pose[:, 2:3]), axis=1)
    rotation[:, 0] *= -1
    translation = -pose[:, 3].dot(rotation)
    width, height = 1352, 1014
    focal = pose[2, 4] / (2704 / width)
    hyper = ModelHiddenParams(argparse.ArgumentParser()).extract(params)
    pipeline = PipelineParams(argparse.ArgumentParser()).extract(params)
    gaussians = GaussianModel(params.sh_degree, hyper)
    snapshot = model / 'point_cloud' / f'iteration_{iteration}'
    gaussians.load_ply(str(snapshot / 'point_cloud.ply'))
    gaussians.load_model(str(snapshot))
    bg = torch.full((3,), float(params.white_background), device='cuda')
    result = model / 'test' / f'ours_{iteration}'
    images, gt = result / 'renders', result / 'gt'
    images.mkdir(parents=True, exist_ok=True)
    gt.mkdir(exist_ok=True)
    started = perf_counter()
    for i in range(len(heldout_frames)):
        view = Camera(i, rotation, translation, focal2fov(focal, width),
                      focal2fov(focal, height), None, None, f'{heldout}_{i:04d}', i,
                      time=i / 300, observation_width=width, observation_height=height)
        prediction = render(view, gaussians, pipeline, bg, cam_type='dynerf')['render']
        if not torch.isfinite(prediction).all():
            raise FloatingPointError(f'non-finite render {i}')
        save_image(prediction, images / f'{i:05d}.png')
        if (i + 1) % 50 == 0:
            print(f'{heldout} rendered {i + 1}/300', flush=True)
    for i, source in enumerate(heldout_frames):
        with Image.open(source) as rgb:
            rgb.convert('RGB').resize((width, height), Image.LANCZOS).save(gt / f'{i:05d}.png')
    print(f'Render and GT export took {perf_counter() - started:.1f} s', flush=True)
    return heldout, result


def region_psnr(result):
    truth = png_paths(result / 'gt')
    predictions = png_paths(result / 'renders')
    values = []
    for path in truth[::5]:
        with Image.open(path) as rgb:
            size = rgb.size
            values.append(np.asarray(rgb.convert('L').resize((338, 254), Image.BOX)))
    spread = np.percentile(values, 90, axis=0) - np.percentile(values, 10, axis=0)
    masks = {}
    for name, mask in [('low_temporal_variation', spread <= 8), ('high_temporal_variation', spread >= 25)]:
        masks[name] = np.asarray(Image.fromarray(mask).resize(size, Image.NEAREST), dtype=bool)
    errors = {name: [] for name in masks}
    for gt, render_path in zip(truth, predictions):
        if gt.name != render_path.name:
            raise ValueError('render and GT frame order differs')
        with Image.open(gt) as a, Image.open(render_path) as b:
            sq = ((np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)) / 255) ** 2
        for name, mask in masks.items():
            errors[name].append(-10 * np.log10(max(float(sq[mask].mean()), 1e-12)))
    return {name: dict(psnr=float(np.mean(errors[name])), pixel_fraction=float(mask.mean()))
            for name, mask in masks.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--iteration', type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    heldout, result = render_holdout(args.dataset, args.model, args.iteration)
    report = dict(heldout=heldout, frames=300, regions=region_psnr(result),
                  region_definition='GT luma p90-p10 across every fifth frame, low <=8 and high >=25 on an 8-bit scale')
    (args.model / 'ablation_regions.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
