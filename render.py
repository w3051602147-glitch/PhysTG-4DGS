#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import imageio
import numpy as np
import torch
from scene import Scene
import os
import cv2
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from utils.panoptic_geometry import load_panoptic_ground_truth, PANOPTIC_RAW_CAMERA_MODEL
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args, ModelHiddenParams
from gaussian_renderer import GaussianModel
from time import time
import threading
import concurrent.futures
from PIL import Image
from pathlib import Path
def multithread_write(image_list, path):
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=None)
    def write_image(image, count, path):
        try:
            torchvision.utils.save_image(image, os.path.join(path, '{0:05d}'.format(count) + ".png"))
            return count, True
        except:
            return count, False
        
    tasks = []
    for index, image in enumerate(image_list):
        tasks.append(executor.submit(write_image, image, index, path))
    executor.shutdown()
    for index, status in enumerate(tasks):
        _, succeeded = status.result()
        if not succeeded:
            _, succeeded = write_image(image_list[index], index, path)
            if not succeeded:
                raise OSError("Failed to write rendered image {} in {}".format(index, path))
    
to8b = lambda x : (255*np.clip(x.cpu().numpy(),0,1)).astype(np.uint8)


def load_ground_truth(view):
    if view.original_image is not None:
        return view.original_image[0:3, :, :]
    if not view.ground_truth_path:
        raise ValueError("test camera has no deferred ground-truth path")
    pixels = np.asarray(Image.open(view.ground_truth_path).convert("RGB")).copy()
    return torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, cam_type):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    masks_path = os.path.join(model_path, name, "ours_{}".format(iteration), "masks")

    makedirs(render_path, exist_ok=True)
    if name in ("train", "test"):
        makedirs(gts_path, exist_ok=True)
        makedirs(masks_path, exist_ok=True)
    print("point nums:",gaussians._xyz.shape[0])
    views = list(views)
    raw_panoptic = (cam_type == "PanopticSports" and
                    any(view.get("camera_model") == PANOPTIC_RAW_CAMERA_MODEL for view in views))
    if raw_panoptic and name in ("train", "test"):
        # Old rectified masks would silently crop raw full-frame metrics.
        if any(Path(masks_path).glob("*.png")):
            raise ValueError("raw Panoptic output contains rectified masks; use a new model/output directory")
    video_path = os.path.join(model_path, name, "ours_{}".format(iteration), "video_rgb.mp4")
    render_start = time()
    with imageio.get_writer(video_path, fps=30) as video_writer:
        for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
            rendering = render(view, gaussians, pipeline, background,cam_type=cam_type)["render"]
            torchvision.utils.save_image(rendering, os.path.join(render_path, "{:05d}.png".format(idx)))
            video_writer.append_data(to8b(rendering).transpose(1, 2, 0))

            if name in ("train", "test"):
                if cam_type == "PanopticSports":
                    gt_image = view["image"] if view["image"] is not None else load_panoptic_ground_truth(view)
                    valid_mask = view.get("valid_mask")
                else:
                    gt_image = load_ground_truth(view)
                    valid_mask = getattr(view, "valid_mask", None)
                torchvision.utils.save_image(gt_image, os.path.join(gts_path, "{:05d}.png".format(idx)))
                if valid_mask is not None:
                    mask = torch.as_tensor(valid_mask, dtype=torch.float32)
                    if mask.ndim == 2:
                        mask = mask.unsqueeze(0)
                    torchvision.utils.save_image(mask, os.path.join(masks_path, "{:05d}.png".format(idx)))
    elapsed = time() - render_start
    print("FPS:", len(views) / max(elapsed, 1e-6))
def render_sets(dataset : ModelParams, hyperparam, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, skip_video: bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, hyperparam)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        cam_type=scene.dataset_type
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
            render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background,cam_type)

        if not skip_test:
            render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background,cam_type)
        if not skip_video:
            render_set(dataset.model_path,"video",scene.loaded_iter,scene.getVideoCameras(),gaussians,pipeline,background,cam_type)
if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    # Load the saved guard threshold unless the render command overrides it.
    parser.set_defaults(dynerf_guard_max_footprint=None)
    # Preserve the architecture and motion settings saved by training unless
    # the user explicitly overrides them on the command line.
    hyperparam = ModelHiddenParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--skip_video", action="store_true")
    parser.add_argument("--configs", type=str)
    args = get_combined_args(parser)
    print("Rendering " , args.model_path)
    if args.configs:
        import mmcv
        import sys
        from utils.params_utils import explicit_cli_dests, merge_hparams
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config, cli_overrides=explicit_cli_dests(parser, sys.argv[1:]))
    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), hyperparam.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, args.skip_video)
