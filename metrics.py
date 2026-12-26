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

from pathlib import Path
import os
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from utils.loss_utils import ssim
from lpipsPyTorch import LPIPS
import json
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser
from pytorch_msssim import ms_ssim
def readImages(renders_dir, gt_dir):
    renders = []
    gts = []
    masks = []
    image_names = []
    masks_dir = gt_dir.parent / "masks"
    image_names_on_disk = sorted(path.name for path in renders_dir.glob("*.png"))
    gt_names_on_disk = sorted(path.name for path in gt_dir.glob("*.png"))
    if not image_names_on_disk or image_names_on_disk != gt_names_on_disk:
        raise ValueError("render and ground-truth PNG filenames must match and be nonempty")
    for fname in image_names_on_disk:
        render = Image.open(renders_dir / fname)
        gt = Image.open(gt_dir / fname)
        renders.append(tf.to_tensor(render).unsqueeze(0)[:, :3, :, :].cuda())
        gts.append(tf.to_tensor(gt).unsqueeze(0)[:, :3, :, :].cuda())
        if masks_dir.is_dir() and (masks_dir / fname).is_file():
            masks.append(tf.to_tensor(Image.open(masks_dir / fname).convert("L")).unsqueeze(0).cuda())
        else:
            masks.append(None)
        image_names.append(fname)
    return renders, gts, masks, image_names

@torch.no_grad()
def evaluate(model_paths):

    full_dict = {}
    per_view_dict = {}
    full_dict_polytopeonly = {}
    per_view_dict_polytopeonly = {}
    print("")
    # Reuse the pretrained networks instead of reloading their large weights
    # for every image. Preserve the repository's original [0, 1] LPIPS fields
    # and also report the expected [-1, 1] input convention explicitly.
    lpips_vgg = LPIPS(net_type='vgg').cuda().eval()
    lpips_alex = LPIPS(net_type='alex').cuda().eval()

    for scene_dir in model_paths:
        try:
            print("Scene:", scene_dir)
            full_dict[scene_dir] = {}
            per_view_dict[scene_dir] = {}
            full_dict_polytopeonly[scene_dir] = {}
            per_view_dict_polytopeonly[scene_dir] = {}

            test_dir = Path(scene_dir) / "test"

            for method in sorted(path.name for path in test_dir.iterdir() if path.is_dir()):
                print("Method:", method)

                full_dict[scene_dir][method] = {}
                per_view_dict[scene_dir][method] = {}
                full_dict_polytopeonly[scene_dir][method] = {}
                per_view_dict_polytopeonly[scene_dir][method] = {}

                method_dir = test_dir / method
                gt_dir = method_dir/ "gt"
                renders_dir = method_dir / "renders"
                renders, gts, masks, image_names = readImages(renders_dir, gt_dir)

                ssims = []
                psnrs = []
                lpipss = []
                lpipsa = []
                lpips_vgg_normalized = []
                lpips_alex_normalized = []
                ms_ssims = []
                Dssims = []
                for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
                    rendering, ground_truth = renders[idx], gts[idx]
                    if masks[idx] is not None:
                        valid = torch.nonzero(masks[idx][0, 0] > 0.5, as_tuple=False)
                        if valid.numel():
                            top, left = valid.min(dim=0).values.tolist()
                            bottom, right = (valid.max(dim=0).values + 1).tolist()
                            rendering = rendering[:, :, top:bottom, left:right]
                            ground_truth = ground_truth[:, :, top:bottom, left:right]
                    ssims.append(ssim(rendering, ground_truth))
                    psnrs.append(psnr(rendering, ground_truth))
                    lpipss.append(lpips_vgg(rendering, ground_truth))
                    ms_ssims.append(ms_ssim(rendering, ground_truth,data_range=1, size_average=True ))
                    lpipsa.append(lpips_alex(rendering, ground_truth))
                    lpips_vgg_normalized.append(lpips_vgg(2 * rendering - 1, 2 * ground_truth - 1))
                    lpips_alex_normalized.append(lpips_alex(2 * rendering - 1, 2 * ground_truth - 1))
                    Dssims.append((1-ms_ssims[-1])/2)

                print("Scene: ", scene_dir,  "SSIM : {:>12.7f}".format(torch.tensor(ssims).mean(), ".5"))
                print("Scene: ", scene_dir,  "PSNR : {:>12.7f}".format(torch.tensor(psnrs).mean(), ".5"))
                print("Scene: ", scene_dir,  "LPIPS-vgg: {:>12.7f}".format(torch.tensor(lpipss).mean(), ".5"))
                print("Scene: ", scene_dir,  "LPIPS-alex: {:>12.7f}".format(torch.tensor(lpipsa).mean(), ".5"))
                print("Scene: ", scene_dir,  "MS-SSIM: {:>12.7f}".format(torch.tensor(ms_ssims).mean(), ".5"))
                print("Scene: ", scene_dir,  "D-SSIM: {:>12.7f}".format(torch.tensor(Dssims).mean(), ".5"))
                print("LPIPS-vgg-normalized: {:.7f}".format(torch.tensor(lpips_vgg_normalized).mean()))
                print("LPIPS-alex-normalized: {:.7f}".format(torch.tensor(lpips_alex_normalized).mean()))

                full_dict[scene_dir][method].update({"SSIM": torch.tensor(ssims).mean().item(),
                                                        "PSNR": torch.tensor(psnrs).mean().item(),
                                                        "LPIPS-vgg": torch.tensor(lpipss).mean().item(),
                                                        "LPIPS-alex": torch.tensor(lpipsa).mean().item(),
                                                        "MS-SSIM": torch.tensor(ms_ssims).mean().item(),
                                                        "D-SSIM": torch.tensor(Dssims).mean().item(),
                                                        "LPIPS-vgg-normalized": torch.tensor(lpips_vgg_normalized).mean().item(),
                                                        "LPIPS-alex-normalized": torch.tensor(lpips_alex_normalized).mean().item()},

                                                    )
                per_view_dict[scene_dir][method].update({"SSIM": {name: ssim for ssim, name in zip(torch.tensor(ssims).tolist(), image_names)},
                                                            "PSNR": {name: psnr for psnr, name in zip(torch.tensor(psnrs).tolist(), image_names)},
                                                            "LPIPS-vgg": {name: lp for lp, name in zip(torch.tensor(lpipss).tolist(), image_names)},
                                                            "LPIPS-alex": {name: lp for lp, name in zip(torch.tensor(lpipsa).tolist(), image_names)},
                                                            "MS-SSIM": {name: lp for lp, name in zip(torch.tensor(ms_ssims).tolist(), image_names)},
                                                            "D-SSIM": {name: lp for lp, name in zip(torch.tensor(Dssims).tolist(), image_names)},
                                                            "LPIPS-vgg-normalized": {name: lp for lp, name in zip(torch.tensor(lpips_vgg_normalized).tolist(), image_names)},
                                                            "LPIPS-alex-normalized": {name: lp for lp, name in zip(torch.tensor(lpips_alex_normalized).tolist(), image_names)},

                                                            }
                                                        )

            with open(scene_dir + "/results.json", 'w') as fp:
                json.dump(full_dict[scene_dir], fp, indent=True, allow_nan=False)
            with open(scene_dir + "/per_view.json", 'w') as fp:
                json.dump(per_view_dict[scene_dir], fp, indent=True, allow_nan=False)
        except Exception as e:
            
            print("Unable to compute metrics for model", scene_dir)
            raise e

if __name__ == "__main__":
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument('--model_paths', '-m', required=True, nargs="+", type=str, default=[])
    args = parser.parse_args()
    evaluate(args.model_paths)
