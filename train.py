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
import copy
import hashlib
import json
import os
import random
import shutil
import sys
from argparse import ArgumentParser, Namespace
from random import randint
from time import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import network_gui, render
from scene import GaussianModel, Scene
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loader_utils import FineSampler, get_stamp_list
from utils.loss_utils import l1_loss, ssim
from utils.params_utils import explicit_cli_dests, merge_hparams
from utils.scene_utils import render_training_image
from utils.timer import Timer

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def camera_time(camera):
    return float(camera["time"] if isinstance(camera, dict) else camera.time)


def camera_name(camera):
    return str(
        camera.get("image_name", camera.get("uid", ""))
        if isinstance(camera, dict)
        else camera.image_name
    )


def _init_auxiliary_supervision(dataset, opt, pipe, background, gaussians, scene, train_cams, first_iter):
    """Initialize unified TG-4DGS Paradigm B auxiliary track loss and optional robust grid bounds."""
    if not opt.auxiliary_tracks:
        return None
    from scene.auxiliary_tracks import AuxiliaryTrackLoss

    expected_times = None
    if scene.dataset_type == "PanopticSports":
        expected_times = np.asarray(sorted({camera_time(cam) for cam in train_cams}), dtype=np.float32)

    auxiliary = AuxiliaryTrackLoss(
        path=opt.auxiliary_tracks,
        dataset_type=scene.dataset_type,
        source_path=dataset.source_path,
        device=gaussians.get_xyz.device,
        track_weight=opt.track_weight,
        static_weight=opt.static_weight,
        world_scale=getattr(dataset, "panoptic_world_scale", 1.0),
        expected_times=expected_times,
        dyn_fraction=getattr(opt, "track_dyn_fraction", 0.0),
        dyn_motion_ratio=getattr(opt, "track_dyn_motion_ratio", 0.004),
        dyn_weight=getattr(opt, "track_dyn_weight", 0.0),
        dyn_weight_end=getattr(opt, "track_dyn_weight_end", -1.0),
        bg_weight=getattr(opt, "track_bg_weight", 0.0),
        dyn_delta=getattr(opt, "track_dyn_delta", 0.25),
        assoc_k=getattr(opt, "track_assoc_k", 8),
    )

    if opt.robust_grid_bounds and first_iter == 1:
        from scene.grid_bounds import fit_robust_grid_bounds

        bounds_start = time()
        bounds = fit_robust_grid_bounds(
            gaussians,
            train_cams,
            auxiliary,
            lambda view: render(view, gaussians, pipe, background, stage="coarse",
                                cam_type=scene.dataset_type)["visibility_filter"],
            dataset_type=scene.dataset_type,
            max_expansion=getattr(opt, "grid_bounds_max_expansion", 0.0),
            clamp_to_init=getattr(opt, "grid_bounds_clamp_to_init", False),
        )
        bounds["fit_seconds"] = time() - bounds_start
        with open(os.path.join(scene.model_path, "grid_bounds.json"), "w", encoding="utf-8") as stream:
            json.dump(bounds, stream, indent=2, allow_nan=False)
        print(
            f"[{scene.dataset_type} grid] span ratios XYZ: {bounds['relative_span_xyz']} "
            f"worst-view opacity coverage: {bounds['worst_view_coverage_after']:.4f}"
        )
    return auxiliary


def scene_reconstruction(
    dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
    checkpoint_iterations, checkpoint, debug_from,
    gaussians, scene, stage, tb_writer, train_iter, timer,
    init_ref_xyz=None,
    color_comp=None,
    vignette_optimizer=None,
):
    first_iter = 0
    gaussians.training_setup(opt)
    if checkpoint:
        if stage == "coarse" and stage not in checkpoint:
            print("start from fine stage, skip coarse stage.")
            return
        if stage in checkpoint:
            (model_params, first_iter) = torch.load(checkpoint)
            gaussians.restore(model_params, opt)

    check_oversize = stage == "fine" and opt.oversize_radius_px > 0
    if check_oversize:
        if scene.dataset_type != "PanopticSports" or not 1 <= opt.oversize_min_cameras <= 63:
            raise ValueError("Multiview oversize pruning requires Panoptic cameras and a valid camera count")
        if opt.oversize_world_fraction <= 0 or opt.pruning_interval <= 0:
            raise ValueError("Multiview oversize pruning requires positive world scale and interval")
        gaussians.start_oversize_tracking()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0
    final_iter = train_iter

    progress_bar = tqdm(range(first_iter, final_iter), desc="Training progress")
    first_iter += 1
    video_cams = scene.getVideoCameras()
    train_cams = scene.getTrainCameras()
    max_gaussians = max(1, int(opt.max_gaussians))
    lazy_camera_stack = scene.dataset_type == "dynerf" and len(train_cams) > 512

    if not viewpoint_stack and not opt.dataloader:
        if lazy_camera_stack:
            viewpoint_stack = list(range(len(train_cams)))
            temp_list = viewpoint_stack.copy()
        else:
            viewpoint_stack = [i for i in train_cams]
            temp_list = copy.deepcopy(viewpoint_stack)

    batch_size = opt.batch_size
    print("data loading done")
    if opt.dataloader:
        viewpoint_stack = scene.getTrainCameras()
        if opt.custom_sampler is not None:
            sampler = FineSampler(viewpoint_stack)
            viewpoint_stack_loader = DataLoader(
                viewpoint_stack, batch_size=batch_size, sampler=sampler, num_workers=16, collate_fn=list
            )
            random_loader = False
        else:
            viewpoint_stack_loader = DataLoader(
                viewpoint_stack, batch_size=batch_size, shuffle=True, num_workers=16, collate_fn=list
            )
            random_loader = True
        loader = iter(viewpoint_stack_loader)

    if stage == "coarse" and opt.zerostamp_init:
        load_in_memory = True
        temp_list = get_stamp_list(viewpoint_stack, 0)
        viewpoint_stack = temp_list.copy()
    else:
        load_in_memory = False

    count = 0
    camera_schedule = hashlib.sha256()
    auxiliary = None
    if stage == "fine":
        auxiliary = _init_auxiliary_supervision(
            dataset, opt, pipe, background, gaussians, scene, train_cams, first_iter
        )

    defog_pruner = None
    defog_interval = int(getattr(opt, "defog_interval", 0))
    if defog_interval > 0 and init_ref_xyz is not None:
        from utils.defog_pruner import TrainOnlyInteriorDefogPruner, extract_train_camera_centers
        train_cam_centers = extract_train_camera_centers(train_cams)
        defog_pruner = TrainOnlyInteriorDefogPruner(
            init_ref_points=init_ref_xyz,
            train_cam_centers=train_cam_centers,
            device=gaussians.get_xyz.device,
            min_mvs_dist=getattr(opt, "defog_min_mvs_dist", 0.35),
            min_scale=getattr(opt, "defog_min_scale", 0.03),
            max_opacity=getattr(opt, "defog_max_opacity", 0.20),
            hull_margin=getattr(opt, "defog_hull_margin", 0.20),
        )
        if defog_pruner.enabled:
            print(
                f"[{stage}] Interior defog pruner active: {len(train_cam_centers)} train cams, "
                f"interval={defog_interval}, margin={defog_pruner.hull_margin}m, "
                f"mvs_dist>{defog_pruner.min_mvs_dist}m, scale>{defog_pruner.min_scale}m, op<{defog_pruner.max_opacity}"
            )
        else:
            defog_pruner = None

    profile_training = stage == "fine"
    if profile_training:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        profile_start = time()

    schedule_events = []
    for iteration in range(first_iter, final_iter + 1):
        if network_gui.conn is None:
            network_gui.try_connect()
        while network_gui.conn is not None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam is not None:
                    count += 1
                    viewpoint_index = count % len(video_cams)
                    if (count // len(video_cams)) % 2 != 0:
                        viewpoint_index = len(video_cams) - viewpoint_index - 1
                    viewpoint = video_cams[viewpoint_index]
                    custom_cam.time = camera_time(viewpoint)
                    net_image = render(
                        custom_cam, gaussians, pipe, background, scaling_modifer,
                        stage=stage, cam_type=scene.dataset_type,
                    )["render"]
                    net_image_bytes = memoryview(
                        (torch.clamp(net_image, min=0, max=1.0) * 255)
                        .byte().permute(1, 2, 0).contiguous().cpu().numpy()
                    )
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                print(e)
                network_gui.conn = None

        iter_start.record()
        gaussians.update_learning_rate(iteration)
        if iteration in (1, final_iter):
            event = dict(
                iteration=iteration,
                xyz_trainable=gaussians._xyz.requires_grad,
                xyz_lr=next(group["lr"] for group in gaussians.optimizer.param_groups if group["name"] == "xyz"),
                gaussian_count=int(gaussians.get_xyz.shape[0]),
            )
            schedule_events.append(event)
            print("[{} geometry] {}".format(stage, event))

        if iteration % 1000 == 0 and (stage == "fine" or not getattr(opt, "sh_fine_only", False)):
            gaussians.oneupSHdegree()

        # Pick a random camera batch
        if opt.dataloader and not load_in_memory:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                print("reset dataloader into random dataloader.")
                if not random_loader:
                    viewpoint_stack_loader = DataLoader(
                        viewpoint_stack, batch_size=opt.batch_size, shuffle=True, num_workers=32, collate_fn=list
                    )
                    random_loader = True
                loader = iter(viewpoint_stack_loader)
                viewpoint_cams = next(loader)
        else:
            viewpoint_cams = []
            while len(viewpoint_cams) < batch_size:
                selected_view = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
                viewpoint_cam = train_cams[selected_view] if lazy_camera_stack else selected_view
                if not viewpoint_stack:
                    viewpoint_stack = temp_list.copy()
                viewpoint_cams.append(viewpoint_cam)
            if not viewpoint_cams:
                continue
        camera_schedule.update(
            (str(iteration) + ":" + ",".join(camera_name(cam) for cam in viewpoint_cams) + "\n").encode("utf-8")
        )

        if (iteration - 1) == debug_from:
            pipe.debug = True

        images = []
        gt_images = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        auxiliary_losses = []
        if auxiliary is not None:
            auxiliary.refresh(gaussians, iteration)
            auxiliary_sample = auxiliary.sample(gaussians)

        for viewpoint_cam in viewpoint_cams:
            render_pkg = render(viewpoint_cam, gaussians, pipe, background, stage=stage, cam_type=scene.dataset_type)
            if auxiliary is not None:
                aux_end = int(getattr(opt, "track_dyn_anneal_end_iter", 0))
                aux_denom = aux_end if aux_end > 0 else final_iter
                aux_progress = min(1.0, float(iteration - 1) / float(max(aux_denom - 1, 1)))
                auxiliary_losses.append(auxiliary.loss(render_pkg["means3D"], camera_time(viewpoint_cam), auxiliary_sample, progress=aux_progress))
            image = render_pkg["render"]
            if color_comp is not None and color_comp.enabled:
                image = color_comp.apply(image, viewpoint_cam)
            viewspace_point_tensor = render_pkg["viewspace_points"]
            visibility_filter = render_pkg["visibility_filter"]
            radii = render_pkg["radii"]
            images.append(image.unsqueeze(0))
            if scene.dataset_type != "PanopticSports":
                gt_image = viewpoint_cam.original_image.cuda()
            else:
                gt_image = viewpoint_cam["image"].cuda()
            gt_images.append(gt_image.unsqueeze(0))
            radii_list.append(radii.unsqueeze(0))
            if check_oversize and opt.pruning_from_iter < iteration < opt.densify_until_iter:
                cam_id = viewpoint_cam.get("camera_id", viewpoint_cam.get("cam_id"))
                gaussians.record_oversize_view(cam_id, radii, opt.oversize_radius_px)
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)

        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)
        image_tensor = torch.cat(images, 0)
        gt_image_tensor = torch.cat(gt_images, 0)

        Ll1 = l1_loss(image_tensor, gt_image_tensor[:, :3, :, :])
        psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
        loss = Ll1
        if stage == "fine" and hyper.time_smoothness_weight != 0:
            tv_loss = gaussians.compute_regulation(
                hyper.time_smoothness_weight, hyper.l1_time_planes, hyper.plane_tv_weight
            )
            loss = loss + tv_loss
        if opt.lambda_dssim != 0:
            ssim_loss = ssim(image_tensor, gt_image_tensor)
            loss = loss + opt.lambda_dssim * (1.0 - ssim_loss)
        aux_track_val = 0.0
        if auxiliary_losses:
            track_loss, static_loss = torch.stack([torch.stack(pair) for pair in auxiliary_losses]).mean(0)
            ramp_steps = max(1, int(opt.track_ramp_steps))
            ramp = min(1.0, max(0.0, (iteration - opt.track_ramp_start) / ramp_steps))
            loss = loss + ramp * (track_loss + static_loss)
            aux_track_val = float(track_loss.detach().item())
            if iteration == 1 or iteration % 1000 == 0:
                aux_end_log = int(getattr(opt, "track_dyn_anneal_end_iter", 0))
                aux_denom_log = aux_end_log if aux_end_log > 0 else final_iter
                aux_p = min(1.0, float(iteration - 1) / float(max(aux_denom_log - 1, 1)))
                dyn_info = f" dyn_pool={len(auxiliary.dyn_pool)} dyn_w={auxiliary.current_dyn_weight(aux_p):.4g}" if getattr(auxiliary, "dyn_pool", None) is not None else ""
                print(
                    f"[{scene.dataset_type} auxiliary {iteration}] "
                    f"track={aux_track_val:.7g} static={static_loss.item():.7g} ramp={ramp:.3f}{dyn_info}"
                )
        if stage == "fine" and opt.opacity_reg > 0:
            loss = loss + opt.opacity_reg * gaussians.get_opacity.mean()
        sh_rest_reg = float(getattr(opt, "sh_rest_reg", 0.0))
        if stage == "fine" and sh_rest_reg > 0 and gaussians.active_sh_degree > 0 and gaussians._features_rest.numel() > 0:
            sh_reg_val = gaussians._features_rest.pow(2).sum(dim=(1, 2)).mean()
            loss = loss + sh_rest_reg * sh_reg_val
            if iteration in (1000, 2000, 5000, 10000, final_iter):
                f_rest_rms = float(gaussians._features_rest.detach().pow(2).mean().sqrt().item())
                print(f"[SH {iteration}] active_sh={gaussians.active_sh_degree} f_rest_rms={f_rest_rms:.5f} sh_reg_loss={(sh_rest_reg * sh_reg_val).detach().item():.6g}")

        if color_comp is not None and color_comp.enabled:
            cc_reg = float(getattr(opt, "cam_color_reg", 0.01))
            if cc_reg > 0:
                loss = loss + cc_reg * color_comp.reg_loss()
            if stage == "fine" and iteration in (1000, 5000, 10000, final_iter):
                st = color_comp.summary_stats()
                print(f"[CamColor {iteration}] gain_std={st['gain_std']:.4f} gain=[{st['gain_min']:.3f},{st['gain_max']:.3f}] bias_std={st['bias_std']:.4f} bias=[{st['bias_min']:.3f},{st['bias_max']:.3f}]")

        vig = getattr(gaussians, "_shared_vignette", None)
        if vig is not None:
            vig_reg = float(getattr(opt, "vignette_reg", 0.0005))
            if vig_reg > 0:
                loss = loss + vig_reg * vig.reg_loss()
            if (stage == "coarse" and iteration == final_iter) or (stage == "fine" and iteration in (1000, 5000, 10000, final_iter)):
                vst = vig.summary_stats()
                print(f"[Vignette {stage} {iteration}] v1={vst['v1_rgb']} v2={vst['v2_rgb']} rms={vst['coeffs_rms']:.5f}")

        if not torch.isfinite(loss).all():
            failure = dict(
                stage=stage,
                iteration=iteration,
                reason="non-finite total loss",
                image_finite_fraction=float(torch.isfinite(image_tensor).float().mean()),
                photometric_l1=float(l1_loss(image_tensor, gt_image_tensor[:, :3, :, :]).detach()),
                nonfinite_deformation_parameters=[
                    name for name, value in gaussians._deformation.named_parameters()
                    if not torch.isfinite(value).all()
                ],
                gaussian_count=int(gaussians.get_xyz.shape[0]),
            )
            with open(os.path.join(scene.model_path, "numerical_failure.json"), "w") as stream:
                json.dump(failure, stream, indent=2)
            raise FloatingPointError(str(failure))

        loss.backward()
        if stage == "fine" and opt.deformation_grad_clip > 0:
            try:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    gaussians._deformation.parameters(), opt.deformation_grad_clip, error_if_nonfinite=True
                )
            except RuntimeError as error:
                failure = dict(
                    stage=stage,
                    iteration=iteration,
                    reason="non-finite deformation gradient",
                    parameters=[
                        name for name, value in gaussians._deformation.named_parameters()
                        if value.grad is not None and not torch.isfinite(value.grad).all()
                    ],
                )
                with open(os.path.join(scene.model_path, "numerical_failure.json"), "w") as stream:
                    json.dump(failure, stream, indent=2)
                raise FloatingPointError(str(failure)) from error
            if tb_writer:
                tb_writer.add_scalar("fine/deformation_gradient_norm", grad_norm.item(), iteration)

        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for vp in viewspace_point_tensor_list:
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + vp.grad
        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_psnr_for_log = 0.4 * psnr_ + 0.6 * ema_psnr_for_log
            total_point = gaussians._xyz.shape[0]
            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.7f}",
                    "psnr": f"{psnr_:.2f}",
                    "point": f"{total_point}",
                    "track": f"{aux_track_val:.5f}",
                })
                progress_bar.update(10)
            if iteration == final_iter:
                progress_bar.close()

            timer.pause()
            training_report(
                tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end),
                testing_iterations, scene, render, [pipe, background], stage, scene.dataset_type,
            )
            if tb_writer and auxiliary_losses:
                tb_writer.add_scalar(stage + "/auxiliary_track_loss", aux_track_val, iteration)
            oversize_until = opt.prune_until_iter if opt.prune_until_iter > 0 else final_iter
            pruned_final_oversize = False
            if (check_oversize
                    and iteration == final_iter
                    and opt.pruning_from_iter < iteration <= oversize_until
                    and iteration % opt.pruning_interval == 0):
                soft_cap = opt.oversize_world_fraction * scene.cameras_extent if iteration < opt.densify_until_iter else None
                hard_cap = opt.max_world_scale_fraction * scene.cameras_extent if opt.max_world_scale_fraction > 0 else None
                oversize_count = gaussians.prune_oversize(
                    opt.oversize_min_cameras,
                    soft_cap,
                    hard_max_world_scale=hard_cap,
                )
                pruned_final_oversize = True
                if oversize_count:
                    print(f"\n[ITER {iteration}] Oversize pruning removed {oversize_count} Gaussians")
            if iteration in saving_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration, stage)
            if dataset.render_process:
                if (iteration < 1000 and iteration % 10 == 9) or (iteration < 3000 and iteration % 50 == 49) or (iteration < 60000 and iteration % 100 == 99):
                    if train_cams:
                        render_training_image(
                            scene, gaussians, [train_cams[iteration % len(train_cams)]],
                            render, pipe, background, stage + "train", iteration,
                            timer.get_elapsed_time(), scene.dataset_type,
                        )
            timer.start()

            # Densification & pruning
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)

                if stage == "coarse":
                    opacity_threshold = opt.opacity_threshold_coarse
                    densify_threshold = opt.densify_grad_threshold_coarse
                else:
                    opacity_threshold = (
                        opt.opacity_threshold_fine_init
                        - iteration * (opt.opacity_threshold_fine_init - opt.opacity_threshold_fine_after) / opt.densify_until_iter
                    )
                    densify_threshold = (
                        opt.densify_grad_threshold_fine_init
                        - iteration * (opt.densify_grad_threshold_fine_init - opt.densify_grad_threshold_after) / opt.densify_until_iter
                    )

                if (iteration > opt.densify_from_iter
                        and iteration % opt.densification_interval == 0
                        and gaussians.get_xyz.shape[0] < max_gaussians):
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify(
                        densify_threshold, opacity_threshold, scene.cameras_extent,
                        size_threshold, 5, 5, scene.model_path, iteration, stage,
                    )
                if (iteration > opt.pruning_from_iter
                        and iteration % opt.pruning_interval == 0
                        and len(gaussians.get_xyz) > opt.prune_min_gaussians):
                    size_threshold = 20 if iteration > opt.opacity_reset_interval and not check_oversize else None
                    scale_cap = opt.max_world_scale_fraction if (stage == "fine" and not check_oversize) else 0.0
                    gaussians.prune(
                        densify_threshold, opacity_threshold, scene.cameras_extent,
                        size_threshold, max_world_scale_fraction=scale_cap,
                    )
                if iteration % opt.densification_interval == 0 and gaussians.get_xyz.shape[0] < max_gaussians and opt.add_point:
                    gaussians.grow(5, 5, scene.model_path, iteration, stage)
                if iteration % opt.opacity_reset_interval == 0:
                    print("reset opacity")
                    gaussians.reset_opacity()
            elif (stage == "fine"
                  and not check_oversize
                  and iteration >= opt.densify_until_iter
                  and iteration <= opt.prune_until_iter
                  and iteration % opt.pruning_interval == 0
                  and len(gaussians.get_xyz) > opt.prune_min_gaussians):
                gaussians.prune(
                    opt.densify_grad_threshold_after, opt.opacity_threshold_fine_after,
                    scene.cameras_extent, None, max_world_scale_fraction=opt.max_world_scale_fraction,
                )

            if (check_oversize
                    and not pruned_final_oversize
                    and opt.pruning_from_iter < iteration <= oversize_until
                    and iteration % opt.pruning_interval == 0):
                soft_cap = opt.oversize_world_fraction * scene.cameras_extent if iteration < opt.densify_until_iter else None
                hard_cap = opt.max_world_scale_fraction * scene.cameras_extent if opt.max_world_scale_fraction > 0 else None
                oversize_count = gaussians.prune_oversize(
                    opt.oversize_min_cameras,
                    soft_cap,
                    hard_max_world_scale=hard_cap,
                )
                if oversize_count:
                    print(f"\n[ITER {iteration}] Oversize pruning removed {oversize_count} Gaussians")

            if defog_pruner is not None:
                defog_from = int(getattr(opt, "defog_from_iter", 1000))
                defog_until_cfg = int(getattr(opt, "defog_until_iter", 0))
                defog_until = defog_until_cfg if defog_until_cfg > 0 else (opt.densify_until_iter - 1)
                if stage == "coarse":
                    defog_until = min(defog_until, final_iter - 1)
                else:
                    defog_until = min(defog_until, opt.densify_until_iter - 1)
                if defog_from <= iteration <= defog_until and iteration % defog_interval == 0:
                    defog_count = defog_pruner.prune(gaussians)
                    if defog_count:
                        print(f"\n[ITER {iteration}] Interior defog pruning removed {defog_count} Gaussians")

            if iteration < final_iter:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                if color_comp is not None and color_comp.enabled:
                    color_comp.optimizer.step()
                    color_comp.optimizer.zero_grad(set_to_none=True)
                if vignette_optimizer is not None:
                    vignette_optimizer.step()
                    vignette_optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + f"_{stage}_" + str(iteration) + ".pth")

    if profile_training:
        torch.cuda.synchronize()
        elapsed = time() - profile_start
        with open(os.path.join(scene.model_path, "fine_profile.json"), "w") as stream:
            json.dump(
                dict(
                    seconds=elapsed,
                    seconds_per_iteration=elapsed / max(1, final_iter - first_iter + 1),
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024 ** 3,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024 ** 3,
                ),
                stream,
                indent=2,
            )
    with open(os.path.join(scene.model_path, stage + "_schedule.json"), "w") as stream:
        json.dump(
            dict(
                first_iteration=first_iter,
                final_iteration=final_iter,
                camera_schedule_sha256=camera_schedule.hexdigest(),
                gaussian_count=int(gaussians.get_xyz.shape[0]),
                schedule_events=schedule_events,
            ),
            stream,
            indent=2,
        )


def training(dataset, hyper, opt, pipe, testing_iterations, saving_iterations,
             checkpoint_iterations, checkpoint, debug_from, expname, coarse_only=False):
    tb_writer = prepare_output_and_logger(expname)
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    timer = Timer()
    scene = Scene(dataset, gaussians, load_coarse=None)
    split_manifest = os.path.join(dataset.source_path, "camera_split.json")
    if scene.getValidationCameras() is not None and os.path.isfile(split_manifest):
        shutil.copy2(split_manifest, os.path.join(args.model_path, "camera_split.json"))

    init_ref_xyz = gaussians.get_xyz.detach().cpu().numpy().copy()
    color_comp = None
    if getattr(opt, "cam_color_comp", False):
        from utils.camera_color_comp import TrainCameraColorCompensator
        color_comp = TrainCameraColorCompensator(
            scene.getTrainCameras(),
            device=gaussians.get_xyz.device,
            lr=getattr(opt, "cam_color_lr", 0.002),
        )
        if color_comp.enabled:
            print(f"[CamColor] Train-only zero-mean affine compensation active on {len(color_comp.camera_keys)} train cams (lr={getattr(opt, 'cam_color_lr', 0.002)}, reg={getattr(opt, 'cam_color_reg', 0.01)})")
    vignette_optimizer = None
    if getattr(gaussians, "_shared_vignette", None) is not None:
        gaussians._shared_vignette = gaussians._shared_vignette.to(gaussians.get_xyz.device)
        vig_lr = float(getattr(opt, "vignette_lr", 0.002))
        vignette_optimizer = torch.optim.Adam(gaussians._shared_vignette.parameters(), lr=vig_lr)
        print(f"[Vignette] Shared camera-agnostic radial vignetting active (6 global params, lr={vig_lr}, reg={getattr(opt, 'vignette_reg', 0.0005)})")

    timer.start()
    scene_reconstruction(
        dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
        checkpoint_iterations, checkpoint, debug_from,
        gaussians, scene, "coarse", tb_writer, opt.coarse_iterations, timer,
        init_ref_xyz=init_ref_xyz,
        color_comp=color_comp,
        vignette_optimizer=vignette_optimizer,
    )
    if coarse_only:
        return
    timer.start()
    scene_reconstruction(
        dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
        checkpoint_iterations, checkpoint, debug_from,
        gaussians, scene, "fine", tb_writer, opt.iterations, timer,
        init_ref_xyz=init_ref_xyz,
        color_comp=color_comp,
        vignette_optimizer=vignette_optimizer,
    )
    if getattr(gaussians, "_shared_vignette", None) is not None:
        gaussians._shared_vignette.save_audit_json(os.path.join(scene.model_path, "shared_vignette.json"))
    if color_comp is not None and color_comp.enabled:
        color_comp.save_audit_json(os.path.join(scene.model_path, "cam_color_comp.json"))


def prepare_output_and_logger(expname):
    if not args.model_path:
        args.model_path = os.path.join("./output/", expname)
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations,
                    scene: Scene, renderFunc, renderArgs, stage, dataset_type):
    if tb_writer:
        tb_writer.add_scalar(f"{stage}/train_loss_patches/l1_loss", Ll1.item(), iteration)
        tb_writer.add_scalar(f"{stage}/train_loss_patchestotal_loss", loss.item(), iteration)
        tb_writer.add_scalar(f"{stage}/iter_time", elapsed, iteration)

    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        train_cameras = scene.getTrainCameras()
        validation_configs = ({
            "name": "train",
            "cameras": [train_cameras[idx % len(train_cameras)] for idx in range(10, 5000, 299)]
            if len(train_cameras) else [],
        },)
        for config in validation_configs:
            if config["cameras"]:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config["cameras"]):
                    image = torch.clamp(
                        renderFunc(viewpoint, scene.gaussians, stage=stage, cam_type=dataset_type, *renderArgs)["render"],
                        0.0, 1.0,
                    )
                    if dataset_type == "PanopticSports":
                        gt_image = torch.clamp(viewpoint["image"].to("cuda"), 0.0, 1.0)
                    else:
                        gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    try:
                        if tb_writer and idx < 5:
                            tb_writer.add_images(
                                stage + "/" + config["name"] + "_view_{}/render".format(camera_name(viewpoint)),
                                image[None], global_step=iteration,
                            )
                            if iteration == testing_iterations[0]:
                                tb_writer.add_images(
                                    stage + "/" + config["name"] + "_view_{}/ground_truth".format(camera_name(viewpoint)),
                                    gt_image[None], global_step=iteration,
                                )
                    except Exception:
                        pass
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image, mask=None).mean().double()
                psnr_test /= len(config["cameras"])
                l1_test /= len(config["cameras"])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config["name"], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(stage + "/" + config["name"] + "/loss_viewpoint - l1_loss", l1_test, iteration)
                    tb_writer.add_scalar(stage + "/" + config["name"] + "/loss_viewpoint - psnr", psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram(f"{stage}/scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar(f"{stage}/total_points", scene.gaussians.get_xyz.shape[0], iteration)
            tb_writer.add_scalar(
                f"{stage}/deformation_rate",
                scene.gaussians._deformation_table.sum() / scene.gaussians.get_xyz.shape[0],
                iteration,
            )
            tb_writer.add_histogram(
                f"{stage}/scene/motion_histogram",
                scene.gaussians._deformation_accum.mean(dim=-1) / 100,
                iteration,
                max_bins=500,
            )
        torch.cuda.empty_cache()


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    torch.cuda.empty_cache()
    parser = ArgumentParser(description="TG-4DGS Paradigm B training script")
    setup_seed(6666)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[3000, 7000, 14000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[14000, 20000, 30_000, 45000, 60000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--coarse_only", action="store_true")
    parser.add_argument("--no_robust_grid_bounds", dest="robust_grid_bounds", action="store_false")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--expname", type=str, default="")
    parser.add_argument("--configs", type=str, default="")

    argv = sys.argv[1:]
    args = parser.parse_args(argv)
    if args.configs:
        import mmcv
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config, cli_overrides=explicit_cli_dests(parser, argv))
    if args.iterations not in args.save_iterations:
        args.save_iterations.append(args.iterations)
    if args.robust_grid_bounds and not args.auxiliary_tracks:
        parser.error("--robust_grid_bounds requires --auxiliary_tracks")
    if args.static_weight and not args.auxiliary_tracks:
        parser.error("--static_weight > 0 requires --auxiliary_tracks")
    if any(not np.isfinite(w) or w < 0 for w in (args.track_weight, args.static_weight)):
        parser.error("--track_weight and --static_weight must be finite and nonnegative")

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    if args.seed is not None:
        setup_seed(args.seed)

    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args), hp.extract(args), op.extract(args), pp.extract(args),
        args.test_iterations, args.save_iterations, args.checkpoint_iterations,
        args.start_checkpoint, args.debug_from, args.expname, coarse_only=args.coarse_only,
    )
    print("\nTraining complete.")
