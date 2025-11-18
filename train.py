"""Adapted from Relightable3DGaussians"""

import sys
import random
from scene.camera import render
from utils.graphics_utils import rgb_to_srgb
from utils import *
from utils import MathUtils as MU
from utils.graphics_utils import image_diff_AE

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import torchvision
from torchvision.utils import save_image, make_grid
from lpipsPyTorch import lpips

import numpy as np

from scene import GaussianCloud, Scene, MultiViewCamera

import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from argparse import Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, ArgumentParserWithDefaults
from collections import defaultdict

from tqdm import tqdm
import time

from typing import Callable, Any, TYPE_CHECKING, Type

if TYPE_CHECKING:
    from scene import _Camera, MultiViewCamera

iterations = 0

def visualize_depth(depth: Tensor, near: float=0.2, far: float=None) -> Tensor:
    """copied and adapted from R3DG"""
    # depth = depth[0].detach().cpu().numpy()
    depth = depth.detach().cpu().numpy()
    colormap = matplotlib.colormaps['turbo']
    curve_fn = lambda x: -np.log(x + np.finfo(np.float32).eps)
    eps = np.finfo(np.float32).eps
    near = max( near if near else depth.min(), 0)
    far = far if far else depth.max()
    near -= eps
    far += eps
    near, far, depth = [curve_fn(x) for x in [near, far, depth]]
    depth = np.nan_to_num(
        np.clip((depth - np.minimum(near, far)) / np.abs(far - near), 0, 1))
    vis = colormap(depth)[:, :, :3]

    out_depth = np.clip(np.nan_to_num(vis), 0., 1.)
    return torch.from_numpy(out_depth).float().cuda().permute(2,0,1)


def training(dataset: ModelParams, opt: OptimizationParams, pipe: PipelineParams, 
             args: Namespace, is_pbr: bool = False, **PREPROCESSOR_MAKROS):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)

    # DEBUG
    # torch.cuda.memory._record_memory_history()

    # -------------------------------------------------------------------
    # Setup Gaussians
    # -------------------------------------------------------------------
    pbr_kwargs = dict()
    gaussians = GaussianCloud( max_sh_degree=dataset.sh_degree, train=True, use_pbr=is_pbr,
                               min_age=opt.minimal_procreation_age,
                               recovery_time=opt.procreation_recovery,
                               debug=dataset.debug_tensors )
    
    if args.checkpoint:
        print("Create Scene from checkpoint {}".format(args.checkpoint))
        scene: Scene = Scene.load_scene( gaussians, dataset, load_iteration=-1, 
                                        resolution_scales=[float(dataset.resolution)], debug_tensors=dataset.debug_tensors, **PREPROCESSOR_MAKROS )
        first_iter = gaussians.create_from_ckpt(Path(args.checkpoint, f"chkpnt{scene.loaded_iter}.pth"), dataset.max_objects, restore_optimizer=True)
        # dataset.max_objects?
    else:
        scene: Scene = Scene.load_scene( gaussians, dataset, resolution_scales=[float(dataset.resolution)], 
                                        debug=pipe.debug, debug_tensors=dataset.debug_tensors, 
                                        normalize_scene=False, **PREPROCESSOR_MAKROS )
        if scene.loaded_iter:
            gaussians.load_ply( Path( dataset.model_path, "point_cloud",
                                     "iteration_" + str(scene.loaded_iter),
                                     "point_cloud.ply" ),
                                dataset.max_objects
                            )
        else:   # if loaded_iter is 0
            gaussians.create_from_pcd( scene.scene_info.point_cloud, scene.cameras_extent, dataset.max_objects,
                                       extra_objects=args.extra_objects)
        
    gaussians.training_setup(opt)
    
    # TODO float(dataset.resolution)
    train_cameras = scene.get_train_cameras(float(dataset.resolution))
    
    # -------------------------------------------------------------------
    # Prepare render function and bg
    # -------------------------------------------------------------------
    render_fn = render
    background = MU.float3(1, 1, 1) if dataset.white_background else MU.float3(0, 0, 0)

    # -------------------------------------------------------------------
    # GUI
    # -------------------------------------------------------------------
    windows = None
    # TODO support gui
    # if args.gui:
    #     cam = scene.getTrainCameras()[0]
    #     c2w = cam.c2w.detach().cpu().numpy()
    #     center = gaussians.get_xyz.mean(dim=0).detach().cpu().numpy()

    #     render_kwargs = {"pc": gaussians, "pipe": pipe, "bg_color": background, "opt": opt, "is_training": False,
    #                      "dict_params": pbr_kwargs}

    #     windows = GUI(cam.image_height, cam.image_width, cam.FoVy,
    #                   c2w=c2w, center=center,
    #                   render_fn=render_fn, render_kwargs=render_kwargs,
    #                   mode='pbr')

    # -------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------
    viewpoint_stack = None
    ema_dict_for_log = defaultdict(int)
    progress_bar = tqdm(range(first_iter + 1, opt.iterations + 1), desc="Training progress",
                        initial=first_iter, total=opt.iterations)
    
    # Set densification Interval to exactly one episode of training views
    if opt.densification_interval <= 0:
        opt.densification_interval = train_cameras.view_count
    
    for iteration in progress_bar:
        global iterations
        iterations += 1

        gaussians.update_learning_rate(iteration, unlock_at=opt.densify_until_iter * 0.66)

        # DEBUG
        # if iteration == 3001:
        #     torch.cuda.memory._record_memory_history()
        
        if windows is not None:
            windows.render()

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0: # and iteration >= ( (opt.densify_until_iter//3) * int(not PREPROCESSOR_MAKROS.get("SH_POS_GRADIENT", False)) ) :
            gaussians.oneup_SH_degree()
        
        # Every 1000 update visibility
        # if is_pbr and iteration % 1000 == 0:
        #     gaussians.update_visibility(pipe.sample_num)

        if dataset.random_background is True:
            background = MU.float3( *np.random.rand(3) )
        
        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack: list[int] = train_cameras.camera_ids.copy()

        loss = 0
        viewpoint_cam_id = viewpoint_stack.pop(random.randint(0, len(viewpoint_stack) - 1))
        train_cameras.select_view( viewpoint_cam_id )

        # # select same camera for debugging
        # train_cameras.select_view(train_cameras.camera_ids[0])

        # Render
        if (iteration - 1) == args.debug_from:
            pipe.debug = True

        pbr_kwargs["iteration"] = iteration - first_iter
        render_pkg = render_fn(
            train_cameras, scene, pipe, background, opt=opt, is_training=True, 
            iteration=iteration, # dict_params=pbr_kwargs, 
            stochastic_sample_rate=pipe.stochastic_sample_rate if pipe.stochastic_sampling else 1.0
        )

        visibility_mask = render_pkg["id_mask"] # bool mask
        
        # Loss
        tb_dict = render_pkg.get("tb_dict")
        loss += render_pkg["loss"]
        if not loss.requires_grad or loss != loss:
            # loss was nan or doesn't have a gradient, this is probably because stochastic samples were used that don't intersect
            print("loss is nan, skip")
            continue
        TimeTracker.start_tracking("backward pass")
        loss.backward()
        TimeTracker.stop_tracking("backward pass")

        psnr = 0
        with torch.no_grad():
            if pipe.save_training_vis:
                save_training_vis(train_cameras, scene, background, render_fn,
                                  pipe, opt, is_pbr, first_iter, iteration, pbr_kwargs)
            # Progress bar
            pbar_dict = {"num": scene.gaussian_cloud.active_gaussians}
            # TODO
            if is_pbr and False:
                pbar_dict["light_mean"] = direct_env_light.get_env.mean().item()
                pbar_dict["env"] = direct_env_light.H
                
            for k in tb_dict:
                if k in ["psnr"]:
                    ema_dict_for_log[k] = 0.4 * tb_dict[k] + 0.6 * ema_dict_for_log[k]
                    pbar_dict[k] = f"{ema_dict_for_log[k]:.{7}f}"
            # if iteration % 10 == 0:
            progress_bar.set_postfix(pbar_dict)

            # Log and save
            psnr = training_report(tb_writer, iteration, tb_dict,
                            scene, render_fn, pipe=pipe, args=args, opt=opt,
                            bg_color=background, dict_params=pbr_kwargs)

            # densification
            MIN_OPACITY = 0.01  # 0.01 is from nvidia, min opacity 0.005 splatting
            if iteration <= opt.densify_until_iter: # iteration > opt.densify_from_iter and 
                # start tracking gradients etc only after warmup
                # uses gradient of positions and render information of how many objects were hit
                gaussians.add_densification_stats( visibility_mask, render_pkg["hit_weight"], train_cameras.position )
                torch.max(
                    gaussians.max_radii2D[:gaussians.active_gaussians], 
                    render_pkg["radii"],
                    out=gaussians.max_radii2D[:gaussians.active_gaussians]
                )
                # -----------------------------------------------------------------------------------
                # DEBUG prints
                # po_gra_lens = MU.length( gaussians._positions.grad, dim=-1 )
                # print("positions grad")
                # print( po_gra_lens.min(), po_gra_lens.max(), po_gra_lens.mean(), po_gra_lens.median() )
                # -----------------------------------------------------------------------------------
                
                if (iteration - opt.densify_from_iter) % opt.densification_interval == 0 and iteration >= opt.densify_from_iter:
                    max_size_threshold = (1/32) if iteration > min(opt.opacity_reset_interval, 5000) else None
                    
                    # min_size_threshold = opt.screen_occupancy_threshold * ( train_cameras.width * train_cameras.height ) * pipe.stochastic_sample_rate if pipe.stochastic_sampling else 1
                    densify_grad_normal_threshold = opt.densify_grad_normal_threshold if iteration > opt.normal_densify_from_iter else 99999
                    min_contribution = opt.image_contribution_threshold
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold, MIN_OPACITY, scene.cameras_extent,    
                        max_size_threshold,
                        iteration=iteration, tb_writer=tb_writer,
                        _path=None if pipe.no_hist_export else args.model_path,
                        histograms=not pipe.no_histograms
                    )
                    
                if (iteration % opt.opacity_reset_interval == 0 and iteration != opt.densify_until_iter) or (
                        dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
                    
            elif iteration % opt.densification_interval == 0:
                # continue debug printing histograms 
                if not pipe.no_histograms:
                    gaussians.debug_histograms( None if pipe.no_hist_export else args.model_path, iteration, min_grad=opt.densify_grad_threshold, tb_writer=tb_writer )
            
            # add a final pruning step to get rid of baggage
            if iteration >= opt.final_prune_at - len(train_cameras.camera_ids) and iteration <= opt.final_prune_at:
                gaussians.add_densification_stats( visibility_mask, render_pkg["hit_weight"], train_cameras.position )
                
                if iteration == opt.final_prune_at:
                    gaussians.prune( MIN_OPACITY/10, None,
                                     opt.image_contribution_threshold, prune_noise=False )
                    gaussians.rebundle()
                    # gaussians.reset_opacity() # TODO, is this really beneficial?
                            
            # Optimizer step
            gaussians.step(camera_pos=train_cameras.position)
            for component in pbr_kwargs.values():
                try:
                    component.step()
                except:
                    pass
                
            # DEBUG
            # if iteration == 1000 or iteration == 3100:
            #     torch.cuda.memory._dump_snapshot( str( Path(dataset.model_path) / f"memory_snapshot_{iteration}.pickle" ) )
            #     torch.cuda.memory._record_memory_history(enabled=None)  # disable tracking

            # save checkpoints
            if iteration % args.save_interval == 0 or iteration == args.iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            if iteration % args.checkpoint_interval == 0 or iteration == args.iterations:
                
                torch.save((gaussians.capture(), iteration),
                           Path(scene.model_path, "chkpnt" + str(iteration) + ".pth"))

                for com_name, component in pbr_kwargs.items():
                    try:
                        torch.save((component.capture(), iteration),
                                   Path(scene.model_path, f"{com_name}_chkpnt" + str(iteration) + ".pth"))
                        print("\n[ITER {}] Saving Checkpoint".format(iteration))
                    except:
                        pass

                    print("[ITER {}] Saving {} Checkpoint".format(iteration, com_name))
    
    if dataset.eval:
        psnr, _ = eval_render(scene, gaussians, render_fn, pipe, background, opt, args, pbr_kwargs)
    
    # store hyperparameters
    if tb_writer:
        hparam_dict: dict[str, Any[bool, str, float, int, None]] = {}
        metric_dict: dict[str, Any[bool, str, float, int, None]] = {}
        
        for key, val in opt.__dict__.items():
            hparam_dict[key] = val
        
        hparam_dict["adapted_depth_var"] = PREPROCESSOR_MAKROS.get('DEPTH_VAR_MOD', False)
        hparam_dict["sh_pos_gradient"] = pipe.sh_pos_gradient
        hparam_dict["stochastic_sample_rate"] = pipe.stochastic_sample_rate if pipe.stochastic_sampling else 1.0
        
        metric_dict["Final PSNR"] = psnr
        metric_dict["Amount Gaussians"] = int(gaussians.active_gaussians)
        
        tb_writer.add_hparams( hparam_dict, metric_dict, run_name=".", global_step=iteration )
        tb_writer.close()

@torch.no_grad()
def training_report(tb_writer, iteration: int, tb_dict: dict[str], scene: Scene, renderFunc: Callable, 
                    pipe: PipelineParams, bg_color: MU.Float3, args: Namespace, 
                    scaling_modifier=1.0, override_color: MU.Float3=None,
                    opt: OptimizationParams = None, **kwargs) -> float:
    if tb_writer:
        for key in tb_dict:
            tb_writer.add_scalar(f'train_loss_patches/{key}', tb_dict[key], iteration)

    psnr_test = 0.0
    # Report test and samples of training set
    if iteration % args.test_interval == 0:
        print(f"begin testing at iteration {iteration}")
        torch.cuda.empty_cache()
        validation_configs: tuple[dict[str, str], dict[str, MultiViewCamera]] = (
            {'name': 'test', 'cameras': scene.get_test_cameras(args.resolution)},
            {'name': 'train', 'cameras': scene.get_train_cameras(args.resolution)}
        )

        for config in validation_configs:
            if config['cameras'] and len(config['cameras'].camera_ids) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                # this is adapted to the new MultiView Camera
                camera: MultiViewCamera = config['cameras']
                for idx, viewpoint_id in enumerate(
                    tqdm(camera.camera_ids, desc="Evaluating " + config['name'], leave=False)
                ):
                    camera.select_view(viewpoint_id)
                    scene.gaussian_cloud.reset_cached_views()
                    render_pkg = renderFunc(camera, scene, pipe, bg_color,
                                            opt, True, iteration, # scaling_modifier=scaling_modifier
                                            **kwargs)

                    image = render_pkg["render"].reshape(camera.height, camera.width, 3)
                    normal = render_pkg["normal"].reshape(camera.height, camera.width, 3)
                    gt_image = camera.target_image().cuda()

                    opacity = torch.clamp( 1-render_pkg["transmittance"], 0.0, 1.0 ).reshape(camera.height, camera.width)
                    
                    depth_var_multiplier = 100 if args.depth_var_mod else 1000
                    visualization_list = [
                        # make_grid requires shape BxCxHxW
                        image.permute(2,0,1),
                        # target images have shape H,W,C
                        gt_image.permute(2,0,1),
                        image_diff_AE(gt_image, image).permute(2,0,1),
                        visualize_depth(render_pkg["depth"].reshape(camera.height, camera.width )),
                        (render_pkg["depth_var"] * depth_var_multiplier ).clamp_max(1).reshape(1, camera.height, camera.width).repeat(3,1,1),
                        (render_pkg["intersections"] / 128 ).clamp_max(1).reshape(1, camera.height, camera.width).repeat(3,1,1), # how many intersections per ray
                        opacity.repeat(3,1,1),
                        ( render_pkg["accum_gradient"] / (opt.densify_grad_threshold * 2) ).clamp(0, 1).reshape(1, camera.height, camera.width).repeat(3,1,1),  # offspring indicator
                        ( render_pkg["scale_gradient"] / (opt.densify_grad_scale_threshold * 2) ).clamp(0, 1).reshape(1, camera.height, camera.width).repeat(3,1,1),  # scale gradient indicator
                        ( render_pkg["quat_gradient"] / (opt.densify_grad_quat_threshold * 2) ).clamp(0, 1).reshape(1, camera.height, camera.width).repeat(3,1,1),  # quat gradient indicator
                        normal.permute(2,0,1) * 0.5 + 0.5,
                        # render_pkg["pseudo_normal"] * 0.5 + 0.5,
                        render_pkg["bbox"].reshape(camera.height, camera.width, 3).permute(2,0,1),
                    ]
                    
                    
                    grid = torchvision.utils.make_grid(
                        torch.stack(visualization_list, dim=0), nrow=4
                    )

                    if tb_writer and (idx < 10):
                        # if tb_writer: # add all images
                        tb_writer.add_images(config['name'] + "/images/_view_{}/render".format(camera.image_name()),
                                             grid[None], global_step=iteration)

                    l1_test += F.l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()

                psnr_test /= len(camera.camera_ids)
                l1_test /= len(camera.camera_ids)
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {} ".format(iteration, config['name'], l1_test,
                                                                                    psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                if iteration == args.iterations:
                    with open(Path(args.model_path, config['name'] + "_loss.txt"), 'w') as f:
                        f.write("L1 {} PSNR {}".format(l1_test, psnr_test))

        torch.cuda.empty_cache()
    return psnr_test


def save_training_vis(viewpoint_cam: MultiViewCamera, scene: Scene, background: Tensor, render_fn: Callable, 
                      pipe: PipelineParams, opt: OptimizationParams, is_pbr: bool, first_iter: int, 
                      iteration: int, pbr_kwargs: dict[str, Any]):
    Path(args.model_path, "visualize").mkdir(parents=True, exist_ok=True)

    # For DEBUGGING PURPOSES
    # viewpoint_cam.select_view(12)
    # viewpoint_cam.select_view(20)
    viewpoint_cam.select_view(viewpoint_cam.camera_ids[0])

    with torch.no_grad():
        if iteration % pipe.save_training_vis_iteration == 0 or iteration == 1 or \
            (iteration % opt.opacity_reset_interval == 1 and iteration > opt.opacity_reset_interval and iteration < opt.densify_until_iter): # DEBUG
            scene.gaussian_cloud.reset_cached_views()
            viewpoint_cam.reset_rays()
            render_pkg = render_fn(viewpoint_cam, scene, pipe, background,
                                   opt=opt, is_training=True, dict_params=pbr_kwargs)

            depth_var_multiplier = (100 if args.depth_var_mod else 1000) / scene.cameras_extent
            render = render_pkg["render"].reshape(viewpoint_cam.height, viewpoint_cam.width, 3)
            target = viewpoint_cam.target_image().cuda()
            visualization_list = [
                # make_grid requires shape BxCxHxW
                render.reshape(viewpoint_cam.height, viewpoint_cam.width, 3).permute(2,0,1),
                # target images have shape H,W,C
                target.permute(2,0,1),
                image_diff_AE(target, render).permute(2,0,1),
                visualize_depth(render_pkg["depth"].reshape(viewpoint_cam.height, viewpoint_cam.width )),
                (render_pkg["depth_var"] * depth_var_multiplier ).clamp_max(1).reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1),
                (render_pkg["intersections"] / 128 ).clamp_max(1).reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1), # how many intersections per ray
                1-render_pkg["transmittance"].reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1),  # opacity
                ( render_pkg["accum_gradient"] / (opt.densify_grad_threshold * 2) ).clamp(0, 1).reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1),  # offspring indicator
                ( render_pkg["scale_gradient"] / (opt.densify_grad_scale_threshold * 2) ).clamp(0, 1).reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1),  # scale gradient indicator
                ( render_pkg["quat_gradient"] / (opt.densify_grad_quat_threshold * 2) ).clamp(0, 1).reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1),  # quat gradient indicator

                render_pkg["normal"].reshape(viewpoint_cam.height, viewpoint_cam.width, 3).permute(2,0,1) * 0.5 + 0.5,
                # render_pkg["pseudo_normal"] * 0.5 + 0.5,
                render_pkg["bbox"].reshape(viewpoint_cam.height, viewpoint_cam.width, 3).permute(2,0,1),
            ]

            grid = torch.stack(visualization_list, dim=0)
            grid = make_grid(grid, nrow=4)
            scale = 1 # grid.shape[-2] / 800
            grid = F.interpolate(grid[None], (int(grid.shape[-2]/scale), int(grid.shape[-1]/scale)))[0]
            save_image(grid, Path(args.model_path, "visualize", f"{iteration:06d}.png"))


def eval_render(scene: Scene, gaussians: GaussianCloud, render_fn: Callable, pipe: PipelineParams,
                background: Tensor, opt: OptimizationParams, args: ModelParams, pbr_kwargs: dict) -> tuple[float, float]:
    """Evaluates scene on all test images, calculates maen PSNR and SSIM

    Returns:
        tuple[float, float]: PSNR and SSIM
    """
    psnr_test = 0.0
    ssim_test = 0.0
    lpips_test = 0.0
    test_cameras = scene.get_test_cameras()
    Path(args.model_path, 'eval', 'render').mkdir(parents=True, exist_ok=True)
    Path(args.model_path, 'eval', 'gt').mkdir(parents=True, exist_ok=True)
    Path(args.model_path, 'eval', 'normal').mkdir(parents=True, exist_ok=True)

    progress_bar = tqdm( range(0, len(test_cameras.camera_ids)), desc="Evaluating",
                        initial=0, total=len(test_cameras.camera_ids) )

    test_shape = (test_cameras.height, test_cameras.width, 3)
    camera_ids = sorted(test_cameras.camera_ids)
    with torch.no_grad():
        for idx in progress_bar:
            test_cameras.select_view(camera_ids[idx])
            results = render_fn(test_cameras, scene, pipe, background, opt=opt, is_training=False,
                                dict_params=pbr_kwargs)
            if gaussians.use_pbr and False:
                image = results["pbr"]
            else:
                image = results["render"]

            image = torch.clamp(image, 0.0, 1.0).reshape(test_shape).permute(2,0,1)
            gt_image = torch.clamp(test_cameras.target_image().to(GPU), 0.0, 1.0).permute(2,0,1)
            psnr_test += psnr(image, gt_image).mean().double()
            ssim_test += ssim(image, gt_image).mean().double()
            lpips_test += lpips(image, gt_image, net_type='vgg').mean().double()
            
            save_image(image, Path(args.model_path, 'eval', "render", f"{test_cameras.image_name()}"))
            save_image(gt_image, Path(args.model_path, 'eval', "gt", f"{test_cameras.image_name()}"))
            save_image((results["normal"].reshape(test_shape).permute(2,0,1) * 0.5 + 0.5).clamp(0.0, 1.0),
                       Path(args.model_path, 'eval', "normal", f"{test_cameras.image_name()}"))

    psnr_test /= len(test_cameras.camera_ids)
    ssim_test /= len(test_cameras.camera_ids)
    lpips_test /= len(test_cameras.camera_ids)
    with open( Path(args.model_path, 'eval', "eval.txt"), "w") as f:
        f.write(f"psnr: {psnr_test}\n")
        f.write(f"ssim: {ssim_test}\n")
        f.write(f"lpips: {lpips_test}\n")
    print("\n[ITER {}] Evaluating {}: PSNR {} SSIM {} LPIPS {}".format(args.iterations, "test", psnr_test,
                                                                       ssim_test, lpips_test))
    return psnr_test, ssim_test

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParserWithDefaults(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument('--gui', action='store_true', default=False, help="use gui")
    # parser.add_argument('-t', '--type', choices=['render', 'normal', 'neilf'], default='render')
    parser.add_argument("--test_interval", type=int, default=2500)
    parser.add_argument("--save_interval", type=int, default=5000)
    parser.add_argument("--quiet", action="store_true") # TODO actually use this!
    parser.add_argument("--checkpoint_interval", type=int, default=5000)
    parser.add_argument("-c", "--checkpoint", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    print(f"Current model path: {args.model_path}")
    # print(f"Current rendering type:  {args.type}")
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state()

    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # is_pbr = args.type in ['neilf']

    try:
        training(lp.extract(args), op.extract(args), pp.extract(args), args,
            # preprocessor directives (backwards.cu compiling)
            # D_VAR_POS_ONLY=False, 
            D_VAR_SCALE=True and (args.lambda_depth_var > 0),
            D_VAR_QUATERNION=True and (args.lambda_depth_var > 0),
            D_VAR_DENSITY=True and (args.lambda_depth_var > 0),
            SH_POS_GRADIENT=args.sh_pos_gradient, # otherwise use view direction only (no pos gradient)
            DEPTH_VAR_MOD=args.depth_var_mod,
            PRECISE_TAU=True # must be True!
        )
        # All done
        print("\nTraining complete.")
    except KeyboardInterrupt:
        print("\nTraining aborted by user")
    except Exception as e:
        print("\nTraining aborted due to Exception:")
        raise(e)
    TimeTracker.stop_tracking(TimeTracker.ALL_TRACKS)

    # print timing statistics
    Path("tmp").mkdir(parents=False, exist_ok=True)
    TimeTracker.create_plot(
        save_at="tmp/avg_train_times.png",
        width=10,
        height=8,
        dpi=240,
        show_errors=False,
        title_appendix=f": {iterations} frames"
    )
    TimeTracker.create_plot(
        avg_time=False,
        save_at="tmp/total_train_times.png",
        width=10,
        height=8,
        dpi=240,
        show_errors=False,
        title_appendix=f": {iterations} frames"
    )
