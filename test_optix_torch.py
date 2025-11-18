"""Taken and adapted from Relightable3DGaussians"""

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


def dual_training(dataset: ModelParams, opt: OptimizationParams, pipe: PipelineParams, 
             args: Namespace, is_pbr: bool = False, **PREPROCESSOR_MAKROS):
    first_iter = 0
    # tb_writer = prepare_output_and_logger(dataset)
    tb_writer = None

    # to enable torch rendering
    PREPROCESSOR_MAKROS["torch_render_support"] = True

    # -------------------------------------------------------------------
    # Setup Gaussians
    # -------------------------------------------------------------------
    pbr_kwargs = dict()
    gaussians = GaussianCloud( max_sh_degree=dataset.sh_degree, train=True, use_pbr=is_pbr,
                               min_age=opt.minimal_procreation_age,
                               recovery_time=opt.procreation_recovery,
                               debug=dataset.debug_tensors )
    
    scene: Scene = Scene.load_scene( gaussians, dataset, resolution_scales=[float(dataset.resolution)], 
                                    debug=pipe.debug, debug_tensors=dataset.debug_tensors, **PREPROCESSOR_MAKROS )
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
    
    # enable full SH from the beginning
    gaussians.active_sh_degree = gaussians.max_sh_degree

    # TODO float(dataset.resolution)
    train_cameras = scene.get_train_cameras(float(dataset.resolution))
    
    # -------------------------------------------------------------------
    # Prepare render function and bg
    # -------------------------------------------------------------------
    def render_optix(*args, **kwargs):
        kwargs["use_optix_render"] = True
        return render(*args, **kwargs)

    def render_torch(*args, **kwargs):
        kwargs["use_optix_render"] = False
        kwargs["trace_depth"] = pipe.trace_depth
        return render(*args, **kwargs)

    background = MU.float3(1, 1, 1) if dataset.white_background else MU.float3(0, 0, 0)

    # -------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------
    num_points: list[int] = []

    pos_devs:       list[int] = []
    scale_devs:     list[int] = []
    quat_devs:      list[int] = []
    shs_dc_devs:    list[int] = []
    shs_rest_devs:  list[int] = []
    dens_devs:      list[int] = []
    avg_volume:   list[float] = []

    viewpoint_stack = None
    ema_dict_for_log = defaultdict(int)
    progress_bar = tqdm(range(first_iter + 1, opt.iterations + 1), desc="Training progress",
                        initial=first_iter, total=opt.iterations)
    
    # Set densification Interval to exactly one episode of training views
    if opt.densification_interval <= 0:
        opt.densification_interval = train_cameras.view_count

    for iteration in progress_bar:
        gaussians.update_learning_rate(iteration, unlock_at=opt.densify_until_iter * 0.66)

        # DEBUG
        # if iteration == 3001:
        #     torch.cuda.memory._record_memory_history()

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0: # and iteration >= ( (opt.densify_until_iter//3) * int(not PREPROCESSOR_MAKROS.get("SH_POS_GRADIENT", False)) ) :
            gaussians.oneup_SH_degree()
        
        # Every 1000 update visibility
        # if is_pbr and iteration % 1000 == 0:
        #     gaussians.update_visibility(pipe.sample_num)

        if dataset.random_background is True:
            background = MU.float3( *np.random.rand(3) )
        
        # Pick a _random_ single Camera
        if not viewpoint_stack:
            # viewpoint_stack: list[int] = train_cameras.camera_ids.copy()
            viewpoint_stack: list[int] = [train_cameras.camera_ids[0]]

        loss = 0
        viewpoint_cam_id = viewpoint_stack.pop(random.randint(0, len(viewpoint_stack) - 1))
        train_cameras.select_view( viewpoint_cam_id )

        # Render
        pbr_kwargs["iteration"] = iteration - first_iter

        torch_pos_gradients     = None
        torch_scale_gradients   = None
        torch_quat_gradients    = None
        torch_shs_dc_gradients  = None
        torch_shs_rest_gradients= None
        torch_dens_gradients    = None
        for render_fn in [render_torch, render_optix]:
            render_pkg = render_fn(
                train_cameras, scene, pipe, background, opt=opt, is_training=True, 
                iteration=iteration, # dict_params=pbr_kwargs, 
                stochastic_sample_rate=pipe.stochastic_sample_rate if pipe.stochastic_sampling else 1.0
            )

            # viewspace_point_tensor, visibility_filter, radii = \
            #     render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
            visibility_mask = render_pkg["id_mask"] # bool mask
            
            # Loss
            tb_dict = render_pkg.get("tb_dict")
            loss += render_pkg["loss"]
            if not loss.requires_grad or loss != loss:
                # loss was nan or doesn't have a gradient, this is probably because stochastic samples were used that don't intersect
                print("loss is nan, skip")
                continue
            
            loss.backward()

            if render_fn is render_torch:
                ag = gaussians.active_gaussians
                torch_pos_gradients     = gaussians._positions_grad[:ag].detach().clone()
                torch_scale_gradients   = gaussians._scales_grad[:ag].detach().clone()
                torch_quat_gradients    = gaussians._quaternions_grad[:ag].detach().clone()
                torch_shs_dc_gradients  = gaussians._shs_dc_grad[:ag].detach().clone()
                torch_shs_rest_gradients= gaussians._shs_rest_grad[:ag].detach().clone()
                torch_dens_gradients    = gaussians._densities_grad[:ag].detach().clone()
                gaussians.optimizer.zero_grad(set_to_none=False)
                torch_loss              = loss.detach().item()
                loss                    = 0
                torch_render            = render_pkg["render"].detach().clone()

        # compare optix and torch gradients
        delta_pos_grad      = torch.abs( torch_pos_gradients      - gaussians._positions_grad[:ag].detach()   )
        delta_scale_grad    = torch.abs( torch_scale_gradients    - gaussians._scales_grad[:ag].detach()      )
        delta_quat_grad     = torch.abs( torch_quat_gradients     - gaussians._quaternions_grad[:ag].detach() )
        delta_shs_dc_grad   = torch.abs( torch_shs_dc_gradients   - gaussians._shs_dc_grad[:ag].detach()      )
        delta_shs_rest_grad = torch.abs( torch_shs_rest_gradients - gaussians._shs_rest_grad[:ag].detach()    )
        delta_dens_grad     = torch.abs( torch_dens_gradients     - gaussians._densities_grad[:ag].detach()   )   
        
        loss_diff = abs( loss.item() - torch_loss ) 
        print(f"Loss difference {loss_diff}")

        if loss_diff > 1e-6:
            # show both images and L1 diff
        # if iteration % 100 == 0:
            show_render_diff(torch_render, render_pkg["render"], train_cameras.height, train_cameras.width)
            pass

        delta_dict = {
            "delta_pos_grad": ( pos_devs, delta_pos_grad, torch_pos_gradients, gaussians._positions_grad[:ag].detach() ),
            "delta_scale_grad": ( scale_devs, delta_scale_grad, torch_scale_gradients, gaussians._scales_grad[:ag].detach() ),
            "delta_quat_grad": ( quat_devs, delta_quat_grad, torch_quat_gradients, gaussians._quaternions_grad[:ag].detach() ),
            "delta_shs_dc_grad": ( shs_dc_devs, delta_shs_dc_grad, torch_shs_dc_gradients, gaussians._shs_dc_grad[:ag].detach() ),
            "delta_shs_rest_grad": ( shs_rest_devs, delta_shs_rest_grad, torch_shs_rest_gradients, gaussians._shs_rest_grad[:ag].detach() ),
            "delta_dens_grad": ( dens_devs, delta_dens_grad, torch_dens_gradients, gaussians._densities_grad[:ag].detach() ),
        }

        for name, (delta_list, delta, torch_grad, optix_grad) in delta_dict.items():
            n_gaussians_dev = torch.sum( delta.reshape(delta.shape[0], -1) > 1e-6, dim=-1 )

            n_deviations = torch.sum( n_gaussians_dev ).item()
            if n_deviations:
                max_dev = delta.max().item()
                max_dev_pos = delta.argmax().item() 
                print(f"{name} has {n_deviations} significant differences, the greatest being {max_dev}:\ntorch: {torch_grad.flatten()[max_dev_pos]}\noptix: {optix_grad.flatten()[max_dev_pos]}")
            # delta_list.append(n_deviations) # per dimension
            delta_list.append( torch.clamp_max(n_gaussians_dev, 1).sum().detach().item() ) # per gaussian
                
        active_points_mask = (gaussians._densities_grad[:ag] != 0).flatten()
        num_points.append( torch.sum(active_points_mask).detach().item() )
        avg_volume.append( torch.prod(gaussians.scales, dim=-1)[active_points_mask].mean().detach().item() )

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
            MIN_OPACITY = 0.01  # 0.01 is from nvidia, min opacity 0.005 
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
                
                if (iteration - opt.densify_from_iter) % opt.densification_interval == 0 and iteration > opt.densify_from_iter:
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
               
            # Optimizer step
            gaussians.step()
            for component in pbr_kwargs.values():
                try:
                    component.step()
                except:
                    pass
                
            # DEBUG
            # if iteration == 1000 or iteration == 3100:
            #     torch.cuda.memory._dump_snapshot( str( Path(dataset.model_path) / f"memory_snapshot_{iteration}.pickle" ) )
            #     torch.cuda.memory._record_memory_history(enabled=None)  # disable tracking
    return num_points, pos_devs, scale_devs, quat_devs, shs_dc_devs, shs_rest_devs, dens_devs, avg_volume

@torch.no_grad
def show_render_diff(torch_render: Tensor, optix_render: Tensor, height: int, width: int):
    
    torch_render = torch_render.reshape(height, width, 3).permute(2,0,1)
    optix_render = optix_render.reshape(height, width, 3).permute(2,0,1)
    visualization_list = [
        # make_grid requires shape BxCxHxW
        torch_render,
        # target images have shape H,W,C
        optix_render,
        image_diff_AE(torch_render, optix_render)
       ]

    grid = torch.stack(visualization_list, dim=0)
    grid = make_grid(grid, nrow=4)
    scale = 1 # grid.shape[-2] / 800
    grid = F.interpolate(grid[None], (int(grid.shape[-2]/scale), int(grid.shape[-1]/scale)))[0]
    
    # Add 0.5 after unnormalizing to [0, 255] to round to the nearest integer
    ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
    
    plt.imshow(ndarr)
    plt.show()
    plt.close()
    # save_image(grid, Path(args.model_path, "visualize", f"{iteration:06d}.png"))


@torch.no_grad()
def training_report(tb_writer, iteration: int, tb_dict: dict[str], scene: Scene, renderFunc: Callable, 
                    pipe: PipelineParams, bg_color: MU.Float3, args: Namespace, 
                    scaling_modifier=1.0, override_color: MU.Float3=None,
                    opt: OptimizationParams = None, is_training: bool = False, **kwargs) -> float:
    if tb_writer:
        for key in tb_dict:
            tb_writer.add_scalar(f'train_loss_patches/{key}', tb_dict[key], iteration)

    return


# def save_training_vis(viewpoint_cam: MultiViewCamera, scene: Scene, background: Tensor, render_fn: Callable, 
#                       pipe: PipelineParams, opt: OptimizationParams, is_pbr: bool, first_iter: int, 
#                       iteration: int, pbr_kwargs: dict[str, Any]):
#     """_summary_

#     Args:
#         viewpoint_cam (MultiViewCamera): _description_
#         scene (Scene): _description_
#         background (Tensor): _description_
#         render_fn (Callable): _description_
#         pipe (PipelineParams): _description_
#         opt (OptimizationParams): _description_
#         is_pbr (bool): _description_
#         first_iter (int): _description_
#         iteration (int): _description_
#         pbr_kwargs (dict[str, Any]): _description_
#     """
#     Path(args.model_path, "visualize").mkdir(parents=True, exist_ok=True)

#     # For DEBUGGING PURPOSES
#     # viewpoint_cam.select_view(12)
#     # viewpoint_cam.select_view(20)
#     viewpoint_cam.select_view(viewpoint_cam.camera_ids[0])

#     with torch.no_grad():
#         if iteration % pipe.save_training_vis_iteration == 0 or iteration == 1 or \
#             (iteration % opt.opacity_reset_interval == 1 and iteration > opt.opacity_reset_interval and iteration < opt.densify_until_iter): # DEBUG
#             scene.gaussian_cloud.reset_cached_views()
#             viewpoint_cam.reset_rays()
#             render_pkg = render_fn(viewpoint_cam, scene, pipe, background,
#                                    opt=opt, is_training=False, dict_params=pbr_kwargs)

#             depth_var_multiplier = 100 if args.depth_var_mod else 1000
#             render = render_pkg["render"].reshape(viewpoint_cam.height, viewpoint_cam.width, 3)
#             target = viewpoint_cam.target_image().cuda()
#             visualization_list = [
#                 # make_grid requires shape BxCxHxW
#                 render.reshape(viewpoint_cam.height, viewpoint_cam.width, 3).permute(2,0,1),
#                 # target images have shape H,W,C
#                 target.permute(2,0,1),
#                 image_diff_AE(target, render).permute(2,0,1),
#                 visualize_depth(render_pkg["depth"].reshape(viewpoint_cam.height, viewpoint_cam.width )),
#                 (render_pkg["depth_var"] * depth_var_multiplier ).clamp_max(1).reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1),
#                 (render_pkg["intersections"] / 128 ).clamp_max(1).reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1), # how many intersections per ray
#                 1-render_pkg["transmittance"].reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1),  # opacity
#                 ( render_pkg["accum_gradient"] / (opt.densify_grad_threshold * 2) ).clamp(0, 1).reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1),  # offspring indicator
#                 ( render_pkg["scale_gradient"] / (opt.densify_grad_scale_threshold * 2) ).clamp(0, 1).reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1),  # scale gradient indicator
#                 ( render_pkg["quat_gradient"] / (opt.densify_grad_quat_threshold * 2) ).clamp(0, 1).reshape(1, viewpoint_cam.height, viewpoint_cam.width).repeat(3,1,1),  # quat gradient indicator

#                 render_pkg["normal"].reshape(viewpoint_cam.height, viewpoint_cam.width, 3).permute(2,0,1) * 0.5 + 0.5,
#                 # render_pkg["pseudo_normal"] * 0.5 + 0.5,
#                 render_pkg["bbox"].reshape(viewpoint_cam.height, viewpoint_cam.width, 3).permute(2,0,1),
#             ]

#             if is_pbr and False:
#                 # TODO
#                 H, W = render_pkg["pbr"].shape[1:]
#                 env = F.interpolate(render_pkg['env'].permute(0, 3, 1, 2), (H, 2*W))
#                 env_0 = env[0, :, :, :W]
#                 env_1 = env[0, :, :, W:]
#                 visualization_list.extend([
#                     render_pkg["base_color"],
#                     render_pkg["roughness"].repeat(3, 1, 1),
#                     render_pkg["visibility"].repeat(3, 1, 1),
#                     render_pkg["diffuse"],
#                     # render_pkg["lights"],
#                     render_pkg["specular"],
#                     # render_pkg["local_lights"],
#                     render_pkg["global_lights"],
#                     render_pkg["pbr"],
#                     rgb_to_srgb(env_0),
#                     rgb_to_srgb(env_1),
#                 ])

#             grid = torch.stack(visualization_list, dim=0)
#             grid = make_grid(grid, nrow=4)
#             scale = 1 # grid.shape[-2] / 800
#             grid = F.interpolate(grid[None], (int(grid.shape[-2]/scale), int(grid.shape[-1]/scale)))[0]
#             save_image(grid, Path(args.model_path, "visualize", f"{iteration:06d}.png"))


def plot_result(num_points, pos_devs, scale_devs, quat_devs, shs_dc_devs, shs_rest_devs, dens_devs, avg_volume):
    import matplotlib.pyplot as plt
    import numpy as np

    # Dummy data for demonstration
    iterations = np.arange(1, len(num_points)+1)
    gradient_deviations = [
        pos_devs, scale_devs, quat_devs, shs_dc_devs, 
        shs_rest_devs, 
        dens_devs
    ]

    # Define styles for each of the 6 plots
    styles = [
        {'color': 'blue', 'linestyle': '-', 'alpha': 0.8, 'label': 'Position Gradient Deviations'},
        {'color': 'red', 'linestyle': '--', 'alpha': 0.7, 'label': 'Scale Gradient Deviations'},
        {'color': 'green', 'linestyle': '-', 'alpha': 0.6, 'label': 'Quaternion Gradient Deviations'},
        {'color': 'purple', 'linestyle': '-.', 'alpha': 0.6, 'label': 'SH DC Gradient Deviations'},
        {'color': 'orange', 'linestyle': '-', 'alpha': 0.5, 'label': 'SH Rest Gradient Deviations'},
        {'color': 'cyan', 'linestyle': '-', 'alpha': 0.4, 'label': 'Density Gradient Deviations'},
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True, squeeze=True,
                                   height_ratios=[0.8, 0.2])

    # Set logarithmic scale for left y-axis
    ax1.set_yscale('symlog', linscale=0.15, linthresh=1, subs=np.arange(10))

    # Create second y-axis for total amount of points (background)
    # ax2 = ax1.twinx()
    ax1.plot(iterations, num_points, color='black', linestyle=':', label='Intersected Gaussians', linewidth=2)
    # ax2.set_ylabel('Amount of Intersected Gaussians', color='black', fontsize=16)

    # Plot gradient deviations
    for data, style in zip(gradient_deviations, styles):
        ax1.plot(iterations, data, **style)

    # share same ticks with first axis
    lims = list(ax1.get_ylim())
    lims[0] = -0.5
    ax1.set_ylim(*lims)
    # ax2.set_ylim(*lims) # Match y-limits
    # ax2.set_yticks(ax1.get_yticks()) # Share ticks
    # ax1.set_xticklabels([]) 

    # Label axes
    # ax1.set_xlabel('Iteration', fontsize=16)
    ax1.set_ylabel('Amount of Gaussians', color='black', fontsize=16)

    # Add grid
    ax1.grid(True, which="both", linestyle='--', linewidth=0.5)
    ax2.grid(True, which="both", linestyle='--', linewidth=0.5)

    avg_volume = np.asarray(avg_volume)
    scaling = 10**(-int(np.log10( np.max(avg_volume) )))
    avg_volume *= scaling
    ax2.plot(avg_volume)
    # ax2.set_yscale('symlog', linscale=0.15, linthresh=1, subs=np.arange(10))
    ax2.set_xlabel('Iteration', fontsize=16)
    ax2.set_ylabel(f'Average Volume\n(upscaled by {scaling})', fontsize=12)
    ax2.set_xticks(np.arange(0, avg_volume.shape[0]+1, 100))

    # Add legend for both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    # lines2, labels2 = ax2.get_legend_handles_labels()
    # ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=12, loc='upper left')
    ax1.legend(lines1, labels1, fontsize=12, loc='upper left')

    # plt.xticks(fontsize=12)
    # plt.yticks(fontsize=12)
    ax1.tick_params(axis='both', which='major', labelsize=12)
    ax2.tick_params(axis='both', which='major', labelsize=12)

    ax1.set_title("Gradient Deviations between PyTorch and OptiX", fontsize=18)
    plt.tight_layout()
    plt.show()
    plt.close()


if __name__ == "__main__":
    # Initialize system state (RNG)
    safe_state()

    parser = ArgumentParserWithDefaults(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    additional_arguments = [
        # "-s=datasets/nerf_synthetic/lego",
        "-s=datasets/mip360/bicycle",
        f"-m={Path(__file__).parent}/tmp_output/",
        "--resolution=0.1",
        "--no_histograms",
        "--no_hist_export",
        "--iterations=1000",
        # "--trace_depth=4",
        "--debug" # only load 5 images
    ]
    args = parser.parse_args(additional_arguments) # don't accept command line input sys.argv[1:]

    # torch.autograd.set_detect_anomaly(True)

    lists = dual_training(lp.extract(args), op.extract(args), pp.extract(args), args)

    # plot results
    plot_result(*lists)