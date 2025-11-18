from arguments import DO_NO_TRACK
DO_NO_TRACK() # don't track and create method timings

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

from typing import Callable, Any, TYPE_CHECKING, Type, Optional

if TYPE_CHECKING:
    from scene import _Camera, MultiViewCamera


def start_eval(dataset: ModelParams, opt: OptimizationParams, pipe: PipelineParams, 
             args: Namespace, **PREPROCESSOR_MAKROS):
    """load scene and prepare evaluation runs"""
    first_iter = 0

    # DEBUG
    # torch.cuda.memory._record_memory_history()

    # -------------------------------------------------------------------
    # Setup Gaussians
    # -------------------------------------------------------------------
    gaussians = GaussianCloud( max_sh_degree=dataset.sh_degree, train=True, use_pbr=False,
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
        scene: Scene = Scene.load_scene( gaussians, dataset, load_iteration=-1, resolution_scales=[float(dataset.resolution)], 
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
    
    # -------------------------------------------------------------------
    # Prepare render function and bg
    # -------------------------------------------------------------------
    render_fn = render
    background = MU.float3(1, 1, 1) if dataset.white_background else MU.float3(0, 0, 0)
    
    eval_render(scene, render_fn, pipe, background, opt, args)


def eval_render(scene: Scene, render_fn: Callable, pipe: PipelineParams,
                background: MU.Float3, opt: Optional[OptimizationParams], args: ModelParams) -> tuple[float, float]:
    """Evaluate current scene

    Args:
        scene (Scene): loaded scene with initialized Gaussian point cloud
        render_fn (Callable): reference to render function to use 
        pipe (PipelineParams): pipeline parameters
        background (MU.Float3/Tensor): background color for evaluation (should be white or black)
        opt (Optional[OptimizationParams]): Optimization parameters, can be None since it's not really used here.
        args (ModelParams): Contains model parameters

    Returns:
        tuple[float, float]: PSNR and SSIM
    """
    psnr_test   = 0.0
    ssim_test   = 0.0
    lpips_test  = 0.0
    test_cameras = scene.get_test_cameras()
    render_path = Path(args.model_path, 'eval', 'render')
    gt_path     = Path(args.model_path, 'eval', 'gt')
    normal_path = Path(args.model_path, 'eval', 'normal')
    bbox_path   = Path(args.model_path, 'eval', 'bbox')

    render_path.mkdir(  parents=True, exist_ok=True )
    gt_path.mkdir(      parents=True, exist_ok=True )
    normal_path.mkdir(  parents=True, exist_ok=True )
    bbox_path.mkdir(    parents=True, exist_ok=True )

    progress_bar = tqdm( range(0, len(test_cameras.camera_ids)), desc="Evaluating",
                        initial=0, total=len(test_cameras.camera_ids) )

    test_shape = (test_cameras.height, test_cameras.width, 3)
    camera_ids = sorted(test_cameras.camera_ids)
    with torch.no_grad():
        for idx in progress_bar:
            test_cameras.select_view(camera_ids[idx])
            results = render_fn(test_cameras, scene, pipe, background, opt=opt, is_training=True)
            image = results["render"]

            image = torch.clamp(image, 0.0, 1.0).reshape(test_shape).permute(2,0,1)
            gt_image = torch.clamp(test_cameras.target_image().to(GPU), 0.0, 1.0).permute(2,0,1)
            psnr_test += psnr(image, gt_image).mean().double()
            ssim_test += ssim(image, gt_image).mean().double()
            lpips_test += lpips(image, gt_image, net_type='vgg').mean().double()
            
            normal = (results["normal"].reshape(test_shape).permute(2,0,1) * 0.5 + 0.5).clamp(0.0, 1.0)
            bbox = torch.clamp(results["bbox"], 0.0, 1.0).reshape(test_shape).permute(2,0,1)

            save_image(image,       render_path / f"{test_cameras.image_name()}" )
            save_image(gt_image,    gt_path / f"{test_cameras.image_name()}"     )
            save_image(normal,      normal_path / f"{test_cameras.image_name()}" )
            save_image(bbox,        bbox_path / f"{test_cameras.image_name()}"   )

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
    op = OptimizationParams(parser) # not really required
    pp = PipelineParams(parser)
    parser.add_argument('-t', '--type', choices=['render', 'normal', 'neilf'], default='render')
    parser.add_argument("-c", "--checkpoint", type=str, default=None)
    sys.argv.append('--eval')
    args = parser.parse_args(sys.argv[1:])
    print(f"Current model path: {args.model_path}")
    print(f"Current rendering type:  {args.type}")
    print("Evaluating " + args.model_path)

    # Initialize system state (RNG)
    safe_state()

    start_eval(lp.extract(args), op.extract(args), pp.extract(args), args,
        # preprocessor directives (backwards.cu compiling)
        # D_VAR_POS_ONLY=False, 
        D_VAR_SCALE=True and (args.lambda_depth_var > 0),
        D_VAR_QUATERNION=True and (args.lambda_depth_var > 0),
        D_VAR_DENSITY=True and (args.lambda_depth_var > 0),
        SH_POS_GRADIENT=args.sh_pos_gradient, # otherwise use view direction only (no pos gradient)
        DEPTH_VAR_MOD=args.depth_var_mod,
        PRECISE_TAU=True # must be True!
    )