"""
Adapted from Relightable 3D Gausians
"""
import glob
import json
import os
import torchvision.transforms
import dearpygui.dearpygui as dpg
# from scipy.spatial.transform import Rotation as R
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from utils import safe_state, MathUtils as MU, Quaternion
from scene import _Camera, MultiViewCamera, Scene, GaussianCloud
from scene.camera import render
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams
# from scene.direct_light_map import DirectLightMap
from utils.graphics_utils import focal2fov, rgb_to_srgb
from pathlib import Path

from typing import Callable
from tqdm import tqdm

    
@torch.no_grad
def step(camera, render_kwargs, steps: int = 10) -> float:
    """returns total render time for `steps` images in ms"""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(steps):
        render_pkg = render(viewpoint_camera=camera, **render_kwargs)
    end.record()
    torch.cuda.synchronize()
    t = start.elapsed_time(end)
    # fps = int(1000 / t)
    return t / steps


with torch.no_grad():
    if __name__ == '__main__':
        # Set up command line argument parser
        parser   = ArgumentParser(description="Testing script parameters")
        model    = ModelParams(parser)
        pipeline = PipelineParams(parser)
        parser.add_argument("--iteration", default=-1, type=int)
        parser.add_argument("--skip_train", action="store_true")
        parser.add_argument("--skip_test", action="store_true")
        parser.add_argument('-t', '--type', choices=['render'], default='render')
        parser.add_argument("--quiet", action="store_true")
        parser.add_argument("-c", "--checkpoint", type=str, default=None,
                            help="resume from checkpoint")
        parser.add_argument("--scale", type=int, default=1)
        parser.add_argument('--hdr2ldr', action="store_true")
        parser.add_argument("--hide_gui", action="store_true")
        parser.add_argument("--bounding_boxes", action="store_true")

        args = parser.parse_args()
        print("Rendering " + args.model_path)

        # Initialize system state (RNG)
        safe_state()
        dataset = model.extract(args)
        pipe = pipeline.extract(args)

        # load scene
        gaussians = GaussianCloud( max_sh_degree=dataset.sh_degree, train=False, use_pbr=False )
        # gaussians = GaussianModel(dataset.sh_degree, render_type=args.type)
        
        pbr_kwargs = dict()
        checkpoints = glob.glob(os.path.join(args.model_path, "chkpnt*.pth"))
        if args.checkpoint is not None or len(checkpoints) > 0:
            if args.checkpoint is not None:
                checkpoint = args.checkpoint
            else:
                checkpoint = sorted(checkpoints, key=lambda x: int(x.split("chkpnt")[-1].split(".")[0]))[-1]
            (model_params, first_iter) = torch.load(checkpoint, weights_only=False)
            gaussians.create_from_ckpt(checkpoint, restore_optimizer=False)
            scene = Scene(gaussians, MAXIMUM_PERFORMANCE=True)
        else:
            scene = Scene.load_scene(gaussians, dataset, load_iteration=args.iteration, MAXIMUM_PERFORMANCE=True)
        
        render_fn = render # render_fn_dict[args.type]
        background = MU.float3(1, 1, 1) if dataset.white_background else MU.float3(0, 0, 0)

        # load all camera from cameras.json if existing as initial state
        center = gaussians.positions.mean(dim=0)
        camera = None
        if os.path.exists( os.path.join(args.model_path, "cameras.json") ):
            cam_dicts = []
            with open(os.path.join(args.model_path, "cameras.json"), 'r') as file:
                cam_dicts = json.load(file)
        
            cam_infos = []
            for _cam_dict in cam_dicts:
                cam_infos.append( MultiViewCamera.JSON_to_cameraInfo(_cam_dict) )
            camera = MultiViewCamera(cam_infos, height=_cam_dict["height"], width=_cam_dict["width"])
        else:
            raise RuntimeError("camera poses must be known to retrieve render times") 

        render_kwargs = {
            "scene": scene,
            "pipeline": pipe,
            "bg_color": background,
            "is_training": False,
            "dict_params": pbr_kwargs
        }

        # intialize pipeline
        step(camera, render_kwargs)

        # render 10 frames per image and measure time
        times = []

        for _id in tqdm(camera.camera_ids):
            camera.select_view(_id)
            times.append(step(camera, render_kwargs, 10))

        mean_time = np.mean(times)

        print(f"MEAN FPS: {1000 / mean_time}")
        Path(args.model_path, "fps.txt").write_text(f"MEAN FPS: {1000 / mean_time}")
            