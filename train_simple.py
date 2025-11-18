"""
Simple trainer that fits a single 2D-image.
"""

from utils import *
from utils import MathUtils as MU, TimeTracker
import torch
import torch.nn as nn
from torch import tensor
from scene import GaussianCloud, Scene, _Camera, _Camera
from scene.camera import render
import matplotlib.pyplot as plt
from pathlib import Path
from typing import NamedTuple

from tqdm import tqdm
import time


class OptParams(NamedTuple):
    percent_dense: float = 0.1
    position_lr_init: float = 0.016
    position_lr_final: float = 0.00016
    scaling_lr: float = 0.005
    rotation_lr: float = 0.001
    sh_lr: float = 0.0025
    opacity_lr: float = 0.05
    position_lr_delay_mult: float = 0
    position_lr_max_steps: float = 1000
    densification_interval: int = 25
    densify_from_iter: int = 10
    densify_until_iter: int = 950
    screen_occupancy_threshold: float = 1.5625e-07
    densify_grad_threshold: float = 0.0002


class PipeParams(NamedTuple):
    trace_depth: int = 8


def create_target_image(width: int, height: int):
    """for now simply create a pattern to recreate"""
    target_image = torch.zeros( (height,width,3), dtype=torch.float32, device=GPU )
    h_w = width // 2
    h_h = height // 2
    target_image[   :h_h,    :h_w, 0] = 1
    target_image[   :h_h, h_w:   , 1] = 1
    target_image[h_h:   ,    :h_w, 2] = 1
    target_image[h_h:   , h_w:   , 0] = 1
    target_image[h_h:   , h_w:   , 1] = 1
    return target_image


def load_target_image(file: Path|str):
    """load a png or jpg from file sytem"""
    from PIL import Image
    import numpy as np
    
    im_frame = Image.open( str(file) )
    return torch.from_numpy( np.array( im_frame ) / 255.0 ).to(dtype=torch.float32, device=GPU)[..., :3] # omit alpha channel


target_image = create_target_image( 800, 800 )
# target_image = load_target_image("/path/to/file")

WIDTH = target_image.shape[1]
HEIGHT = target_image.shape[0]


if __name__ == "__main__":   
    g_count  = ( HEIGHT * WIDTH ) // 10 # 10_000
    cloud    = GaussianCloud( allocate_objects=g_count )
    bg_color = MU.float3(0, 0, 0)

    cloud.add_gaussian(
        MU.float3( 0, 2, 0 ),
        MU.float3( 0.1, 0.1, 0.1 ),
        MU.float4( 1, 0, 0, 0 ),
        MU.float3( *torch.rand(3) ),
        0.5
    )
    # add more gaussians for a better initialization
    # cloud.add_gaussian_batch(...)

    # Scene
    s = Scene( cloud )
    c = _Camera( HEIGHT, WIDTH, fov=10, position=MU.float3(0,-10,0, None), look_at=MU.float3(0,0,0, None), debug_print=False )
    s.cameras_extent = 1.0
    
    loss_fn = nn.MSELoss()
    opt     = OptParams()
    pipe    = PipeParams()
    cloud.training_setup( opt )
    # optimizer = torch.optim.Adam( cloud.parameters(), lr=0.05 ) 
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.4)
    torch.autograd.set_detect_anomaly(False) 
    
    tmp_path = WORKSPACE_PATH / "tmp"
    train_path = tmp_path / "train"
    train_path.mkdir(exist_ok=True)
    
    torch.cuda.empty_cache()
    
    try:
        for i in tqdm( range(opt.position_lr_max_steps) ):
            render_pkg = render(c, s, pipe, opt=opt, is_training=True, calculate_loss_internally=False, bg_color=bg_color ) # we calculate loss in this file
            _image: torch.Tensor = render_pkg["render"].reshape(c.height, c.width, 3)

            # save img without stochastic sampling
            with torch.no_grad():
                __image: torch.Tensor = _image.detach().clone().swapaxes(0,1)
                plt.imsave( str(train_path / f"train_{i}.png"), __image.clamp(0,1).cpu().detach().numpy() )
            

            loss = loss_fn(_image*10, target_image.swapaxes(0,1)*10)
            print(loss)
            if not loss.requires_grad or loss != loss:
                # this should not happen
                breakpoint()
                break
            
            TimeTracker.start_tracking("backward pass")
            loss.backward(retain_graph=False) 
            TimeTracker.stop_tracking("backward pass")
            
            # Densification
            cloud.add_densification_stats( render_pkg["id_mask"], render_pkg["hit_weight"], c.position )
            if i >= opt.densify_from_iter and i % opt.densification_interval == 0 and i < opt.densify_until_iter:
                # size_threshold for gaussians, TODO find values that fit the new algorithms 
                max_size_threshold = None
                min_size_threshold = opt.screen_occupancy_threshold * ( WIDTH * HEIGHT )
                cloud.densify_and_prune(
                    opt.densify_grad_threshold, 0.005, s.cameras_extent, 
                    max_size_threshold, iteration=i
                )
            
            TimeTracker.start_tracking("backward step")
            cloud.step()
            TimeTracker.stop_tracking("backward step")
            
    except KeyboardInterrupt:
        pass

    except Exception as e:
        # Something went even more wrong than anticipated
        raise e
    
    finally:
        # Ensure all tracked times are properly closed
        TimeTracker.stop_tracking(TimeTracker.ALL_TRACKS)

    plt.imsave( tmp_path / "train.png", _image.clamp(0,1).cpu().detach().numpy() )
    TimeTracker.create_plot(
        save_at=str(tmp_path / "avg_train_simple_times.png"),
        width=10,
        height=8,
        dpi=240,
        show_errors=False
    )
    TimeTracker.create_plot(
        avg_time=False,
        save_at=str(tmp_path / "total_train_simple_times.png"),
        width=10,
        height=8,
        dpi=240,
        show_errors=False
    )
    
    cloud.save_ply(tmp_path / "simple.ply")