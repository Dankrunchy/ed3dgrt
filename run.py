from utils import *
from utils import MathUtils as MU, TimeTracker
import torch
from torch import tensor
from scene import GaussianCloud, Scene, _Camera
import matplotlib.pyplot as plt

from tqdm import tqdm
import time


if __name__ == "__main__":
    safe_state()
    g_count = 1_000_000
    cloud = GaussianCloud( allocate_objects=g_count, train=False )

    spread = 100    # should be approx. same as camera -z
    cloud.add_gaussian_batch(
        torch.rand( g_count, 3, dtype=torch.float32, device=GPU )*2*spread-spread + MU.float3(0, 5, 0),
        torch.rand( g_count, 3, dtype=torch.float32, device=GPU ) * 0.5 + 0.1,
        torch.stack( [MU.float4( 1,0,0,0) ] * g_count, dim = 0 ),
        # Quaternion.normalize( torch.rand( g_count, 4, dtype=torch.float32, device=GPU ) + 0.01 ),
        torch.rand( g_count, 3, dtype=torch.float32, device=GPU ) / 2 + 0.5,
        torch.rand( g_count, dtype=torch.float32, device=GPU ) / 2 + 0.5
    )
    # for _ in tqdm( range(g_count) ):
    #     cloud.add_gaussian(
    #         MU.float3( *( (torch.rand(3)*2*spread-spread) ) ) + MU.float3(0, 0, 5),
    #         MU.float3( *(torch.rand(3)*2 + 0.1) ),
    #         Quaternion.normalize( MU.float4( *(torch.rand(4) + 0.01) ) ),
    #         MU.float3( *torch.rand(3) ),
    #         torch.rand(1).item()
    #     )
    
    # for i in tqdm( range(g_count) ):
    #     cloud.add_gaussian(
    #         MU.float3( -10+i/2,0,i ),
    #         MU.float3( 1,1,1 ),
    #         MU.float4(1,0,0,0),
    #         MU.float3( *torch.rand(3) ),
    #         0.5
    #     )
    
    # cloud.add_gaussian(
    #     MU.float3( 0,2,0 ),
    #     MU.float3( 3,1,1 ),
    #     # Quaternion.normalize( MU.float4( *(torch.rand(4) + 0.01) ) ),
    #     Quaternion.normalize( MU.float4(1,0,1,0) ),
    #     MU.float3( 1,1,0 ),
    #     0.5
    # )
    # cloud.add_gaussian(
    #     MU.float3( 2,0,10 ),
    #     MU.float3( 1,1,1 ),
    #     # Quaternion.normalize( MU.float4( *(torch.rand(4) + 0.01) ) ),
    #     MU.float4(1,0,0,0),
    #     MU.float3( 1,0.2,0.2 ),
    #     0.5
    # )
    
    # Scene
    s = Scene( cloud )
    c = _Camera( 800, 800, position=MU.float3(0,-spread*2,0, None), look_at=MU.float3(0,6,0, None), debug_print=False )
    
    # render
    counter = 0
    update_bar = tqdm(desc="Render Cycle")
    try:
        while True:
            _start_time = time.time_ns()
            with torch.no_grad():
                results = c.render( s, trace_depth=16, sample_rate=1.0 )
                pix     = results["render"]
                mask    = results["render_mask"]
            _render_time = (time.time_ns() - _start_time) * 1e-9
            
            counter += 1
            update_bar.update(1)
            update_bar.set_postfix( FPS=f"{round(1.0/_render_time, 2)}" )
            
            # DEBUG
            if counter == 10:
                break
            
    except KeyboardInterrupt:
        print(f"\nInterrupted after {counter} iterations")
    except Exception as e:
        print("\nAborted\n")
        raise(e)
    
    # final_img = torch.zeros((c.height, c.width, 3), dtype=torch.float32, device=GPU)
    # mask = mask if mask is not None else torch.ones((c.height, c.width), dtype=torch.bool, device=GPU)
    # final_img[mask] = pix[...]
    final_img = pix.reshape(c.height, c.width, 3)
    plt.imsave( "tmp/my.png", final_img.clamp(0,1).cpu().detach().numpy() )
    TimeTracker.create_plot(
        save_at="tmp/avg_run_times.png",
        width=10,
        height=8,
        dpi=240,
        show_errors=False,
        title_appendix=f": {counter} frames"
    )
    TimeTracker.create_plot(
        avg_time=False,
        save_at="tmp/total_run_times.png",
        width=10,
        height=8,
        dpi=240,
        show_errors=False,
        title_appendix=f": {counter} frames"
    )