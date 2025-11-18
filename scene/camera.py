from __future__ import annotations
from utils import TensorChecker, GPU, CPU, MathUtils as MU, TimeTracker, static_vars, deprecated
import time
import torch
import numpy as np
import cupy as cp
from torch import Tensor, tensor
import torch.nn.functional as F
from numpy.typing import ArrayLike
from scene.dataset_readers import CameraInfo
from utils.loss_utils import ssim, psnr
import cv2
from typing import Optional, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from scene.scene_class import Scene
    from arguments import PipelineParams, OptimizationParams


# predefined set of random RGB boundinb box colors
BBOX_COLORS = torch.tensor( [
    [1,0,0],
    [0,1,0],
    [0,0,1],
    [1,1,0],
    [0,1,1],
    [1,0,1],
    [1,1,1],
], dtype=torch.float32, device=GPU, requires_grad=False )
BBOX_COLORS_LEN = BBOX_COLORS.shape[0]


def render(viewpoint_camera: Camera, scene: Scene, pipeline: PipelineParams, bg_color: MU.Float3 = None,
           opt: OptimizationParams = None, is_training: bool = False, iteration: int = 0, mode="render",
           stochastic_sample_rate: float = 1.0, use_optix_render=True, calculate_loss_internally=True, **kwargs) -> dict[str, Any]:
    """FIXME adapt to current setup

    Args:
        viewpoint_camera (Camera): reference to Camera (pinhole, orbit, ...). Must be `MultiViewCamera` when training.
        scene (Scene): contains GPU reference and the point cloud
        pipeline (PipelineParams): contains information about the render pipeline.
        bg_color (MU.Float3, optional): background/environment color. The default color when left empty is black. Defaults to None.
        opt (OptimizationParams, optional): Optimization parameters, such as learning rates, only required when training. Defaults to None.
        is_training (bool, optional): Additional measure (to `opt`) to set training or inference mode. Defaults to False.
        iteration (int, optional): The current training iteration, used to change the loss modifiers. Defaults to 0.
        mode (str, optional): Currently not used. Defaults to "render".
        stochastic_sample_rate (float, optional): For Stochastic Sampling. Values >= 1.0 means no stochastic sampling is used. Defaults to 1.0.

    Returns:
        dict[str, Any]: _description_
    """
    
    results = {
        "render": None,
        "bbox": None
    }

    _render_fn = viewpoint_camera.render if use_optix_render else viewpoint_camera.render_torch

    # elif mode == "render":  # Default mode
    # at this point "render" is still a flat Tensor, based on a (height, width, 3) shape!
    results.update( _render_fn( scene, pipeline.trace_depth, bg_color, sample_rate=stochastic_sample_rate, all_info=False, training=is_training ) )
    
    if is_training and calculate_loss_internally:
        loss, tb_dict = calculate_loss( viewpoint_camera, scene, results, opt, iteration, pipeline )
        results["tb_dict"] = tb_dict
        results["loss"]    = loss
    
    return results

    
def calculate_loss(viewpoint_camera: MultiViewCamera, scene: Scene, render_pkg: dict[str, Any], 
                   opt: OptimizationParams, iteration: int, pipe: PipelineParams) -> tuple[Tensor, dict]:
    """Calculates loss based on l1 loss and SSIM.
    Additional loss metrics can be added, depending on the optimization params.

    Args:
        viewpoint_camera (MultiViewCamera): Camera type that stores all camera views and their respective target image.
        scene (Scene): scene containing the gaussian point cloud.
        render_pkg (dict[str, Any]): containing all views generated bt the camera render method.
        opt (OptimizationParams): Optimization parameters, in this case the loss parameters.
        iteration (int): which training iteration

    Returns:
        tuple[Tensor, dict]: returns the loss tensor with gradient tree, and the individual detached loss components according to their name in the dict
    """
    tb_dict = {
        "num_points": scene.gaussian_cloud.active_gaussians,
    }
    rendered_image           = render_pkg["render"] # flat tensor
    render_mask: Tensor|None = render_pkg.get("render_mask")
    rendered_transmittance    = render_pkg["transmittance"]
    """
    rendered_depth           = render_pkg["depth"]
    rendered_normal          = render_pkg["normal"]
    visibility_filter        = render_pkg["visibility_filter"]
    """
    gt_image = viewpoint_camera.target_image().cuda()
    image_mask = viewpoint_camera.image_mask().cuda()

    if render_mask is not None:
        # select rendered pixels from ground truth
        gt_image    = gt_image[render_mask].reshape(-1,3)
    else:
        rendered_image = rendered_image.reshape(gt_image.shape[0], gt_image.shape[1], 3)
    
    Ll1                 = F.l1_loss(rendered_image, gt_image)
    # ignore ssim if not applicable due to stochastic rendering
    ssim_val            = ssim(rendered_image, gt_image) if render_mask is None else torch.tensor(1.0)
    tb_dict["loss_l1"]  = Ll1.detach().item()
    tb_dict["psnr"]     = psnr(rendered_image, gt_image).mean().detach().item()
    tb_dict["ssim"]     = ssim_val.detach().item()
    if render_mask is None:
        loss            = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_val)
    else:
        loss            = Ll1
    
    # entire (valid/non-alpha) image should reach a transmittance of zero (i.e. opacity of 1)
    if opt.lambda_mask_entropy > 0:
        t = rendered_transmittance.clamp(1e-6, 1 - 1e-6)
        loss_mask_entropy = -( image_mask[render_mask].flatten() * torch.log(1 - t) + (1-image_mask[render_mask].flatten()) * torch.log(t) ).mean()
        tb_dict["loss_mask_entropy"] = loss_mask_entropy.detach().item()
        loss = loss + opt.lambda_mask_entropy * loss_mask_entropy
   
    """
    if opt.lambda_normal_render_depth > 0:
        normal_pseudo = render_pkg['pseudo_normal']
        loss_normal_render_depth = F.mse_loss(
            rendered_normal * image_mask, normal_pseudo.detach() * image_mask)
        tb_dict["loss_normal_render_depth"] = loss_normal_render_depth.item()
        loss = loss + opt.lambda_normal_render_depth * loss_normal_render_depth

    if opt.lambda_normal_smooth > 0:
        loss_normal_smooth = first_order_edge_aware_loss(rendered_normal, gt_image)
        tb_dict["loss_normal_smooth"] = loss_normal_smooth.item()
        lambda_normal_smooth = opt.lambda_normal_smooth
        loss = loss + lambda_normal_smooth * loss_normal_smooth
    
    if opt.lambda_depth_smooth > 0:
        loss_depth_smooth = first_order_edge_aware_loss(rendered_depth, gt_image)
        tb_dict["loss_depth_smooth"] = loss_depth_smooth.item()
        lambda_depth_smooth = opt.lambda_depth_smooth
        loss = loss + lambda_depth_smooth * loss_depth_smooth
        
    if opt.lambda_point_entropy > 0:
        ws = render_pkg["weights"]
        vis_opacities = render_pkg["opacities"]
        loss_point_entropy = (ws * (
                        - vis_opacities * torch.log(vis_opacities + 1e-10)
                        - (1 - vis_opacities) * torch.log(1 - vis_opacities + 1e-10)
                        )).mean()
        tb_dict["loss_normal_smooth"] = loss_point_entropy.item()
        loss = loss + opt.lambda_point_entropy * loss_point_entropy
        
    if opt.lambda_orientation > 0 and iteration > opt.lambda_orientation_from_iter:
        ws = render_pkg["weights"].clamp_max(1)
        normals = render_pkg["normals"]
        directions = render_pkg["directions"]
        loss_orientation = (ws * (normals * directions).sum(-1, keepdim=True).clamp_min(0.0)).mean()
        tb_dict["loss_orientation"] = loss_orientation.item()
        loss = loss + opt.lambda_orientation * loss_orientation
    
    """

    if opt.lambda_depth_var > 0:
        depth_var = render_pkg["depth_var"]
        loss_depth_var = depth_var.clamp_min(1e-6).sqrt().mean()
        tb_dict["loss_depth_var"] = loss_depth_var.detach().item()
        if pipe.depth_var_mod:
            # lambda_depth_var = opt.lambda_depth_var * min( 10 ** ((iteration - opt.densify_until_iter//2) / (opt.densify_until_iter//2)), 100 )
            lambda_depth_var = opt.lambda_depth_var * min( 10 ** ((iteration - opt.densify_until_iter//2) / (opt.densify_until_iter//2)), 5 )
        else:
            lambda_depth_var = opt.lambda_depth_var * min( 10 ** (iteration / (opt.densify_until_iter//2)), 100 )
            # lambda_depth_var = opt.lambda_depth_var * min( 10 ** ((iteration - opt.densify_until_iter//2) / (opt.densify_until_iter//2)), 20 )
        # lambda_depth_var = opt.lambda_depth_var
        loss = loss + lambda_depth_var * loss_depth_var / max(scene.cameras_extent, 1e-3)
    
    if opt.lambda_intersections > 0:
        # Penalize too many intersections, should lead to 'harder' surfaces
        intersections = render_pkg["intersections"]
        # loss_intersections = torch.nn.functional.softplus( intersections - opt.lambda_intersections_treshold, beta=1.0, threshold=2*opt.lambda_intersections_treshold ).mean()
        loss_intersections = 0.01 * torch.nn.functional.softplus( intersections - opt.lambda_intersections_treshold, beta=1.0, threshold=2*opt.lambda_intersections_treshold ).square().mean()
        tb_dict["loss_intersections"] = loss_intersections.detach().item()
        # lambda_intersections = opt.lambda_intersections * min( 10 ** ((iteration - opt.densify_until_iter//2) / (opt.densify_until_iter//2)), 5 )
        lambda_intersections = opt.lambda_intersections * min( 10 ** (iteration / (opt.densify_until_iter//2)), 2.5 )
        loss = loss + lambda_intersections * loss_intersections
    
    if opt.lambda_density_cross_entropy > 0:
        # ws = render_pkg["weights"]
        # vis_opacities = render_pkg["opacities"]
        densities = scene.gaussian_cloud.densities
        
        loss_density_entropy = (
            - densities * torch.log(densities + 1e-10)
            - (1 - densities) * torch.log(1 - densities + 1e-10)
        ).mean()
        tb_dict["loss_density_entropy"] = loss_density_entropy.item()
        
        lambda_density_cross_entropy = opt.lambda_density_cross_entropy * \
            min( 10 ** ((iteration - opt.densify_until_iter) / opt.densify_until_iter), 10 )
        
        loss = loss + lambda_density_cross_entropy * loss_density_entropy
    
    if opt.lambda_surface > 0:
        pos = scene.gaussian_cloud.positions
        center, _ = torch.median(pos, dim=0)
        loss_surface = torch.exp( -(pos - center[None, ...]).abs().mean() )
        
        tb_dict["loss_surface"] = loss_surface.detach().item()
        loss = loss + opt.lambda_surface * loss_surface
    
    if opt.lambda_scaling > 0:
        scaling = scene.gaussian_cloud.scales
        scaling_loss = (scaling - scaling.mean(dim=-1, keepdim=True)).abs().sum(-1).mean()
        lambda_scaling = opt.lambda_scaling - 0.99 * opt.lambda_scaling * min(1, 4 * iteration / opt.iterations)
        
        loss = loss + lambda_scaling * scaling_loss
    
    tb_dict["loss"] = loss.item()
    
    return loss, tb_dict


class Camera(TensorChecker):
    """
    Simple Pinhole Camera, mostly to be used for testing of simple 2D scenes or as an interactive Camera
    Now using Right handed coordinate system, the same as in blender (x right, y forward, z up)
    """
    def __init__(self, height: int, width: int, position: MU.Float3 = MU.float3(0,0,0), look_at: MU.Float3 = MU.float3(0,1,0), 
                 fov: int = 90, debug_print: bool = False, debug: bool = False) -> None:
        """initializes new Pinhole Camera, the fov must be smaller than 180

        Args:
            height (int): camera/image height in pixels
            width (int): camera/image width in pixels
            position (MU.Float3, optional): Point in space the camera is positioned at. Defaults to MU.float3(0,0,0).
            look_at (MU.Float3, optional): Point in space the camera points towards. Defaults to MU.float3(0,1,0).
            fov (int, optional): horizontal fov in degrees. Defaults to 90.
            debug_print (bool, optional): Prints additional timings when enabled (but only when using the torch renderer, hence it is mostly deprecated).  
                Defaults to False.
            debug (bool, optional): Enables tensor tracking through `TensorChecker`. Defaults to False.
        """
        super().__init__(DEBUG=debug, VERBOSE=False)
        # shows intersection and rendering times if True
        self._debug_print = debug_print

        self.height: int = height
        self.width:  int = width
        self.fov:    int = min(fov, 179.9)  # horizontal fov must be < 180 (otherwise different implementation required)
        # FIXME this results in unstable numbers for high fovs (use stereographic mapping instead?)
        # TODO use intrensics K instead? skew is realizable

        self._position: MU.Float3 = position.cuda(GPU)
        self._look_at: MU.Float3 = look_at.cuda(GPU)
        # no camera optimization, so rays can be static, but I don't know if it's faster
        # to calculate this in optix on the fly or move it to the gpu global memory
        # Problem: constant memory has to be hardcoded which has faster access times than global mem
        # Disadvantage Optix: additional Optix code for ray_generation required, but might be advantageous
        with torch.no_grad():
            self.origins      = torch.empty( (self.height, self.width, 3), dtype=torch.float32, device=GPU, requires_grad=False )
            self.directions   = torch.empty( (self.height, self.width, 3), dtype=torch.float32, device=GPU, requires_grad=False )
            self._image_mask  = torch.full( (self.height, self.width), True, dtype=torch.int8, device=GPU, requires_grad=False )
            self.reset_origin()
            self.reset_rays()

    def image_mask(self, *args, **kwargs) -> Tensor:
        """Only here for compatibility with `MultViewCamera` used for `sample_stochastically`. 
        For the default camera this returns a simple value indicating that all pixels are valid under the mask.

        Returns:
            Tensor: Mask with all ones since no target image was given (in contrast to `MultiViewCamera`)
        """
        return self._image_mask

    @torch.no_grad()
    def sample_stochastically(self, sample_rate: float = 1.0, mask_samples: float = 0.75) -> tuple[int, Tensor, Tensor, Tensor]:
        """samples a random subset of all rays, with `mask_samples` of all rays being sampled within the target image mask (if available). 
        This means that primarily rays will be sampled that are bound to hit 'geometry' (if initialized properly).  
        
        If the total amount of `sample_rate * mask_samples` rays is greather than the amount of pixels inside the mask, the entire mask will be sampled and the remaining
        rays distributed randomly into the non-mask area of the image. 

        Args:
            sample_rate (float, optional): Proportional amount samples/rays to image size.  
                Must be between )0, 1.0]. Defaults to 1.0 (i.e. all rays are selected).
            mask_samples (float, optional): Proportional amount of all samples being within the target mask (if it exists).  
                Must be between )0, 1.0]. Defaults to 0.75 (i.e. 75% of sampled rays are within mask).

        Returns:
            tuple[int, Tensor, Tensor, Tensor]: amount of selected rays, selected pixels bool mask (shape: (self.width, self.height)), sub_origins (flat), sub_directions (flat)
        """
        # TODO IMPORTANCE SAMPLING! (bas_positioned on areas that are more noisy / have errors)

        # create random unique subset using samples within image mask
        # assure that rays are sampled ONLY within mask
        mask_size_count = self.image_mask().sum()
        
        # Equation:
        # mask_size_count * sample_rate_mask + (total_count - mask_size_count) * sample_rate_out = sample_rate * total_count
        # Assuming: sample_rate_out = (1-mask_samples) * sample_rate_mask
        sample_rate_mask  = (self.width*self.height) * sample_rate / ( mask_size_count + (1 - mask_samples) * (self.width*self.height - mask_size_count) )
        # since sample_rate_mask might be bigger than 1 due to limited mask_size, adjust out_rate based on a maximum of sample_rate_mask = 1.0
        sample_rate_out   = ( (self.width*self.height) * sample_rate - mask_size_count * min(sample_rate_mask, 1.0) ) / (self.width*self.height - mask_size_count)

        sampled_mask = torch.rand(mask_size_count, device=GPU) < sample_rate # create samples only for mask, and if sample_rate > 1 no error will occur

        selected = torch.full((self.height, self.width), False, dtype=torch.bool, device=GPU)
        selected[self.image_mask().view(torch.bool)] = sampled_mask[...]    # image_mask is store as int8, so it's compatible with mathematic operations as well as being directly seen as a bool

        masked_sample_rates = self.image_mask() * sample_rate_mask + (1-self.image_mask()) * sample_rate_out

        selected = torch.rand((self.height, self.width), device=GPU) < masked_sample_rates
        
        # select new origins, directions
        sub_orgs = self.origins[selected]
        sub_dirs = self.directions[selected]
        
        return selected.sum().item(), selected, sub_orgs, sub_dirs
    
    @property
    def position(self) -> MU.Float3:
        return self._position
    
    @torch.no_grad()
    def reset_origin(self):
        """called after render pass to set the ray origins back to camera origin"""
        self.origins[...] = self._position[...]
    
    @torch.no_grad()
    def reset_rays(self, up_axis: MU.Float3 = MU.float3(0, 0, 1)):
        """called after render pass to set the ray directions back according to camera intrinsics"""
        U, V, W              = self.uvw_frame( self._position, self._look_at, up_axis )
        _x_dirs              = torch.linspace( -1.0, 1.0, self.width, device=GPU )
        _y_dirs              = -torch.linspace( -1.0, 1.0, self.height, device=GPU )
        d                    = torch.stack( torch.meshgrid( _y_dirs, _x_dirs, indexing='ij' ) )
        self.directions[...] = MU.normalize( d[0].unsqueeze(-1) * V + d[1].unsqueeze(-1) * U + W )

    def uvw_frame(self, position: MU.Float3, look_at: MU.Float3, up_axis=MU.float3( 0, 0, 1, GPU )) -> tuple[MU.Float3, MU.Float3, MU.Float3]:
        """Constructs camera UVW space from data given in constructor.
        Assumes a right hand coordinate system, with the z-axis pointing upwards"""
        W = (look_at - position)
        wlen = torch.sqrt( (W*W).sum() )
        # make sure that there is a target to look at (no 360° camera)
        assert wlen > 0, (position, look_at)

        # we do normalize W -- since it implies focal length and for now we want that only via the field of view
        W /= wlen
        wlen = 1.0
        # FIXME assumes that W is never exactly along 'up'-axis
        U = MU.normalize( torch.linalg.cross( W, up_axis ) )
        V = MU.normalize( torch.linalg.cross( U, W ) )

        ulen = wlen * np.tan(0.5 * np.deg2rad(self.fov))
        U *= ulen

        vlen = ulen * (self.height / self.width)  # aspect ratio
        V *= vlen

        return ( U, V, W )

    def set_debug_print(self, _print: bool):
        """Disable printing, free clutter during training"""
        self._debug_print = _print
    
    @deprecated(-2)
    def render_bboxes(self, scene: Scene, bg_color: Tensor = None, **kwargs) -> Tensor:
        """Shows bboxes in the color of the object. additionally integrates depth information (capped to 0.2)
        This function is deprecated and should probably not be used

        Args:
            scene (Scene): reference to the scene to be sampled.
            trace_depth (int, optional): how many intersections per call can be retrieved. Defaults to 4.
            bg_color (Tensor, optional): Custom background tensor shape == (3,) || (width,height,3). Defaults to None/Black.

        Returns:
            Tensor: bboxes renderd using albedo in left hand coordinate space
        """
        frame = torch.zeros( (self.height, self.width, 3), dtype=torch.float32, device=GPU )
        cloud  = scene.gaussian_cloud
        
        counter = 0
            
        # torch.cuda.synchronize(GPU)
        # create rays and test against scene 
        if self._debug_print: _start_time = time.time_ns()
        ints_frame = scene.get_intersections( frame, self.origins,  # new_origins, 
                                            self.directions, None, self.width*self.height, 1, allow_negative_distances=False, **kwargs )
        flat_mask = ints_frame.flattened_mask(1)
        valid_mask = (ints_frame.masks >= 0)
            
        if self._debug_print: _intersect_time += time.time_ns() - _start_time
        
        counter += 1
        # print(counter)
        
        ids         = ints_frame.primitive_ids[:,:,0]
        albedos     = cloud.albedo[ids.flatten()].reshape( self.height, self.width, 3 )
        distances   = ints_frame.distances[:,:,0]
        max_d       = torch.max( distances[valid_mask] ).item()
        min_d       = torch.min( distances[valid_mask] ).item()
        
        int_mask    = ( 0 < ints_frame.masks ) # .int() # multiply afterwards
        frame      += albedos[...] * int_mask.unsqueeze(-1) * torch.clamp( -(torch.nan_to_num(distances,0,0,0)-min_d)/(max_d-min_d) +1, 0.05, 1 ).unsqueeze(-1) 
        
        if isinstance(bg_color, Tensor):
            frame[...] += ~int_mask.unsqueeze(-1) * bg_color[...]
        
        if self._debug_print: _render_time += time.time_ns() - _start_time
        
        torch.cuda.empty_cache()
                
        # clip/limit rgb values 
        # not a job of this function
        # frame = torch.clamp(frame, 0.0, 1.0)
        
        # prepare for next render call
        self.reset_origin()
        
        if self._debug_print: print(f"Retrieved OptiX Intersections: {counter} times")
        if self._debug_print: print(f"Intersections time: {(_intersect_time) / 1e9}s")
        if self._debug_print: print(f"Render time: {(_render_time) / 1e9}s")

        return frame

    def render(self, scene: Scene, trace_depth: int = 4, bg_color: Tensor = None, sample_rate: float = 1.0, 
               all_info: bool = False, training: bool = True, **kwargs) -> dict[str, Tensor|None]:
        """Uses the OptiX tracing pipeline for alpha blending.

        Args:
            scene (Scene): Reference to the scene to be sampled.
            trace_depth (int, optional): How many intersections per call can be retrieved. Defaults to 4.
            bg_color (Tensor, optional): Custom background tensor shape == (3,) || (width,height,3). Defaults to None/Black.
            sample_rate (float, optional): For Stochastic Sampling. Values >= 1.0 means no stochastic sampling is used. Defaults to 1.0.
            all_info (bool, optional): If additional information about alpha, transmittance and intersections shall be returned. Costs additional time! Defaults to False.
            training (bool, optional): If True then prepares resources for the backward pass. Defaults to True.

        Returns:
            dict[Tensor|None]: Dictionary with different render passes:
              - "render":           rendered image in left hand coordinate space, flat (w*h or stochastic_samples, 3)
              - "render_mask":      which rays are selected, if None no stochastic sampling was used (w, h, 3)
              - "transmittance":    per ray transmittance (i.e. how 'transparent' the pixels are) (w, h, )
              - "depth":            the expected/accumulated depth, based on weight (w, h, )
              - "depth_var":        the depth variance, based on weight (w, h, )
              - "normal":           The pseudonormal of the intersected 'surface' (w, h, 3)
              - "radii":            An approximation of the screen space radius as used in Gaussian Splatting
              - "hit_weight":       for each gaussian how much weight it contributed in total to the image
              - "id_mask":          for each gaussian, if it contributed to the scene at all
              - "bbox":             The alpha blended bounding box. The weight is defined by the gaussians maximum density without falloff.
              - "intersections":    The amount of intersections per ray (w, h, )
              - "accum_gradient":   visual representation of the per gaussian accumulated position gradient, alpha blended (w, h, )
              - "scale_gradient":   visual representation of the per gaussian accumulated scale gradient, alpha blended (w, h, )
              - "quat_gradient":    visual representation of the per gaussian accumulated rotation gradient, alpha blended (w, h, )
        """
        # TODO optimized version for forward only

        # prepare render call
        self.reset_origin()
        selected_rays: Tensor|None = None
        sel_rays_count: int = self.width * self.height
        
        if sample_rate < 1.0:
            with torch.no_grad():
                self.reset_rays()
                sel_rays_count, selected_rays, new_origins, new_dirs = self.sample_stochastically(sample_rate)
                # fill first <n> values of allocated buffers
                self.origins.reshape(-1,3)[:sel_rays_count] = new_origins[...]
                # reset rays after this!
                self.directions.reshape(-1,3)[:sel_rays_count] = new_dirs[...]
                scene.gaussian_cloud.reset_cached_views()   # required since new random subset

        frame       = torch.zeros( (sel_rays_count, 3), dtype=torch.float32, device=GPU, requires_grad=True )
        normals     = torch.zeros( (sel_rays_count, 3), dtype=torch.float32, device=GPU, requires_grad=False ) # using weighted average along the rays and final normalization
        bbox        = torch.zeros( (sel_rays_count, 3), dtype=torch.float32, device=GPU, requires_grad=False ) # using weighted average along the rays

        transmittance = torch.ones ( sel_rays_count, dtype=torch.float32, device=GPU, requires_grad=True )
        depth         = torch.zeros( sel_rays_count, dtype=torch.float32, device=GPU, requires_grad=True ) # using weighted average along the rays
        depth2        = torch.zeros( sel_rays_count, dtype=torch.float32, device=GPU, requires_grad=True ) # using weighted average along the rays, square of depth to get var
        
        # as in how many intersections per ray
        intersections = torch.zeros( sel_rays_count, dtype=torch.float32, device=GPU, requires_grad=False )
        
        # per gaussian
        radii = torch.zeros( scene.gaussian_cloud.active_gaussians, dtype=torch.float32, device=GPU, requires_grad=False )
        
        # For visualizing where the most position shifting is happening
        weighted_accum_pos_grad   = torch.zeros( sel_rays_count, dtype=torch.float32, device=GPU, requires_grad=False )
        # DEBUG: Same, but for scale and rotation
        weighted_accum_scale_grad = torch.zeros( sel_rays_count, dtype=torch.float32, device=GPU, requires_grad=False )
        weighted_accum_quat_grad  = torch.zeros( sel_rays_count, dtype=torch.float32, device=GPU, requires_grad=False )
        
        frame, transmittance, normals, bbox, depth, depth2, intersections = scene.render_image(
            frame, transmittance, normals, bbox, depth, depth2, intersections, 
            scene.gaussian_cloud.ids_weight, weighted_accum_pos_grad,
            weighted_accum_scale_grad, weighted_accum_quat_grad, radii,
            self.height, self.width, self.origins, self.directions,
            sel_rays_count, bg_color, trace_depth, training=training
        )
        
        # since depth is an expected value, scale depth and depth2 so that total probability equals 1,
        # otherwise for (1-transmittance) the depth will be 0 which skews the depth variance calculation
        # e.g. if only 1 Gaussian is intersected with a weight of 0.5 at a distance of 10, the variance should be 0
        # since only 1 gaussian is intersected, but the calulated variance would be 0.5 * 10**2 - (0.5*10)**2 = 25!
        i_opacity_safe = 1.0 / (1.0 - transmittance)
        i_opacity_safe = torch.nan_to_num(i_opacity_safe, 0.0, 0.0, 0.0)
        
        depth_var = depth2 * i_opacity_safe - (depth * i_opacity_safe).square()
        
        # radii is more like a percentage of the screen size
        # This might not work properly with stochastic sampling
        radii *= 1.0 / (self.width * self.height)
        
        return {
            "render":           frame, 
            "render_mask":      selected_rays,
            "transmittance":    transmittance,
            "depth":            depth,
            "depth_var":        depth_var,
            "normal":           normals,
            "radii":            radii,
            "hit_weight":       scene.gaussian_cloud.ids_weight,        # TODO not really required, see Gaussians
            "id_mask":          scene.gaussian_cloud.ids_weight > 0,    # TODO not really required, see Gaussians
            "bbox":             bbox,
            "intersections":    intersections,
            "accum_gradient":   weighted_accum_pos_grad,
            "scale_gradient":   weighted_accum_scale_grad,
            "quat_gradient":    weighted_accum_quat_grad
        }

    @deprecated(-2)
    @static_vars(MIN_TRANSMITTANCE=0.001)
    def render_torch(self, scene: Scene, trace_depth: int = 4, bg_color: Tensor = None, sample_rate: float = 1.0, 
                     all_info: bool = False, **kwargs) -> dict[str, Tensor|None]:
        """
        Args:
            scene (Scene): Reference to the scene to be sampled.
            trace_depth (int, optional): How many intersections per call can be retrieved. Defaults to 4.
            bg_color (Tensor, optional): Custom background tensor shape == (3,) || (width,height,3). Defaults to None/Black.
            sample_rate (float, optional): For Stochastic Sampling. Values >= 1.0 means no stochastic sampling is used. Defaults to 1.0.
            all_info (bool, optional): If additional information about alpha, transmittance and intersections shall be returned. Costs additional time! Defaults to False.

        Returns:
            dict[Tensor|None]: Dictionary with different render passes:
              - "render": rendered image in left hand coordinate space, flat (w*h or stochastic_samples, 3)
              - "render_mask": which rays are selected, if None no stochastic sampling was used (w, h, 3)
              - "transmittance": the closer to 0, the denser the rays (w*h or stochastic_samples, )
              - "depth": float values with distance to intersected objects (w*h or stochastic_samples, )
              - "depth_var": variance along weighted depth (w*h or stochastic_samples, )
              - "normal": retrieved gaussian normals
              - "hit_weight": how often each unique primitive was hit (sorted)
              - "id_mask": which primitives were hit at all
              
              if all_info, additionally:
              - "intersections": normalized view of all intersection depths + imbedded rgb
              - "alpha": Alpha of first intersected primitive
        """
        # prepare render call
        self.reset_origin()
        selected_rays: Tensor|None = None
        sel_rays_count: int = self.width * self.height
        scene.reset()
        
        if sample_rate < 1.0:
            with torch.no_grad():
                self.reset_rays()
                sel_rays_count, selected_rays, new_origins, new_dirs = self.sample_stochastically(sample_rate)
                # fill first <n> values of allocated buffers
                self.origins.reshape(-1,3)[:sel_rays_count] = new_origins[...]
                # reset rays after this!
                self.directions.reshape(-1,3)[:sel_rays_count] = new_dirs[...]
                scene.gaussian_cloud.reset_cached_views()   # required since new random subset

        frame      = torch.zeros( (sel_rays_count, 3), dtype=torch.float32, device=GPU )
        cloud      = scene.gaussian_cloud
        _transmiss = torch.ones( sel_rays_count, dtype=torch.float32, device=GPU )
        # bbox_t     = torch.ones( sel_rays_count, dtype=torch.float32, device=GPU )
        depth      = torch.zeros( sel_rays_count, dtype=torch.float32, device=GPU ) # using weighted average along the rays
        # depth2     = torch.zeros( sel_rays_count, dtype=torch.float32, device=GPU ) # using weighted average along the rays, square of depth to get var
        # normal     = torch.zeros( (sel_rays_count, 3), dtype=torch.float32, device=GPU ) # using weighted average along the rays
        # bbox       = torch.zeros( (sel_rays_count, 3), dtype=torch.float32, device=GPU ) # using weighted average along the rays
        
        gaussian_normals = cloud.normals
        
        exit_conditions = torch.ones( sel_rays_count, dtype=torch.int8, device=GPU, requires_grad=False )

        # for _debug_print
        _intersect_time = 0
        _render_time = 0
        # if multiple passes are required
        # new_origins = self.origins.detach().clone().contiguous().cuda()
        # import cupy as cp
        # new_origins = cp.empty( self.origins.shape, dtype=cp.float32 )
        # new_origins[...] = cp.asarray(self.origins)[...]
        
        # used for calculating distance along multiple trace calls
        static_origins = self.origins.clone().detach() # .reshape(-1, 1, 3)[:sel_rays_count]
        static_directions = self.directions.clone().detach()

        trace_from_distance = torch.zeros_like(depth).contiguous()

        counter = 0
        first_call = True
        while(True):
            # torch.cuda.synchronize(GPU)
            # create rays and test against scene 
            if self._debug_print: _start_time = time.time_ns()
            trace_from_distance[...] = 0 # this should lead to an infinity loop, why doesn't it?
            ints_frame = scene.get_intersections( frame, self.height, self.width, self.origins, self.directions, 
                                                 trace_from_distance, selected_rays, sel_rays_count, bg_color, 
                                                 trace_depth, allow_negative_distances=not first_call, **kwargs )
            # assert (static_origins == self.origins).all()
            # assert (static_directions == self.directions).all()

            first_call = False
            flat_mask = ints_frame.flattened_mask(1)
            valid_mask = (ints_frame.masks > 0)
            
            # for next traces, use static_origins if using this 
            with torch.no_grad():
                self.origins[valid_mask] += ( 
                    self.directions * 
                    ( ints_frame.distances.flatten()[flat_mask] + 1e-4 ).reshape( *ints_frame.masks.shape, 1 )
                )[valid_mask]
            
            # assert self.origins.is_contiguous() == True
            
            if self._debug_print: _intersect_time += time.time_ns() - _start_time
            
            _traced_depth = ints_frame.get_traced_max_depth()
            if _traced_depth == 0:
                # print("all gaussians traced")
                break
            
            counter += 1
            # print(counter)
            
            TimeTracker.start_tracking("torch render")
            if self._debug_print: _start_time = time.time_ns()
            # particle response alpha
            # NOTE clone() unfortunately required for autograd
            
            ids         = ints_frame.primitive_ids.reshape(-1, trace_depth)[:sel_rays_count].squeeze().clone() # select only traced rays
            # alphas      = cloud.particle_response_density( ints_frame.intersections.reshape(-1, trace_depth, 3)[:sel_rays_count], ids, ints_frame.unique_ids ).reshape(-1, trace_depth)
            alphas      = cloud.particle_response_density( ints_frame.intersections, ids, ints_frame.unique_ids ).reshape(-1, trace_depth)
            # to achieve a similar effect as in cuda with ignoring the entire path if alpha < 1/255 we have to set all alphas smaller than this value to 0
            alphas      = torch.where(alphas <= 1/255, 0, alphas)
            # albedos     = cloud.particle_response_albedo_pbr( ids ).reshape(-1, trace_depth, 3)
            albedos     = cloud.particle_response_albedo( ids, self.directions.reshape(-1,3)[:sel_rays_count] ).reshape(-1, trace_depth, 3)
            # distance from camera origin to intersection 
            # abs_dist    = MU.length( ints_frame.intersections - self.origins.reshape(-1, 1, 3)[:sel_rays_count], dim=-1 ) * (ints_frame.primitive_ids.reshape(-1, trace_depth)[:sel_rays_count] >= 0) \
            #     + (ints_frame.primitive_ids.reshape(-1, trace_depth)[:sel_rays_count] == -1) * scene.cameras_extent # set distance to zero if no intersection

            # torch.cuda.synchronize(GPU)
            
            # Works fine, but requires LOTS of memory for the gradients (in eval mode no problem)
            # memory allocation jumps can be traced back to `maximum_response_distance`
            TimeTracker.start_tracking("render_loop")
            int_mask = 0
            for i in range(_traced_depth):
                int_mask    = ( i < ints_frame.masks ).flatten()[:sel_rays_count] # .int() # multiply afterwards
                with torch.no_grad():
                    int_mask &= exit_conditions.view(torch.bool)   # stop updating rays where condition is fulfilled

                # print( i, int_mask.sum() )
                # Equation 3 in 3DGS Paper
                # weighted average for depth
                weight      = (_transmiss * alphas[:,i] * int_mask) # implicit masking
                # depth      += weight * abs_dist[:,i]   # ints_frame.tmp_distances[..., i]
                # depth2     += weight * abs_dist[:,i].square()
                # with torch.no_grad():
                    # normal     += weight.unsqueeze(-1) * gaussian_normals[ ids[:,i] ]

                    # dens        = cloud.densities[ids[:,i]].squeeze() * int_mask
                    # bbox       += (bbox_t * dens).unsqueeze(-1) * BBOX_COLORS[ids[:,i] % BBOX_COLORS_LEN]
                    # bbox_t      = bbox_t * (1.0 - dens)

                # color
                _new_frame  = weight.unsqueeze(-1) * albedos[:,i]
                frame      += _new_frame
                # apply mask onto transmittance, otherwise faulty values will arise (creates new tensor!)
                _transmiss  = _transmiss * ( 1.0 - alphas[:,i] * int_mask ) 
                
                with torch.no_grad():
                    exit_conditions &= ( ( _transmiss*int_mask ) >= Camera.render_torch.MIN_TRANSMITTANCE )
            
            # print(_traced_depth)
            TimeTracker.stop_tracking("render_loop")

            if self._debug_print: _render_time += time.time_ns() - _start_time
            TimeTracker.stop_tracking("torch render")
            
            # additional _transmiss based exit condition
            if (exit_conditions == 0).all() or _traced_depth < trace_depth:
                break
            break # stop after first trace
            torch.cuda.empty_cache()

        # final cleanups / modifications
        if isinstance(bg_color, Tensor):
            frame[...] += _transmiss.unsqueeze(-1) * bg_color.unsqueeze(0)
        
        # normalize normal
        # normal = MU.normalize( normal, dim=-1 )
        
        # i_opacity_safe = 1.0 / (1.0 - _transmiss)
        # i_opacity_safe = torch.nan_to_num(i_opacity_safe, 0.0, 0.0, 0.0)
    
        # depth_var = depth2 * i_opacity_safe - (depth * i_opacity_safe).square()

        # clip/limit rgb values 
        # not a job of this function
        # frame = torch.clamp(frame, 0.0, 1.0)
        
        print(_traced_depth, exit_conditions.sum())

        if self._debug_print: print(f"Retrieved OptiX Intersections: {counter} times")
        if self._debug_print: print(f"Intersections time: {(_intersect_time) / 1e9}s")
        if self._debug_print: print(f"Render time: {(_render_time) / 1e9}s")

        return {
            "render":       frame, 
            "render_mask":  selected_rays,
            "transmittance": _transmiss,
            # "depth":        depth,
            # "depth_var":    depth_var, # depth2- depth.square(),
            # "normal":       normal,
            "hit_weight":   scene.gaussian_cloud.ids_weight,
            "id_mask":      scene.gaussian_cloud.ids_weight > 0,
            "id_count":     ints_frame.ids_count,
            # "bbox":         bbox,
        }
        
        return {
            "render":           frame, 
            "render_mask":      selected_rays,
            "transmittance":     transmittance,
            "depth":            depth,
            "depth_var":        depth_var,
            "normal":           normals,
            "radii":            radii,
            # extract additional information for densification
            # get amount of pixels/rays each primitive was hit by (to check which ones can be deleted)
            # TODO additionally filter by weight or sth. similiar, gaussians that are behind others and cannot be seen should not be counted!
            "hit_weight":       scene.gaussian_cloud.ids_weight,
            "id_mask":          scene.gaussian_cloud.ids_weight > 0,
            "bbox":             bbox,
            "intersections":    intersections,
            "accum_gradient":   weighted_accum_pos_grad,
            "scale_gradient":   weighted_accum_scale_grad,
            "quat_gradient":    weighted_accum_quat_grad
        }


# TODO use Colmap standard for initialization
class MultiViewCamera(Camera):
    """
    Using the same render function as `Camera`, the direction tensors aren't created using UVW frames but using the
    COLMAP standard
    """
    def __init__(self, cameras: list[CameraInfo], resolution: float = None, height: int = None, width: int = None, to_device: bool = True, debug_print: bool = False, debug: bool = False) -> None:
        """
        `width` and `height` should be the same format as in the target images (assuming the format stays the same!).
        If the target resolution is smaller, then the camera images are resized.
        Resolution scales proportionally to the image resolution and takes precedence over `width` and `height`.
        
        Does not initialize super class since we only want to reuse the render function

        Args:
            cameras (list[CameraInfo]): All informations required to move camera
            resolution (float, optional): Proportional to the target images. Defaults to None.
            height (int, optional): _description_. Defaults to None.
            width (int, optional): _description_. Defaults to None.
            to_device (bool, optional): if images should be preloaded onto GPU, requires lots of memory for big images
            debug_print (bool, optional): _description_. Defaults to False.
            debug (bool, optional): Enables tensor tracking. Defaults to False.
        """
        assert len(cameras) > 0, "No Camera Information given"
        if resolution is not None:
            # set width and height proportional to the target images
            # height = int( resolution * cameras[0].height ) 
            # width  = int( resolution * cameras[0].width  ) 
            height = int( resolution * cameras[0].image.shape[0] ) 
            width  = int( resolution * cameras[0].image.shape[1]  ) 
        else:
            if not height or height <= 0:
                # height = cameras[0].height
                height = cameras[0].image.shape[0]
            if not width or width <= 0:
                # width = cameras[0].width
                width = cameras[0].image.shape[1]
        
        for cam in cameras:
            # assert height <= cam.height, f"Camera {cam.uid} has different height than the rest."
            # assert width <= cam.width, f"Camera {cam.uid} has different width than the rest."
            try:
                assert height <= cam.image.shape[0], f"Camera {cam.uid} has different height than the rest."
                assert width <= cam.image.shape[1], f"Camera {cam.uid} has different width than the rest."
            except AttributeError:
                continue

        # remove as soon as TensorChecker is not part of Camera
        TensorChecker.__init__(self, DEBUG=debug, VERBOSE=False)
        
        # shows intersection and rendering times if True
        self._debug_print = debug_print

        self.height: int = height
        self.width:  int = width
        
        self.view_count = len(cameras)
        # might be interesting but why do I make it more complicated for myself than it needs to be?
        # self._view_select = torch.zeros(width, height, dtype=torch.int64, device=GPU)       
        self._view_select: int = 0
        
        # to retrieve based on viewing id
        # translate Camera Info to torch tensors
        self._camera_dict: dict[int, CameraInfo] = {
            cam.uid: CameraInfo(
                cam.uid,
                torch.asarray( cam.R ).to( GPU, torch.float32 ),
                torch.asarray( cam.T ).to( GPU, torch.float32 ),
                None if cam.image is None else torch.asarray( cv2.resize( cam.image, (width, height) ) ).clamp(0.0, 1.0).to( GPU if to_device else CPU, torch.float32 ),
                cam.image_path,
                cam.image_path,
                width,
                height,
                cam.fov_x, cam.fov_y, cam.fx, cam.fy, cam.cx, cam.cy,
                None if cam.normal is None else torch.asarray( cv2.resize( cam.normal, (width, height) ) ).to( GPU if to_device else CPU, torch.float32 ) if cam.normal is not None else None,   # torch.zeros((height, width, 3) ) ).to( GPU, torch.float32 ),
                None if cam.depth is None else torch.asarray( cv2.resize( cam.depth, (width, height) ) ).to( GPU if to_device else CPU, torch.float32 ) if cam.depth is not None else None,     # torch.zeros((height, width, 3) ) ).to( GPU, torch.float32 ),
                None if cam.image_mask is None else torch.asarray( cv2.resize( cam.image_mask, (width, height) ) if cam.image_mask is not None else torch.ones( (height, width, 3) ) ).to( GPU if to_device else CPU, torch.int8 ),
                cam.additional_camera_params
            ) for cam in cameras 
        }
        
        # in case no uid 0 exists
        self._view_select = list(self._camera_dict.keys())[0]
        
        # no camera optimization, so rays can be static, but I don't know if it's faster
        # to calculate this in optix on the fly or move it to the gpu global memory
        # Problem: constant memory has to be hardcoded which has faster access times than global mem
        # Disadvantage Optix: additional Optix code for ray_generation required, but might be advantageous
        with torch.no_grad():
            self.origins    = torch.empty( (self.height, self.width, 3), dtype=torch.float32, device=GPU, requires_grad=False )
            self.directions = torch.empty( (self.height, self.width, 3), dtype=torch.float32, device=GPU, requires_grad=False )
            self.reset_origin()
            self.reset_rays()

    def add_view(self, cam_info: CameraInfo):
        """
        Use the Colmap standard for camera initialization, here only basic pinhole cameras will be created/used.
        camera.uid will be used to add/set Camera to config!
        
        `width`, `height` must be the same as for the initialization
        
        `normal`, `depth`, `image_mask` are only relevant for training and will be ignored for now.

        additional_camera_params is to be used when modeling fisheye lenses or sth similar
        
        Args:\n
        cam_info (CameraInfo):
            uid (int): _description_
            R (ArrayLike): Extrinsic rotation, shape (3,3)
            T (ArrayLike): Extrinsic translation, shape(3) (aka position)
            image (ArrayLike): _description_
            image_path (str): _description_
            image_name (str): _description_
            width (int): _description_
            height (int): _description_
            fov_x (float): _description_
            fov_y (float): _description_
            fx (float, optional): focal length x. Defaults to None.
            fy (float, optional): focal length y. Defaults to None.
            cx (float, optional): pincipal point x. Defaults to None.
            cy (float, optional): pincipal point y. Defaults to None.
            normal (ArrayLike, optional): _description_. Defaults to None.
            depth (ArrayLike, optional): _description_. Defaults to None.
            image_mask (ArrayLike, optional): _description_. Defaults to None.
            additional_camera_params (dict, optional): _description_. Defaults to None.
        """
        cam = cam_info
        assert cam.width <= self.width, f"Camera {cam.uid} has different width than the already existing ones."
        assert cam.height <= self.height,  f"Camera {cam.uid} has different height than the already existing ones."
        
        if self._camera_dict.get(cam_info.uid) is not None:
            self.view_count += 1
        
        self._camera_dict[cam_info.uid] = CameraInfo(
            cam.uid,
            torch.asarray( cam.R ).to( GPU, torch.float32 ),
            torch.asarray( cam.T ).to( GPU, torch.float32 ),
            torch.asarray( cv2.resize(cam.image, (self.height, self.width)) ).clamp(0.0, 1.0).to( GPU, torch.float32 ),
            cam.image_path,
            cam.image_path,
            self.width,
            self.height,
            cam.fov_x, cam.fov_y, cam.fx, cam.fy, cam.cx, cam.cy,
            torch.asarray( cv2.resize( cam.normal, (self.height, self.width) ) if cam.normal is not None else torch.zeros((self.height, self.width, 3) ) ).to( GPU, torch.float32 ),
            torch.asarray( cv2.resize( cam.depth, (self.height, self.width) ) if cam.depth is not None else torch.zeros((self.height, self.width, 3) ) ).to( GPU, torch.float32 ),
            torch.asarray( cv2.resize( cam.image_mask, (self.height, self.width) ) if cam.image_mask is not None else torch.ones( (self.height, self.width, 3) ) ).to( GPU, torch.int8 ),
            cam.additional_camera_params
        )
    
    def select_view(self, view_id: int):
        """selects camera to be used for rendering

        Args:
            view_id (int): integer with camera ids
        """
        assert self._camera_dict.get(view_id) is not None, "invalid Camera ID"
        
        self._view_select = view_id
        
        self.reset_origin()
        self.reset_rays()
    
    @property
    def camera_ids(self) -> list[int]:
        """all available camera ids"""
        return list(self._camera_dict.keys())
    
    def target_image(self, target_id: int = None) -> Tensor:
        """returns target image of currently selected camera if `target_id` is None

        Args:
            target_id (int, optional): target_image of specified id. Defaults to None.
            
        Returns:
            Tensor: target image, shape (height, width, 3)
        """
        id = target_id or self._view_select
        return self._camera_dict[id].image
    
    def image_path(self, target_id: int = None) -> str:
        """returns path of image of currently selected camera if `target_id` is None

        Args:
            target_id (int, optional): _description_. Defaults to None.

        Returns:
            str: image path
        """
        id = target_id or self._view_select
        return self._camera_dict[id].image_name
    
    def image_name(self, target_id: int = None) -> str:
        """returns name of image of currently selected camera if `target_id` is None

        Args:
            target_id (int, optional): _description_. Defaults to None.

        Returns:
            str: image name
        """
        from pathlib import Path
        
        id = target_id or self._view_select
        return Path(self._camera_dict[id].image_name).name
    
    def image_mask(self, target_id: int = None) -> Tensor:
        """returns mask of image of currently selected camera if `target_id` is None

        Args:
            target_id (int, optional): if None then the current view is used as id. Defaults to None.

        Returns:
            Tensor: target image mask, shape (height, width)
        """
        id = target_id or self._view_select
        return self._camera_dict[id].image_mask
    
    def selected_cam(self) -> CameraInfo:
        return self._camera_dict[self._view_select]
    
    @staticmethod
    def JSON_to_cameraInfo(json_cam: dict) -> CameraInfo:
        def focal2fov(focal, pixels):
            return 2 * np.arctan(pixels / (2 * focal))

        rot = np.array(json_cam['rotation'])
        pos = np.array(json_cam['position'])
        H, W = json_cam['height'], json_cam['width']

        if 'cx' not in json_cam:
            if 'fx' in json_cam:
                FovX = focal2fov(json_cam["fx"], W)
                FovY = focal2fov(json_cam["fy"], H)
            else:
                FovX = json_cam["FoVx"]
                FovY = json_cam["FoVy"]
        else:
            if 'fx' in json_cam:
                FovX = focal2fov(json_cam["fx"], W)
                FovY = focal2fov(json_cam["fy"], H)
        
        return CameraInfo(
            json_cam['id'],
            rot,
            pos,
            None,
            None,
            json_cam['img_name'],
            W,
            H,
            FovX,
            FovY,
            json_cam.get("fx"),
            json_cam.get("fy")
        )

    @staticmethod
    def cameraInfo_to_JSON(id: int, camera: CameraInfo) -> dict:
        pos = camera.T
        rot = camera.R
        serializable_array_2d = [x.tolist() for x in rot]

        if camera.cx is None:
            camera_entry = {
                'id':       id,
                'img_name': camera.image_name,
                'width':    camera.width,
                'height':   camera.height,
                'position': pos.tolist(),
                'rotation': serializable_array_2d,
                'FoVx':     camera.fov_x,
                'FoVy':     camera.fov_y,
            }
        else:
            camera_entry = {
                'id':       id,
                'img_name': camera.image_name,
                'width':    camera.width,
                'height':   camera.height,
                'position': pos.tolist(),
                'rotation': serializable_array_2d,
                'fx':       camera.fx,
                'fy':       camera.fy,
                'cx':       camera.cx,
                'cy':       camera.cy,
            }
        return camera_entry

    @torch.no_grad()
    def reset_origin(self):
        """called after render pass to set the ray origins back to camera origin
        """
        # self.origins[...] = ( self._transforms[:, :3, 3].reshape(-1, 3)[self._view_select.flatten()] ).reshape( self.height, self.width, 3 )
        self.origins[...] = self._camera_dict[self._view_select].T
    
    @property
    def position(self) -> MU.Float3:
        return self._camera_dict[self._view_select].T
    
    @torch.no_grad()
    def reset_rays(self, *args):
        """called after render pass to set the ray directions back according to camera intrinsics
        using a left-hand-system
        """
        U, V, W              = self.uvw_frame()
        _x_dirs              = torch.linspace( -1.0, 1.0, self.width, device=GPU )
        _y_dirs              = torch.linspace( -1.0, 1.0, self.height, device=GPU )
        d                    = torch.stack( torch.meshgrid( _y_dirs, _x_dirs, indexing='ij' ) )
        self.directions[...] = MU.normalize( d[0].unsqueeze(-1) * V + d[1].unsqueeze(-1) * U + W )
    
    def uvw_frame(self) -> tuple[MU.Float3, MU.Float3, MU.Float3]:
        """Constructs camera UVW space from selected camera using colmap space (RHS, y down)"""
        def focal2fov(focal, pixels):
            return 2 * np.arctan(pixels / (2 * focal))
        
        cam = self.selected_cam()
        # TODO focal length
        W = cam.R @ MU.float3( 0,0,1 ) # default view along z axis
        wlen = torch.sqrt( (W*W).sum() )   # should be 1 otherwise faulty rotation (TBD when focal length included)
        # make sure that there is a target to look at (no 360° camera)
        assert wlen > 0

        # we do not normalize W -- since it implies focal length and this might be included in the loaded camera data
        # W /= wlen
        # wlen = 1.0
        
        U = cam.R @ MU.float3( 1,0,0 )
        V = cam.R @ MU.float3( 0,1,0 )

        fov_x = cam.fov_x or focal2fov(cam.fx, self.width)
        fov_y = cam.fov_y or focal2fov(cam.fy, self.height)

        ulen = wlen * np.tan(0.5 * (fov_x)) # already in rads
        U *= ulen

        vlen = wlen * np.tan(0.5 * (fov_y)) # already in rads
        V *= vlen

        return ( U, V, W )