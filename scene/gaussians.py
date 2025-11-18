from __future__ import annotations
from utils import Quaternion, TensorChecker, GPU, MathUtils as MU, TimeTracker, deprecated, static_vars
from utils import sh_utils as SHU
import torch
import torch.nn.functional as f
from torch import Tensor
from numpy.typing import NDArray
import cupy as cp
import numpy as np
from scene.scene_utils import BasicPointCloud
from simple_knn._C import distCUDA2

from pathlib import Path
from plyfile import PlyData, PlyElement

from typing import Any, Iterator, Callable, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from arguments import OptimizationParams
    # For IDE autocomplete
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        ...

USE_BOXES = False


def get_expon_lr_func(lr_init: float, lr_final: float, lr_delay_steps: int = 0,
                      lr_delay_mult: float = 1.0, max_steps: int = 1000000) -> Callable[[int], float]:
    """Adapted from Plenoxels

    Continuous learning rate decay function. Adapted from JaxNeRF
    The returned rate is lr_init when step=0 and lr_final when step=max_steps, and
    is log-linearly interpolated elsewhere (equivalent to exponential decay).
    If lr_delay_steps>0 then the learning rate will be scaled by some smooth
    function of lr_delay_mult, such that the initial learning rate is
    lr_init*lr_delay_mult at the beginning of optimization but will be eased back
    to the normal learning rate when steps>lr_delay_steps.
    
    Args:
        lr_init (float): _description_
        lr_final (float): _description_
        lr_delay_steps (int, optional): _description_. Defaults to 0.
        lr_delay_mult (float, optional): _description_. Defaults to 1.0.
        max_steps (int, optional): the number of steps during optimization. Defaults to 1000000.

    Returns:
        Callable[[int], float]: HoF which takes step as input
    """

    def helper(step: int) -> float:
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
            # Disable this parameter
            return 0.0
        if lr_delay_steps > 0:
            # A kind of reverse cosine decay.
            delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1)
            )
        else:
            delay_rate = 1.0
        t = np.clip(step / max_steps, 0, 1)
        log_lerp = np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)
        return delay_rate * log_lerp

    return helper


class GaussianCloud(TensorChecker):
    
    @staticmethod
    def _inverse_sigmoid(value: Tensor|Any, epsilon: float = 1e-6) -> Tensor:
        """
        Calculates inverse of Sigmoid so that density or albedo can be initialized with the intended values.
        
        value will be clamped between 0 and 1 so that no nans or infs are created,
        using epsilon as the exclusion distance (must be bigger than 0!)"""
        value = torch.asarray( value, dtype=torch.float32 ).clamp( epsilon, 1-epsilon )
        return torch.log( value / (1.0 - value) )
    
    @staticmethod
    def _sigmoid(value: Tensor|Any, epsilon: float = 1e-6) -> Tensor:
        """
        To prevent divison by zero errors cap sigmoid at 0 + epsilon
        """
        return torch.clamp( f.sigmoid( value ), epsilon )
    
    def _activation_functions(self):
        """defines activation functions used when accessing the tensors
        """
        self._density_f:    Callable = self._sigmoid
        self._i_density_f:  Callable = self._inverse_sigmoid
        
        # size must not be truly zero!
        self._scale_f:      Callable = torch.exp # lambda x: f.relu(x) + 1e-6
        self._i_scale_f:    Callable = torch.log 
        
        if self.use_pbr:
            self._albedo_f:      Callable = self._sigmoid
            self._i_albedo_f:    Callable = self._inverse_sigmoid
            self._roughness_f:   Callable = self._sigmoid
            self._i_roughness_f: Callable = self._inverse_sigmoid
            self._emissivity_f:  Callable = lambda x: self._sigmoid(x) * 1.1 + 0.1
            self._i_emissivity_f:Callable = lambda x: self._sigmoid(x) * 1.1 + 0.1
    
    def __init__(self, allocate_objects: int = None, max_sh_degree: int = 3, train: bool = True, 
                 use_pbr: bool = False, 
                 min_age: int = 0, recovery_time: int = 0, debug: bool = False, *args, **kwargs):
        """Creates a new gaussian point cloud and preallocates resources if wanted.
        To prevent late memory issues, resource allocation is not done automatically and instead must be manually allocated
        by calling `GaussianCloud.reallocate_memory()`
        The amount of allocated objects is not equal to the amount of active gaussians in the scene, but the upper limit of supported objects that can be added.
        
        Args:
            allocate_objects (int, optional): Amount of objects for which memory is reserved. Defaults to None.
            max_sh_degree (int, optional): Maximum degree of spherical harmonics. Requires the most memory of all Gaussian parameters. Defaults to 3.
            train (bool, optional): Allocates training resources when training. Defaults to True.
            use_pbr (bool, optional): remnant of R3DGS, does nothing. Defaults to False.
            min_age (int, optional): experimental parameter that allows to select a minimum 'age' for each gaussian before it can be cloned or split. 
                The age is incremented after each `densify_and_prune` call. Defaults to 0.
            recovery_time (int, optional): experimental parameter that allows to select the minimum 'time' that must have passed before a gaussian can be cloned or split AGAIN
                The age is incremented after each `densify_and_prune` call. Defaults to 0.
        """
        super().__init__(DEBUG=debug, VERBOSE=False)  # TensorChecker init
        
        self.active_sh_degree   = max_sh_degree
        self.max_sh_degree      = max_sh_degree

        self._sh_rest_degrees = (max_sh_degree + 1) ** 2 - 1
        '''amount of rgb components for higher SH degrees'''


        # TODO either activatable by config or through iterations count, for now always active and allocate memory
        self.use_pbr = use_pbr 
        self.is_training = train

        # for reducing 
        self._min_age: int = min_age
        self._recovery_time: int = recovery_time
        
        self._activation_functions()

        # trainable tensors
        if allocate_objects:
            self._positions     = torch.zeros( (allocate_objects, 3), dtype=torch.float32, device=GPU, requires_grad=True ).contiguous()
            self._scales        = torch.zeros( (allocate_objects, 3), dtype=torch.float32, device=GPU, requires_grad=True ).contiguous()
            self._quaternions   = torch.zeros( (allocate_objects, 4), dtype=torch.float32, device=GPU, requires_grad=True ).contiguous()
            # self._gaussians: Tensor     = torch.zeros( (allocate_objects, 3+3+4), dtype=torch.float32, device=GPU, requires_grad=True ).contiguous()
            
            # first SH Component, i.e. base/default(?) color
            self._shs_dc        = torch.empty( (allocate_objects, 1, 3),                dtype=torch.float32, device=GPU, requires_grad=True ).contiguous()
            # all follow up components
            self._shs_rest      = torch.empty( (allocate_objects, self._sh_rest_degrees, 3),  dtype=torch.float32, device=GPU, requires_grad=True ).contiguous() 
            
            # memory efficient joint solution (FIXME moving average deviation)
            # self._shs           = torch.zeros( (allocate_objects, (self.max_sh_degree + 1) ** 2, 3), dtype=torch.float32, device=GPU, requires_grad=True ).contiguous() 
            # self._shs_hook      = self._shs.register_post_accumulate_grad_hook( self._sh_lr_hook )
            # hook can be removed using .remove()
            
            # base color + density
            # self._albedos       = torch.empty( (allocate_objects, 3), dtype=torch.float32, device=GPU, requires_grad=True ).contiguous()
            self._densities     = torch.zeros( (allocate_objects, 1), dtype=torch.float32, device=GPU, requires_grad=True ).contiguous()
           
            if train:
                # allocate memory for gradients
                self._positions_grad    = torch.zeros( (allocate_objects, 3), dtype=torch.float32, device=GPU, requires_grad=False ).contiguous()
                self._scales_grad       = torch.zeros( (allocate_objects, 3), dtype=torch.float32, device=GPU, requires_grad=False ).contiguous()
                self._quaternions_grad  = torch.zeros( (allocate_objects, 4), dtype=torch.float32, device=GPU, requires_grad=False ).contiguous()
                # self._shs_grad          = torch.zeros( (allocate_objects, (self.max_sh_degree + 1) ** 2, 3), dtype=torch.float32, device=GPU, requires_grad=False ).contiguous() 
                self._shs_dc_grad       = torch.zeros( (allocate_objects, 1, 3),                dtype=torch.float32, device=GPU, requires_grad=False ).contiguous() 
                self._shs_rest_grad     = torch.zeros( (allocate_objects, self._sh_rest_degrees, 3),  dtype=torch.float32, device=GPU, requires_grad=False ).contiguous() 
                self._densities_grad    = torch.zeros( (allocate_objects, 1), dtype=torch.float32, device=GPU, requires_grad=False ).contiguous()

                self._positions.grad    = self._positions_grad
                self._scales.grad       = self._scales_grad
                self._quaternions.grad  = self._quaternions_grad
                self._densities.grad    = self._densities_grad
                # self._shs.grad          = self._shs_grad
                self._shs_dc.grad       = self._shs_dc_grad
                self._shs_rest.grad     = self._shs_rest_grad

            # self.transform = {}
            if self.use_pbr:
                self._albedos           = torch.zeros( (allocate_objects, 3), dtype=torch.float32, device=GPU, requires_grad=True ).contiguous()
                self._roughness         = torch.zeros( (allocate_objects, 1), dtype=torch.float32, device=GPU, requires_grad=True ).contiguous()
                # used to smoothly transition between Radiance (SH) and PBR
                self._emissivity        = torch.zeros( (allocate_objects, 1), dtype=torch.float32, device=GPU, requires_grad=True ).contiguous()
                # we don't need baked incoming light
                # self._incidents_dc      = torch.empty(0)
                # self._incidents_rest    = torch.empty(0)
                # we don't want baked visibility
                # self._visibility_dc     = torch.empty(0)
                # self._visibility_rest   = torch.empty(0)
                if train:
                    # allocate memory for gradients
                    self._albedos_grad      = torch.zeros( (allocate_objects, 3), dtype=torch.float32, device=GPU, requires_grad=False ).contiguous()
                    self._roughness_grad    = torch.zeros( (allocate_objects, 1), dtype=torch.float32, device=GPU, requires_grad=False ).contiguous()
                    self._emissivity_grad   = torch.zeros( (allocate_objects, 1), dtype=torch.float32, device=GPU, requires_grad=False ).contiguous()
            # self.base_color_scale = torch.ones(3, dtype=torch.float, device="cuda")
            # self._materials: Tensor     = torch.zeros( (allocate_objects, 3+1), dtype=torch.float32, device=GPU, requires_grad=True ).contiguous()

            # optimizing (gradients)
            # TODO check what is needed
            self._gaussian_weights_accum = torch.zeros( allocate_objects, dtype=torch.float32, device=GPU )   # weighted average of ray hits per object
            # self.weights_accum           = torch.empty( allocate_objects, dtype=torch.float32, device=GPU )
            self.xyz_gradient_accum      = torch.zeros( allocate_objects, dtype=torch.float32, device=GPU )
            self.scale_gradient_accum    = torch.zeros( allocate_objects, dtype=torch.float32, device=GPU )
            self.quat_gradient_accum     = torch.zeros( allocate_objects, dtype=torch.float32, device=GPU )
            # self.normal_gradient_accum   = torch.empty( allocate_objects, dtype=torch.float32, device=GPU )
            self.denom                   = torch.zeros( allocate_objects, dtype=torch.int32, device=GPU )  # how often add_densification is called per gaussian
        self.percent_dense          = 0
        self.spatial_lr_scale       = 1.0   # should be proportional to scene size
        self.optimizer: torch.optim.Optimizer                = None
        self.position_scheduler_args: Callable[[int], float] = None
            
        # bounding box fixed array
        _FACES = 12 if USE_BOXES else 20 # icosahedron has 20 Faces (Triangles)
        # if allocate_objects:
        #     self._vertices: NDArray = cp.empty( (allocate_objects, _FACES, 3, 3), dtype=cp.float32 )

        # self._icosa_base: NDArray = cp.empty( (_FACES, 3, 3), dtype=cp.float32, order='F' )  # column major style makes copying WAY faster using cupy
        self._icosa_base: Tensor = torch.empty( (_FACES, 3, 3), dtype=torch.float32, device=GPU )  # row major style for custom CUDA code
        if not USE_BOXES:
            self._create_base_icosahedron()
        
        self._vertices_set = False
        self._requires_rebuild = True
        # how many times tensors have been updated (vertices moved) since the last rebuild
        # rebuild every 500 iterations or so regardless of new or removed gaussians
        self._requires_rebuild_counter = 0  
        self.TRIANGLES_PER_OBJECT = _FACES
        
        if allocate_objects:
            self._id_translator     = torch.arange( allocate_objects,   dtype=torch.int32, device=GPU )
            self._id_arrange        = torch.arange( allocate_objects+1, dtype=torch.int32, device=GPU )    # since -1 is also handled as an id
            # utility for pruning, maximum weight (during render) a primitive was hit by, if it's too low it can probably be removed
            self.max_radii2D        = torch.zeros( allocate_objects, dtype=torch.float32, device=GPU )
            self._reproductable_flag= torch.zeros( allocate_objects, dtype=torch.int8,    device=GPU )
            self.ids_weight         = torch.zeros( allocate_objects, dtype=torch.float32, device=GPU )

        # how many gaussians are stored
        self._g_count: int  = 0
        self._max_g:   int  = allocate_objects or 0
        
        # used for pruning
        if allocate_objects:
            self._to_delete     = cp.zeros( allocate_objects, dtype=cp.int32 ) # requires around 4MiB using 1 million gaussians
            self._del_mask      = cp.zeros( allocate_objects, dtype=cp.int8 )
        
        self._to_delete_counter: int = 0
        self._viewed: int = 0
        
        _cuda_defrag = cp.RawModule(
            code=( Path(__file__).parent / "cuda_utils" / "defrag.cu" ).read_bytes().decode(),
        )
        _cuda_defrag.compile()
        # usable for all datatypes as long as same amount of bytes i.e. (4, 12, 16)
        self._defragment_byte_kernel     = _cuda_defrag.get_function("defragment_int8")
        self._defragment_float_kernel    = _cuda_defrag.get_function("defragment_float")
        self._defragment_float3_kernel   = _cuda_defrag.get_function("defragment_float3")
        self._defragment_float4_kernel   = _cuda_defrag.get_function("defragment_float4")
        # for shs rest, shs_dc can be defragmented using float3
        self._defragment_shs_kernel      = _cuda_defrag.get_function(f"defragment_float{self._sh_rest_degrees}")
        
        _icosa_mesh = cp.RawModule(
            code=( Path(__file__).parent / "cuda_utils" / "icosahedron_bbox.cu" ).read_bytes().decode(),
            options=( "--include-path", str( Path(__file__).parent.parent / "intersections" / "optix_raytracing" / "utils" ) )
        )
        _icosa_mesh.compile()
        self._icosahedron_mesh_kernel   = _icosa_mesh.get_function("get_icosahedron_mesh")

        # minimum size allowed for scales in non activated form
        self._min_scale_limit = self._i_scale_f( MU.float1(1e-5) ) # 1e-4
        # start with bigger gaussian first, unlock smaller scale after a while (now that gradients are more stable, not required anymore)
        self._min_scale = self._i_scale_f( MU.float1(1e-5) ) 
        
        # cached values for reuse
        self._i_covs_cached: Tensor      = None
        self._i_comp_cached: Tensor      = None
        self._d_g_cached: Tensor         = None
        self._d_g_squared_cached: Tensor = None

    @property
    def requires_rebuild(self) -> bool:
        """Returns information whether optix rebuild is required (instead of update)"""
        return self._requires_rebuild

    @property
    def active_gaussians(self) -> int:
        """Returns amount of gaussians added to the point cloud that are used for rendering. This number will ALWAYS be `<= self.total_gaussians`"""
        return self._g_count

    @property
    def total_gaussians(self) -> int:
        """Returns maximum amount of gaussians that CAN be added before `self.reallocate_memory(...)` must be called"""
        return self._max_g
    
    def _remove_cached_values(self):
        """deletes all cached values so that they will have to be recalculated. Ensuring data correctness"""
        self._i_covs_cached      = None
        self._i_comp_cached      = None
        self._d_g_cached         = None
        self._d_g_squared_cached = None
    
    def reset_cached_views(self):
        """deletes all cached values that assume the same viewing direction as the previous calls.
        This has to be called by an (interactive) viewer once the camera direction changes"""
        self._d_g_cached         = None
        self._d_g_squared_cached = None
    
    def reset_rebuild_counter(self):
        """Function to be called whenever the BVH/Acceleration Structure was rebuilt and not just updated.  
        This resets the counter that will trigger a rebuild after 500 training steps
        """
        self._requires_rebuild_counter = 0
    
    @torch.no_grad()
    @static_vars( REBUILD_AFTER_STEPS=25 )
    def update_cloud(self):
        """only to be called after backpropagation step, so that bounding box is recalculated,
        normalizes Quaternions (doesn't have to be done on each call)"""
        self._vertices_set    = False
        
        # rebuild BVH after a while
        self._requires_rebuild_counter += 1
        if self._requires_rebuild_counter >= GaussianCloud.update_cloud.REBUILD_AFTER_STEPS:
            self._requires_rebuild = True
        
        # Test during learning, normalization part of pipeline
        # self._quaternions[:self._g_count] = Quaternion.normalize( self._quaternions[:self._g_count] )[...]
        self._remove_cached_values()

        # clamp minimum scale
        torch.clamp( self._scales[:self._g_count], self._min_scale, out=self._scales[:self._g_count] )
    
    def update_learning_rate(self, iteration: int, unlock_at: int = None):
        """Learning rate scheduling per step and delimit size constraint"""
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "positions":
                lr = self.position_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr
        
        # if iteration > (unlock_at or 10_000):
        #     self._min_scale = self._min_scale_limit


    def _zero_grad(self):
        """sets all gradients to zero (instead of setting it to None).
        No new tensors will have to be created on freed memory
        """
        self._positions_grad[...]   = 0.0
        self._scales_grad[...]      = 0.0
        self._quaternions_grad[...] = 0.0
        self._densities_grad[...]   = 0.0
        # self._shs_grad[...]         = 0.0
        self._shs_dc_grad[...]      = 0.0
        self._shs_rest_grad[...]    = 0.0

    @TimeTracker.track
    def step(self, camera_pos: MU.Float3 = None, update_cloud=True):
        """calls step function for torch optimizer
        Args:
            camera_pos (Tensor, optional): if given then the gradient is multiplied with the distance to the camera. 
                This will achieve a similar result as the WorldToView Projection in Gaussian Splatting
            update_cloud (bool, optional): if Quaternions shall be normalized after the step and the bboxes recalculated. Defaults to True
        """

        if camera_pos is not None:
            with torch.no_grad():
                camera_distance = MU.length( self.positions - camera_pos.reshape(-1,3), dim=-1 )
                camera_distance = torch.add(camera_distance, 1e-12, out=camera_distance)
                camera_distance_sq = torch.square(camera_distance)
                camera_distance_sq = torch.multiply(camera_distance_sq, 0.5, out=camera_distance_sq)
                self._positions_grad[:self.active_gaussians] *= camera_distance_sq.unsqueeze(-1)
                self._scales_grad[:self.active_gaussians] *= torch.sqrt(camera_distance.unsqueeze(-1))

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=False)

        if update_cloud:
            self.update_cloud()
    
    @property
    def vertices_set(self) -> bool:
        """If vertices changed position due to position, size or rotatin changes or if they have been built. Useful for BVH"""
        return self._vertices_set
    
    def trainable_tensors(self) -> list[Tensor]:
        """special function that is only required for the `RayLauncher` class, returning all tensors that need gradients.
        This is needed to upkeep the torch calling/backpropagation conventions

        Returns:
            list[Tensor]: trainable tensors
        """
        # TODO PBR
        return [
            self._positions,
            self._scales,
            self._quaternions,
            # self._shs,
            self._shs_dc,
            self._shs_rest,
            self._densities
        ]   

    def trainable_tensors_grads(self) -> list[Tensor]:
        """special function that is only required for the `RayLauncher` class, returning all gradient tensors that are preallocated.
        This is needed to upkeep the torch calling/backpropagation conventions

        Returns:
            list[Tensor]: trainable tensors' gradients
        """
        # TODO PBR
        if self.is_training:
            return [
                self._positions_grad,
                self._scales_grad,
                self._quaternions_grad,
                self._shs_grad,
                self._densities_grad
            ]   
        else:
            return [
                None,
                None,
                None,
                None,
                None
            ]   

    def capture(self) -> list[Tensor|int|float]:
        """
        list of parameters to be saved. We will only store the amount of used tensors
        Returns:
            list[Tensor]: saveable parameters
        """

        opt_state: tuple[dict[str, dict[int, dict], list]] = self.optimizer.state_dict() if self.optimizer else None,
        
        if opt_state is not None:
            # reduce state_dict tensors to current size
            state, param_groups = opt_state[0]["state"], opt_state[0]["param_groups"]
            state_copy = {}
            for _key, _st in state.items():
                state_copy[_key] = _st.copy()
                state_copy[_key]['exp_avg']      = _st['exp_avg'][:self.active_gaussians].clone()
                state_copy[_key]['exp_avg_sq']   = _st['exp_avg_sq'][:self.active_gaussians].clone()
            
            opt_state = ({"state": state_copy, "param_groups": param_groups},)
        
        captured_list = [
            self.active_gaussians,
            self.active_sh_degree,
            # Gaussian
            self._positions[:self._g_count].clone(),
            self._scales[:self._g_count].clone(),
            self._quaternions[:self._g_count].clone(),

            # Radiance
            # self._shs[:self._g_count].clone(),
            self._shs_dc[:self._g_count].clone(),
            self._shs_rest[:self._g_count].clone(),
            self._densities[:self._g_count].clone(),

            self._gaussian_weights_accum[:self._g_count].clone(),
            self.xyz_gradient_accum[:self._g_count].clone(),
            # self.normal_gradient_accum,
            self.denom[:self._g_count].clone(),
            self._reproductable_flag[:self._g_count].clone(),
            opt_state,
            self.spatial_lr_scale,
        ]
        if self.use_pbr:
            captured_list.extend([
                self._albedos[:self._g_count].clone(),
                self._roughness[:self._g_count].clone(),
                self._emissivity[:self._g_count].clone()
            ])

        return captured_list
    
    
    def restore(self, model_args: list[Tensor], training_args: OptimizationParams = None,
                is_training: bool = False, restore_optimizer: bool = True) -> dict:
        """intialize gaussian cloud from saved parameters 

        Args:
            model_args (list[Tensor]): containing gaussian and material tensor
            training_args (OptimizationParams, optional): Training specific arguments, modifieable through cmd line parser. Defaults to None.
            is_training (bool, optional): if true sets up training. Defaults to False.
            restore_optimizer (bool, optional): tries loading the Optimizers internal state values if available. Defaults to True.
        
        Returns:
            dict: Optimizer state dict (to be used in `create_from_ckpt`)
        """
        (
            self._g_count,
            self.active_sh_degree,
            # Gaussian
            self._positions,
            self._scales,
            self._quaternions,

            # Radiance
            # self._shs,
            self._shs_dc,
            self._shs_rest,
            self._densities,

            self._gaussian_weights_accum,
            self.xyz_gradient_accum,
            # self.normal_gradient_accum,
            self.denom,
            self._reproductable_flag,
            optimizer_state_dict,
            self.spatial_lr_scale,
        ) = [ mod.to(GPU) if isinstance(mod, torch.Tensor) else mod for mod in model_args[:14] ]
        
        if len(model_args) > 14 and self.use_pbr:
            (
                self._albedos,
                self._roughness,
                self._emissivity
            ) = [ mod.to(GPU) for mod in model_args[14:] ]

        if is_training and training_args is not None:
            self.training_setup(training_args)
            # try:
            #     self._shs_hook.remove()
            # except:
            #     pass
            # self._shs_hook = self._shs.register_post_accumulate_grad_hook( self._sh_lr_hook )
            
            # self.weights_accum = weights_accum
            # self.xyz_gradient_accum = xyz_gradient_accum
            # self.normal_gradient_accum = normal_gradient_accum
            # self.denom = denom
            if restore_optimizer:
                # TODO automatically match the opt_dict
                try:
                    self.optimizer.load_state_dict( optimizer_state_dict )
                except Exception as e:
                    print(e)
                    print("Could not load Optimizer")
        
        obj_count: int = self._max_g 
        _FACES = 12 if USE_BOXES else 20 # icosahedron has 20 Faces (Triangles)
        # self._vertices: NDArray  = cp.empty( (obj_count, _FACES, 3, 3), dtype=cp.float32 )
        self._vertices_set = False
        self.TRIANGLES_PER_OBJECT = _FACES
            
        self._max_g:   int  = obj_count
        self._id_translator = torch.arange( obj_count,   dtype=torch.int32, device=GPU )
        self._id_arrange    = torch.arange( obj_count+1, dtype=torch.int32, device=GPU )
        self.max_radii2D    = torch.zeros( obj_count,    dtype=torch.float32, device=GPU )
        self.ids_weight     = torch.zeros( obj_count,    dtype=torch.float32, device=GPU )
        # self._newly_added   = torch.zeros( obj_count,    dtype=torch.int8,  device=GPU )
        
        return optimizer_state_dict
    
    def create_from_ckpt(self, path: Path|str, max_objects: int = None, restore_optimizer: bool = False) -> int:
        """Fills the Cloud with values from checkpoint created during training

        Args:
            path (Path | str): Tries loading the pytorch model from `path`
            max_objects (int): preallocate memory for `max_objects` Gaussians. Copies all values from loaded values. Defaults to None.
            restore_optimizer (bool, optional): tries loading the Optimizers internal state values if available. Defaults to False.

        Returns:
            int: iteration of loaded checkpoint
        """
        # FIXME gradients need to be reallocated
        (model_args, first_iter) = torch.load( path, weights_only=False )

        opt_dict = self.restore( model_args, restore_optimizer=False )
        
        if restore_optimizer:
            # TODO automatically match the opt_dict
            try:
                self.optimizer.load_state_dict( opt_dict )
            except Exception as e:
                print(e)
                print("Could not load optimizer state_dict!")
        
        if max_objects and self._g_count < max_objects:
            self.reallocate_memory( max_objects )
        
        return first_iter
    
    def create_from_pcd(self, pcd: BasicPointCloud, cameras_extent: float, max_objects: int, extra_objects: int = 0):
        """Creates Gaussian cloud from a basic point cloud, containing only the positions, the base color (0th degree) (and normals, not used)

        Args:
            pcd (BasicPointCloud): contains positions and colors
            cameras_extent (float): camera extent of scene
            max_objects (int): allocate memory for this amount of objects. Set as high as possible for high quality scenes.
            extra_objects (int): amount of additional random points to create. These are randomly places inside the bounding box of the `pcd` pointcloud. 
                Increases density of scene and _might_ help with training, but most likely not.
        """
        self.spatial_lr_scale = cameras_extent
        self.active_sh_degree = 0
        max_objects = max(max_objects, pcd.points.shape[0])
        self.reallocate_memory( max_objects )
        extra_objects = min( extra_objects, max_objects - pcd.points.shape[0])

        with torch.no_grad():
            if extra_objects:
                # extra_points = (np.random.random( (extra_objects, 3) ) - 0.5) * 2 * np.max(np.abs(pcd.points) - np.mean(pcd.points, axis=0 ), axis=0) + np.mean(pcd.points, axis=0 )
                # calculate axis aligned bounding box of all points
                x_low, x_up, y_low, y_up, z_low, z_up = (
                    np.min(pcd.points[:,0]), np.max(pcd.points[:,0]),
                    np.min(pcd.points[:,1]), np.max(pcd.points[:,1]),
                    np.min(pcd.points[:,2]), np.max(pcd.points[:,2])
                )
                rand = np.random.random( (extra_objects, 3) )
                extra_points = np.asarray((x_low, y_low, z_low)) + rand * np.asarray((x_up-x_low, y_up-y_low, z_up-z_low))
                
                points = np.concatenate( (pcd.points, extra_points), axis=0 )
                colors = np.concatenate( (pcd.colors, np.full((extra_objects, 3), 0.5, dtype=pcd.colors.dtype)), axis=0 )
            else:
                points = pcd.points
                colors = pcd.colors

            # # DEBUG
            # num_pts = 100_000
            # points = np.random.random((num_pts, 3)) * 2.6 - 1.3
            # colors = np.full((num_pts, 3), 0.5, dtype=pcd.colors.dtype)

            fused_point_cloud = torch.from_numpy( np.asarray( points ) ).to(dtype=torch.float32, device=GPU)
            self._g_count = fused_point_cloud.shape[0]
            # fused_normal = torch.tensor(np.asarray(pcd.normals)).float().to(GPU)
            fused_color       = torch.from_numpy( np.asarray( colors ) ).to(dtype=torch.float32, device=GPU)
            shs_dc            = torch.zeros((self._g_count, 1, 3)).to(dtype=torch.float32, device=GPU)
            shs_dc[:, 0 ]     = SHU.RGB2SH(fused_color)
            # shs_dc[:, 1:]     = 0.0

            print("Number of points at initialisation : ", self._g_count)
            # THIS INITIALIZATION STEP IS VERY IMPORTANT!!
            dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(points).float().cuda()), 0.0000001)
            scales = torch.clamp(self._i_scale_f( torch.sqrt(dist2) )[..., None].repeat(1, 3), self._min_scale, None ) # self._i_scale_f( 0.1 * MU.float1(cameras_extent) )
            # FOR DEBUGGING
            # scales = torch.full_like( fused_color, self._i_scale_f(MU.float1(0.02)).item(), dtype=torch.float32, device=GPU )
            
            # Quaternions
            rots = torch.zeros((self._g_count, 4), dtype=torch.float32, device=GPU)
            rots[:, 0] = 1

            opacities = self._i_density_f(MU.float1(0.1)) * torch.ones((self._g_count, 1), dtype=torch.float32, device=GPU)

            self._positions[:self._g_count]   = fused_point_cloud[...]
            self._scales[:self._g_count]      = scales[...]
            self._quaternions[:self._g_count] = rots[...]
            # self._normal = nn.Parameter(fused_normal.requires_grad_(True))
            # self._shs[:self._g_count]         = shs[...]
            self._shs_dc[:self._g_count]      = shs_dc[...]
            self._shs_rest[:self._g_count]    = 0.0
            self._densities[:self._g_count]   = opacities[...]
        
        self._positions.requires_grad_(True)
        self._scales.requires_grad_(True)
        self._quaternions.requires_grad_(True)
        # self._shs.requires_grad_(True)
        self._shs_dc.requires_grad_(True)
        self._shs_rest.requires_grad_(True)
        self._densities.requires_grad_(True)

        if self.use_pbr:
            base_color = torch.zeros_like( fused_point_cloud )
            roughness  = torch.zeros( (self._g_count, 1), dtype=torch.float32, device=GPU )
            emissivity = torch.zeros_like( roughness )

            self._albedos[:self._g_count]    = base_color[...]
            self._roughness[:self._g_count]  = roughness[...]
            self._emissivity[:self._g_count] = emissivity[...]
            self._albedos.requires_grad_(True)
            self._roughness.requires_grad_(True)
            self._emissivity.requires_grad_(True)

    def construct_list_of_attributes(self) -> list[str]:
        """
        Returns:
            list[str]: list of attribute names for the .ply file to contain
        """
        l = ['x', 'y', 'z', ] # 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._shs_dc.shape[1] * self._shs_dc.shape[2]):
            l.append('f_shs_{}'.format(i))
        for i in range(self._shs_rest.shape[1] * self._shs_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
            
        for i in range(self._scales.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._quaternions.shape[1]):
            l.append('rot_{}'.format(i))
        l.append('opacity')
            
        if self.use_pbr:
            for i in range(self._albedos.shape[1]):
                l.append('rgb_{}'.format(i))
            l.append('roughness')
            l.append("emissivity")
            # for i in range(self._incidents_dc.shape[1] * self._incidents_dc.shape[2]):
            #     l.append('incidents_dc_{}'.format(i))
            # for i in range(self._incidents_rest.shape[1] * self._incidents_rest.shape[2]):
            #     l.append('incidents_rest_{}'.format(i))
            # for i in range(self._visibility_dc.shape[1] * self._visibility_dc.shape[2]):
            #     l.append('visibility_dc_{}'.format(i))
            # for i in range(self._visibility_rest.shape[1] * self._visibility_rest.shape[2]):
            #     l.append('visibility_rest_{}'.format(i))

        return l
    
    def save_ply(self, path: str|Path):
        """Stores a pytorch '.ply' file at specified location

        Args:
            path (str | Path): path to file
        """
        path = Path( str(path) )
        if path.is_dir():
            path /= "point_cloud.ply"
        # not necessarily this function's job
        path.parent.mkdir( parents=True, exist_ok=True )

        positions   = self._positions[:self._g_count].detach().cpu().numpy()
        # shs         = self._shs[:self._g_count].detach().flatten(start_dim=1).cpu().numpy()
        shs_dc      = self._shs_dc[:self._g_count].detach().flatten(start_dim=1).cpu().numpy()
        shs_rest    = self._shs_rest[:self._g_count].detach().flatten(start_dim=1).cpu().numpy()
        # normal      = self._normal.detach().cpu().numpy()
        scales      = self._scales[:self._g_count].detach().cpu().numpy()
        quaternions = self._quaternions[:self._g_count].detach().cpu().numpy()
        densities   = self._densities[:self._g_count].detach().cpu().numpy()

        
        attributes_list = [positions, shs_dc, shs_rest, scales, quaternions, densities]
        
        if self.use_pbr:
            attributes_list.extend([
                self._albedos[:self._g_count].detach().cpu().numpy(),
                self._roughness[:self._g_count].detach().cpu().numpy(),
                self._emissivity[:self._g_count].detach().cpu().numpy(),
                # self._incidents_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy(),
                # self._incidents_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy(),
                # self._visibility_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy(),
                # self._visibility_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy(),
            ])

        dtype_full = [ (attribute, 'f4') for attribute in self.construct_list_of_attributes() ] 

        elements    = np.empty(self._g_count, dtype=dtype_full)
        attributes  = np.concatenate(attributes_list, axis=1)
        elements[:] = list( map(tuple, attributes) )
        el          = PlyElement.describe(elements, 'vertex')
        PlyData( [el] ).write( str(path) )
    
    def load_ply(self, path: Path|str, max_object_count: int = 0):
        """uses .ply file to initialize gaussians

        Args:
            path (Path | str): path to ply file
            max_object_count (int, optional): fixed amount of gaussians that are allocated.
                Only as many gaussians as .ply requires are used (rest lie dormant).
                If left empty or smaller than .ply, as many as required is allocated. Defaults to 0.
        """
        path = str(path)
        plydata = PlyData.read(path)

        xyz     = np.stack((np.asarray(plydata.elements[0]["x"]),
                            np.asarray(plydata.elements[0]["y"]),
                            np.asarray(plydata.elements[0]["z"])), axis=1)
        
        # normal  = np.stack((np.asarray(plydata.elements[0]["nx"]),
        #                     np.asarray(plydata.elements[0]["ny"]),
        #                     np.asarray(plydata.elements[0]["nz"])), axis=1)
        
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        # Spherical Harmonics (SH)
        # shs = np.zeros((xyz.shape[0], (self.max_sh_degree + 1) ** 2 * 3))
        # # shs[:, 0, 0] = np.asarray(plydata.elements[0]["f_shs_0"])
        # # shs[:, 0, 1] = np.asarray(plydata.elements[0]["f_shs_1"])
        # # shs[:, 0, 2] = np.asarray(plydata.elements[0]["f_shs_2"])

        # shs_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_shs_")]
        # shs_f_names = sorted(shs_f_names, key=lambda x: int(x.split('_')[-1]))
        # assert len(shs_f_names) == 3 * (self.max_sh_degree + 1) ** 2
        
        # # shs_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        # for idx, attr_name in enumerate(shs_f_names):
        #     shs[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        # shs = shs.reshape( (shs.shape[0], (self.max_sh_degree + 1) ** 2, 3) )

        shs_dc = np.zeros((xyz.shape[0], 1, 3))
        shs_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_shs_0"])
        shs_dc[:, 0, 1] = np.asarray(plydata.elements[0]["f_shs_1"])
        shs_dc[:, 0, 2] = np.asarray(plydata.elements[0]["f_shs_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
        shs_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            shs_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        shs_extra = shs_extra.reshape((shs_extra.shape[0], self._sh_rest_degrees, 3))

        # Scale
        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split('_')[-1]))
        scales      = np.zeros( (xyz.shape[0], len(scale_names)) )
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray( plydata.elements[0][attr_name] )

        # Rotation
        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot_")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split('_')[-1]))
        rots      = np.zeros( (xyz.shape[0], len(rot_names)) )
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray( plydata.elements[0][attr_name] )

        self._positions   = torch.tensor(xyz,       dtype=torch.float32, device=GPU).contiguous().requires_grad_(True)
        # self._normal   = nn.Parameter( torch.tensor(normal,    dtype=torch.float, device=GPU.requires_grad_(True) )
        self._quaternions = torch.tensor(rots,      dtype=torch.float32, device=GPU).contiguous().requires_grad_(True)
        self._scales      = torch.tensor(scales,    dtype=torch.float32, device=GPU).contiguous().requires_grad_(True)
        
        self._densities   = torch.tensor(opacities, dtype=torch.float32, device=GPU).contiguous().requires_grad_(True)
        
        # self._shs         = torch.tensor(shs,       dtype=torch.float32, device=GPU).requires_grad_(True)
        # self._shs_hook    = self._shs.register_post_accumulate_grad_hook( self._sh_lr_hook )
        
        self._shs_dc      = torch.tensor(shs_dc,    dtype=torch.float32, device=GPU).contiguous().requires_grad_(True)
        self._shs_rest    = torch.tensor(shs_extra, dtype=torch.float32, device=GPU).contiguous().requires_grad_(True)

        self.active_sh_degree = self.max_sh_degree
        
        if self.use_pbr:
            albedo_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rgb_")]
            albedo_names = sorted( albedo_names, key=lambda x: int(x.split('_')[-1]) )
            albedos      = np.zeros( (xyz.shape[0], len(albedo_names)) )
            for idx, attr_name in enumerate(albedo_names):
                albedos[:, idx] = np.asarray(plydata.elements[0][attr_name])

            roughness = np.asarray(plydata.elements[0]["roughness"])[..., np.newaxis]
            emissivity = np.asarray(plydata.elements[0]["emissivity"])[..., np.newaxis]
            
            self._albedos    = torch.tensor(albedos,   dtype=torch.float32, device=GPU).requires_grad_(True)
            self._roughness  = torch.tensor(roughness, dtype=torch.float32, device=GPU).requires_grad_(True)
            self._emissivity = torch.tensor(emissivity, dtype=torch.float32, device=GPU).requires_grad_(True)

        self._g_count     = opacities.shape[0]
        max_g             = max( self._g_count, max_object_count )
        
        self._gaussian_weights_accum = torch.zeros( max_g, dtype=torch.float32, device=GPU )
        self.xyz_gradient_accum      = torch.zeros( max_g, dtype=torch.float32, device=GPU )
        self.scale_gradient_accum    = torch.zeros( max_g, dtype=torch.float32, device=GPU )
        self.quat_gradient_accum     = torch.zeros( max_g, dtype=torch.float32, device=GPU )
        self.denom                   = torch.zeros( max_g, dtype=torch.int32,   device=GPU )
        self.max_radii2D             = torch.zeros( max_g, dtype=torch.float32, device=GPU )
        self.ids_weight              = torch.zeros( max_g, dtype=torch.float32, device=GPU )
        self._reproductable_flag     = torch.zeros( max_g, dtype=torch.int8,    device=GPU )

        self.reallocate_memory( max_g )
    
    def training_setup(self, training_args: OptimizationParams):
        """Sets up learning rates and Optimizer/Scheduler for gaussians

        Args:
            training_args (OptimizationParams): _description_
        """
        self.percent_dense           = training_args.percent_dense
        self._gaussian_weights_accum = torch.zeros( self._max_g, dtype=torch.float32, device=GPU )
        self.xyz_gradient_accum      = torch.zeros( self._max_g, dtype=torch.float32, device=GPU )
        self.scale_gradient_accum    = torch.zeros( self._max_g, dtype=torch.float32, device=GPU )
        self.quat_gradient_accum     = torch.zeros( self._max_g, dtype=torch.float32, device=GPU )
        self.denom                   = torch.zeros( self._max_g, dtype=torch.int32,   device=GPU )
        self.max_radii2D             = torch.zeros( self._max_g, dtype=torch.float32, device=GPU )
        self.ids_weight              = torch.zeros( self._max_g, dtype=torch.float32, device=GPU )
        self._reproductable_flag     = torch.zeros( self._max_g, dtype=torch.int8,    device=GPU )

        l = [
            {'params': [self._positions],   'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "positions"},
            {'params': [self._scales],      'lr': training_args.scaling_lr,    "name": "scales"},
            # {'params': [self._normal],      'lr': training_args.normal_lr,   "name": "normal"},
            {'params': [self._quaternions], 'lr': training_args.rotation_lr,   "name": "quaternions"},
            {'params': [self._densities],   'lr': training_args.opacity_lr,    "name": "densities"},
            # optimized solution, uses `self._sh_lr_hook(grad)` to keep tensor intact while able to use
            # 2 learning rates
            # {'params': [self._shs],         'lr': training_args.sh_lr,         "name": "shs"},
            # 3DGS based solution, memory inefficient
            {'params': [self._shs_dc],      'lr': training_args.sh_lr,         "name": "shs_dc"},
            {'params': [self._shs_rest],    'lr': training_args.sh_lr / 20.0,  "name": "shs_rest"}
        ]

        if self.use_pbr:
            # if training_args.light_rest_lr < 0:
            #     training_args.light_rest_lr = training_args.light_lr / 20.0
            # if training_args.visibility_rest_lr < 0:
            #     training_args.visibility_rest_lr = training_args.visibility_lr / 20.0

            l.extend([
                {'params': [self._albedos],     'lr': training_args.albedo_lr,      "name": "albedos"},
                {'params': [self._roughness],   'lr': training_args.roughness_lr,   "name": "roughness"},
                {'params': [self._emissivity],  'lr': training_args.emissivity_lr,  "name": "emissivity"},
                # {'params': [self._incidents_dc],    'lr': training_args.light_lr, "name": "incidents_dc"},
                # {'params': [self._incidents_rest],  'lr': training_args.light_rest_lr, "name": "incidents_rest"},
                # {'params': [self._visibility_dc],   'lr': training_args.visibility_lr, "name": "visibility_dc"},
                # {'params': [self._visibility_rest], 'lr': training_args.visibility_rest_lr, "name": "visibility_rest"},
            ])
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.position_scheduler_args = get_expon_lr_func(
            lr_init        = training_args.position_lr_init  * self.spatial_lr_scale,
            lr_final       = training_args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult  = training_args.position_lr_delay_mult,
            max_steps      = training_args.position_lr_max_steps,
            lr_delay_steps = training_args.densify_from_iter
        )

        # If training starts everything is newly added, so remove this flag
        self._reproductable_flag[...] = 0
    
    def _optimizer_state_get_tensors(self, tensor_name: str) -> list[Tensor]:
        """Not only the Tensors and their gradients must be rebundled, BUT ALSO the optimizer states.  
        This function returns all tensors that have to be defragmented based on the name of the original tensor:  
        i.e. 
        ```
        self._positions -> tensor_name='positions'
        self._shs_dc    -> tensor_name='shs_dc'
        self._albedos   -> tensor_name='albedos'
        ```

        Returns:
            list[Tensor]: list of Optimizer Tensors that ave to be defragmented/rebundled
        """
        _opt_group_by_name = {
            group.get("name"): group for group in self.optimizer.param_groups
        }
        group = _opt_group_by_name.get( tensor_name )
        if group:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state:    # should not be None, BUT during development it might be
                return [
                    stored_state["exp_avg"],
                    stored_state["exp_avg_sq"],
                    # group["params"][0], # This is a reference to the tensor itself, not required 
                    # in rebundling since the original tensor is already defragmented, but it should not cause any harm
                ]
        return []

    @property
    def properties(self) -> Tensor:
        """returns tensor with all shape/position related variables"""
        raise NotImplementedError()
    
    @property
    def material_properties(self) -> Tensor:
        """returns tensor with all color/density related variables"""
        raise NotImplementedError()
    
    @property
    def positions(self) -> Tensor:
        """returns positions memory slice of bundled gaussian dataset"""
        return self._positions[:self._g_count]
    
    @property
    def scales(self) -> Tensor:
        """returns scales memory slice of bundled gaussian dataset"""
        # TODO store activated functions if not training
        return self._scale_f( self._scales[:self._g_count] )
    
    @property
    def i_scales(self) -> Tensor:
        """returns inverted scales memory slice of bundled gaussian dataset"""
        # TODO store activated functions if not training
        return self._scale_f( -self._scales[:self._g_count] )
    
    @property
    def quaternions(self) -> Tensor:
        """returns quaternions memory slice of bundled gaussian dataset"""
        if self.is_training:
            return Quaternion.normalize( self._quaternions[:self._g_count] )
        else:
            # During execution normalize ONCE at the beginning!
            return self._quaternions[:self._g_count]
    
    @torch.no_grad
    def normalize_quaternions(self):
        """Call this function only during execution mode (i.e. inference). Will make execution a bit faster.
        """
        self._quaternions[:self._g_count] = Quaternion.normalize( self._quaternions[:self._g_count] )
    
    @property
    def densities(self) -> Tensor:
        """returns densities sigma memory slice of bundled gaussian dataset"""
        # TODO store activated functions if not training
        return self._density_f( self._densities[:self._g_count] )
    
    @property
    def albedo(self) -> Tensor:
        """returns PBR albedo memory slice of bundled gaussian dataset"""
        return self._albedo_f( self._albedos[:self._g_count] )
    
    @property
    def roughness(self) -> Tensor:
        """returns PBR roughness memory slice of bundled gaussian dataset"""
        return self._roughness_f( self._roughness[:self._g_count] )

    @property
    def emissivity(self) -> Tensor:
        """returns PBR emissivity memory slice of bundled gaussian dataset"""
        return self._emissivity_f( self._emissivity[:self._g_count] )

    @property 
    def shs(self) -> Tensor:
        """returns Spherical Harmonics for all degrees"""
        # based on R3DG
        # NOTE instead of creating a new Tensor every time, it might be possible to adjust the Optimizer
        # that different learning rates may be applied onto the same tensor.
        # This would be a lot more efficient, since here, every time this value is accessed, (assuming 1Mil Gaussians)
        # 1e6 * (4**2) * 3 * 4 bytes = 183 MiB has to be copied and is duplicated
        return torch.cat( [self._shs_dc[:self._g_count], self._shs_rest[:self._g_count]], dim=1 )
        
        # Problem with this method is the moving averages in the Adam optimizer, this would require a custom Optimizer
        # return self._shs[:self._g_count]
    
    @static_vars(LR_COEFF=1/20)
    def _sh_lr_hook(self, sh: Tensor):
        """Hook that has to be registered for the `self._shs` Tensor. Adapts the gradient based on masks
        instead of by having 2 separate Tensors. This improves memory consistency and doesn't require copying A LOT of data each iteration.  
        Applies additional fraction `GaussianCloud._sh_lr_hook.LR_COEFF` onto the shs_rest part.
        
        Every time `self._shs` is newly created, 
        ```python
        self._shs.register_post_accumulate_grad_hook( self._sh_lr_hook )
        ```
        HAS TO BE CALLED!
        """
        if sh.grad is not None and self.active_sh_degree > 0:
            # _shs_dc would be sh[..., 0]
            # additional lr tweaking based on tests with complex colors
            # if self.active_sh_degree > 2:
            #       sh.grad[...] *= 1/2
            # sh.grad[...,  1:9, :] *= GaussianCloud._sh_lr_hook.LR_COEFF
            # sh.grad[...,  9: , :] *= GaussianCloud._sh_lr_hook.LR_COEFF * 0.25
            # R3DG Variant
            sh.grad[..., 1:, :] *= GaussianCloud._sh_lr_hook.LR_COEFF
            
    @property
    def normals(self) -> Tensor:
        """returns world coordinate normals based on shortest axis of covariance matrix.  
        Used by torch renderer"""
        # TODO? cache?
        # look for scales and retrieve shortest axis, THEN rotate
        with torch.no_grad():
            short_ax = torch.argsort( self.scales, dim=1 )[:,0].flatten()
            # we now know if x-0, y-1 or z-2 axis is shortest
            normals = torch.zeros_like( self.positions )
            # torch indexing/gathering lets us down once again so instead flat indexing will be used
            short_ax = self._id_arrange[ :short_ax.shape[0] ] * 3 + short_ax
            normals.flatten()[short_ax] = 1.0

        # rotate 
        return Quaternion.rotate( self.quaternions, normals )[:, 1:]
    
    def oneup_SH_degree(self):
        """increases SH degree by one if possible"""
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1
    
    @TimeTracker.track
    def get_covariances(self) -> Tensor:
        """returns covariances for all gaussians, shape (x, 3, 3)"""
        _rotations = Quaternion.quaternions_to_rotation( self.quaternions )
        scales = self.scales
        _scale = ( scales*scales ).reshape(-1, 1, 3)
        return torch.bmm( ( _rotations * _scale ),  _rotations.swapdims(1,2) )
    
    @TimeTracker.track
    def get_inverse_covariances(self, ids: Tensor = None) -> Tensor:
        """returns inverse covariances for all gaussians if `ids = None` else only for specified ids, return Tensor shape (x, 3, 3)"""
        # use cached values for all gaussians when possible
        if self._i_covs_cached is None:
            _quaternions = self.quaternions # self.quaternions[ids] if ids is not None else self.quaternions
            _scales       = self.scales # self.scales[ids] if ids is not None else self.scales
            
            _i_rotations = Quaternion.quaternions_to_rotation( Quaternion.inverse( _quaternions ) )
            # to prevent nans set _iscale to 0 if size is zero
            # this is done implicitly by using an epsilon for the divison part first and then
            # multiplying by 0
            # _i_scale = ( self.scales**-2).reshape(-1, 1, 3)
            _i_scale = ( (_scales )**-2 ).reshape(-1, 1, 3) # (_scales + 1e-12)
            self._i_covs_cached = torch.bmm( ( _i_rotations.swapdims(1,2) * _i_scale ),  _i_rotations )
        
        return self._i_covs_cached[ids] if ids is not None else self._i_covs_cached
    
    @torch.no_grad
    def reallocate_memory(self, amount_ojects: int):
        """Allocates memory for `amount_objects`. This must be greater equal than the amount of tracked objects

        Raises:
            ValueError: if `amount_objects` is too small
        """
        if amount_ojects < self._g_count:
            raise ValueError(f"Can't set new buffer size to {amount_ojects} as there are still {self._g_count} traced gaussians")
        elif amount_ojects <= 0:
            raise ValueError(f"Can't set new buffer size to {amount_ojects}")
        
        realloc_list: list[tuple[str, torch.dtype, tuple[int, ...]]] = [
            ( "_positions",                 torch.float32, (amount_ojects, 3) ), 
            ( "_scales",                     torch.float32, (amount_ojects, 3) ), 
            ( "_quaternions",               torch.float32, (amount_ojects, 4) ), 
            ( "_densities",                 torch.float32, (amount_ojects, 1) ), 
            # ( "_shs",                       torch.float32, (amount_ojects, (self.max_sh_degree + 1) ** 2, 3) ), 
            ( "_shs_dc",                    torch.float32, (amount_ojects, 1, 3) ), 
            ( "_shs_rest",                  torch.float32, (amount_ojects, self._sh_rest_degrees, 3) ), 
            ( "_gaussian_weights_accum",    torch.float32, (amount_ojects, )  ), 
            ( "max_weight",                 torch.float32, (amount_ojects, )  ), 
            ( "_reproductable_flag",        torch.int8,    (amount_ojects, )  ), 
            ( "ids_weight",                 torch.float32, (amount_ojects, )  ), 
            ( "max_radii2D",                torch.float32, (amount_ojects, )  ), 
        ]
        
        if self.use_pbr:
            realloc_list.extend([
                ( "_albedos",               torch.float32, (amount_ojects, 3) ),
                ( "_roughness",             torch.float32, (amount_ojects, 1) ),
                ( "_emissivity",            torch.float32, (amount_ojects, 1) ),
            ])

        if self.is_training:
            realloc_list.extend([
                ( "_positions_grad",        torch.float32, (amount_ojects, 3) ),
                ( "_scales_grad",           torch.float32, (amount_ojects, 3) ),
                ( "_quaternions_grad",      torch.float32, (amount_ojects, 4) ),
                # ( "_shs_grad",              torch.float32, (amount_ojects, (self.max_sh_degree + 1) ** 2, 3) ),
                ( "_shs_dc_grad",           torch.float32, (amount_ojects, 1, 3) ), 
                ( "_shs_rest_grad",         torch.float32, (amount_ojects, self._sh_rest_degrees, 3) ), 
                ( "_densities_grad",        torch.float32, (amount_ojects, 1) ),
            ])
            if self.use_pbr:
                realloc_list.extend([
                    ( "_albedos_grad",      torch.float32, (amount_ojects, 3) ),
                    ( "_roughness_grad",    torch.float32, (amount_ojects, 1) ),
                    ( "_emissivity_grad",   torch.float32, (amount_ojects, 1) ),
                ])

        # try:
        #     self._shs_hook.remove()
        # except:
        #     pass
        
        # allocate and copy values
        with torch.no_grad():
            for (_tensor_name, dtype, shape) in realloc_list:
                if self._g_count:
                    _tmp    = getattr( self, _tensor_name, None )
                setattr( self, _tensor_name, torch.zeros( shape, dtype=dtype, device=GPU ).contiguous() )
                if self._g_count and _tmp is not None and len(_tmp) >= self._g_count:
                    getattr( self, _tensor_name )[ :self._g_count ] = _tmp[ :self._g_count ]

        # reallocate optimizer tensors (if required)
        if self.is_training and self.optimizer:
            _opt_group_by_name = {
                group["name"]: group for group in self.optimizer.param_groups
            }
            opt_list = [
                ( "positions",   torch.float32, (amount_ojects, 3) ), 
                ( "scales",      torch.float32, (amount_ojects, 3) ), 
                ( "quaternions", torch.float32, (amount_ojects, 4) ), 
                ( "densities",   torch.float32, (amount_ojects, 1) ), 
                # ( "shs",         torch.float32, (amount_ojects, (self.max_sh_degree + 1) ** 2, 3) ), 
                ( "shs_dc",      torch.float32, (amount_ojects, 1, 3) ), 
                ( "shs_rest",    torch.float32, (amount_ojects, self._sh_rest_degrees, 3) ), 
            ]
            if self.use_pbr:
                # TODO 
                ...

            for (_tensor_name, dtype, shape) in opt_list:
                group = _opt_group_by_name.get( _tensor_name )
                if group:
                    stored_state = self.optimizer.state.get(group['params'][0], None)
                    if stored_state:    # should not be None, BUT during development it might be
                        if self._g_count:
                            _tmp    = stored_state["exp_avg"]
                        stored_state["exp_avg"] = torch.zeros( shape, dtype=dtype, device=GPU ).contiguous()
                        if self._g_count:
                            stored_state["exp_avg"][ :self._g_count ] = _tmp[ :self._g_count ]
                        
                        if self._g_count:
                            _tmp    = stored_state["exp_avg_sq"]
                        stored_state["exp_avg_sq"] = torch.zeros( shape, dtype=dtype, device=GPU ).contiguous()
                        if self._g_count:
                            stored_state["exp_avg_sq"][ :self._g_count ] = _tmp[ :self._g_count ]

        # enable gradients again
        self._positions.requires_grad_(True)
        self._scales.requires_grad_(True)
        self._quaternions.requires_grad_(True)
        self._densities.requires_grad_(True)
        # self._shs.requires_grad_(True)
        # self._shs_hook = self._shs.register_post_accumulate_grad_hook( self._sh_lr_hook )
        self._shs_dc.requires_grad_(True)
        self._shs_rest.requires_grad_(True)


        # set gradient tensor to be the preallocated ones
        if self.is_training:
            self._positions.grad    = self._positions_grad
            self._scales.grad        = self._scales_grad
            self._quaternions.grad  = self._quaternions_grad
            self._densities.grad    = self._densities_grad
            # self._shs.grad          = self._shs_grad
            self._shs_dc.grad       = self._shs_dc_grad
            self._shs_rest.grad     = self._shs_rest_grad

        if self.use_pbr:
            # TODO
            ...

        # vertices
        # if torch.cuda.is_available():
            # _FACES = 12 if USE_BOXES else 20 # icosahedron has 20 Faces
            # self._vertices: NDArray  = cp.empty( (amount_ojects, _FACES, 3, 3), dtype=cp.float32 )
            # self._vertices_set = False
            # self.TRIANGLES_PER_OBJECT = _FACES

        self._max_g         = amount_ojects
        self._id_translator = torch.arange( amount_ojects,   dtype=torch.int32, device=GPU )
        self._id_arrange    = torch.arange( amount_ojects+1, dtype=torch.int32, device=GPU )
        self._to_delete     = cp.zeros( amount_ojects, dtype=cp.int32 )  # requires around 4MiB using 1 million gaussians
        self._del_mask      = cp.zeros( amount_ojects, dtype=cp.int8 )
        self._to_delete_counter: int = 0
        self._remove_cached_values()
        torch.cuda.empty_cache()
        
    @torch.no_grad()
    def add_gaussian(self, position: MU.Float3, size: MU.Float3, quaternion: MU.Float4,
                     albdeo: MU.Float3, density: float, use_activation: bool = True):
        """adds gaussian to preallocated tensors, raises MemoryException if space not sufficient"""
        i = self._g_count
        if i < self._max_g:
            # self._gaussians[i,  :3] = position[...]
            # self._gaussians[i, 3:6] = size[...]
            # self._gaussians[i, 6: ] = quaternion[...]
            self._positions[i]      = position[...]
            self._scales[i]         = self._i_scale_f( size )[...] if use_activation else size[...]
            self._quaternions[i]    = quaternion[...]
            
            self._densities[i]      = self._i_density_f( float(density) )[...] if use_activation else float(density)
            # self._shs[i, 0]         = SHU.RGB2SH( albdeo )[...]
            # self._shs[i, 1:]        = 0.0
            self._shs_dc[i, 0]      = SHU.RGB2SH( albdeo )[...]
            self._shs_rest[i, ...]  = 0.0
            
            if self.use_pbr:
                self._albedos[i]    = self._i_albedo_f( albdeo )[...] if use_activation else albdeo[...]
            
            self._reproductable_flag[i]    = self._min_age
            self._g_count += 1
            self._vertices_set = False
            self._remove_cached_values()
        else:
            raise MemoryError(f"Allocated memory only for {self._max_g} gaussians.\nPlease call `reallocate_memory()`")
    
    @torch.no_grad()
    def add_gaussian_batch(self, positions: Tensor, scales: Optional[Tensor] = None, quaternions: Optional[Tensor] = None,
                     albedos: Optional[Tensor] = None, densities: Optional[Tensor] = None,
                     shs_dc: Optional[Tensor] = None, shs_rest: Optional[Tensor] = None, roughnesses: Optional[Tensor] = None, emissivities: Optional[Tensor] = None,
                     use_activation: bool = True, copy_gradients: Tensor = None):
        """adds gaussian batch to preallocated tensors, raises MemoryError if space not sufficient

        Args:
            positions (Tensor): shape (x,3)
            scales (Tensor): shape (x,3) or (3,), if None then `[0.1, 0.1, 0.1,]` will be used. Don't uses sized with a volume bigger than 9!
            quaternions (Tensor): must be normalized! shape (x,4) or (4,), if None then `[1, 0, 0, 0]` will be used
            albedos (Tensor): Base color (also for SH if `shs` is `None`) shape (x,3) or (3,), if None then `[0.5, 0.5, 0.5]` will be used
            densities (Tensor): shape (x,) or (1,), if `None` then `[0.1]` will be used
            shs_dc (Tensor): shape(x, 1, 3). If `None`, then albedo will be used as basis
            shs_rest (Tensor): shape(x, (self.max_sh_degree + 1) ** 2 - 1, 3). If `None`, filled with 0.0
            roughnesses (Tensor): shape(x, 1). If `None`, then `[0.5]` will be used
            emissivities (Tensor): shape(x, 1). If `None`, then `[1.0]` will be used
            use_activation (bool, optional): Set this to off if you want to copy values. Defaults to `True`
            copy_gradients (Tensor, optional): If None no gradients will be copied, otherwise must be bool mask to retrieve Moving Averages
            from Optimizer. Defaults to `None`
            
        Raises:
            MemoryError: if space is not sufficient, call `reallocate_memory()`
        """
        _batch_size = positions.shape[0]
        i = self._g_count
        
        if scales is None:
            scales       = MU.float3( 0.05,0.05,0.05, GPU )
        if quaternions is None:
            quaternions = MU.float4( 1,0,0,0, GPU )
        if albedos is None:
            albedos     = MU.float3( 0.5,0.5,0.5, GPU )
        if densities is None:
            densities   = MU.float1( 0.1, GPU )
        if self.use_pbr:
            if roughnesses is None:
                roughnesses  = MU.float1( 0.5, GPU )
            if emissivities is None:
                emissivities = MU.float1( 0.5, GPU )
        
        if ( i+_batch_size ) <= self._max_g:
            # self._gaussians[i:i+_batch_size,  :3] = positions.to(device=GPU)[...]
            # self._gaussians[i:i+_batch_size, 3:6] = scales.to(device=GPU)[...]
            # self._gaussians[i:i+_batch_size, 6: ] = quaternions.to(device=GPU)[...]
            # self._materials[i:i+_batch_size,  :3]   = self._i_albedo_f( albedos.to(device=GPU) )[...]
            # self._materials[i:i+_batch_size,  3]    = self._i_density_f( densities.to(device=GPU) )[...]
            
            self._positions[i:i+_batch_size]    = positions.detach().to(device=GPU)[...]
            self._scales[i:i+_batch_size]        = self._i_scale_f( scales.detach().to(device=GPU) )[...] if use_activation else scales.detach().to(device=GPU)[...]
            self._quaternions[i:i+_batch_size]  = quaternions.detach().to(device=GPU)[...]

            self._densities[i:i+_batch_size]    = self._i_density_f( densities.detach().to(device=GPU) ).reshape(-1, 1)[...] if use_activation else densities.detach().to(device=GPU)[...]

            # Spherical Harmonics
            if shs_dc is None:
                # self._shs[i:i+_batch_size, 0]   = SHU.RGB2SH( albedos.detach().to(device=GPU) )[...] if use_activation else albedos.detach().to(device=GPU)[...]
                # self._shs[i:i+_batch_size, 1:]  = 0.0
                self._shs_dc[i:i+_batch_size, 0]     = SHU.RGB2SH( albedos.detach().to(device=GPU) )[...] if use_activation else albedos.detach().to(device=GPU)[...]
                self._shs_rest[i:i+_batch_size, ...] = 0.0
            else:
                # copies SHs
                # self._shs[i:i+_batch_size]      = shs.detach().to(device=GPU)[...]
                self._shs_dc[i:i+_batch_size]   = shs_dc.detach().to(device=GPU)[...]
                if shs_rest is not None:
                    self._shs_rest[i:i+_batch_size] = shs_rest.detach().to(device=GPU)[...]
                else:
                    self._shs_rest[i:i+_batch_size, ...] = 0.0

            if self.use_pbr:
                self._albedos[i:i+_batch_size]      = self._i_albedo_f( albedos.detach().to(device=GPU) )[...] if use_activation else albedos.detach().to(device=GPU)[...]
                self._roughness[i:i+_batch_size]    = self._i_roughness_f( roughnesses.detach().to(device=GPU) )[...] if use_activation else roughnesses.detach().to(device=GPU)[...]
                self._emissivity[i:i+_batch_size]   = self._i_emissivity_f( emissivities.detach().to(device=GPU) )[...] if use_activation else emissivities.detach().to(device=GPU)[...]

            if copy_gradients is not None:
                if positions.grad is not None:
                    self._positions_grad[i:i+_batch_size]   = positions.grad[...]
                if scales.grad is not None:
                    self._scales_grad[i:i+_batch_size]      = scales.grad[...]
                if quaternions.grad is not None:
                    self._quaternions_grad[i:i+_batch_size] = quaternions.grad[...]

                if densities.grad is not None:
                    self._densities_grad[i:i+_batch_size]   = densities.grad[...]
                if shs_dc.grad is not None:
                    self._shs_dc_grad[i:i+_batch_size]      = shs_dc.grad[...]
                if shs_rest.grad is not None:
                    self._shs_rest_grad[i:i+_batch_size]    = shs_rest.grad[...]

                if self.use_pbr:
                    if self._albedos.grad is not None and albedos.grad is not None:
                        self._albedos_grad[i:i+_batch_size]    = albedos.grad[...]
                    if self._roughness.grad is not None and roughnesses.grad is not None:
                        self._roughness_grad[i:i+_batch_size]  = roughnesses.grad[...]
                    if self._emissivity.grad is not None and emissivities.grad is not None:
                        self._emissivity_grad[i:i+_batch_size] = emissivities.grad[...]

                # copy optimizer moving averages
                for opt_tensors in ["positions", "scales", "quaternions", "densities", "shs_dc",
                                    "shs_rest", "albedos", "roughness", "emissivity"]:
                    for o_t in self._optimizer_state_get_tensors(opt_tensors):
                        o_t[i:i+_batch_size] = o_t[:copy_gradients.shape[0]][copy_gradients]

            # It's another function's duty to remove this flag
            self._reproductable_flag[i:i+_batch_size] = self._min_age  # amount of iterations this flag will be present

            self._g_count += _batch_size
            self._vertices_set = False
            self._requires_rebuild = True
        else:
            raise MemoryError(f"Allocated memory only for {self._max_g} gaussians.\nPlease call `reallocate_memory()`")
    
    @torch.no_grad()
    def remove_gaussian(self, id: int) -> None:
        """marks a single entry/gaussian as to be removed. This in itself doesn't do anything just yet, since
        the memory has to be bundled again by calling
        ```python
        self.rebundle()
        ```
        Only after this action the gaussian will not be rendered anymore.

        Args:
            id (int): ID of the gaussian, counting from zero, must be smaller than the total amount of gaussians in usage
        """
        assert id < self._g_count, f"The specified Gaussian ID ({id}) does not exist!"
        self._to_delete[self._to_delete_counter] = id
        self._to_delete_counter += 1
        # apply mask
        self._del_mask[ id ] = 1 
    
    @torch.no_grad()
    def remove_gaussian_batch(self, ids: Tensor) -> None:
        """marks an array of gaussians as to be removed. This in itself doesn't do anything just yet, since
        the memory has to be bundled again by calling. Only valid ids are accepted, the rest is filtered
        ```python
        self.rebundle()
        ```
        Only after this action the gaussians will not be rendered anymore.

        Args:
            ids (Tensor): tensor with all ids to be removed (as int32). Shape must be flat!
        """
        # assert (ids < self._g_count).all(), f"Some of the specified Gaussian IDs do not exist!"
        ids = ids[ids < self._g_count]  # filter to valid ids (requires more memory)
        
        _batch_size = ids.shape[0]
        cp_ids = cp.from_dlpack(ids) # ids must be on device for this to work
        self._to_delete[ self._to_delete_counter : self._to_delete_counter+_batch_size ] = cp_ids[...]
        self._to_delete_counter += _batch_size
        # apply mask
        self._del_mask[ cp_ids ] = 1
    
    @torch.no_grad
    @TimeTracker.track
    def rebundle(self, additional_float_tensors: list[Tensor] = [], additional_float3_tensors: list[Tensor] = [], additional_byte_tensors: list[Tensor] = []):
        """
        Removes all gaussians that were marked as 'to be removed' and makes the tensors contiguous again (aka rebundling).
        It is assumed that this function is called after the gradient has been calculated and thus the gradients
        will be moving positions as well. This should not lead to a problem since the gaussians are the leaf tensors and
        no additional dependencies should exist (as in no other gradient will be damaged due to this operation).
        
        Args:
            additional_float_tensors (list[Tensor], optional): Additional (temporary) tensors that need to be defragmented as well, element size 4 bytes
            additional_float3_tensors (list[Tensor], optional): Additional (temporary) tensors that need to be defragmented as well, element size 12 bytes
            additional_byte_tensors(list[Tensor], optional): Additional (temporary) tensors that need to be defragmented as well, element size 1 bytes
            
        There are 2 approaches to this problem:
        1. Create new Tensor and copy valid data:
            - Pro:    
                - Easy to implement
                - Gradients will be copied as well
            - Con:    
                - Memory Consumption will double
                - Most likely slower as well since ALL data will have to be copied
        2. Defragment Tensor and reuse memory
            - Pro:    
                - Good Memory Consumption
                - Most likely faster
            - Con:    
                - More difficult to implement (Massively parallel memory defragmentation)
                - Gradients might not be copied implictily or at least lead to autograd errors -> Can be copied manually as well
        
        USING 2, idea loosely based on "GPU-native gas dynamic solver on octree-based AMR grids; I Menshov and P Pavlukhin 2020 J. Phys.: Conf. Ser. 1640 012017"
        
        THIS ALGORITHM STRONGLY ASSUMES THAT NO ID IS REMOVED TWICE BEFORE REBUNDLING, OTHERWISE UNFORSEEN DATA LOSSES
        MIGHT OCCUR!
        """
        if self._to_delete_counter <= 0:
            return  # nothing to do
        
        threads    = min(self._to_delete_counter, 1024)    # how many threads per block (1024, is hardware limit)
        grid_size  = ( (self._to_delete_counter-1) // threads ) + 1 # as many blocks as to run on entire to_delete block
        
        s = cp.cuda.Stream()
        with s:
            # sort indices for inner block sorting
            TimeTracker.start_tracking("rebundle_sorting")
            # TODO use a custom kernel for fast radix sort
            to_delete = cp.sort( self._to_delete[ : self._to_delete_counter ] )   # should be faster using non stable algorithms
            TimeTracker.stop_tracking("rebundle_sorting")
            
            
            # create cumulative mask
            TimeTracker.start_tracking("rebundle_cumsum")
            # FIXME this should not be that slow
            cum_mask = cp.empty(self._to_delete_counter+1, dtype=cp.uint32)
            # leave first element as comparative basis without causing MemoryErrors
            cp.cumsum( self._del_mask[ self._g_count-self._to_delete_counter : self._g_count ], dtype=cp.uint32, out=cum_mask[1:] )
            cum_mask[0] = 0
            TimeTracker.stop_tracking("rebundle_cumsum")
            s.synchronize()

            # Defrag bytes
            _byte_tensors = [ self._reproductable_flag ]
            _byte_tensors.extend( additional_byte_tensors )
            for _bytes in _byte_tensors:
                if _bytes is not None:
                    self._defragment_byte_kernel( (grid_size,), (threads, ), 
                        (
                            _bytes.data_ptr(), np.int32(self._g_count), to_delete.data.ptr, np.int32(self._to_delete_counter), 
                            0, cum_mask[1:].data.ptr
                        ) 
                    )    # grid, block and arguments, shared memory in bytes

            # Defrag float32 or int32 (as long as it's 4 byte)
            # self.xyz_gradient_accum, self.denom should not be necessary to defragment
            _float_tensors = [ self._densities, self._densities_grad, self.ids_weight, 
                               self.xyz_gradient_accum, self.denom, self.max_radii2D,
                               self.scale_gradient_accum, self.quat_gradient_accum,
                               self._gaussian_weights_accum ]
            _float_tensors.extend( additional_float_tensors )
            # Optimizer tensors
            _float_tensors.extend( self._optimizer_state_get_tensors("densities") )
            if self.use_pbr:
                _float_tensors.extend([
                    self._roughness, self._roughness_grad, self._emissivity, self._emissivity_grad
                ])
                _float_tensors.extend( self._optimizer_state_get_tensors("roughness") )
                _float_tensors.extend( self._optimizer_state_get_tensors("emissivity") )
            
            for _floats in _float_tensors:
                if _floats is not None:
                    self._defragment_float_kernel( (grid_size,), (threads, ), 
                        (
                            _floats.data_ptr(), np.int32(self._g_count), to_delete.data.ptr, np.int32(self._to_delete_counter), 
                            0, cum_mask[1:].data.ptr
                        ) 
                    )    # grid, block and arguments, shared memory in bytes
            
            # Defrag float 3s
            _float3_tensors = [ self._positions, self._positions_grad, self._scales, self._scales_grad, self._shs_dc, self._shs_dc_grad ]
            _float3_tensors.extend( additional_float3_tensors )
            # Optimizer tensors
            for _tensor_name in ["positions", "scales", "shs_dc"]:
                _float3_tensors.extend( self._optimizer_state_get_tensors(_tensor_name) )
            if self.use_pbr:
                _float3_tensors.extend([
                    self._albedos, self._albedos.grad, 
                ])
                _float3_tensors.extend( self._optimizer_state_get_tensors("albedos") )
            
            for _float3s in _float3_tensors:
                if _float3s is not None:
                    self._defragment_float3_kernel( (grid_size,), (threads, ), 
                        (
                            _float3s.data_ptr(), np.int32(self._g_count), to_delete.data.ptr, np.int32(self._to_delete_counter), 
                            0, cum_mask[1:].data.ptr
                        ) 
                    )    # grid, block and arguments, shared memory in bytes
            
            # Defrag float 4s
            _float4_tensors = [ self._quaternions, self._quaternions_grad ]
            _float4_tensors.extend( self._optimizer_state_get_tensors("quaternions") )
            
            for _float4s in _float4_tensors:
                if _float4s is not None:
                    self._defragment_float4_kernel( (grid_size,), (threads, ), 
                        (
                            _float4s.data_ptr(), np.int32(self._g_count), to_delete.data.ptr, np.int32(self._to_delete_counter), 
                            0, cum_mask[1:].data.ptr
                        ) 
                    )    # grid, block and arguments, shared memory in bytes

            # Defrag SHS (custom size, up to degree 3 is supported in CUDA, but can easily be extended)
            self._defragment_shs_kernel
            _float_shs_tensors = [ self._shs_rest, self._shs_rest_grad ]
            _float_shs_tensors.extend( self._optimizer_state_get_tensors("shs_rest") )
            
            for _float_shs in _float_shs_tensors:
                if _float_shs is not None:
                    self._defragment_shs_kernel( (grid_size,), (threads, ), 
                        (
                            _float_shs.data_ptr(), np.int32(self._g_count), to_delete.data.ptr, np.int32(self._to_delete_counter), 
                            0, cum_mask[1:].data.ptr
                        ) 
                    )    # grid, block and arguments, shared memory in bytes
                    
        # should not cause issues, but for correct times and debugging
        s.synchronize()

        self._g_count -= self._to_delete_counter      # assuming to_delete_counter is never bigger than _g_count
        self._vertices_set = False                    # Force Bounding Box/BVH update
        self._requires_rebuild = True                 # Force Bounding Box/BVH rebuild
        self._to_delete[:self._to_delete_counter] = 0 # reset deleters (not necessarily required due to self._to_delete_counter)
        self._del_mask[...] = 0                       # reset mask
        self._to_delete_counter = 0

        # Reset optimizer states for all freed elements since these won't be overwritten automatically
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state:
                stored_state["exp_avg"][self._g_count:]     = 0.0
                stored_state["exp_avg_sq"][self._g_count:]  = 0.0
                # manually set gradients to zero for deleted gaussians, otherwise exp_avg(_sq) might still be updated
                # based on the residual values in .grad and this could accumulate over time
                group["params"][0][self._g_count:]          = 0.0
        
    @TimeTracker.track
    def maximum_response_distance(self, origins: Tensor, directions: Tensor, ids: Tensor, unique_ids: Tensor = None) -> Tensor:
        """calculates maximum response distance for all gaussians listed in `ids`.
        Allows negative distances since backfaces are traced and maximum will be behind that
        
        Based on Nvidia 3DRT Paper

        Args:
            origins (Tensor): ray origins from camera, shape (height, width, 3)
            directions (Tensor): ray directions from camera, shape (height, width, 3)
            ids (Tensor): which gaussians have been intersected, shape (height, width, depth)
            unique_ids (Tensor): which gaussians have been intersected, each gaussian only once and sorted, shape (x,)
                if value not given then calculated on the fly
        Returns:
            Tensor: distance along ray for maximum density per depth layer, shape (width*height, depth)
        """
        _depth          = ids.shape[-1]
        # assume all values can be stored on GPU at once
        
        # TimeTracker.start_tracking("mrd_data")
        # _flat_ids       = ids.flatten() 
        # _positions      = self.positions[ _flat_ids ].reshape(*origins.shape[:2], -1, 3)    # height, width, depth, 3
        # _scales         = self.scales[ _flat_ids ].reshape(-1, 3, 1) # width*height*depth, 3, 1
        # TimeTracker.stop_tracking("mrd_data")
        
        # TimeTracker.start_tracking("mrd_rotation")
        # _rotations_T    = Quaternion.quaternions_to_rotation( self.quaternions[ _flat_ids ] ).swapdims(1, 2)
        # _inv_comp       = ( (1.0/_scales) * _rotations_T ).contiguous()
        # TimeTracker.stop_tracking("mrd_rotation")
        
        # TimeTracker.start_tracking("mrd_bmms")
        # o_g             = torch.bmm( _inv_comp, (origins.unsqueeze(2) - _positions).reshape(-1, 3, 1) )
        # d_g             = torch.bmm( _inv_comp, torch.stack( [directions]*_depth, dim=2 ).reshape(-1, 3, 1) )
        
        # max_dens_distance = torch.bmm( -o_g.swapdims(1, 2), d_g ) / (torch.bmm( d_g.swapdims(1, 2), d_g ) + 1e-6)
        # TimeTracker.stop_tracking("mrd_bmms")
        
        # same but optimized (it is faster overall even though the total tracked time seems to be higher)
        TimeTracker.start_tracking("mrd_data_acq")
        
        if unique_ids is None:
            unique_ids  = torch.unique(ids)
        
        self._id_translator[unique_ids] = self._id_arrange[ :unique_ids.shape[0] ]
        _flat_ids       = ids.flatten() 
        _positions      = self.positions[ _flat_ids ].reshape(-1, _depth, 3)    # height*width, depth, 3
        _i_scales         = self.i_scales.reshape(-1, 3, 1)    # len(unique_ids), 3, 1
        TimeTracker.stop_tracking("mrd_data_acq")
        
        TimeTracker.start_tracking("mrd_rotation")
        # cache rotations (_inv_comp) when possible
        # calculate with fewer values (way faster) or calculate all at once and then reuse (assuming all gaussians will be hit at one point)
        if self._i_comp_cached is None:
            _rotations_T    = Quaternion.quaternions_to_rotation( self.quaternions ).swapdims(1, 2)
            _inv_comp       = ( _i_scales * _rotations_T ).contiguous()
            # upscale result
            self._i_comp_cached = _inv_comp
            
        _inv_comp       = self._i_comp_cached[ _flat_ids ]
        TimeTracker.stop_tracking("mrd_rotation")
        
        TimeTracker.start_tracking("mrd_bmms")
        # origins will change most of the time
        o_g             = torch.bmm( _inv_comp, (origins.reshape(-1,1,3) - _positions).reshape(-1, 3, 1) )
        # cache d_g when possible (since it's not changing as often)
        # NOTE this assumes that the directions tensor stays the same until self.update_cloud() is called! Once this assumption changes this will be faulty
        if self._d_g_cached is None:
            self._d_g_cached = torch.bmm( _inv_comp, torch.stack( [directions]*_depth, dim=-2 ).reshape(-1, 3, 1) )
        d_g = self._d_g_cached
        
        if self._d_g_squared_cached is None:
            self._d_g_squared_cached = (torch.bmm( d_g.swapdims(1, 2), d_g ) ) # + 1e-6

        # cache (torch.bmm( d_g.swapdims(1, 2), d_g ) + 1e-6) when possible (since it's not changing as often)
        # print("o_g", o_g.shape)
        # print("d_g", d_g.shape)
        max_dens_distance = torch.bmm( -o_g.swapdims(1, 2), d_g ) / self._d_g_squared_cached
        TimeTracker.stop_tracking("mrd_bmms")
        
        return max_dens_distance.reshape(-1, _depth)
    
    @TimeTracker.track
    def particle_response_density(self, intersections: Tensor, ids: Tensor, unique_ids: Tensor = None) -> Tensor:
        """calculates response density alpha for all gaussians listed in `ids`.  
        
        Based on Nvidia 3DRT Paper

        Args:
            intersections (Tensor): the 3d point at which density is to be retrieved, shape (height, width, depth, 3)
            ids (Tensor): which gaussians have been intersected, shape (height, width, depth)
            unique_ids (Tensor): which gaussians have been intersected, each gaussian only once and sorted, shape (x,)
                if value not given then calculated on the fly

        Returns:
            Tensor: density per depth layer, shape (height, width, depth)
        """
        if unique_ids is None:
            unique_ids  = torch.unique(ids)
            
        self._id_translator[unique_ids] = self._id_arrange[ :unique_ids.shape[0] ]
        
        _flat_ids       = ids.flatten()
        _positions      = self.positions[ _flat_ids ].reshape( *intersections.shape )
        _densities      = self.densities[ _flat_ids ].reshape( *intersections.shape[:-1] )
        # _inv_covs       = self.get_inverse_covariances( _flat_ids )
        _inv_covs       = self.get_inverse_covariances( unique_ids ) [ self._id_translator[_flat_ids] ]
        # _inv_covs       = self.get_inverse_covariances( None ) [ _flat_ids ]
        
        return torch.clamp_max(_densities * torch.exp( 
            torch.bmm(
                -(intersections-_positions).reshape(-1, 1, 3),
                torch.bmm( _inv_covs, (intersections-_positions).reshape(-1, 3, 1) )
            ).reshape( *intersections.shape[:-1] ) * 0.5 # otherwise steeper profile and more unnecessary rendering
        ), 0.99)
    
    @TimeTracker.track
    def particle_response_albedo_pbr(self, ids: Tensor) -> Tensor:
        """retrieves albedo for each ids - ray

        Args:
            ids (Tensor): which gaussians have been intersected, shape (height, width, depth)

        Returns:
            Tensor: albedo for each ray and intersection, shape (height, width, depth)
        """
        _flat_ids   = ids.flatten()
        _albedos    = self.albedo[ _flat_ids ].reshape( *ids.shape, 3 )
        return _albedos
    
    @TimeTracker.track
    def particle_response_albedo(self, ids: Tensor, directions: Tensor) -> Tensor:
        """retrieves albedo for each ids - ray, evaluating Spherical Harmonics

        Args:
            ids (Tensor): which gaussians have been intersected, shape (height * width, depth)
            directions (Tensor): Ray directions, to evaluate Spherical Harmonic, shape (height * width, 3)

        Returns:
            Tensor: albedo for each ray and intersection, shape (height, width, depth)
        """
        depth = ids.shape[-1]
        _flat_ids   = ids.flatten()
        # _albedos    = self.albedo[ _flat_ids ].reshape( *ids.shape, 3 )
        return ( 0.5 + # since RGB2SH uses a 0.5 offset for zero centering 
            SHU.eval_sh( self.active_sh_degree, self.shs[ _flat_ids ], torch.stack([directions]*depth, dim=1).reshape(-1,3) )
        ).reshape( *ids.shape, 3 ).clamp_min(0) 
        
    def _create_base_icosahedron(self):
        """fills `self._icosa_base` so that copying is then faster"""
        self._icosa_base[ 0, 0, :] = torch.tensor( [ 0.894425,  0.447215,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[ 0, 1, :] = torch.tensor( [ 0.276385,  0.447215, -0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[ 0, 2, :] = torch.tensor( [ 0.000000,  1.000000,  0.000000], dtype=torch.float32, device=GPU )
        
        self._icosa_base[ 1, 0, :] = torch.tensor( [ 0.276385,  0.447215, -0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[ 1, 1, :] = torch.tensor( [-0.723600,  0.447215, -0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[ 1, 2, :] = torch.tensor( [ 0.000000,  1.000000,  0.000000], dtype=torch.float32, device=GPU )

        self._icosa_base[ 2, 0, :] = torch.tensor( [-0.723600,  0.447215, -0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[ 2, 1, :] = torch.tensor( [-0.723600,  0.447215,  0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[ 2, 2, :] = torch.tensor( [ 0.000000,  1.000000,  0.000000], dtype=torch.float32, device=GPU )
             
        self._icosa_base[ 3, 0, :] = torch.tensor( [-0.723600,  0.447215,  0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[ 3, 1, :] = torch.tensor( [ 0.276385,  0.447215,  0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[ 3, 2, :] = torch.tensor( [ 0.000000,  1.000000,  0.000000], dtype=torch.float32, device=GPU )

        self._icosa_base[ 4, 0, :] = torch.tensor( [ 0.276385,  0.447215,  0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[ 4, 1, :] = torch.tensor( [ 0.894425,  0.447215,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[ 4, 2, :] = torch.tensor( [ 0.000000,  1.000000,  0.000000], dtype=torch.float32, device=GPU )

        self._icosa_base[ 5, 0, :] = torch.tensor( [ 0.723600, -0.447215, -0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[ 5, 1, :] = torch.tensor( [ 0.276385,  0.447215, -0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[ 5, 2, :] = torch.tensor( [ 0.894425,  0.447215,  0.000000], dtype=torch.float32, device=GPU )

        self._icosa_base[ 6, 0, :] = torch.tensor( [-0.276385, -0.447215, -0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[ 6, 1, :] = torch.tensor( [-0.723600,  0.447215, -0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[ 6, 2, :] = torch.tensor( [ 0.276385,  0.447215, -0.850640], dtype=torch.float32, device=GPU )

        self._icosa_base[ 7, 0, :] = torch.tensor( [-0.894425, -0.447215,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[ 7, 1, :] = torch.tensor( [-0.723600,  0.447215,  0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[ 7, 2, :] = torch.tensor( [-0.723600,  0.447215, -0.525720], dtype=torch.float32, device=GPU )

        self._icosa_base[ 8, 0, :] = torch.tensor( [-0.276385, -0.447215,  0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[ 8, 1, :] = torch.tensor( [ 0.276385,  0.447215,  0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[ 8, 2, :] = torch.tensor( [-0.723600,  0.447215,  0.525720], dtype=torch.float32, device=GPU )

        self._icosa_base[ 9, 0, :] = torch.tensor( [ 0.723600, -0.447215,  0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[ 9, 1, :] = torch.tensor( [ 0.894425,  0.447215,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[ 9, 2, :] = torch.tensor( [ 0.276385,  0.447215,  0.850640], dtype=torch.float32, device=GPU )

        self._icosa_base[10, 0, :] = torch.tensor( [ 0.723600, -0.447215, -0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[10, 1, :] = torch.tensor( [-0.276385, -0.447215, -0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[10, 2, :] = torch.tensor( [ 0.276385,  0.447215, -0.850640], dtype=torch.float32, device=GPU )

        self._icosa_base[11, 0, :] = torch.tensor( [-0.276385, -0.447215, -0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[11, 1, :] = torch.tensor( [-0.894425, -0.447215,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[11, 2, :] = torch.tensor( [-0.723600,  0.447215, -0.525720], dtype=torch.float32, device=GPU )

        self._icosa_base[12, 0, :] = torch.tensor( [-0.894425, -0.447215,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[12, 1, :] = torch.tensor( [-0.276385, -0.447215,  0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[12, 2, :] = torch.tensor( [-0.723600,  0.447215,  0.525720], dtype=torch.float32, device=GPU )

        self._icosa_base[13, 0, :] = torch.tensor( [-0.276385, -0.447215,  0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[13, 1, :] = torch.tensor( [ 0.723600, -0.447215,  0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[13, 2, :] = torch.tensor( [ 0.276385,  0.447215,  0.850640], dtype=torch.float32, device=GPU )

        self._icosa_base[14, 0, :] = torch.tensor( [ 0.723600, -0.447215,  0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[14, 1, :] = torch.tensor( [ 0.723600, -0.447215, -0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[14, 2, :] = torch.tensor( [ 0.894425,  0.447215,  0.000000], dtype=torch.float32, device=GPU )

        self._icosa_base[15, 0, :] = torch.tensor( [ 0.000000, -1.000000,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[15, 1, :] = torch.tensor( [-0.276385, -0.447215, -0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[15, 2, :] = torch.tensor( [ 0.723600, -0.447215, -0.525720], dtype=torch.float32, device=GPU )

        self._icosa_base[16, 0, :] = torch.tensor( [ 0.000000, -1.000000,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[16, 1, :] = torch.tensor( [-0.894425, -0.447215,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[16, 2, :] = torch.tensor( [-0.276385, -0.447215, -0.850640], dtype=torch.float32, device=GPU )

        self._icosa_base[17, 0, :] = torch.tensor( [ 0.000000, -1.000000,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[17, 1, :] = torch.tensor( [-0.276385, -0.447215,  0.850640], dtype=torch.float32, device=GPU )
        self._icosa_base[17, 2, :] = torch.tensor( [-0.894425, -0.447215,  0.000000], dtype=torch.float32, device=GPU )

        self._icosa_base[18, 0, :] = torch.tensor( [ 0.723600, -0.447215,  0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[18, 1, :] = torch.tensor( [ 0.000000, -1.000000,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[18, 2, :] = torch.tensor( [ 0.723600, -0.447215, -0.525720], dtype=torch.float32, device=GPU )

        self._icosa_base[19, 0, :] = torch.tensor( [ 0.000000, -1.000000,  0.000000], dtype=torch.float32, device=GPU )
        self._icosa_base[19, 1, :] = torch.tensor( [ 0.723600, -0.447215,  0.525720], dtype=torch.float32, device=GPU )
        self._icosa_base[19, 2, :] = torch.tensor( [-0.276385, -0.447215,  0.850640], dtype=torch.float32, device=GPU )

        # self._icosa_base[ 0, 0, :] = MU.float3(0, 0, -1)
        # self._icosa_base[ 0, 1, :] = MU.float3(-0.7236, 0.52572, -0.447215)
        # self._icosa_base[ 0, 2, :] = MU.float3(0.276385, 0.85064, -0.447215)
        # self._icosa_base[ 1, 0, :] = MU.float3(-0.7236, 0.52572, -0.447215)
        # self._icosa_base[ 1, 1, :] = MU.float3(0, 0, -1)
        # self._icosa_base[ 1, 2, :] = MU.float3(-0.7236, -0.52572, -0.447215)
        # self._icosa_base[ 2, 0, :] = MU.float3(0, 0, -1)
        # self._icosa_base[ 2, 1, :] = MU.float3(0.276385, 0.85064, -0.447215)
        # self._icosa_base[ 2, 2, :] = MU.float3(0.894425, 0, -0.447215)
        # self._icosa_base[ 3, 0, :] = MU.float3(0, 0, -1)
        # self._icosa_base[ 3, 1, :] = MU.float3(0.894425, 0, -0.447215)
        # self._icosa_base[ 3, 2, :] = MU.float3(0.276385, -0.85064, -0.447215)
        # self._icosa_base[ 4, 0, :] = MU.float3(0, 0, -1)
        # self._icosa_base[ 4, 1, :] = MU.float3(0.276385, -0.85064, -0.447215)
        # self._icosa_base[ 4, 2, :] = MU.float3(-0.7236, -0.52572, -0.447215)
        # self._icosa_base[ 5, 0, :] = MU.float3(-0.7236, 0.52572, -0.447215)
        # self._icosa_base[ 5, 1, :] = MU.float3(-0.7236, -0.52572, -0.447215)
        # self._icosa_base[ 5, 2, :] = MU.float3(-0.894425, 0, 0.447215)
        # self._icosa_base[ 6, 0, :] = MU.float3(0.276385, 0.85064, -0.447215)
        # self._icosa_base[ 6, 1, :] = MU.float3(-0.7236, 0.52572, -0.447215)
        # self._icosa_base[ 6, 2, :] = MU.float3(-0.276385, 0.85064, 0.447215)
        # self._icosa_base[ 7, 0, :] = MU.float3(0.894425, 0, -0.447215)
        # self._icosa_base[ 7, 1, :] = MU.float3(0.276385, 0.85064, -0.447215)
        # self._icosa_base[ 7, 2, :] = MU.float3(0.7236, 0.52572, 0.447215)
        # self._icosa_base[ 8, 0, :] = MU.float3(0.276385, -0.85064, -0.447215)
        # self._icosa_base[ 8, 1, :] = MU.float3(0.894425, 0, -0.447215)
        # self._icosa_base[ 8, 2, :] = MU.float3(0.7236, -0.52572, 0.447215)
        # self._icosa_base[ 9, 0, :] = MU.float3(-0.7236, -0.52572, -0.447215)
        # self._icosa_base[ 9, 1, :] = MU.float3(0.276385, -0.85064, -0.447215)
        # self._icosa_base[ 9, 2, :] = MU.float3(-0.276385, -0.85064, 0.447215)
        # self._icosa_base[10, 0, :] = MU.float3(-0.7236, 0.52572, -0.447215)
        # self._icosa_base[10, 1, :] = MU.float3(-0.894425, 0, 0.447215)
        # self._icosa_base[10, 2, :] = MU.float3(-0.276385, 0.85064, 0.447215)
        # self._icosa_base[11, 0, :] = MU.float3(0.276385, 0.85064, -0.447215)
        # self._icosa_base[11, 1, :] = MU.float3(-0.276385, 0.85064, 0.447215)
        # self._icosa_base[11, 2, :] = MU.float3(0.7236, 0.52572, 0.447215)
        # self._icosa_base[12, 0, :] = MU.float3(0.894425, 0, -0.447215)
        # self._icosa_base[12, 1, :] = MU.float3(0.7236, 0.52572, 0.447215)
        # self._icosa_base[12, 2, :] = MU.float3(0.7236, -0.52572, 0.447215)
        # self._icosa_base[13, 0, :] = MU.float3(0.276385, -0.85064, -0.447215)
        # self._icosa_base[13, 1, :] = MU.float3(0.7236, -0.52572, 0.447215)
        # self._icosa_base[13, 2, :] = MU.float3(-0.276385, -0.85064, 0.447215)
        # self._icosa_base[14, 0, :] = MU.float3(-0.7236, -0.52572, -0.447215)
        # self._icosa_base[14, 1, :] = MU.float3(-0.276385, -0.85064, 0.447215)
        # self._icosa_base[14, 2, :] = MU.float3(-0.894425, 0, 0.447215)
        # self._icosa_base[15, 0, :] = MU.float3(-0.276385, 0.85064, 0.447215)
        # self._icosa_base[15, 1, :] = MU.float3(-0.894425, 0, 0.447215)
        # self._icosa_base[15, 2, :] = MU.float3(0, 0, 1)
        # self._icosa_base[16, 0, :] = MU.float3(0.7236, 0.52572, 0.447215)
        # self._icosa_base[16, 1, :] = MU.float3(-0.276385, 0.85064, 0.447215)
        # self._icosa_base[16, 2, :] = MU.float3(0, 0, 1)
        # self._icosa_base[17, 0, :] = MU.float3(0.7236, -0.52572, 0.447215)
        # self._icosa_base[17, 1, :] = MU.float3(0.7236, 0.52572, 0.447215)
        # self._icosa_base[17, 2, :] = MU.float3(0, 0, 1)
        # self._icosa_base[18, 0, :] = MU.float3(-0.276385, -0.85064, 0.447215)
        # self._icosa_base[18, 1, :] = MU.float3(0.7236, -0.52572, 0.447215)
        # self._icosa_base[18, 2, :] = MU.float3(0, 0, 1)
        # self._icosa_base[19, 0, :] = MU.float3(-0.894425, 0, 0.447215)
        # self._icosa_base[19, 1, :] = MU.float3(-0.276385, -0.85064, 0.447215)
        # self._icosa_base[19, 2, :] = MU.float3(0, 0, 1)

    def free_bbs(self):
        """frees data required for 'bounding box' calculation"""
        try:
            del self._vertices
        except:
            pass

    @static_vars( SQRT_2=np.sqrt(2), LOG_I_A_MIN=np.float32(np.log( 1/0.01 )) )
    @TimeTracker.track
    def get_bbs(self) -> Tensor:
        """return bounding boxes as triangles, since icosahedrons will be way more performant,
        but for now can also be a simple bounding box (as triangles).
        This will also set `self.requires_rebuild` to `False`, so use that information before calling this function!

        Returns:
            NDArray: Cupy Tensor with bounding boxes, shape = (-gaussians-, -triangle-, -vertices-3, -vertex-3).  
                -faces- is amount half the amount of <triangles> and either 6 for a bounding box or 20 for an icosahedron
        """
        # Please note that the triangles have to be created clockwise for it to be front facing and counter clockwise
        # for backface! THIS IS IMPORTANT SO THAT ONLY BACKFACES ARE SAMPLED IN OPTIX (We don't want two intersections per gaussian) 
        if not self._vertices_set:
            s = cp.cuda.Stream()
            # if self._requires_rebuild:
            self.free_bbs()
            self._vertices: Tensor = torch.zeros( (self._g_count, self.TRIANGLES_PER_OBJECT, 3, 3), dtype=torch.float32, device=GPU ).contiguous()

            if USE_BOXES:
                # calculate bounding boxes for all gaussians (not necessarily axis aligned) 
                # at the 3 sigma border
                # 1. assume axis aligned variance and set vertices
                # z-axis faces (left hand system, x is right, y is up)
                # FIXME front face intersection!
                self._vertices[:, 0, 0, :] = torch.tensor( [-1, -1, -1], dtype=torch.float32, device=GPU )
                self._vertices[:, 0, 1, :] = torch.tensor( [-1,  1, -1], dtype=torch.float32, device=GPU )
                self._vertices[:, 0, 2, :] = torch.tensor( [ 1,  1, -1], dtype=torch.float32, device=GPU )

                self._vertices[:, 1, 0, :] = torch.tensor( [-1, -1, -1], dtype=torch.float32, device=GPU )
                self._vertices[:, 1, 1, :] = torch.tensor( [ 1,  1, -1], dtype=torch.float32, device=GPU )
                self._vertices[:, 1, 2, :] = torch.tensor( [ 1, -1, -1], dtype=torch.float32, device=GPU )
                
                # other side, flip orientation (for normal)
                self._vertices[:, 2, [2, 1, 0], :]  = self._vertices[:, 0] * torch.tensor( [1, 1, -1], dtype=torch.float32, device=GPU )
                self._vertices[:, 3, [2, 1, 0], :]  = self._vertices[:, 1] * torch.tensor( [1, 1, -1], dtype=torch.float32, device=GPU )

                # x-axis faces (left hand system, z is right, y is up)
                self._vertices[:, 4, 0, :] = torch.tensor( [-1, -1,  1], dtype=torch.float32, device=GPU )
                self._vertices[:, 4, 1, :] = torch.tensor( [-1,  1,  1], dtype=torch.float32, device=GPU )
                self._vertices[:, 4, 2, :] = torch.tensor( [-1,  1, -1], dtype=torch.float32, device=GPU )
                
                self._vertices[:, 5, 0, :] = torch.tensor( [ 1, -1,  1], dtype=torch.float32, device=GPU )
                self._vertices[:, 5, 1, :] = torch.tensor( [ 1, -1, -1], dtype=torch.float32, device=GPU )
                self._vertices[:, 5, 2, :] = torch.tensor( [ 1,  1, -1], dtype=torch.float32, device=GPU )
                
                # other side, flip orientation (for normal)
                self._vertices[:, 6, [2, 1, 0], :]  = self._vertices[:, 4] * torch.tensor( [-1, 1, 1], dtype=torch.float32, device=GPU )
                self._vertices[:, 7, [2, 1, 0], :]  = self._vertices[:, 5] * torch.tensor( [-1, 1, 1], dtype=torch.float32, device=GPU )

                # y-axis faces (left hand system, x is right, z is up)
                self._vertices[:, 8, 0, :] = torch.tensor( [-1, -1,  1], dtype=torch.float32, device=GPU )
                self._vertices[:, 8, 1, :] = torch.tensor( [-1, -1, -1], dtype=torch.float32, device=GPU )
                self._vertices[:, 8, 2, :] = torch.tensor( [ 1, -1, -1], dtype=torch.float32, device=GPU )
                
                self._vertices[:, 9, 0, :] = torch.tensor( [-1,  1,  1], dtype=torch.float32, device=GPU )
                self._vertices[:, 9, 1, :] = torch.tensor( [ 1,  1,  1], dtype=torch.float32, device=GPU )
                self._vertices[:, 9, 2, :] = torch.tensor( [ 1,  1, -1], dtype=torch.float32, device=GPU )
                
                # other side, flip orientation (for normal)
                self._vertices[:, 10, [2, 1, 0], :] = self._vertices[:, 8] * torch.tensor( [1, -1, 1], dtype=torch.float32, device=GPU )
                self._vertices[:, 11, [2, 1, 0], :] = self._vertices[:, 9] * torch.tensor( [1, -1, 1], dtype=torch.float32, device=GPU )
                
                # 2. apply scales for 3 sigma border FIXME this is not correct yet
                self._vertices[...] *= self.scales[:, None, None, :].detach() * 3
                # self._vertices[...] *= self.scales[:, None, None, :].detach() * torch.sqrt( 2 * torch.log( self.densities[:, None, None, :].detach() ) + GaussianCloud.get_bbs.LOG_I_A_MIN )

                # 3. rotate box according to quaternion
                q = Quaternion.rotate( self.quaternions[:, None, None, :].detach(), self._vertices )
                self._vertices[...] = q[..., 1:4]   # only imaginary parts are 3d point
                
                # 4. account for position
                self._vertices += self.positions[:, None, None, :].detach()
            else:
                # use optimized CUDA Kernel
                # start as many blocks as possible, data latencies will make this the fastest option
                # even if 12 threads in a warp are not working (results achieved experimentally)
                # using a thread size of 1024 takes up to <...> times longer
                threads    = min(self._g_count, 1)    # how many threads per block (1024, is hardware limit)
                grid_size  = ( (self._g_count - 1) // threads ) + 1 # as many blocks as to run on all (active) gaussians

                with s:
                    # use data locality by warp accessing a single vertex
                    quaternions = self.quaternions
                    self._icosahedron_mesh_kernel(
                        (grid_size, ), (20, threads), # start a thread for each face
                        ( 
                            self._vertices.data_ptr(),
                            self._icosa_base.data_ptr(),
                            self._positions.data_ptr(), 
                            self._scales.data_ptr(), 
                            self._densities.data_ptr(), 
                            # self.densities.data_ptr(), 
                            quaternions.data_ptr(),
                            self._g_count,
                            GaussianCloud.get_bbs.LOG_I_A_MIN
                        )
                    ) # grid, block and arguments, shared memory in bytes

                # # calculate (clamped) icosahedrons for all gaussians
                # # base vertices
                # TimeTracker.start_tracking("copy vertices")
                # self._vertices[:self._g_count] = self._icosa_base[...]
                # TimeTracker.stop_tracking("copy vertices")

                # # transform vertices based on min alpha, position and rotation
                # # _a_min = 0.01
                # # _i_a_min = 100  # 1 / _a_min
                # # log(i_a_min) = 4.6051702
                # # alpha and sigma
                # TimeTracker.start_tracking("clamp vertices")
                # # self._vertices[...] *= cp.sqrt( 2 * cp.log( cp.asarray( self.densities[:, None, None, :].detach() ) * _i_a_min ) )
                # # self._vertices[...] *= GaussianCloud.get_bbs.SQRT_2 * cp.sqrt( cp.log( cp.asarray( self.densities[:, None, None, :].detach() ) ) + GaussianCloud.get_bbs.LOG_I_A_MIN )   # should be a few cycles faster in theory, even faster when skipping activation function
                # self._vertices[:self._g_count] *= GaussianCloud.get_bbs.SQRT_2 * cp.sqrt( -cp.log( 1.0 + cp.exp( -cp.asarray( self._densities[:self._g_count, None, None, :].detach() ) ) ) + GaussianCloud.get_bbs.LOG_I_A_MIN )   # faster
                # self._vertices[:self._g_count] *= cp.asarray( self.scales[:self._g_count, None, None, :].detach() )
                # TimeTracker.stop_tracking("clamp vertices")
                
                # # rotation
                # TimeTracker.start_tracking("rotate vertices")
                # q = cp.asarray( Quaternion.rotate( self.quaternions[:, None, None, :].detach(), self._vertices[:self._g_count] ) )
                # self._vertices[:self._g_count] = q[..., 1:4]   # only imaginary parts are 3d point
                # TimeTracker.stop_tracking("rotate vertices")
                
                # # account for position
                # TimeTracker.start_tracking("translate vertices")
                # self._vertices[:self._g_count] += cp.asarray( self.positions[:, None, None, :].detach() )
                # TimeTracker.stop_tracking("translate vertices")
                
            self._vertices_set = True
            self._requires_rebuild = False
            s.synchronize()

        return self._vertices[:self._g_count]
    
    @torch.no_grad
    @TimeTracker.track
    def densify_and_split(self, grads: Tensor, grad_threshold: float, scene_extent: float, 
                          N: int = 2, max_screen_size: float = None, carry_moving_average: bool = False) -> Tensor:
        """Splits available gaussians, if big enough.

        Args:
            grads (Tensor): accumulated position gradient of gaussians
            grad_threshold (float): if `grads` is bigger than this threshold, gaussian is eligible for splitting.
            scene_extent (float): Used for determining gaussians relative size and if it can be split. Should probably be the same as self.camera_extent.
            N (int, optional): into how many subgaussians is split. Defaults to 2.
            max_screen_size (float, optional): How big a viewspace radius (percentage of screen) can be top before it's split
            carry_moving_average (bool, optional): Experimental option that allows to keep (a part) of the gradient's moving average after splitting. Defaults to `False`.
        """
        n_init_points = grads.shape[0]
        # Extract points that satisfy the gradient condition
        # padded_grad                  = torch.zeros( (n_init_points), device=GPU )
        # padded_grad[...]             = grads[:n_init_points].squeeze()
        # padded_grad_normal           = torch.zeros( (n_init_points), device=GPU )
        # padded_grad_normal[:grads_normal.shape[0]] = grads_normal.squeeze()
        
        selected_pts_mask   = torch.where( grads >= grad_threshold, True, False )
        # selected_pts_mask_normal     = torch.where( padded_grad_normal >= grad_normal_threshold, True, False)
        # print("densify_and_split_normal:", selected_pts_mask_normal.sum().item(), "/", self.get_xyz.shape[0])

        # Quaternion gradient heuristic
        # selected_pts_mask_quat = torch.where( quat_grads[:n_init_points] >= quat_grad_threshold, True, False )
        # selected_pts_mask = torch.logical_or(selected_pts_mask, selected_pts_mask_quat, out=selected_pts_mask)
        
        scales = self.scales
        # exclude points that are too small for splitting 
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, 
            torch.max(scales[:n_init_points], dim=1).values > self.percent_dense * scene_extent,
            out=selected_pts_mask
        )
        
        # # gaussians that are splittable should have lower threshold to be split (since there might be lots of opposing gradients)
        # selected_pts_mask = torch.logical_or(
        #     selected_pts_mask, 
        #     torch.logical_and(
        #         torch.where( torch.abs(grads) >= (grad_threshold * 0.75), True, False ),
        #         torch.max(scales[:n_init_points], dim=1).values > self.percent_dense * 5 * scene_extent,
        #     ),
        #     out=selected_pts_mask
        # )
        
        # # gaussians that are too big must be split (instead of deleted)
        # selected_pts_mask = torch.logical_or(
        #     selected_pts_mask,
        #     torch.max(scales[:n_init_points], dim=1).values > 0.1 * scene_extent,
        #     out=selected_pts_mask
        # )
        # same for viewspace sizes
        if max_screen_size is not None:
            selected_pts_mask = torch.logical_or(
                selected_pts_mask,
                self.max_radii2D[:n_init_points] > max_screen_size,
                out=selected_pts_mask
            )
        
        # split all points that are simply too big
        # selected_pts_mask = torch.logical_or(
        #     selected_pts_mask, 
        #     torch.max(scales[:n_init_points], dim=1).values > 10 * self.percent_dense * scene_extent
        # )
        # print("densify_and_split:", selected_pts_mask.sum().item(), "/", self.get_xyz.shape[0])

        new_size = selected_pts_mask.sum().item() + self._g_count
        
        # remove points heuristically if overflow would occur
        if new_size > self._max_g:
            tmp_g_count = self._g_count
            deleted_count = self.visibility_prune()
            # selected_pts_mask is bool -> single byte
            self.rebundle(additional_byte_tensors=[selected_pts_mask], additional_float_tensors=[grads])
            selected_pts_mask[ tmp_g_count-deleted_count : ] = False
            selected_pts_mask = selected_pts_mask[:self._g_count]
            grads = grads[:self._g_count]
            n_init_points = min(self._g_count, n_init_points) # setting to self._g_count should be fine as well

        # limit mask if still exceeding memory limits       carry_moving_average     
        new_size = selected_pts_mask.sum().item() + self._g_count
        remaining_slots = self._max_g - self._g_count
        if new_size > self._max_g:
            remainder = torch.zeros( new_size - self._g_count, dtype=torch.bool, device=selected_pts_mask.device )
            remainder[:remaining_slots] = True
            selected_pts_mask[selected_pts_mask == True] &= remainder
            new_size = self._max_g
        
        if remaining_slots and new_size > self._g_count:
            amount_split = new_size - self._g_count
            print(f"Split {amount_split} gaussians")
            
            _scales  = self.scales[:n_init_points][ selected_pts_mask ] # in case rebundling happened
            stds    = _scales.repeat(N, 1)   # (N, 3)
            # means   = torch.zeros_like( stds )  # (N, 3)
            # samples = torch.normal(mean=means, std=stds)
            
            # samples = torch.normal( mean=torch.zeros_like(_scales), std=_scales ) # (1, 3)
            # alternatively, always along axis
            samples = _scales
            # NEW
            # additionally, normalize direction and place two new gaussians point symmetrically
            samples = MU.normalize( samples, dim=-1 ) * 2 * _scales * ( 1 - 1 / (0.8 * N) )
            samples = torch.cat( [samples, -samples] )
            
            rots    = Quaternion.normalize( self._quaternions[:n_init_points][ selected_pts_mask ] ).repeat(N, 1)
            
            # this aligns the new points along the stretched part of the gaussian with some additional randomness
            new_pos      = Quaternion.rotate(rots, samples).squeeze(-1)[..., 1:4] + self._positions[:n_init_points][ selected_pts_mask ].repeat(N, 1)
            # new_normal  = self._normal[selected_pts_mask].repeat(N, 1)
            # For N=2 -> PHI = 1.6 as in the 3DGS Paper, Section 5.2
            new_scaling  = torch.clamp( self._i_scale_f( stds / (0.8 * N) ), self._min_scale )   # use inverse activation function here since use_activation=False for add_gaussian_batch
            new_rotation = rots # self._quaternions[:n_init_points][ selected_pts_mask ].repeat(N, 1)
            # new_shs      = self._shs[:n_init_points][ selected_pts_mask ].repeat(N, 1, 1)
            new_shs_dc   = self._shs_dc[:n_init_points][ selected_pts_mask ].repeat(N, 1, 1)
            new_shs_rest = self._shs_rest[:n_init_points][ selected_pts_mask ].repeat(N, 1, 1)
            new_density  = self._densities[:n_init_points][ selected_pts_mask ].repeat(N, 1)

            if self.use_pbr:
                new_albedo      = self._albedos[:n_init_points][ selected_pts_mask ].repeat(N, 1)
                new_roughness   = self._roughness[:n_init_points][ selected_pts_mask ].repeat(N, 1)
                new_emissivity  = self._emissivity[:n_init_points][ selected_pts_mask ].repeat(N, 1)
                # new_incidents_dc = self._incidents_dc[selected_pts_mask].repeat(N, 1, 1)
                # new_incidents_rest = self._incidents_rest[selected_pts_mask].repeat(N, 1, 1)
                # new_visibility_dc = self._visibility_dc[selected_pts_mask].repeat(N, 1, 1)
                # new_visibility_rest = self._visibility_rest[selected_pts_mask].repeat(N, 1, 1)
            else:
                new_albedo      = None
                new_roughness   = None
                new_emissivity  = None
            
            if carry_moving_average:
                # copy optimizer moving averages (if wanted)
                moving_averages: list[list[Tensor]] = []
                for opt_tensors in ["positions", "scales", "quaternions", "densities", "shs_dc", 
                                    "shs_rest", "albedos", "roughness", "emissivity"]:
                    m_avgs = []
                    for o_t in self._optimizer_state_get_tensors(opt_tensors):
                        m_avgs.append( o_t[:n_init_points][selected_pts_mask].clone() )
                    moving_averages.append( m_avgs )
            
            # delete original gaussians used for splitting, id required, so gather ids using bool mask
            self.remove_gaussian_batch( self._id_arrange[:n_init_points][selected_pts_mask] )
            self.rebundle() # grads won't be used anymore so no need to defragment
            
            print(f"New Split positions mean {new_pos.mean(dim=0)}")
            
            # add split gaussians back into pool
            self.add_gaussian_batch(
                new_pos,
                new_scaling,
                new_rotation,
                new_albedo,
                new_density,
                new_shs_dc,
                new_shs_rest,
                new_roughness,
                new_emissivity,
                use_activation=False
            )
            
            if carry_moving_average:
                # copy moving averages to new gaussians
                for i, opt_tensors in enumerate( ["positions", "scales", "quaternions", "densities", "shs_dc", 
                                                "shs_rest", "albedos", "roughness", "emissivity"] ):
                    for j, o_t in enumerate(self._optimizer_state_get_tensors(opt_tensors)):
                        o_t[ self._g_count-amount_split : self._g_count ] = moving_averages[i][j]
                        o_t[ self._g_count-2*amount_split : self._g_count-amount_split ] = moving_averages[i][j]
        return grads

    @torch.no_grad()
    @TimeTracker.track
    def densify_and_clone(self, grads: Tensor, grad_threshold: float,
                          scene_extent: float, carry_moving_average: bool = False) -> Tensor:
        """Clones gaussian, if small enough

        Args:
            grads (Tensor): accumulated position gradient of gaussians
            grad_threshold (float): if `grads` is bigger than this threshold, gaussian is eligible for splitting.
            scene_extent (float): Used for determining gaussians relative size and if it can be cloned. Should probably be the same as self.camera_extent.
            carry_moving_average (bool, optional): Experimental option that allows to keep (a part) of the gradient's moving average after splitting. Defaults to `False`.

        Returns:
            Tensor: grads with smaller size if required, otherwise unchanged
        """
        
        # Extract points that satisfy the gradient condition
        n_init_points = grads.shape[0]
        # Extract points that satisfy the gradient condition
        # padded_grad                  = torch.zeros( (n_init_points), device=GPU )
        # padded_grad[...]             = grads[:n_init_points].squeeze()
        # padded_grad_normal           = torch.zeros( (n_init_points), device=GPU )
        # padded_grad_normal[:grads_normal.shape[0]] = grads_normal.squeeze()
        
        selected_pts_mask   = torch.where( grads >= grad_threshold, True, False )
        # selected_pts_mask_normal     = torch.where( padded_grad_normal >= grad_normal_threshold, True, False)
        # print("densify_and_split_normal:", selected_pts_mask_normal.sum().item(), "/", self.get_xyz.shape[0])

        # Quaternion gradient heuristic
        # selected_pts_mask_quat = torch.where( quat_grads >= quat_grad_threshold, True, False )
        # selected_pts_mask = torch.logical_or(selected_pts_mask, selected_pts_mask_quat, out=selected_pts_mask)
        
        scales = self.scales
        # exclude points that are too big for cloning 
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, 
            torch.max(scales[:n_init_points], dim=1).values <= self.percent_dense * scene_extent,
            out=selected_pts_mask
        )
        # print("densify_and_clone:", selected_pts_mask.sum().item(), "/", self.get_xyz.shape[0])
                
        # remove points heuristically if overflow would occur
        new_size = selected_pts_mask.sum().item() + self._g_count
        if new_size > self._max_g:
            tmp_g_count = self._g_count
            deleted_count = self.visibility_prune()
            # selected_pts_mask is bool -> single byte
            self.rebundle( additional_float_tensors=[grads], additional_byte_tensors=[selected_pts_mask])
            selected_pts_mask[ tmp_g_count-deleted_count : ] = False
            grads = grads[:self._g_count]
            
        # limit mask if still exceeding memory limits            
        new_size = selected_pts_mask.sum().item() + self._g_count
        remaining_slots = self._max_g - self._g_count
        if new_size > self._max_g:
            remainder = torch.zeros( new_size - self._g_count, dtype=torch.bool, device=selected_pts_mask.device )
            remainder[:remaining_slots] = True
            selected_pts_mask[selected_pts_mask == True] &= remainder
            new_size = self._max_g
        
        _g_count_before_clone = self._g_count
        
        if remaining_slots and new_size > self._g_count:
            print(f"Cloned {new_size - self._g_count} gaussians")
            new_pos      = self._positions.detach()     [ :n_init_points ][ selected_pts_mask ]
                # + MU.length( scales.detach()[ :n_init_points ][ selected_pts_mask ], dim=-1 ).unsqueeze(-1) \
                # * (self._positions.grad[ :n_init_points ][ selected_pts_mask ] + 1e-4) \
                # * 1e-7 * self.spatial_lr_scale # move clone opposite to current gradient, prevent clones having the exact same mesh 
            new_scales   = self._scales.detach()        [ :n_init_points ][ selected_pts_mask ]
            new_rotation = self._quaternions.detach()    [ :n_init_points ][ selected_pts_mask ]
            # new_shs      = self._shs.detach()        [:n_init_points][ selected_pts_mask ]
            new_shs_dc   = self._shs_dc.detach()        [:n_init_points][ selected_pts_mask ]
            new_shs_rest = self._shs_rest.detach()      [:n_init_points][ selected_pts_mask ]
            new_density  = self._densities.detach()     [ :n_init_points ][ selected_pts_mask ]

            # # copy gradients manually
            # new_pos.grad      = -self._positions.grad[ :n_init_points ][ selected_pts_mask ]
            # new_scales.grad   =  self._scales.grad[ :n_init_points ][ selected_pts_mask ]
            # new_rotation.grad =  self._quaternions.grad[ :n_init_points ][ selected_pts_mask ]
            # # new_shs.grad      =  self._shs.grad[:n_init_points][ selected_pts_mask ]
            # new_shs_dc.grad   =  self._shs_dc.grad[:n_init_points][ selected_pts_mask ]
            # new_shs_rest.grad =  self._shs_rest.grad[:n_init_points][ selected_pts_mask ]
            # new_density.grad  =  self._densities.grad[ :n_init_points ][ selected_pts_mask ]

            if self.use_pbr:
                new_albedo      = self._albedos.detach()[:n_init_points][ selected_pts_mask ]
                new_roughness   = self._roughness.detach()[:n_init_points][ selected_pts_mask ]
                new_emissivity  = self._emissivity.detach()[:n_init_points][ selected_pts_mask ]

                # copy gradients manually
                new_albedo.grad      = self._albedos.grad[:n_init_points][ selected_pts_mask ] if self._albedos.grad is not None else None
                new_roughness.grad   = self._roughness.grad[:n_init_points][ selected_pts_mask ] if self._roughness.grad is not None else None
                new_emissivity.grad  = self._emissivity.grad[:n_init_points][ selected_pts_mask ] if self._emissivity.grad is not None else None
            else:
                new_albedo      = None
                new_roughness   = None
                new_emissivity  = None

            # DEBUG
            print(f"New Cloned positions mean {new_pos.mean(dim=0)}")
            
            self.add_gaussian_batch(
                new_pos,
                new_scales,
                Quaternion.normalize( new_rotation ),
                new_albedo,
                new_density,
                new_shs_dc,
                new_shs_rest,
                new_roughness,
                new_emissivity,
                use_activation=False,
                copy_gradients=selected_pts_mask if carry_moving_average else None, # it might be interesting to turn this on
            )
            # add recovery time
            self._reproductable_flag[:n_init_points][ selected_pts_mask ] = self._recovery_time
            
            # remove moving average for position
            # for opt_tensors in ["positions", "scales", "densities", "quaternions"]: #  "positions", "scales", "quaternions", "densities", "shs", "albedos", "roughness", "emissivity"]:
            #     for o_t in self._optimizer_state_get_tensors(opt_tensors):
            #         o_t[ self._g_count-new_pos.shape[0] : self._g_count ] *= 0.0
            
            # copy weight, so that newly created gaussians don't get deleted immediately 
            # if split requires visibility pruning
            # self._gaussian_weights_accum[_g_count_before_clone : self._g_count] = \
            #     self._gaussian_weights_accum[:n_init_points][ selected_pts_mask ]
            
            # extend grads in case splitting needs to access visibilitz prune as well
            new_grads = torch.empty((self._g_count), dtype=torch.float32, device=GPU)
            new_grads[:grads.shape[0]] = grads[...]
            new_grads[grads.shape[0]:] = 0.0
            grads = new_grads
        return grads
    
    @torch.no_grad
    @TimeTracker.track
    def densify_and_prune(self, min_grad: float, min_opacity: float, extent: float, 
                          max_screen_size: float|None,
                          weights_threshold: float = None,
                          iteration: int = 0, histograms: bool = True, _path: str|None = "", tb_writer: SummaryWriter = None):
        """Should be called periodically, removes gaussians that can't be seen or are insignificant.
        Adds new gaussians based on accumulated position gradient through cloning and splitting.

        Args:
            min_grad (float): the minimum accumulated gradient needed so that gaussian is cloned or split
            min_opacity (float): Minimum opacity a gaussian must have, otherwise it will be pruned.
            extent (float): the scene extent.
            max_screen_size (float | None): maximum proportional size a gaussian is allowed to have before it's pruned.
            weights_threshold (float, optional):  What the accumulated density of an object has to be at least. If None then not used. Defaults to None.
            iteration (int, optional): Current iteration of training. Only used for histogram title and file name.
            histograms (bool, optional): Creates debug histograms of gradients, scales, ...  
                This slows down training a lot. Defaults to True.
            _path (str, optional): Path to dir at which to store histogram graphics and numpy arrays. Defaults to ""
            tb_writer (SummaryWriter, optional): TensorBoard writer.
        """
        # print(self.xyz_gradient_accum.shape)
        grads = self.xyz_gradient_accum[:self._g_count] / self.denom[:self._g_count]
        # grads_normal = self.normal_gradient_accum / self.denom
        # quat_grads = self.quat_gradient_accum[:self._g_count] / self.denom[:self._g_count]
        quat_grads = None
        
        # if division by zero in self.denom
        # grads[grads.isnan()] = 0.0
        grads = torch.nan_to_num(grads, 0.0, 0.0, 0.0, out=grads)

        # grads_normal[grads_normal.isnan()] = 0.0
        # quat_grads[quat_grads.isnan()] = 0.0
        
        # This flag can now be decreased for ALL objects, since the flag is used as a multiplier
        # for gradient_accum, so no harm can be done now
        self._reproductable_flag[:self._g_count] = torch.maximum( 
            self._reproductable_flag[:self._g_count]-1, self._id_arrange[0], out=self._reproductable_flag[:self._g_count]
        )

        # -------------------------------------------------------
        # DEBUG
        if histograms:
            self.debug_histograms( _path, iteration, grads, min_grad=min_grad, tb_writer=tb_writer)
        # -------------------------------------------------------
        
        # prune first and rebundle, then add new gaussians through splitting and cloning
        max_screen_size_prune = max_screen_size * 2 if max_screen_size else None
        self.prune( min_opacity, max_screen_size_prune, weights_threshold )
        self.rebundle( additional_float_tensors=[ grads ] ) # self.denom, self.xyz_gradient_accum
        grads[self._g_count:] = 0.0 # should not be necessary, but just in case
        grads = grads[:self._g_count]   # when gradient gets pruned size must be adjusted for densify_and...!
        # quat_grads = quat_grads[:self._g_count]
        
        grads = self.densify_and_clone(grads, min_grad, extent, carry_moving_average=False)
        grads = self.densify_and_split(grads, min_grad, extent, 2, max_screen_size, carry_moving_average=False)

        # tensors and gradients are compacted and ready for step() 
        self._viewed = 0
        self._gaussian_weights_accum[:grads.shape[0]] = 1 - (grads > 0).view(torch.int8) # only for gaussians hit by rays (without using mask)
        self._gaussian_weights_accum[grads.shape[0]:] = 0
        self.max_radii2D[...] = 0
        self.denom[...] = 0
        self.xyz_gradient_accum[...] = 0
        self.scale_gradient_accum[...] = 0
        self.quat_gradient_accum[...] = 0
        torch.cuda.empty_cache()
        
        # EXPERIMENTAL reduce moving averages from positions optimizer (reduce xyz_gradient_accum)
        # after gaussians is not considered 'new' anymore
        # for exp_avg_ in self._optimizer_state_get_tensors("positions"):
        #     exp_avg_[:self._g_count][ self._reproductable_flag[:self._g_count] == 0 ] *= 0.1
    
    @torch.no_grad
    def debug_histograms(self, _path: Path|str|None, iteration: int, grads: Tensor = None, bin_count: int = 1000, 
                         min_grad: float = None, tb_writer: SummaryWriter = None):
        """Creates histograms and exports numpy arrays For debugging and introspection.
        This function is fairly time intensive

        Args:
            _path (Path | str | None): Path to folder of where to store graphs. If None then written only to Tensorboard if available.
            iteration (int): Which iteration during traniing, used for file names.
            grads (Tensor, optional): Accumulated gradient. If None then calculated on the fly. Defaults to None.
            bin_count (int, optional): Amount of bins for histograms. Defaults to 1000.
            min_grad (float, optional): The densification threshold. If None not drawn in graphic. Defaults to None.
            tb_writer (SummaryWriter, optional): Tensorboard Writer. Defaults to None.
        """
        def add_to_tb_writer(title: str, values: NDArray):
            if tb_writer:
                values = values.astype(float).reshape(-1)
                sum_sq = values.dot(values)
                
                tb_writer.add_histogram_raw(
                    tag=title,
                    min=values.min(),
                    max=values.max(),
                    num=len(values),
                    sum=values.sum(),
                    sum_squares=sum_sq,
                    bucket_limits=bins[1:].tolist(),
                    bucket_counts=counts.tolist(),
                    global_step=iteration)
        
        if grads is None:
            grads = self.xyz_gradient_accum[:self._g_count] / self.denom[:self._g_count]
            # if division by zero in self.denom
            grads = torch.nan_to_num(grads, 1e-12, 1e-12, 1e-12, out=grads)
        
        _grads_np = grads.cpu().numpy()
        counts, bins = np.histogram(_grads_np, bins=bin_count)
        
        # skip lowest grad count (with most gaussians)
        # f = plt.figure(figsize=(12, 8))
        # plt.hist(bins[:-1], bins, weights=counts, log=True)
        # plt.title(f'Grad Distribution iteration {iteration}')
        # plt.xlabel("Accumulated Grad")
        # plt.ylabel("Amount of Gaussians")
        # path = Path(_path, "graphs", f"grads_{iteration}.png")
        if _path is not None:
            path = Path(_path, "graphs", "gradients", f"grads_{iteration}.npy")
            path.parent.mkdir(parents=True, exist_ok=True)
            # plt.savefig( str(path) )
            np.save(path, np.asarray( [counts, bins, grads.shape[0]], dtype=object ))
        
        add_to_tb_writer('Accumulated Gradients Distribution', _grads_np)
        
        # scale distribution
        _scales_np = self.scales.cpu().numpy()
        counts, bins = np.histogram(_scales_np, bins=bin_count)
        
        if _path is not None:
            path = Path(_path, "graphs", "scales", f"scales_{iteration}.npy")
            path.parent.mkdir(parents=True, exist_ok=True)
            # plt.savefig( str(path) )
            np.save(path, np.asarray( [counts, bins, grads.shape[0]], dtype=object ))
        
        add_to_tb_writer('Scale Distribution', _scales_np)
        
        # density distribution
        _density_np = self.densities.cpu().numpy()
        counts, bins = np.histogram(_density_np, bins=bin_count)
        
        if _path is not None:
            path = Path(_path, "graphs", "densities", f"densities_{iteration}.npy")
            path.parent.mkdir(parents=True, exist_ok=True)
            # plt.savefig( str(path) )
            np.save(path, np.asarray( [counts, bins, grads.shape[0]], dtype=object ))
        
        add_to_tb_writer('Density Distribution', _density_np)
        
        # Plot scale/grad correlation
        import matplotlib.pyplot as plt
        f = plt.figure(figsize=(12, 8))
        plt.scatter( grads.detach().cpu().numpy(), torch.prod(self.scales, dim=-1).detach().cpu().numpy(),
                     s=2.5 )
        plt.grid(True, which="both", linestyle="--", linewidth=0.5)  # Background grid
        plt.xscale("log") # gradients can get very big, so use log scale
        plt.yscale("log")
        
        if min_grad:
            plt.axvline(x=min_grad, color='red', linestyle='--', linewidth=1.0, label="Densification Threshold")
            plt.legend()
        
        title_pre = f"{Path(_path).name}: " if _path is not None else ""
        plt.title(f'{title_pre}Accumulated Gradient - Scale Correlation, iteration {iteration}')
        plt.xlabel("Accumulated Grad")
        plt.ylabel('"Volume" (product of all axes)')
        
        if _path is not None:
            path = Path(_path, "graphs", "correlations")
            path.mkdir(exist_ok=True, parents=True)
            plt.savefig( str(path / f"corr_{iteration}.png") )
        plt.close()
        
        if tb_writer:
            tb_writer.add_figure("Accumulated Gradient - Scale Correlation", f, global_step=iteration)
        
    
    @torch.no_grad
    @TimeTracker.track
    def prune(self, min_opacity: float, max_screen_size: float|None,
              weights_threshold: float = None, prune_noise: bool = True):
        """marks all gaussians for delete where opacity is smaller than `min_opacity` or that are 
        not/too little visible. Call `self.rebundle()` afterwards!
        The conditions for pruning may be extended or altered in the future! 

        Args:
            min_opacity (float): minimum opacity a gaussian must have, otherwise it's pruned.
            max_screen_size (float | None): Approximate relative screen size a Gaussian is allowed to have before being pruned.  
            weights_threshold (float, optional): What the accumulated density of an object has to be at least. If None then not used. Defaults to None.
            prune_noise (bool): If the 'volume' of a Gaussian is too small, assume it's noise and not usable and thus must be pruned. Defaults to True.
        """
        # apply inverse activation function on min_opacity instead of onto opacity, WAY fewer operations
        min_opacity = self._i_density_f( min_opacity ).item()
        prune_mask = (self._densities[:self._g_count] < min_opacity).squeeze()
        
        if sum(prune_mask.shape) == 0:
            prune_mask = prune_mask.reshape(-1)

        # remove insignificant gaussians
        if weights_threshold:
            prune_mask = torch.logical_or( self._gaussian_weights_accum[:self._g_count] < weights_threshold, prune_mask, out=prune_mask )
        
        # prune points that are too big, i.e. accumulated weight is too big
        # TODO max_screen_size has to be measured in pixel ratio
        if max_screen_size:
            # NOTE I'm not sure if we want to prune big gaussians, it would most likely be better to split them
            big_points_vs = self.max_radii2D[:self._g_count] > max_screen_size
            prune_mask = torch.logical_or( big_points_vs, prune_mask, out=prune_mask )

        if prune_noise:
            # prune gaussians that are most likely noise, i.e. if volume/area of gaussian is too small
            # min_volume = 0.015625 * self._size_f( self._min_size )**2
            pruned_count_without_noise = prune_mask[:self._g_count].sum()
            min_volume = 100 * self._scale_f( self._min_scale_limit )**3
            prune_mask = torch.logical_or( torch.prod(self.scales, dim=1) <= min_volume, prune_mask, out=prune_mask )
        
        # delete points marked for pruning, id required, so gather ids using bool mask
        self.remove_gaussian_batch( self._id_arrange[:self._g_count][prune_mask] )
        if not prune_noise:
            print(f"Pruned {prune_mask[:self._g_count].sum()} gaussians")
        else:
            total_pruned = prune_mask[:self._g_count].sum()
            print(f"Pruned {total_pruned} gaussians, detected as noise: {total_pruned - pruned_count_without_noise}")

    @static_vars(PRUNE_TO=0.9)
    @torch.no_grad
    @TimeTracker.track
    def visibility_prune(self) -> int:
        """based on 3DGRT 'visibility pruning'
        reduces size to `PRUNE_TO` (=90%) of the total allocated size by removing all gaussians contributing the least
        
        self.rebundle() has to be called after this method is used!
        
        Returns:
            amount of removed entries
        """
        to_delete_count = max(0, self._g_count - int(GaussianCloud.visibility_prune.PRUNE_TO * self._max_g))
        
        if to_delete_count > 0:
            # sort gaussians by weight (i.e. how relevant a gaussian is in the scene)
            indices = torch.argsort(self._gaussian_weights_accum[:self._g_count])
            self.remove_gaussian_batch(indices[:to_delete_count])
            del indices
            torch.cuda.empty_cache()
        
        return to_delete_count
    
    @torch.no_grad
    @TimeTracker.track
    def add_densification_stats(self, update_filter: Tensor, hits: Tensor, camera_position: MU.Float3 ):
        """Following 3DGRT we use the 3D world gradients and not 2D viewspace gradients

        Args:
            update_filter (Tensor[bool]): Tensor with mask/ids for gradients to be updated. Either shape (self._max_g) type bool ( deprecated or (any,) type int )
                NOTE: Don't use int32 masks, this is SO MUCH SLOWER!
            hits (Tensor[float32]): how many weighted rays/pixels were hitting object at position x. Shape (self._max_g, )
        """
        # self.weights_accum += weights
        # does basically the same apparently
        self._gaussian_weights_accum[:self._g_count] += hits[:self._g_count]
        
        pos_grad_norm = MU.length( self._positions.grad[:self._g_count], dim=-1 )

        # TimeTracker.start_tracking("ADS_gradient_accum")
        # This is very slow (based on R3DGS)
        # self.xyz_gradient_accum[update_filter] += torch.norm(self._positions.grad[update_filter, :], dim=-1)
        # use implicit masking instead
        camera_distance = MU.length( self.positions - camera_position.unsqueeze(0), dim=-1 ) * 0.5
        # self.xyz_gradient_accum[:self._g_count] += ( 
        #     pos_grad_norm * update_filter[:self._g_count] *
        #     # half distance to prevent underfitting in distant regions
        #     camera_distance
        # ) * torch.maximum( 1-self._reproductable_flag[:self._g_count], self._id_arrange[0] )   # allows only 'older' gaussians to be eligible for offsprings
        
        # why do we even use the update_filter, we already know that positions.grad is only filled
        # if it was intersected?
        self.xyz_gradient_accum[:self._g_count] += ( 
            pos_grad_norm * (camera_distance)
            # half distance to prevent underfitting in distant regions
        ) * torch.maximum( 1-self._reproductable_flag[:self._g_count], self._id_arrange[0] )   # allows only 'older' gaussians to be eligible for offsprings
        
        # # TimeTracker.stop_tracking("ADS_gradient_accum")
        
        # ----------------------------------------------------------------        
        # Experiment, look at scale and quaternion gradients to see if it covers underrepresented areas better
        # ----------------------------------------------------------------
        self.scale_gradient_accum[:self._g_count] += ( 
            # pretend scales has a linear activation function by dividing by activated scale (see backward.cu)
            MU.length( self._scales.grad[:self._g_count] / self.scales, dim=-1 ) * 
            # update_filter[:self._g_count] *
            camera_distance
        )
        
        self.quat_gradient_accum[:self._g_count] += ( 
            MU.length( self._quaternions.grad[:self._g_count], dim=-1 ) * 
            # update_filter[:self._g_count] *
            1
        )
        # ----------------------------------------------------------------
        
        
        # self.normal_gradient_accum[update_filter] += torch.norm(
        #     self._normal.grad[update_filter], dim=-1)
        
        # TimeTracker.start_tracking("ADS_denom")
        # Using masks is SLOW, use bool implicitly as integers instead!
        # For big tensors this is a difference between 37ms vs 0.02ms!
        # self.denom[update_filter] += 1
        # self.denom[:self._g_count] += update_filter[:self._g_count]
        # again, why not use gaussian gradient itself as a filter
        self.denom[:self._g_count] += (pos_grad_norm > 0)
        self._viewed += 1
        self.ids_weight[...] = 0.0
        # TimeTracker.stop_tracking("ADS_denom")

    @torch.no_grad
    @static_vars(RESET_MAX=_inverse_sigmoid(0.011))
    def reset_opacity(self):
        """
        sets all densities to `RESET_MAX` again, this increases chances that better fits might be found and floaters are removed
        """
        # this assumes that density uses the sigmoid activation function
        torch.minimum( self._densities[:self._g_count], GaussianCloud.reset_opacity.RESET_MAX, out=self._densities[:self._g_count] )
        for mv_avg in self._optimizer_state_get_tensors("densities"):
            mv_avg[...] = 0.0