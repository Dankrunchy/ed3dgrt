"""
This file handles the forward and backward passes through torch and launches
the OptiX programs
"""
from __future__ import annotations
from utils import GPU, MathUtils as MU, TimeTracker
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from intersections.optix_binding import OptiXBinding, DeviceContext, MemoryPointer, OptixTraversableHandle, array_to_device_memory

from typing import TypeAlias, NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from scene import Scene


ForwardTensors: TypeAlias = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


class _LaunchParams(NamedTuple):
    optix_bindings: tuple[OptiXBinding, OptiXBinding]
    launch_params:  tuple[list[tuple[str, str, int]], list[tuple[str, str, int]]]   # all pointers
    sel_rays_count: int # how many rays are launched
    image:          Tensor
    transmittance:  Tensor
    normals:        Tensor
    bbox:           Tensor
    depth:          Tensor
    depth2:         Tensor
    intersections:  Tensor
    T_sum:          Tensor
    positions_grad: Tensor
    scales_grad:    Tensor
    quats_grad:     Tensor
    shs_grad:       Tensor
    densities_grad: Tensor
    max_distance:   Tensor = None


class _LaunchRays(torch.autograd.Function):
    """
    This Autograd Function has to be newly created for each call into Optix
    using 
    ```python
    _LaunchRays.apply(...)
    ```
    to access the `forward` function
    """
    # @staticmethod
    # def forward(ctx, optix_bindings: tuple[OptiXBinding, OptiXBinding], launch_params: tuple[list, list], sel_rays_count: int,
    #             image: Tensor, transmittance: Tensor, normals: Tensor, bbox: Tensor, 
    #             depth: Tensor, depth2: Tensor, intersections: Tensor, T_sum: Tensor, normalized_quaternions: Tensor, scales: Tensor,
    #             *trainable_tensors: Tensor ) -> ForwardTensors:
    @staticmethod
    def forward(ctx, positions: Tensor, scales: Tensor, quaternions: Tensor, shs: Tensor, densities: Tensor, params: _LaunchParams) -> ForwardTensors:
        ctx.sel_rays_count = params.sel_rays_count

        # store optix binding for backward pass
        fwd_bind, bwd_bind     = params.optix_bindings
        fwd_params, bwd_params = params.launch_params
        ctx.bwd_bind           = bwd_bind
        ctx.bwd_params         = bwd_params
        # ctx.params = params # CAUSES MASSIVE MEMORY LEAKS, DON'T DO THIS

        # Launch rays
        fwd_bind.launch( fwd_params, params.sel_rays_count )
        
        # includes gradient tensors themselves!
        ctx.save_for_backward( 
            positions, scales, quaternions, shs, densities,
            params.image,
            params.transmittance,
            params.bbox,
            params.depth,
            params.depth2,
            params.intersections,
            params.T_sum, 
            params.positions_grad, params.scales_grad, params.shs_grad, params.quats_grad, params.densities_grad,
            params.max_distance,
        ) 
        
        return (params.image, params.transmittance, params.normals, params.bbox, params.depth, params.depth2, params.intersections)
    
    @torch.autograd.function.once_differentiable
    @staticmethod
    def backward(ctx, dL_dray_colors: Tensor, dL_dray_transmittance: Tensor,
                 dL_dray_normal: None, dL_dray_bbox: None,
                 dL_dray_depth: Tensor, dL_dray_depth2: Tensor, 
                 dL_dray_intersections: Tensor):
        
        # stored tensors using ctx.save_for_backward(...)
        
        # image, transmittance = ctx.saved_tensors[0], ctx.saved_tensors[1]
        # quaternions_len: int = ctx.saved_tensors[6].shape[0]
        # trainable_params: list[Tensor] = ctx.saved_tensors[8:]

        ( 
            positions, scales, quaternions, shs, densities,
            image,
            transmittance,
            bbox,
            depth,
            depth2,
            intersections,
            T_sum, 
            positions_grad, scales_grad, shs_grad, quats_grad, densities_grad,
            max_distance
        ) = ctx.saved_tensors

        bwd_params: list[tuple[str, str, MemoryPointer]] = ctx.bwd_params

        # add pointers to gauss gradients
        bwd_params.append( ( 'u8', 'dL_dpos',            array_to_device_memory( positions_grad ) ) ), 
        bwd_params.append( ( 'u8', 'dL_dscales',         array_to_device_memory( scales_grad )    ) ), 
        bwd_params.append( ( 'u8', 'dL_dquats',          array_to_device_memory( quats_grad )     ) ), 
        bwd_params.append( ( 'u8', 'dL_dshs',            array_to_device_memory( shs_grad )       ) ), 
        bwd_params.append( ( 'u8', 'dL_ddens',           array_to_device_memory( densities_grad ) ) ), 

        # add pointer to ray losses
        bwd_params.append( ( 'u8', 'dL_dpixels',         array_to_device_memory( dL_dray_colors )        ) )
        bwd_params.append( ( 'u8', 'dL_dtransmittance',  array_to_device_memory( dL_dray_transmittance )  ) )
        bwd_params.append( ( 'u8', 'dL_dintersections',  array_to_device_memory( dL_dray_intersections ) ) )
        bwd_params.append( ( 'u8', 'dL_ddepth',          array_to_device_memory( dL_dray_depth )         ) )
        bwd_params.append( ( 'u8', 'dL_ddepth2',         array_to_device_memory( dL_dray_depth2 )        ) )

        # Launch rays for backward function
        ctx.bwd_bind.launch( bwd_params, ctx.sel_rays_count )

        # return tensors here in same order as given to forward function
        # for values that aren't Tensors return None
        # NOTE For somewhat upkeeping the conventions, the tensors to be optimized are given to the forward function, but they are not actually used
        #   since the params list is already precreated by `RayLauncher`. `_LaunchRays is to be kept as clean and simple as possible since it's recreated each frame`

        return (
            None, # positions_grad, return None, because positions_grad is filled directly by Optix
            None, # scales_grad, return None, because scales_grad is filled directly by Optix
            quats_grad, 
            shs_grad, 
            None, # densities_grad, return None, because densities_grad is filled directly by Optix, 

            None  # _LaunchParams, no gradient possible
        )


class RayLauncher(nn.Module):
    def __init__(self, scene: Scene, training_mode: bool = False, *args, 
                 **OPTIX_PREPROCESSOR_MAKROS):
        super().__init__(*args)

        # used to access required data that needs to be forwarded to the optix binding
        self._scene: Scene = scene

        self._forward_binding = OptiXBinding()
        ctx: DeviceContext = self._forward_binding.ctx
        # use same device context for both bindings since it's running on the same data
        self._backward_binding = OptiXBinding(ctx)

        self._opt_trav_handle: OptixTraversableHandle = None

        # Optix pipeline
        self._configured_trace_depth: int = 0

        self._training: bool = training_mode
        self._TRIANGLES_PER_OBJECT = self._scene.gaussian_cloud.TRIANGLES_PER_OBJECT    # FIXME bad accessor
        self._OPTIX_PREPROCESSOR_MAKROS = OPTIX_PREPROCESSOR_MAKROS

    def set_trace_depth(self, trace_depth: int):
        """Recompiles the codes if necessary and configures OptiX pipeline.
        Must be called before launching/forwarding

        Args:
            trace_depth (int): must be between 1 and 16 (inclusive). Sets how many intersections can be accumulated in one pass.
        """
        assert trace_depth >= 1
        # assert trace_depth <= 16

        if self._configured_trace_depth != trace_depth:
            self._forward_binding.compile(
                forward=True,
                training=self._training, 
                BUFFER_SIZE=trace_depth,
                TRIANGLES_PER_OBJECT=self._TRIANGLES_PER_OBJECT,
                **self._OPTIX_PREPROCESSOR_MAKROS
            )
            self._forward_binding.prepare_pipeline(trace_depth)
            self._forward_binding.prepare_sbt()

            if self._training:
                self._backward_binding.compile(
                    forward=False,
                    training=self._training, 
                    BUFFER_SIZE=trace_depth,
                    TRIANGLES_PER_OBJECT=self._TRIANGLES_PER_OBJECT,
                    **self._OPTIX_PREPROCESSOR_MAKROS
                )
                self._backward_binding.prepare_pipeline(trace_depth)
                self._backward_binding.prepare_sbt()

            self._configured_trace_depth = trace_depth

    def prepare_BVH(self):
        """Builds the BVH for forward and backward pass if needed. 
        Deprecated: ~Uses fast build if RayLauncher configured in training mode (since it'll take more time than the tracing).~
        Uses BVH updates if the cloud allows it.

        Call this function before tracing any rays!
        """
        if not self._scene.gaussian_cloud.vertices_set:
            
            if not self._scene.gaussian_cloud.is_training:
                # normalize quaternions once for BVH building and rendering, no changes after that
                self._scene.gaussian_cloud.normalize_quaternions()
            
            requires_rebuild = self._scene.gaussian_cloud.requires_rebuild
            vertices = self._scene.gaussian_cloud.get_bbs()
            if requires_rebuild:
                self._scene.gaussian_cloud.reset_rebuild_counter()

            fast_build = False # self._training
            self._opt_trav_handle = self._forward_binding.build_acceleration_structure( self._forward_binding.ctx, vertices, 
                                                                                        not requires_rebuild, fast_build=fast_build )
            self._backward_binding.gas_handle = self._opt_trav_handle

            # free memory of vertices as fast as possible
            self._scene.gaussian_cloud.free_bbs()
    
    def _create_params(self, positions: Tensor, scales: Tensor, quaternions: Tensor, shs: Tensor, densities: Tensor,
                positions_grad: Tensor, scales_grad: Tensor, shs_grad: Tensor, quaternions_grad: Tensor, densities_grad: Tensor,
                image: Tensor, transmittance: Tensor, T_sum: Tensor, normals: Tensor, bbox: Tensor, 
                depth: Tensor, depth2: Tensor, intersections: Tensor, ids_weight: Tensor, 
                accum_gradient: Tensor, accumulated_scale_grad: Tensor, 
                accumulated_quat_grad: Tensor, weighted_accum_gradient: Tensor, 
                weighted_accum_scale_grad: Tensor, weighted_accum_quat_grad: Tensor,
                radii: Tensor, height: int, width: int,
                origins: Tensor, directions: Tensor, sel_rays_count: int, 
                bg_color: MU.Float3|None, max_distance: Tensor|None) -> tuple[ list[tuple[str, str, MemoryPointer|int]], list[tuple[str, str, MemoryPointer|int]] ]:
        """Must be called whenever memory addresses change. For safety, call this every time before an optix launch is started.
        The structure must compy with whatever is defined in the header files for the optix programs.

        Returns:
            tuple[ list[tuple[str, str, MemoryPointer]], list[tuple[str, str, MemoryPointer]] ]: Pointers to parameters for forward and backward pass
        """
        origin_ptr  = array_to_device_memory( origins    ) 
        dir_ptr     = array_to_device_memory( directions )

        cl = self._scene.gaussian_cloud
        pos_ptr         = array_to_device_memory( positions         )
        scale_ptr       = array_to_device_memory( scales            )
        quats_ptr       = array_to_device_memory( quaternions       )
        shs_ptr         = array_to_device_memory( shs               )
        dens_ptr        = array_to_device_memory( densities         )
        bg_color_ptr    = array_to_device_memory( bg_color          )
        img_ptr         = array_to_device_memory( image             )
        trans_ptr       = array_to_device_memory( transmittance     )
        T_sum_ptr       = array_to_device_memory( T_sum             )
        normal_ptr      = array_to_device_memory( normals           )
        bbox_ptr        = array_to_device_memory( bbox              )
        depth_ptr       = array_to_device_memory( depth             )
        depth2_ptr      = array_to_device_memory( depth2            )
        ids_we_ptr      = array_to_device_memory( ids_weight        )

        inter_ptr       = array_to_device_memory( intersections     )
        
        accum_grad_ptr  = array_to_device_memory( accum_gradient    )
        accum_scale_ptr = array_to_device_memory( accumulated_scale_grad )
        accum_quat_ptr  = array_to_device_memory( accumulated_quat_grad )
        
        we_acc_grad_ptr = array_to_device_memory( weighted_accum_gradient )
        we_acc_scale_ptr   = array_to_device_memory( weighted_accum_scale_grad )
        we_acc_quat_ptr    = array_to_device_memory( weighted_accum_quat_grad )

        radii_ptr       = array_to_device_memory( radii             )
        max_dist_ptr    = array_to_device_memory( max_distance      )

        # gradients
        if cl.is_training:
            dL_dpos_ptr   = array_to_device_memory( positions_grad   )
            dL_dsizes_ptr = array_to_device_memory( scales_grad      )
            dL_dquats_ptr = array_to_device_memory( quaternions_grad )
            dL_dshs_ptr   = array_to_device_memory( shs_grad         )
            dL_ddens_ptr  = array_to_device_memory( densities_grad   )
        else:
            dL_dpos_ptr   = 0
            dL_dsizes_ptr = 0
            dL_dquats_ptr = 0
            dL_dshs_ptr   = 0
            dL_ddens_ptr  = 0

        # TODO more accurate scene_extent_metric
        scene_extent = np.float32( 2*self._scene.cameras_extent ) 
        
        forward_params = [
            # ray information
            ( 'u8', 'origins',          origin_ptr       ),
            ( 'u8', 'directions',       dir_ptr          ),
            
            # primitive information
            ( 'u8', 'positions',        pos_ptr          ),
            ( 'u8', 'scales',           scale_ptr        ),
            ( 'u8', 'quaternions',      quats_ptr        ),
            ( 'u8', 'shs',              shs_ptr          ),
            ( 'u8', 'densities',        dens_ptr         ),


            ( 'u4', 'active_sh_degree', np.uint32(cl.active_sh_degree)    ),
            ( 'u4', 'max_sh_coeffs',    np.uint32(cl.max_sh_degree + 1) ** 2 ),

            
            # image information
            ( 'u8', 'image',            img_ptr           ),
            ( 'u8', 'transmittance',     trans_ptr         ),
            ( 'u8', 'T_sum',            T_sum_ptr         ),
            ( 'u8', 'normals',          normal_ptr        ),
            ( 'u8', 'bbox',             bbox_ptr          ), 
            ( 'u8', 'depth',            depth_ptr         ), 
            ( 'u8', 'depth2',           depth2_ptr        ),
            ( 'u8', 'ids_weight',       ids_we_ptr        ),
            ( 'u8', 'intersections',    inter_ptr         ),
            ( 'u8', 'ray_accum_grad',   we_acc_grad_ptr   ),
            ( 'u8', 'ray_scale_grad',   we_acc_scale_ptr  ),
            ( 'u8', 'ray_quat_grad',    we_acc_quat_ptr   ),
            
            ( 'u8', 'accum_grad',       accum_grad_ptr    ),
            ( 'u8', 'accum_scale',      accum_scale_ptr   ),
            ( 'u8', 'accum_quat',       accum_quat_ptr    ),
        
            ( 'u8', 'radii',            radii_ptr         ),
            
            ( 'u8', 'bg_color',         bg_color_ptr      ), 
            # ( 'u4', 'image_width',     np.uint32(width)  ),
            # ( 'u4', 'image_height',    np.uint32(height) ),
            ( 'f4', 'scene_extent',     scene_extent      ),            # deprecated, TODO remove
            ( 'u4', 'amount_rays',      np.uint32(sel_rays_count) ),    # deprecated, TODO remove
            # must be aligned to 8 byte!
            
            ( 'u8', 'max_distance',     max_dist_ptr      ),

            # optix information
            ( 'u8', 'trav_handle',      self._opt_trav_handle )
        ]

        backward_params = [
            # ray information
            ( 'u8', 'origins',       origin_ptr       ),
            ( 'u8', 'directions',    dir_ptr          ),
            
            # primitive information
            ( 'u8', 'positions',     pos_ptr          ),
            ( 'u8', 'scales',        scale_ptr         ),
            ( 'u8', 'quaternions',   quats_ptr        ),
            ( 'u8', 'shs',           shs_ptr          ),
            ( 'u8', 'densities',     dens_ptr         ),


            ( 'u4', 'active_sh_degree', np.uint32(cl.active_sh_degree)    ),
            ( 'u4', 'max_sh_coeffs', np.uint32(cl.max_sh_degree + 1) ** 2 ),

            
            # image information
            ( 'u8', 'image',         img_ptr          ), 
            ( 'u8', 'bg_color',      bg_color_ptr     ), 
            ( 'u8', 'final_T' ,      trans_ptr        ), 
            ( 'u8', 'final_T_sum',   T_sum_ptr        ), 
            ( 'u8', 'final_depth',   depth_ptr        ), 
            ( 'u8', 'final_depth2',  depth2_ptr       ), 

            ( 'f4', 'scene_extent',  scene_extent     ),            # deprecated, TODO remove
            ( 'u4', 'amount_rays',   np.uint32(sel_rays_count) ),   # deprecated, TODO remove
            # must be aligned to 8 byte!
            # ( 'u4', 'image_width',   np.uint32(width) ),
            # ( 'u4', 'image_height',  np.uint32(height)),

            ( 'u8', 'max_distance',  max_dist_ptr     ),

            # optix information
            ( 'u8', 'trav_handle',   self._opt_trav_handle  )

            # dL_dpixels and other gradients have to be added by the backward function!
        ]

        return forward_params, backward_params
    
    @TimeTracker.track
    def forward(self, image: Tensor, transmittance: Tensor, normals: Tensor, bbox: Tensor, 
                depth: Tensor, depth2: Tensor, intersections: Tensor, ids_weight: Tensor,
                accum_gradient: Tensor, accumulated_scale_grad: Tensor,
                accumulated_quat_grad: Tensor, weighted_accum_gradient: Tensor, 
                weighted_accum_scale_grad: Tensor, weighted_accum_quat_grad: Tensor, 
                radii: Tensor, height: int, width: int, origins: Tensor, 
                directions: Tensor, sel_rays_count: int, bg_color: MU.Float3) -> ForwardTensors:
        
        self.prepare_BVH()
        
        T_sum = torch.zeros_like( transmittance )

        # TODO move this and create non trainable tensors (and gradients if required) here
        gc = self._scene.gaussian_cloud

        positions   = gc._positions
        # scales      = gc.i_scales
        scales      = gc._scales
        quaternions = gc.quaternions   # normalized if training
        # quaternions = gc._quaternions   # normalized if training
        shs         = gc.shs
        # shs         = gc._shs_dc
        densities   = gc._densities
        
        if self._training:
            # create new Tensor if using activated function or modify _LaunchRays.backward to use allocated tensor
            positions_grad      = gc._positions_grad
            scales_grad         = gc._scales_grad
            quaternions_grad    = torch.zeros_like( quaternions )
            # quaternions_grad    = gc._quaternions_grad
            shs_grad            = torch.zeros_like( shs )
            # shs_grad            = gc._shs_dc_grad
            densities_grad      = gc._densities_grad

            max_distance        = torch.zeros_like( depth )
        else:
            positions_grad      = None
            scales_grad         = None
            quaternions_grad    = None
            shs_grad            = None
            densities_grad      = None
            max_distance        = None

        cuda_params = self._create_params(
            positions, scales, quaternions, shs, densities,
            positions_grad, scales_grad, quaternions_grad, shs_grad, densities_grad,
            image, transmittance, T_sum, normals, bbox, depth, depth2, intersections, ids_weight, 
            accum_gradient, accumulated_scale_grad, accumulated_quat_grad, 
            weighted_accum_gradient, weighted_accum_scale_grad, 
            weighted_accum_quat_grad, radii, height, width, origins, directions,
            sel_rays_count, bg_color, max_distance
        )
        
        params = _LaunchParams(
            (self._forward_binding, self._backward_binding),
            cuda_params,
            sel_rays_count,
            image,
            transmittance,
            normals,
            bbox,
            depth,
            depth2,
            intersections,
            T_sum,
            positions_grad, scales_grad, quaternions_grad, shs_grad, densities_grad,
            max_distance
        )
        
        result = _LaunchRays.apply( 
            positions, scales, quaternions, shs, densities,
            params 
        )

        return result