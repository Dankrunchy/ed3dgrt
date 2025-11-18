from __future__ import annotations
import os
from utils import GPU, TensorChecker, TimeTracker, deprecated
from intersections import OptiXBinding, IntersectionTrace, RayLauncher, array_to_device_memory
from scene.dataset_readers import sceneLoadTypeCallbacks, SceneInfo
from scene.camera import MultiViewCamera
from scene import GaussianCloud
import torch
from torch import Tensor
from pathlib import Path
import json
import random
import warnings

from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from intersections.ray_launcher import ForwardTensors
    from scene.dataset_readers import CameraInfo
    from arguments import ModelParams
    from utils import MathUtils as MU


class Scene(TensorChecker):
    """Manages scene intersections and forwards"""
    
    def __init__(self, gaussian_cloud: GaussianCloud, model_path: str|Path = None, loaded_iter: int = 0, debug: bool = False,
                 torch_render_support: bool = False, **OPTIX_PREPROCESSOR_MAKROS):
        """Manages scene, i.e. the gaussian cloud, as well as the camera views and manages the OptiX interface

        Args:
            gaussian_cloud (GaussianCloud): all particles and training parameters.
            model_path (str | Path, optional): Path to directory storing all output files, such as model params, images and tensorboard logs.  
                Can also be used for loading a previously trained model. Defaults to None.
            loaded_iter (int, optional): for storing at which iteration the scene was loaded. Defaults to 0.
            debug (bool, optional): enables Tensor Tracker which is useful for ensuring Tensors don't get reallocated,  
                causing troubles within CUDA or Optix Kernels. Defaults to False.
            torch_render_support (bool, optional): uses deprecated torch renderer instead of OptiX (but still OptiX for finding intersections). Defaults to False.
        """
        super().__init__(DEBUG=debug, VERBOSE=False)
        
        self._cloud: GaussianCloud = gaussian_cloud
        
        self._intersection_trace: Optional[IntersectionTrace] = None
        
        # deprecated
        if torch_render_support:
            self._optix_binding: Optional[OptiXBinding] = OptiXBinding()
            self._optix_prepared = False
            self._OPTIX_PREPROCESSOR_MAKROS = OPTIX_PREPROCESSOR_MAKROS

        self.ray_launcher = RayLauncher(self, gaussian_cloud.is_training, **OPTIX_PREPROCESSOR_MAKROS)

        # buffers may need to be recreated when switching between cameras
        self.origin_ptr: int = 0
        self.dir_ptr:    int = 0
        
        # params required for training with loaded scenes, set by load_scene or manually
        self.model_path: Path = Path(model_path) if model_path else None
        self.loaded_iter: int = max(loaded_iter, 0)
        self.train_cameras: dict[float, MultiViewCamera] = {}
        self.test_cameras: dict[float, MultiViewCamera] = {}
        self.scene_info: SceneInfo = None
        # radius of cameras around center
        self.cameras_extent: float = 1.0
    
    @staticmethod
    def _searchForMaxIteration(folder: str|Path) -> int:
        """returns maximum iteration checkpoint of savefiles

        Args:
            folder (str | Path): path to folder

        Returns:
            int: maximum iteration found in foulder, if none are found then 0
        """
        try:
            saved_iters = [int(fname.split("_")[-1]) for fname in os.listdir( str(folder) )] or [0]
            return max(saved_iters)
        except NotADirectoryError:
            return -1
        except FileNotFoundError:
            return -1
        except Exception as e:
            warnings.warn(f"Encountered unexpected exception:\n{e}")
    
    def save(self, iteration: int):
        """Save gaussians to `point_cloud.ply` at specified folder

        Args:
            iteration (int): naming based on iteration
        """
        point_cloud_path = Path( self.model_path, f"point_cloud/iteration_{iteration}" )
        self.gaussian_cloud.save_ply( Path(point_cloud_path, "point_cloud.ply") )
    
    @classmethod
    def load_scene(cls, gaussian_cloud: GaussianCloud, args: ModelParams, load_iteration: int = 0, 
                   shuffle: bool = True, resolution_scales: list[float] = [ 1.0 ], 
                   normalize_scene=False, debug=False, debug_tensors=False,
                   **preprocessor_makros) -> Scene:
        """Creates Scene and Camera stores Camera Informations
        
        Args:
            gaussian_cloud (GaussianCloud): reference to empty or prefilled point cloud.
            args (ModelParams): model parameters, set by cmd line parser
            load_iteration (int, optional): Try loading model in `model_path` at iteration `load_iteration`.  
                If this value is negative, search for latest iteration. Defaults to 0.
                shuffle (bool, optional): shuffle cameras once upon loading. Defaults to True.
            resolution_scales (list[float], optional): List of camera scales which can be selected.  
                Contrary to GaussianSplatting, this acts as an multiplier on the resolution.  
                Better leave it at its default value. Defaults to `[ 1.0 ]`.

        Returns:
            Scene: newly created scene with OptiX interface ready for use
        """
        if load_iteration:
            if load_iteration < 0:
                loaded_iter = cls._searchForMaxIteration( Path(args.model_path, "point_cloud") )
            else:
                loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(loaded_iter))
        else: 
            loaded_iter = 0

        if loaded_iter < 0:
            raise FileNotFoundError(f"No model could be found under '{args.model_path}'")
        
        if Path(args.source_path, "sparse").exists():
            scene_info = sceneLoadTypeCallbacks["Colmap"](
                args.source_path, args.images, args.eval, debug=debug
            )
        elif Path(args.source_path, "transforms_train.json").exists():
            if "stanford_orb" in args.source_path:
                print("Found keyword stanford_orb, assuming Stanford ORB data set!")
                scene_info = sceneLoadTypeCallbacks["StanfordORB"](
                    args.source_path, args.white_background, args.eval, debug=debug
                )
            elif "Synthetic4Relight" in args.source_path:
                print("Found transforms_train.json file, assuming Synthetic4Relight data set!")
                scene_info = sceneLoadTypeCallbacks["Synthetic4Relight"](
                    args.source_path, args.white_background, args.eval, debug=debug
                )
            else:
                print("Found transforms_train.json file, assuming Blender data set!")
                scene_info = sceneLoadTypeCallbacks["Blender"](
                    args.source_path, args.white_background, args.eval, debug=debug,
                )
        elif Path(args.source_path, "inputs/sfm_scene.json").exists():
            print("Found sfm_scene.json file, assuming NeILF data set!")
            scene_info = sceneLoadTypeCallbacks["NeILF"](
                args.source_path, args.white_background, args.eval, debug=debug
            )
        else:
            assert False, "Could not recognize scene type!"

        # gaussian_cloud: GaussianCloud, model_path: str|Path = None, loaded_iter: int = -1):
        scene = cls( gaussian_cloud, args.model_path, loaded_iter, debug=debug_tensors, **preprocessor_makros )
        
        if not loaded_iter:
            # copy ply file to training output
            with ( open( scene_info.ply_path, 'rb' ) as src_file, 
                   open( Path(args.model_path, "input.ply"), 'wb' ) as dest_file ):
                dest_file.write( src_file.read() )
            
            # TODO is this camlist json really needed? -> yes, as long as it shall be contained in a single file only
            json_cams: list[dict] = []
            camlist: list[CameraInfo] = []
            
            if scene_info.test_cameras:
                camlist.extend( scene_info.test_cameras )
            
            if scene_info.train_cameras:
                camlist.extend( scene_info.train_cameras )

            for id, cam in enumerate(camlist):
                json_cams.append( MultiViewCamera.cameraInfo_to_JSON(id, cam) )

            with open( Path(scene.model_path, "cameras.json"), 'w' ) as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle( scene_info.train_cameras )  # Multi-res consistent random shuffling
            random.shuffle( scene_info.test_cameras  )  # Multi-res consistent random shuffling

        scene.cameras_extent = scene_info.nerf_normalization.get("radius", 1.0)

        if normalize_scene:
            # normalize by std 
            import numpy as np
            _std = np.max( np.std( scene_info.point_cloud.points, axis=0 ) )
            scene_info.point_cloud.points[...] /= _std
            
            for cam in scene_info.train_cameras:
                cam.T[...] /= _std

            if scene_info.test_cameras:
                for cam in scene_info.test_cameras:
                    cam.T[...] /= _std
                    
            scene.cameras_extent /= _std

        # Create MultiViewCameras per resolution
        print("Loading Cameras")

        # TODO load from json
        # with open( Path(scene.model_path, "cameras.json"), 'r' ) as file:
        #     json_cams = json.load(file)

        for resolution_scale in resolution_scales:
            # print(f"Loading Training Cameras at scale {resolution_scale}")
            scene.train_cameras[resolution_scale] = MultiViewCamera(scene_info.train_cameras, resolution_scale)
            # print(f"Loading Test Cameras at scale {resolution_scale}")
            if scene_info.test_cameras:
                scene.test_cameras[resolution_scale] = MultiViewCamera(scene_info.test_cameras, resolution_scale, to_device=False)

        scene.scene_info = scene_info
        return scene
    
    def get_train_cameras(self, resolution: float = 1.0) -> MultiViewCamera | None:
        return self.train_cameras.get(resolution)
    
    def get_test_cameras(self, resolution: float = 1.0) -> MultiViewCamera | None:
        return self.test_cameras.get(resolution)
    
    @property
    def intersection_trace(self) -> IntersectionTrace:
        return self._intersection_trace
    
    @property
    def gaussian_cloud(self) -> GaussianCloud:
        return self._cloud
    
    @deprecated(-2)
    def reset(self):
        """Called before (torch) render trace is started, this can be used to (re)set some variables that are not accessible from the render call 
        """
        if self._intersection_trace is not None:
            self._intersection_trace.reset_unique_ids_weight()

    @deprecated(-2)
    def _create_trace(self, height: int, width: int, origins: Tensor, directions: Tensor, trace_depth: int = 4, 
                      use_optix = True, force_rebuild = False, **kwargs) -> IntersectionTrace:
        """allocates memory for the following get_intersections calls
        if a rebuild is required then reallocate based on requirements.
        Reserve enough space for a single ray hitting every object twice! (if `trace_all`)
        args:
            origins: tensor from which the width and height can be extracted or the allocated data can be used for the 
                Trace itself. This is only useful if rays have to be altered externally
            
            directions: same as origins but for the ray direction

            trace_depth: if True then reserve enough space for a single ray hitting every object twice. This implicitly negates the
                tensor reuse of origins and directions and a new tensor will be created.
                If trace_depth is an int, allocate exact amount

            use_optix: reduces memory footprint of the `IntersectionTrace`
        """
        max_intersections = max(int(trace_depth), 1)

        if (not self._intersection_trace or self._intersection_trace.width != width or 
            self._intersection_trace.height != height or self._intersection_trace.max_depth < max_intersections
            or (not self._intersection_trace.has_overflow and not use_optix) or force_rebuild ):
            # reallocate buffers
            if self._intersection_trace:
                # free memory
                del self._intersection_trace
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            # TODO check if reusing buffer is wanted
            _rays = (None, None)
            self._intersection_trace = IntersectionTrace(height, width, max_intersections, GPU, *_rays, use_optix)
            self._optix_prepared = False
        else:
            self._intersection_trace.reset_trace(max_intersections)
        #     if origins.data_ptr() != self.origin_ptr or directions.data_ptr() != self.dir_ptr:
        #         # new camera object
        #         self._optix_prepared = False
        
        # self.origin_ptr = origins.data_ptr()
        # self.dir_ptr    = directions.data_ptr()
        
        return self._intersection_trace
    
    @deprecated(-2)
    def get_intersections(self, image: Tensor, height: int, width: int, origins: Tensor, directions: Tensor, trace_from_distance: Tensor,
                          selected_rays: Tensor|None, sel_rays_count: int, bg_color: MU.Float3|None, trace_depth: int = 4,
                          allow_negative_distances: bool=True, **kwargs) -> IntersectionTrace:
        """returns reference to stored IntersectionTrace containing all necessary information for rendering with pytorch

        Args:
            origins (Tensor): Image tensor (height*width, 3).
            height (int): image height
            width (int): image width
            origins (Tensor): Tensor with all ray origins. The memory address should preferably stay the same for all calls.
            directions (Tensor): Tensor with all ray directions. The memory address should preferably stay the same for all calls.
            sel_rays_count (int): Normally this value should be the same as `width*height`, if it's smaller, then it is assumed that stochastic sampling is used.
            bg_color (Float3): float3 that is background color.
            trace_depth (int, optional): Exact buffer size definition, i.e. how many intersections per trace call can be stored. Defaults to 4.
            allow_negative_distances (bool, optional): If an intersection can be behind the origin. This should be False for the first call, and True for all else. Defaults to True.

        Returns:
            IntersectionTrace: Contains all information one needs for rendering.
        """
        def prepare_BVH(optix_binding: OptiXBinding):
            # copied from RayLauncher, it's not pretty but I don't have time rn
            if not self.gaussian_cloud.vertices_set:
                if not self.gaussian_cloud.is_training:
                    # normalize quaternions once for BVH building and rendering, no changes after that
                    self.gaussian_cloud.normalize_quaternions()
                
                requires_rebuild = self.gaussian_cloud.requires_rebuild
                vertices = self.gaussian_cloud.get_bbs()
                if requires_rebuild:
                    self.gaussian_cloud.reset_rebuild_counter()

                fast_build = False # self._training
                gas_handle = optix_binding.build_acceleration_structure( optix_binding.ctx, vertices, 
                                                                                    not requires_rebuild, fast_build=fast_build )
                
                optix_binding.gas_handle = gas_handle

                # not pretty but fast
                self.ray_launcher._opt_trav_handle = gas_handle
                self.ray_launcher._forward_binding.gas_handle = gas_handle
                self.ray_launcher._backward_binding.gas_handle = gas_handle

                # free memory of vertices as fast as possible
                self.gaussian_cloud.free_bbs()

        # reserve enough space for a single ray hitting every object twice! (if wanted)
        # this will be very memory intensive though if there are lots of objects and many pixels!
        intersections = self._create_trace(height, width, origins, directions, trace_depth, True, **kwargs)
        # torch.cuda.synchronize(GPU)
        
        # prepare OptiX
        op = self._optix_binding
        op.compile(
            for_torch=True,
            BUFFER_SIZE = max( 1, int(trace_depth) ),
            TRIANGLES_PER_OBJECT = self.gaussian_cloud.TRIANGLES_PER_OBJECT,
            **self._OPTIX_PREPROCESSOR_MAKROS
        )  # will do nothing after the first time (if arguments are same)
        if not self._optix_prepared: 
            # NOTE For secondary rays the origins and directions vector should be a separate vector (use trace!)
            op.prepare_pipeline( max( 1, int(trace_depth) ) ) # will do (basically) nothing if the camera sensor size hasn't changed
            op.prepare_sbt()
            self._optix_prepared = True
        prepare_BVH(op)
            
        with torch.no_grad():                
            tdm = array_to_device_memory
            params: list[tuple[str, str, int]] = [
                # ray information
                ( 'u8', 'origins',          tdm(origins)    ),
                ( 'u8', 'directions',       tdm(directions) ),
                ( 'u8', 't_min',            tdm(trace_from_distance) ),

                # intersection information
                ( 'u8', 'primitive_ids',    tdm(intersections.primitive_ids) ),
                # ( 'u8', 'intersections',    tdm(intersections.intersections) ),
                ( 'u8', 'distances',        tdm(intersections.distances)     ),
                ( 'u8', 'masks',            tdm(intersections.masks)         ),

                # optix information
                ( 'u8', 'trav_handle',      op.gas_handle )
            ]

            # fills trace_from_distance for next round
            op.launch(params, sel_rays_count)
            
            # intersections everywhere where primitive_id != -1
            # TimeTracker.start_tracking("optix_ids")
            
            # for i in range( int(trace_depth) ):
            #     intersections.increase_mask( ( intersections.primitive_ids[:,:,i] != -1 ).int() )
            # does the same but slightly faster
            # NOTE this is now done in optix
            # intersections.increase_mask( torch.sum( ( intersections.primitive_ids != -1 ).int(), dim=2 ) )
            
            # intersections.calc_unique_ids( self._cloud.total_gaussians )
            
            # TimeTracker.stop_tracking("optix_ids")
        
            orgs = origins.reshape(-1,1,3)[:sel_rays_count]
            dirs = directions.reshape(-1,1,3)[:sel_rays_count]

        # set intersections to where maximum density would be
        # clone() unfortunately required for autograd
        distances = self.gaussian_cloud.maximum_response_distance( 
            orgs, dirs, intersections.primitive_ids.reshape(-1, trace_depth)[:sel_rays_count].clone(), intersections.unique_ids
        )
        if not allow_negative_distances:
            distances = torch.clamp(distances, 0)

        # keep calculated distance of mesh for further calculations
        # intersections.distances[...] = distances.reshape(height, width, -1)[...]
        intersections.intersections = orgs + torch.nan_to_num(distances, 0, 0, 0).unsqueeze(-1)[:sel_rays_count] * dirs

        # intersections.intersections = orgs + distances.unsqueeze(-1) * dirs
        
        # If Calculation is done in optix
        # intersections.intersections = intersections.intersections.reshape(-1, trace_depth, 3)[:sel_rays_count]
        
        # torch.cuda.synchronize(GPU)

        return intersections

    def render_image(self, image: Tensor, transmittance: Tensor, normals: Tensor, bbox: Tensor, 
                     depth: Tensor, depth2: Tensor, intersections: Tensor, ids_weight: Tensor,
                     weighted_accum_gradient: Tensor, weighted_accum_scale_grad: Tensor,
                     weighted_accum_quat_grad: Tensor, radii: Tensor,
                     height: int, width: int, origins: Tensor, directions: Tensor, 
                     sel_rays_count: int, bg_color: MU.Float3, trace_depth: int = 16, 
                     training: bool = True) -> ForwardTensors:
        """fills all tensors given up to `ids_weight`. These have to be preallocated!
        NOTE: This is not pretty and should be hidden inside RayLauncher.

        Args:
            image (Tensor): Will be filled with the rendered image. Float32 tensor of shape (height * width, 3)
            transmittance (Tensor): Remaining transmittance after render. Prefilled with 1. Float32 tensor of shape (height * width)
            normals (Tensor): Will be filled with pseudonormals. Float32 tensor of shape (height * width, 3)
            bbox (Tensor): Will be filled with visual representation of the bounding box. Float32 tensor of shape (height * width, 3)
            depth (Tensor): Will be filled with pseudodepth/distance to 'surface'. Float32 tensor of shape (height * width)
            depth2 (Tensor): Will be filled with squared pseudodepth/distance to 'surface'. Float32 tensor of shape (height * width)
            intersections (Tensor): Will be filled with to float converted amount of intersections per ray. Float32 tensor of shape (height * width)
            ids_weight (Tensor): Will be filled with weight=transmittance*alpha per object. Float32 tensor of shape (amount of gaussians, )
            weighted_accum_gradient (Tensor): Will be filled with alpha blended representation of accumulated position gradient.
                Useful for identifying issues during training. Float32 tensor of shape (height * width, )
            radii (Tensor): Will be filled with approximation of screen size using amount of intersections. Float32 tensor of shape (amount of gaussians, )
            height (int): height height 
            width (int): width width 
            origins (Tensor): tensor of camera origins for each pixel. Should be (0,0,0) if no depth of field is wanted. Float32 tensor of shape (height * width, 3)
            directions (Tensor): tensor of camera ray directions for each pixel. Float32 tensor of shape (height * width, 3)
            sel_rays_count (int): Amount of selected pixels for rendering. This will NOT be height * width when using stochastic sampling.
            bg_color (MU.Float3): Simple RGB tensor with 3 floats between 0.0 and 1.0 defining the background color.
            trace_depth (int, optional): Amount of intersections to trace per OptiX Trace. Can't be more than 16 and will most likely be the fastest option (see 3DGRT). Defaults to 16.
        """
        self.ray_launcher.set_trace_depth(trace_depth)
        
        # ONLY FOR DEBUGGING/VISUALIZATIONS during training
        if training:
            accumulated_grad = self._cloud.xyz_gradient_accum[:self._cloud.active_gaussians] / self._cloud.denom[:self._cloud.active_gaussians]
            accumulated_grad[ accumulated_grad.isnan() ] = 0.0
            
            accumulated_scale_grad = self._cloud.scale_gradient_accum[:self._cloud.active_gaussians] / self._cloud.denom[:self._cloud.active_gaussians]
            accumulated_scale_grad[ accumulated_scale_grad.isnan() ] = 0.0
            
            accumulated_quat_grad = self._cloud.quat_gradient_accum[:self._cloud.active_gaussians] / self._cloud.denom[:self._cloud.active_gaussians]
            accumulated_quat_grad[ accumulated_quat_grad.isnan() ] = 0.0
        else:
            accumulated_grad        = None
            accumulated_scale_grad  = None
            accumulated_quat_grad   = None
            
        # fills image, transmittance, normals, depth, 
        return self.ray_launcher(
            image, transmittance, normals, bbox, 
            depth, depth2, intersections, ids_weight,
            accumulated_grad, accumulated_scale_grad, accumulated_quat_grad, weighted_accum_gradient, 
            weighted_accum_scale_grad, weighted_accum_quat_grad,
            radii, height, width, origins, directions, 
            sel_rays_count, bg_color
        )