from __future__ import annotations
from utils import TensorChecker
import torch
from torch import Tensor, tensor
from typing import Optional, TYPE_CHECKING


class IntersectionTrace(TensorChecker):
    """
    DEPRECATED
    
    stores all the data that a single `Intersection` for the entire scene class Stores in a more efficient Torch Tensor.
    This has the benefit of using optimized numpy syntax for accessing individual values for the entire frame.
    
    This will take up a LOT of memory if not initialized carefully!
    """
    def __init__(self, height: int, width: int, depth: int=1, device: Optional[torch.device] = None,
                 origins: Optional[Tensor] = None, directions: Optional[Tensor] = None, use_optix = True, debug: bool = False) -> None:
        """
        args:  
            `depth`: for how many passes values are stored

            `origins`: if given use this as the reference for self.ray_origins, shape should be (depth, width, height, 3)

            `directions`: if given use this as the reference for self.ray_directions, shape should be (depth, width, height, 3)
            
            debug (bool, optional): Enables tensor tracking. Defaults to False.
        """
        super().__init__(DEBUG=debug, VERBOSE=False)
        # we store one additional depth, so that the Intersection calculation can have an "overflow" without causing errors
        # this eliminates the need to perform time intensive checks on the cost of memory
        shape = ( height, width, depth+1 if not use_optix else depth ) 
        self.has_overflow = not use_optix

        self.device: torch.device = device

        # self.primitive_ids: Tensor[torch.int32]         = torch.empty(shape,            dtype=torch.int32,   device=device)
        self.primitive_ids: Tensor[torch.int32]         = torch.full(shape, -1,           dtype=torch.int32,   device=device, requires_grad=False)
        # has to be recalculated with self.calc_unique_ids()
        self.unique_ids: Tensor[torch.int32]   = None
        # self.ids_weight: Tensor[torch.float32] = None
        self.ids_count:  Tensor[torch.int32]   = None    
        
        # required for sorting based on depth (if depth = 1 not required) (unless sorting is done by OptiX)
        self.distances: Tensor[torch.float32]           = torch.full(shape, torch.inf,  dtype=torch.float32, device=device)
        # to be used for recalculated distance (since distance contains backface distance)
        # self.tmp_distances: Tensor                      = torch.full(shape, torch.inf,  dtype=torch.float32, device=device)
        self.intersections: Tensor[torch.float32]       = torch.empty((*shape, 3),      dtype=torch.float32, device=device)
        
        # self.ray_origins: Tensor[torch.float32]         = torch.empty((*shape, 3),      dtype=torch.float32, device=device)
        # self.ray_directions: Tensor[torch.float32]      = torch.empty((*shape, 3),      dtype=torch.float32, device=device)

        # self.normals: Tensor[torch.float32]             = torch.empty((*shape, 3),      dtype=torch.float32, device=device)
        # which depth passes are filled (has to be int32 to be used for indexing)
        self.masks: Tensor[torch.int32]                 = torch.zeros((height, width),  dtype=torch.int32,   device=device, requires_grad=False)
    
        # for checking if still partially empty
        self.max_depth: int = depth
        self.width: int = width
        self.height: int = height
        # for torch.minimum comparisons
        self._max_depth_tensor: Tensor[torch.int32]     = tensor(depth, dtype=torch.int32, device=device)
        # utilities for sort()
        self._reshaper_indices = depth * torch.arange(width*height, dtype=torch.int32, device=device).reshape(height, width)

    def calc_unique_ids(self, total_gaussians: int):
        """gets unique ids from all intersected ones, can be used to speed up some calculations

        Args:
            total_gaussians (int): used to initialize self.unique_ids_count, which can then be used for densification
        """
        self.unique_ids, counts = torch.unique( self.primitive_ids, return_counts=True )

        # remove -1 FIXME leads to issues down the line since too many rays will return -1
        # if self.unique_ids[0] == -1:
        #     self.unique_ids = self.unique_ids[1:]
        #     counts          = counts[1:]
        
        if self.ids_weight is None or self.ids_weight.shape[0] < total_gaussians:
            self.ids_weight = torch.zeros( total_gaussians, dtype=torch.float32, device=self.masks.device )
            self.ids_count  = torch.zeros( total_gaussians, dtype=torch.float32, device=self.masks.device )

        # add counts to position in unique_ids_count
        # self.unique_ids_count[ self.unique_ids ] += counts            
    
    def reset_unique_ids_weight(self):
        """Should be called whenever this array was used in an operation"""
        try:
            self.ids_weight[...] = 0.0
        except:
            pass

    @torch.no_grad()
    def flattened_mask(self, subtract: int = 0) -> Tensor:
        """use this to index a (flattened) Tensor with masks
        Usage:
        ```self.distances.flatten()[self.flattened_mask] = ...

        self.intersections.reshape(-1,3)[self.flattened_mask] = ...
        """
        _flat_mask = self._reshaper_indices + (self.masks-subtract)

        return _flat_mask.flatten()
    
    @torch.no_grad()
    def flatten_indices(self, indices: Tensor) -> Tensor:
        """assumes indices to be of shape `(height, width)` where the index references the depth value"""

        _tmp = self._reshaper_indices + indices 
        return _tmp.flatten()

    @torch.no_grad()
    def increase_mask(self, values: Tensor):
        # mask must only have a maximum value of depth-1, last buffer is a "trash slot"
        self.masks = torch.minimum( self._max_depth_tensor, self.masks+values, out=self.masks )
    
    @torch.no_grad()
    def get_traced_max_depth(self) -> int:
        return torch.max(self.masks).item()

    @torch.no_grad()
    def reset_trace(self, depth: int):
        """prepare class for a new call -> `masks` and `distances[0]` are reset
        depth shows how many layers are actually used (required for `increase_mask`)"""
        self.masks.fill_(0).detach_()
        self.primitive_ids.fill_(-1).requires_grad_(False)
        self.distances.fill_(torch.inf).detach_()
        self._max_depth_tensor.fill_(depth).detach_()
        # reset gradients
        self.distances = self.distances.detach().contiguous()
        self.intersections = self.intersections.fill_(-1).detach().contiguous()
        # self.normals = self.normals.detach()

    def sort(self):
        """sort all arrays based on distance"""
        # if single pass only it's already "sorted" i.e. minimum distance at first pass
        if self._max_depth_tensor.item() == 1:
            return
        
        _sorted_args = torch.argsort(self.distances, dim=2)
        # shape = self.distances.shape

        # FIXME using gather wherever possible (is faster!)
        with torch.no_grad():
            # retrieved by optix
            self.primitive_ids[...] = self.primitive_ids.   gather(2, _sorted_args)[...]
        self.distances[...]         = self.distances.       gather(2, _sorted_args)[...]

        # using indices
        # print(_sorted_args)
        # indexing for sorting with argsort only works properly with flat arrays, so we calculate those indices if they were flattened
        # outermost indexing
        _sorted_args *= self.width * self.max_depth
        # print(_sorted_args)
        # 2nd layer indexing
        _sorted_args += self._reshaper_indices
        # print(_sorted_args)
        # last layer
        _sorted_args = _sorted_args.flatten()
        # self.primitives = self.primitives.flatten()[_sorted_args.detach().cpu().numpy()].reshape(self.primitives.shape)
        # self.primitive_ids: Tensor[torch.int32]         = self.primitive_ids.flatten()[_sorted_args].reshape(self.primitive_ids.shape)
        # self.distances: Tensor[torch.float32]           = self.distances.flatten()[_sorted_args].reshape(self.distances.shape)
        self.intersections: Tensor[torch.float32]       = self.intersections.reshape(-1,3)[_sorted_args].reshape(self.intersections.shape)
        # self.ray_origins: Tensor[torch.float32]         = self.ray_origins.reshape(-1,3)[_sorted_args].reshape(self.ray_origins.shape)
        # self.ray_directions: Tensor[torch.float32]      = self.ray_directions.reshape(-1,3)[_sorted_args].reshape(self.ray_directions.shape)
        # self.normals: Tensor[torch.float32]             = self.normals.reshape(-1,3)[_sorted_args].reshape(self.normals.shape)
