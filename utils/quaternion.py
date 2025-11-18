from __future__ import annotations

from numpy.typing import NDArray
import torch
from torch import Tensor, tensor
import cupy as cp
from typing import Optional
from utils.utils import MathUtils as MU


class Quaternion:
    """To be more efficient, no OOP"""
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Do not initialize this class and use as namespace/struct instead")
    
    def __new__(cls, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0, device=None) -> MU.Float4:
        """
        Returns a new Float4 `Tensor`, NOT a `Quaternion` object!  
        Default Initialization (1,0,0,0) meaning no rotation
        """
        return MU.float4( w, x, y, z ) if device is None else MU.float4( w, x, y, z, device )
    
    @classmethod
    def rotate(cls, quat: Tensor|NDArray, point: Tensor|NDArray) -> Tensor|NDArray:
        """
        rotates a point using a quaternion:  

        DON'T USE THIS FUNCTION FOR OPERATIONS THAT REQUIRE CORRECT GRADIENTS, AUTOGRAD FAILS USING THIS METHOD!  
        INSTEAD USE
        ```python
        Quaternion.quaternions_to_rotation(quat) @ point
        ```
        IT'S SLOWER BUT THE GRADIENTS ARE CORRECT
        
        Args:
            quat (Tensor | NDArray): Must be a quaternion, shape (x, ..., 4)
            point (Tensor | NDArray): Can either be a quaternion OR a point of shape (x, ..., 3)

        Returns:
            Tensor|NDArray: rotated point as a Quaternion, shape (x,4)
        """
        return cls.multiply( cls.inverse(quat), point, quat ) 
    
    @classmethod
    def multiply(cls, *quaternions: Tensor|NDArray) -> Tensor|NDArray:
        """multiply multiple Quaternions"""
        _tmp = quaternions[0]
        for _q in quaternions[1:]:
            _tmp = cls._multiply(_tmp, _q)
        return _tmp
    
    @staticmethod
    def _multiply(q1: Tensor|NDArray, q2: Tensor|NDArray) -> Tensor|NDArray:
        """
        product of two Quaternions, shape (x, ..., 4):  
        t = r*s  

        (t0, t1, t2, t3) = (r0, r1, r2, r3) ✕ (s0, s1, s2, s3)  

        Is defined as:  
        
        t0 = (r0s0 - r1s1 - r2s2 - r3s3)  
        
        t1 = (r0s1 + r1s0 - r2s3 + r3s2)  
        
        t2 = (r0s2 + r1s3 + r2s0 - r3s1)  
        
        t3 = (r0s3 - r1s2 + r2s1 + r3s0)  
        
        https://danceswithcode.net/engineeringnotes/quaternions/quaternions.html
        
        Args:
            q1 (Tensor | NDArray): Must be a quaternion
            q2 (Tensor | NDArray): Can either be a quaternion OR a point of shape (x, ..., 3), assuming s0 = 0

        Returns:
            Tensor|NDArray: multiplied quaternion
        """
        _type = torch if isinstance(q1, Tensor) else cp
        if isinstance(q1, Tensor) and not isinstance(q2, Tensor):
            q2 = torch.as_tensor(q2, dtype=torch.float32, device=q2.device.id)
            
        kwargs = {  # stack along second axis
            "dim" if isinstance(q1, Tensor) else "axis": -1,
        }
        s0 = q2[...,0] if q2.shape[-1] == 4 else 0.0
        s1 = q2[...,1] if q2.shape[-1] == 4 else q2[...,0]
        s2 = q2[...,2] if q2.shape[-1] == 4 else q2[...,1]
        s3 = q2[...,3] if q2.shape[-1] == 4 else q2[...,2]
        
        return _type.stack(
            (
                q1[...,0] * s0 - q1[...,1] * s1 - q1[...,2] * s2 - q1[...,3] * s3, 
                q1[...,0] * s1 + q1[...,1] * s0 - q1[...,2] * s3 + q1[...,3] * s2, 
                q1[...,0] * s2 + q1[...,1] * s3 + q1[...,2] * s0 - q1[...,3] * s1, 
                q1[...,0] * s3 - q1[...,1] * s2 + q1[...,2] * s1 + q1[...,3] * s0, 
            ),
            **kwargs
        )
        
    @classmethod
    def from_matrix(cls, matrix: Tensor) -> tuple[Tensor, Quaternion]:
        """creates a size and Quaternion tuple given a certain wanted shape matrix
        
        args:
            matrix: must be of shape ( [x,] 3, 3 )
            
        returns:
            tuple with all sizes and all Quaternions ( shape ([x,]3) and ([x,]4) )
        """
        # extract lengths of vectors first and normalize matrix
        sizes = MU.length(matrix, dim=-2).reshape( *( i for i in matrix.shape[:-2] ), 1, 3 ) # torch.sqrt( torch.sum( matrix**2, dim=0 ) )
        matrix /= sizes

        # based on q_x
        _add_or_sub = tensor( [
            [ +1, +1, +1 ],
            [ +1, -1, -1 ],
            [ -1, +1, -1 ],
            [ -1, -1, +1 ]
        ], dtype=torch.float32, device=matrix.device )
        # TODO fix for multiple rotation matrices at once
        qs = torch.sqrt( 0.25 * (1 + torch.sum( _add_or_sub * torch.diagonal(matrix, dim1=-2, dim2=-1), dim=-1 ) ) )

        # set qs based on maximum absolute q
        max_q: int = torch.argmax(qs).item()
        match max_q:
            case 0:
                qs[1] = ( matrix[2,1] - matrix[1,2] ) / ( 4 * qs[0] )
                qs[2] = ( matrix[0,2] - matrix[2,0] ) / ( 4 * qs[0] )
                qs[3] = ( matrix[1,0] - matrix[0,1] ) / ( 4 * qs[0] )
            case 1:
                qs[0] = ( matrix[2,1] - matrix[1,2] ) / ( 4 * qs[1] )
                qs[2] = ( matrix[0,1] + matrix[1,0] ) / ( 4 * qs[1] )
                qs[3] = ( matrix[0,2] + matrix[2,0] ) / ( 4 * qs[1] )
            case 2:
                qs[0] = ( matrix[0,2] - matrix[2,0] ) / ( 4 * qs[2] )
                qs[1] = ( matrix[0,1] + matrix[1,0] ) / ( 4 * qs[2] )
                qs[3] = ( matrix[1,2] + matrix[2,1] ) / ( 4 * qs[2] )
            case 3:
                qs[0] = ( matrix[1,0] - matrix[0,1] ) / ( 4 * qs[3] )
                qs[1] = ( matrix[0,2] + matrix[2,0] ) / ( 4 * qs[3] )
                qs[2] = ( matrix[1,2] + matrix[2,1] ) / ( 4 * qs[3] )

        if torch.any(qs != qs):
            # prouces nans if this is the case
            raise ValueError("Can't create a Quaternion from a nontorthogonal matrix!")

        return sizes.squeeze(), qs.squeeze()

    @classmethod
    def quaternions_to_rotation(cls, quaternions: Tensor|NDArray, out: Tensor|NDArray = None) -> Tensor|NDArray:
        """
        converts a Tensor of quaternions into rotation matrices

        args:
            quaternions: must be of shape (..., 4)

        returns:
            new Tensor of rotation matrices with shape (..., 3, 3)
        """
        base_class = torch if isinstance(quaternions, Tensor) else cp
        # required for correct stacking for cupy and torch
        base_dim = { 'dim' if isinstance(quaternions, Tensor) else 'axis': -1 }
        # quaternion = [w, x, y, z]
        w = quaternions[..., 0].reshape( *quaternions.shape[:-1], 1 )
        x = quaternions[..., 1].reshape( *quaternions.shape[:-1], 1 )
        y = quaternions[..., 2].reshape( *quaternions.shape[:-1], 1 )
        z = quaternions[..., 3].reshape( *quaternions.shape[:-1], 1 )

        # rotations = base_class.stack([
        #     1 - 2 * (y*y + z*z),  2 * (x*y - w*z),        2 * (x*z + w*y),
        #     2 * (x*y + w*z),        1 - 2 * (x*x + z*z),  2 * (y*z - w*x),
        #     2 * (x*z - w*y),        2 * (y*z + w*x),        1 - 2 * (x*x + y*y),
        # ], **base_dim, out=out).reshape(*quaternions.shape[:-1], 3, 3)
        
        # same but with microoptimizations
        x_x = x*x
        x_y = x*y
        x_z = x*z
        x_w = x*w
        y_y = y*y
        y_z = y*z
        y_w = y*w
        z_z = z*z
        z_w = z*w
        
        rotations = base_class.stack([
            1 - 2 * (y_y + z_z),  2 * (x_y - z_w),        2 * (x_z + y_w),
            2 * (x_y + z_w),        1 - 2 * (x_x + z_z),  2 * (y_z - x_w),
            2 * (x_z - y_w),        2 * (y_z + x_w),        1 - 2 * (x_x + y_y),
        ], **base_dim, out=out).reshape(*quaternions.shape[:-1], 3, 3)
        
        return rotations.float()

    @classmethod
    def normalize(cls, quaternions: Tensor) -> Tensor:
        """should be called before using `Quaternion.quaternions_to_rotation()` otherwise the outcome might be unwanted"""
        # return quaternions * torch.rsqrt( torch.sum(quaternions*quaternions, axis=-1, keepdim=True) )
        return torch.nn.functional.normalize(quaternions, dim=-1)
    
    @classmethod
    def inverse(cls, quaternions: Tensor|NDArray) -> Tensor|NDArray:
        """Much more efficient for inverse rotations.  
        for Quaternion( w, x, y, z ), the inverse is Quaternion( w, -x, -y, -z )
        
        args:
            quaternions: must be of shape (..., 4)
        """
        inverted = -quaternions
        inverted[..., 0] *= -1
        return inverted
