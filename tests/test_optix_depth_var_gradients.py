"""
Does the same as test_gradient.py but calculates the gradients using Optix
"""
from unittest import TestCase
from arguments import OptimizationParams
import argparse
from scene import GaussianCloud, Scene
from utils import MathUtils as MU, Quaternion, GPU, TimeTracker as TT

import torch
from typing import Callable
from functools import wraps


def print_wrap(func: Callable) -> Callable:
    """Creates `print` boundaries and sets up gaussians required
    for test.

    Args:
        func (Callable): test function to be wrapped

    Returns:
        Callable: wrapped function
    """
    @wraps(func)
    def _inner(*args, **kwargs):
        print(func.__name__)
        # setup class
        TestOptixDepthVarGradients.set_up_class(args[0])
        results = func(*args, **kwargs)
        print('#'*150 + '\n')
        return results
    return _inner
    

class TestOptixDepthVarGradients(TestCase):
    """
    Perform Unit-tests for Date
    """        
    def set_up_class(self) -> None:
        """set up basic GaussianCloud and backprop necessities"""
        self.g_count = 2
        g = self.g_count
        self.cloud = GaussianCloud(self.g_count, train=True, debug=False)
        self.cloud.active_sh_degree = 3
        
        self.cloud.add_gaussian(
            MU.float3( -0.3, 0, .1 ), # MU.float3( -2.5,2,2.5 ),
            MU.float3( 0.5, 0.6, 0.6 ),
            # Quaternion.normalize( Quaternion(1,1,0,1) ), # small offset for x-axis gradient whenever x-rotation is enabled, why, the rest is fine
            Quaternion.normalize( Quaternion(1,0,0,1) ),
            MU.float3( 1,0.6,0 ), # yellow
            0.5
        )
        # second gaussian behind first one to test gradient for multiple steps
        self.cloud.add_gaussian(
            MU.float3( 0.2, 2, 0.3 ),
            MU.float3( 0.3, 0.7, 0.4 ),
            Quaternion.normalize( Quaternion(1,1,1,1) ),
            MU.float3( 0,1,0 ), # green
            0.9
        )

        opt, nmsp = self.setup_args()
        self.cloud.training_setup( opt.extract(nmsp) )
        
        self.org      = MU.float3(0,-3,0).reshape(1,3)
        self.view_dir = MU.normalize( MU.float3(0, 1, 0) ).reshape(1,3)
        
        self.loss_fn      = torch.nn.functional.l1_loss
        self.target_pixel = MU.float3( 0,0,0.4 ) # dark blue
        
        # in Equations 'm'
        self.min_alpha_log = torch.log( MU.float1(0.01) )
    
    def render_torch(self, mod_depth_var = False) -> tuple[MU.Float1, MU.Float3, MU.Float1, MU.Float1, MU.Float1, MU.Float3]:
        """renders only one pixel using `self.view_dir`.
        Based on the original python forward render. Used to retrieve gradient using autograd.
        
        Returns: tuple[loss, pixel color, transmission, alpha, distance, rgb]
        """
        # We know there is an intersection with the both gaussian because we've set it so
        
        ids = torch.tensor([[0,1]], dtype=torch.int32, device=GPU)
        dist = self.cloud.maximum_response_distance( 
            self.org,
            self.view_dir,
            ids
        )
        # DON'T USE Quaternion.rotate, IT SCREWS UP THE GRADIENTS
        # o_g = (1/self.cloud.sizes) * Quaternion.rotate( Quaternion.inverse(self.cloud.quaternions), self.cloud.positions - self.org )[..., 1:4]
        # d_g = (1/self.cloud.sizes) * Quaternion.rotate( Quaternion.inverse(self.cloud.quaternions), self.view_dir )[..., 1:4]
        
        o_g = (1/self.cloud.scales).reshape(-1,3,1) * torch.bmm( Quaternion.quaternions_to_rotation(Quaternion.inverse(self.cloud.quaternions)), (self.cloud.positions - self.org).reshape(-1,3,1) )
        d_g = (1/self.cloud.scales).reshape(-1,3,1) * torch.bmm( Quaternion.quaternions_to_rotation(Quaternion.inverse(self.cloud.quaternions)), torch.stack([self.view_dir]*ids.flatten().shape[0]).reshape(-1,3,1) )
        
        dist2 = ( dist + torch.sqrt( 
            dist**2 - (( torch.sum(o_g*o_g, dim=1) + 
                       2*(self.min_alpha_log - 
                          torch.log(self.cloud.densities)) 
                      ) / torch.sum(d_g*d_g, dim=1)).reshape(1,-1) # one ray
        ) )
        
        ints = self.org.reshape(-1,1,3) + dist.reshape(1,-1,1) * self.view_dir.reshape(-1,1,3)
        
        alpha = self.cloud.particle_response_density( ints, ids )
        rgb = self.cloud.particle_response_albedo( ids, self.view_dir )
        
        transmission = MU.float1( 1.0 )
        img_rgb      = MU.float3( 0,0,0 )
        depth        = MU.float1(0.0)
        depth2       = MU.float1(0.0)
        
        for i in range(2): # 2 intersections
            weight   = (transmission * alpha[:,i]).squeeze()
            img_rgb += weight * rgb[:,i].squeeze()
            depth   += weight * dist[:,i].squeeze()
            if mod_depth_var:
                depth2  += weight * (dist2[:,i] ** 2).squeeze() # modified depth var
            else:
                depth2  += weight * (dist[:,i] ** 2).squeeze() # regular depth var
            
            transmission = transmission * ( 1.0 - alpha[:,i] )
        
        depth_var = depth2 - depth.square()
        
        # calculate gradient
        loss = self.loss_fn( depth_var, torch.zeros_like(depth_var) )
        loss.backward()
        
        return loss, img_rgb, transmission, alpha, dist, rgb
    
    @staticmethod
    def setup_args():
        parser = argparse.ArgumentParser()
        opt = OptimizationParams(parser)
        nmsp = parser.parse_args([
            "--position_lr_init=1.0",
            "--scaling_lr=1.0",
            "--rotation_lr=1.0",
            "--albedo_lr=1.0",
            "--opacity_lr=1.0",
            "--sh_lr=1.0",
        ])
        return opt, nmsp
    
    def render_optix(self, mod_depth_var = False) -> MU.Float1:
        """
        Renders one pixel using Optix and calculates gradients (putting them)
        into `self.cloid.<tensor>.grad`
        
        Returns: Loss tensor
        """
        # Reset all gradients 
        self.set_up_class()

        scene = Scene( self.cloud, DEPTH_VAR_MOD=mod_depth_var, PRECISE_TAU=True, D_VAR_POS=True, D_VAR_SCALE=True, D_VAR_QUATERNION=True, D_VAR_DENSITY=True )
        scene.cameras_extent = 0.0
        
        # only one pixel is rendered
        img_rgb      = MU.float3(0,0,0)

        # not required for tests, but for call
        transmission = MU.float1(1.0)
        normals      = MU.float3(0,0,0)
        bbox         = MU.float3(0,0,0)
        depth        = MU.float1(0.0)
        depth2       = MU.float1(0.0)
        intersects   = MU.float1(0.0) # TODO remove me
        ids_weight   = self.cloud.ids_weight

        img_rgb, transmission, normals, bbox, depth, depth2, intersects, *args = scene.render_image( 
            img_rgb, transmission, normals, bbox,
            depth, depth2, intersects, ids_weight, self.cloud.xyz_gradient_accum, self.cloud.scale_gradient_accum, self.cloud.quat_gradient_accum,
            self.cloud.max_radii2D,
            1, 1, self.org, self.view_dir, 
            1, bg_color = None, trace_depth = 16 )
        
        # calculate gradient
        depth_var = depth2 - depth.square()
        
        loss = self.loss_fn( depth_var, torch.zeros_like(depth_var) )
        loss.backward()
        return loss, img_rgb, transmission

    @print_wrap
    def test_pos_gradient(self):
        """calculate position gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render_torch()
        # print(loss)
        
        print("Autograd")
        autograd_pos = self.cloud._positions.grad.clone()
        print(autograd_pos)
        # print(self.cloud._sizes.grad)
        # print(self.cloud._quaternions.grad)
        
        print("Optix")
        op_loss, op_img_rgb, op_transmission = self.render_optix()

        self.assertAlmostEqual(loss.item(), op_loss.item(), delta=5e-4)

        dL_dp = self.cloud._positions.grad.clone()
        print(dL_dp)

        for i in range( autograd_pos.flatten().shape[0] ):
            self.assertAlmostEqual( autograd_pos.flatten()[i], dL_dp.flatten()[i], delta=5e-4 )
    
    @print_wrap
    def test_scale_gradient(self):
        """calculate size gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render_torch()
        # print(loss)
        
        print("Autograd")
        autograd_size = self.cloud._scales.grad.clone()
        print(autograd_size)
        # print(self.cloud._quaternions.grad)
        
        print("Optix")
        op_loss, op_img_rgb, op_transmission = self.render_optix()

        self.assertAlmostEqual(loss.item(), op_loss.item(), delta=5e-4)
        
        dL_ds = self.cloud._scales.grad.clone()
        print(dL_ds)

        for i in range( autograd_size.flatten().shape[0] ):
            self.assertAlmostEqual( autograd_size.flatten()[i], dL_ds.flatten()[i], delta=1e-3 )
            
    @print_wrap
    def test_quaternion_gradient(self):
        """calculate quaternion gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render_torch()
        # print(loss)
        
        print("Autograd")
        autograd_quat = self.cloud._quaternions.grad.clone()
        print(autograd_quat)
        
        print("Optix")
        op_loss, op_img_rgb, op_transmission = self.render_optix()

        self.assertAlmostEqual(loss.item(), op_loss.item(), delta=5e-4)
        
        dL_dq = self.cloud._quaternions.grad.clone()
        print(dL_dq)

        for i in range(4):
            self.assertAlmostEqual( autograd_quat.flatten()[i], dL_dq.flatten()[i], delta=5e-4 )
            
    @print_wrap
    def test_density_gradient(self):
        """calculate quaternion gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render_torch()
        # print(loss)
        
        print("Autograd")
        autograd_dens = self.cloud._densities.grad.clone()
        print(autograd_dens)
        
        print("Optix")
        op_loss, op_img_rgb, op_transmission = self.render_optix()

        self.assertAlmostEqual(loss.item(), op_loss.item(), delta=5e-4)

        dL_ddens = self.cloud._densities.grad.clone()
        print(dL_ddens)

        for i in range( autograd_dens.flatten().shape[0] ):
            self.assertAlmostEqual( autograd_dens.flatten()[i], dL_ddens.flatten()[i], delta=1e-4 )


    @print_wrap
    def test_pos_gradient_mod(self):
        """calculate position gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render_torch(mod_depth_var=True)
        # print(loss)
        
        print("Autograd")
        autograd_pos = self.cloud._positions.grad.clone()
        print(autograd_pos)
        # print(self.cloud._sizes.grad)
        # print(self.cloud._quaternions.grad)
        
        print("Optix")
        op_loss, op_img_rgb, op_transmission = self.render_optix(mod_depth_var=True)

        self.assertAlmostEqual(loss.item(), op_loss.item(), delta=5e-4)

        dL_dp = self.cloud._positions.grad.clone()
        print(dL_dp)

        for i in range( autograd_pos.flatten().shape[0] ):
            self.assertAlmostEqual( autograd_pos.flatten()[i], dL_dp.flatten()[i], delta=5e-4 )
    
    @print_wrap
    def test_scale_gradient_mod(self):
        """calculate scale gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render_torch(mod_depth_var=True)
        # print(loss)
        
        print("Autograd")
        autograd_size = self.cloud._scales.grad.clone()
        print(autograd_size)
        # print(self.cloud._quaternions.grad)
        
        print("Optix")
        op_loss, op_img_rgb, op_transmission = self.render_optix(mod_depth_var=True)

        self.assertAlmostEqual(loss.item(), op_loss.item(), delta=5e-4)
        
        dL_ds = self.cloud._scales.grad.clone()
        print(dL_ds)

        for i in range( autograd_size.flatten().shape[0] ):
            self.assertAlmostEqual( autograd_size.flatten()[i], dL_ds.flatten()[i], delta=1e-3 )
            
    @print_wrap
    def test_quaternion_gradient_mod(self):
        """calculate quaternion gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render_torch(mod_depth_var=True)
        # print(loss)
        
        print("Autograd")
        autograd_quat = self.cloud._quaternions.grad.clone()
        print(autograd_quat)
        
        print("Optix")
        op_loss, op_img_rgb, op_transmission = self.render_optix(mod_depth_var=True)

        self.assertAlmostEqual(loss.item(), op_loss.item(), delta=5e-4)
        
        dL_dq = self.cloud._quaternions.grad.clone()
        print(dL_dq)

        for i in range(4):
            self.assertAlmostEqual( autograd_quat.flatten()[i], dL_dq.flatten()[i], delta=5e-4 )
            
    @print_wrap
    def test_density_gradient_mod(self):
        """calculate density gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render_torch(mod_depth_var=True)
        # print(loss)
        
        print("Autograd")
        autograd_dens = self.cloud._densities.grad.clone()
        print(autograd_dens)
        
        print("Optix")
        op_loss, op_img_rgb, op_transmission = self.render_optix(mod_depth_var=True)

        self.assertAlmostEqual(loss.item(), op_loss.item(), delta=5e-4)

        dL_ddens = self.cloud._densities.grad.clone()
        print(dL_ddens)

        for i in range( autograd_dens.flatten().shape[0] ):
            self.assertAlmostEqual( autograd_dens.flatten()[i], dL_ddens.flatten()[i], delta=1e-4 )
