from unittest import TestCase
from arguments import OptimizationParams
import argparse
from scene import GaussianCloud
from utils import MathUtils as MU, Quaternion, GPU, TimeTracker as TT
from functools import wraps

import torch
import numpy as np
from typing import Callable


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
        TestGradients.set_up_class(args[0])
        results = func(*args, **kwargs)
        print('#'*150 + '\n')
        return results
    return _inner
    

class TestGradients(TestCase):
    """
    Perform Unit-tests for Gradient components
    """        
    def set_up_class(self) -> None:
        """set up basic GaussianCloud and backprop necessities"""
        self.g_count = 1
        g = self.g_count
        self.cloud = GaussianCloud(self.g_count)
        
        self.cloud.add_gaussian(
            MU.float3( -0.2, 3, 0.3 ), # MU.float3( -2.5,2,2.5 ),
            MU.float3( 2,1,2 ),
            Quaternion.normalize( Quaternion(1,0,1,1) ),
            MU.float3( 1,1,0 ), # yellow
            0.5
        )
        opt, nmsp = self.setup_args()
        self.cloud.training_setup( opt.extract(nmsp) )
        
        self.org      = MU.float3(0,-1,0).reshape(1,3)
        self.view_dir = MU.normalize( MU.float3(0, 1, 0) ).reshape(1,3)
        
        self.loss_fn      = torch.nn.functional.l1_loss
        self.target_pixel = MU.float3( 0,0,0.4 ) # dark blue
    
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
    
    @property
    def o_g(self):
        o_g = (1/self.cloud.scales) * Quaternion.rotate( Quaternion.inverse(self.cloud.quaternions), self.cloud.positions - self.org )[..., 1:4]
        return o_g.reshape(3,1)
    
    @property
    def d_g(self):
        d_g = (1/self.cloud.scales) * Quaternion.rotate( Quaternion.inverse(self.cloud.quaternions), self.view_dir )[..., 1:4]
        return d_g.reshape(3,1)
    
    @property
    def D_T(self):
        d_g = self.d_g
        return ( d_g / (d_g.T @ d_g) ).reshape(1,3)
    
    @property
    def O_T(self):
        d_g = self.d_g
        return ( self.o_g / (d_g.T @ d_g) ).reshape(1,3)
    
    @property
    def M_T(self):
        M_T = (1/self.cloud.scales).reshape(-1,3,1) * Quaternion.quaternions_to_rotation( Quaternion.inverse(self.cloud.quaternions) )
        return M_T.reshape(3,3)
    
    @print_wrap
    def test_dtau_ddg(self):
        """calculate d_g gradient for tau"""
        
        # use custom d_g leaf tensor
        o_g = self.o_g
        d_g = torch.rand_like(o_g)
        d_g.requires_grad_(True)
        
        tau = (o_g.T @ d_g) / (d_g.T @ d_g)
        
        loss = self.loss_fn( tau, MU.float1(0) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(d_g.grad)
        
        print("Manually")
        with torch.no_grad():
            dL_dtau = torch.where( (tau - 0) < 0, -1, 1 ).float()
            # print(dL_dpix)
            
            dL_ddg = (o_g.T - 2*tau*d_g.T) / (d_g.T @ d_g)
            dL_ddg *= dL_dtau
            # activation function of size is exp!
            # dL_ddg *= self.cloud.sizes
            
        print(dL_ddg)

        for i in range(3):
            self.assertAlmostEqual( d_g.grad.squeeze()[i], dL_ddg.squeeze()[i], delta=1e-6 )
    
    @print_wrap
    def test_dtau_dog(self):
        """calculate o_g gradient for tau"""
        
        # use custom o_g leaf tensor
        d_g = self.d_g
        o_g = torch.rand_like(d_g)
        o_g.requires_grad_(True)
        
        tau = (o_g.T @ d_g) / (d_g.T @ d_g)
        
        loss = self.loss_fn( tau, MU.float1(0) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(o_g.grad)
        
        print("Manually")
        with torch.no_grad():
            dL_dtau = torch.where( (tau - 0) < 0, -1, 1 ).float()
            # print(dL_dpix)
            
            dL_dog = (d_g.T) / (d_g.T @ d_g)
            dL_dog *= dL_dtau
            # activation function of size is exp!
            # dL_ddg *= self.cloud.sizes
            
        print(dL_dog)

        for i in range(3):
            self.assertAlmostEqual( o_g.grad.squeeze()[i], dL_dog.squeeze()[i], delta=1e-6 )
    
    @print_wrap
    def test_dog_dp(self):
        """calculate pos gradient for o_g"""
        loss = self.loss_fn( self.o_g, torch.zeros_like(self.o_g) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(self.cloud._positions.grad)
        
        print("Manually")
        with torch.no_grad():
            # 1/3 since 3 channels and only one target pixel for l1 loss
            dL_dog = (1/3) * torch.where( (self.o_g - 0) < 0, -1, 1 ).float().reshape(1,3)
            # print(dL_dpix)
            
            dL_dp = (1/self.cloud.scales).reshape(3,1) * Quaternion.quaternions_to_rotation( Quaternion.inverse(self.cloud.quaternions) ).reshape(3,3)
            dL_dp = dL_dog @ dL_dp
            # activation function of size is exp!
            # dL_ddg *= self.cloud.sizes
            
        print(dL_dp)

        for i in range(3):
            self.assertAlmostEqual( self.cloud._positions.grad.squeeze()[i], dL_dp.squeeze()[i], delta=1e-6 )
            
    @print_wrap
    def test_dtau_ddg(self):
        """calculate d_g gradient for tau"""
        
        # use custom d_g leaf tensor
        o_g = self.o_g
        d_g = torch.rand_like(o_g)
        d_g.requires_grad_(True)
        
        tau = (o_g.T @ d_g) / (d_g.T @ d_g)
        
        loss = self.loss_fn( tau, MU.float1(0) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(d_g.grad)
        
        print("Manually")
        with torch.no_grad():
            dL_dtau = torch.where( (tau - 0) < 0, -1, 1 ).float()
            # print(dL_dpix)
            
            dL_ddg = (o_g.T - 2*tau*d_g.T) / (d_g.T @ d_g)
            dL_ddg *= dL_dtau
            # activation function of size is exp!
            # dL_ddg *= self.cloud.sizes
            
        print(dL_ddg)

        for i in range(3):
            self.assertAlmostEqual( d_g.grad.squeeze()[i], dL_ddg.squeeze()[i], delta=1e-5 )
    
    @print_wrap
    def test_dptau__dpog(self):
        """calculate partial o_g gradient for tau_"""
        
        # use custom o_g leaf tensor
        d_g = self.d_g
        o_g = torch.rand_like(d_g)
        o_g.requires_grad_(True)
        
        tau = 0.1 # (o_g.T @ d_g) / (d_g.T @ d_g)
        
        density_factor = -4.0
        
        tau_ = tau + torch.sqrt( tau**2 - ( o_g.T @ o_g + 2*density_factor )/(d_g.T @ d_g) )
        
        loss = self.loss_fn( tau_, torch.zeros_like(tau_) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(o_g.grad)
        
        print("Manually")
        with torch.no_grad():
            dL_dtau = torch.where( (tau_ - 0) < 0, -1, 1 ).float()
            # print(dL_dpix)
            
            dL_dog = -(o_g.T) / (d_g.T @ d_g) / (tau_ - tau)
            dL_dog *= dL_dtau
            # activation function of size is exp!
            # dL_ddg *= self.cloud.sizes
            
        print(dL_dog)

        for i in range(3):
            self.assertAlmostEqual( o_g.grad.squeeze()[i], dL_dog.squeeze()[i], delta=1e-6 )
    
    @print_wrap
    def test_dptau__dpdg(self):
        """calculate partial d_g gradient for tau_"""
        
        # use custom o_g leaf tensor
        o_g = self.o_g
        d_g = torch.rand_like(o_g)
        d_g.requires_grad_(True)
        
        tau = 0.1 # (o_g.T @ d_g) / (d_g.T @ d_g)
        
        density_factor = -4.0
        
        tau_ = tau + torch.sqrt( tau**2 - ( o_g.T @ o_g + 2*density_factor )/(d_g.T @ d_g) )
        
        loss = self.loss_fn( tau_, torch.zeros_like(tau_) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(d_g.grad)
        
        print("Manually")
        with torch.no_grad():
            dL_dtau = torch.where( (tau_ - 0) < 0, -1, 1 ).float()
            # print(dL_dpix)
            
            dL_ddg = (-d_g.T * (tau_**2 - 2*tau_*tau) ) / ( (d_g.T@d_g) * (tau_ - tau) )
            dL_ddg *= dL_dtau
            # activation function of size is exp!
            # dL_ddg *= self.cloud.sizes
            
        print(dL_ddg)

        for i in range(3):
            self.assertAlmostEqual( d_g.grad.squeeze()[i], dL_ddg.squeeze()[i], delta=1e-6 )
    
    @print_wrap
    def test_dtau__dog(self):
        """calculate o_g gradient for tau'"""
        
        # use custom o_g leaf tensor
        d_g = self.d_g
        o_g = torch.rand_like(d_g)
        o_g.requires_grad_(True)
        
        tau = (o_g.T @ d_g) / (d_g.T @ d_g)
        
        density_factor = -4.0
        
        tau_ = tau + torch.sqrt( tau**2 - ( o_g.T @ o_g + 2*density_factor )/(d_g.T @ d_g) )
        
        loss = self.loss_fn( tau_, torch.zeros_like(tau_) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(o_g.grad)
        
        print("Manually")
        with torch.no_grad():
            dL_dtau = torch.where( (tau_ - 0) < 0, -1, 1 ).float()
            # print(dL_dpix)
            
            F_T = (tau_ * d_g.T - o_g.T ) / (d_g.T@d_g)
            dL_dog = F_T / (tau_ - tau)
            dL_dog *= dL_dtau
            # activation function of size is exp!
            # dL_ddg *= self.cloud.sizes
            
        print(dL_dog)

        for i in range(3):
            self.assertAlmostEqual( o_g.grad.squeeze()[i], dL_dog.squeeze()[i], delta=1e-6 )
    
    @print_wrap
    def test_dtau__ddg(self):
        """calculate d_g gradient for tau'"""
        
        # use custom o_g leaf tensor
        o_g = self.o_g
        d_g = torch.rand_like(o_g)
        d_g.requires_grad_(True)
        
        tau = (o_g.T @ d_g) / (d_g.T @ d_g)
        
        density_factor = -4.0
        
        tau_ = tau + torch.sqrt( tau**2 - ( o_g.T @ o_g + 2*density_factor )/(d_g.T @ d_g) )
        
        loss = self.loss_fn( tau_, torch.zeros_like(tau_) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(d_g.grad)
        
        print("Manually")
        with torch.no_grad():
            dL_dtau = torch.where( (tau_ - 0) < 0, -1, 1 ).float()
            # print(dL_dpix)
            
            Y_T = (tau_ * o_g.T - tau_**2 * d_g.T ) / (d_g.T@d_g)
            dL_ddg = Y_T / (tau_ - tau)
            dL_ddg *= dL_dtau
            # activation function of size is exp!
            # dL_ddg *= self.cloud.sizes
            
        print(dL_ddg)

        for i in range(3):
            self.assertAlmostEqual( d_g.grad.squeeze()[i], dL_ddg.squeeze()[i], delta=1e-5 )
    
    @print_wrap
    def test_dtau__dp(self):
        """calculate p gradient for tau'"""
        
        # use custom d_g leaf tensor
        o_g = self.o_g
        d_g = torch.rand(3, dtype=torch.float32, device=o_g.device).reshape(3,1)
        
        # d_g.requires_grad_(True)
        
        tau = (o_g.T @ d_g) / (d_g.T @ d_g)
        
        density_factor = -4.0
        
        tau_ = tau + torch.sqrt( tau**2 - ( o_g.T @ o_g + 2*density_factor )/(d_g.T @ d_g) )
        
        loss = self.loss_fn( tau_, torch.zeros_like(tau_) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(self.cloud._positions.grad)
        
        print("Manually")
        with torch.no_grad():
            dL_dtau = torch.where( (tau_ - 0) < 0, -1, 1 ).float()
            # print(dL_dpix)
            
            dL_dp = ( (tau_ * d_g.T - o_g.T ) / (d_g.T@d_g) @ self.M_T ) / (tau_ - tau)
            dL_dp *= dL_dtau
            # activation function of size is exp!
            # dL_ddg *= self.cloud.sizes
            
        print(dL_dp)

        for i in range(3):
            self.assertAlmostEqual( self.cloud._positions.grad.squeeze()[i], dL_dp.squeeze()[i], delta=1e-6 )
    
    @print_wrap
    def test_dtau__ds(self):
        """calculate s gradient for tau'"""
        # use custom d_g leaf tensor
        o_g = self.o_g
        d_g = self.d_g # torch.rand(3, dtype=torch.float32, device=o_g.device).reshape(3,1)
        
        # d_g.requires_grad_(True)
        
        tau = (o_g.T @ d_g) / (d_g.T @ d_g)
        
        density_factor = -4.0
        
        tau_ = tau + torch.sqrt( tau**2 - ( o_g.T @ o_g + 2*density_factor )/(d_g.T @ d_g) )
        
        loss = self.loss_fn( tau_, torch.zeros_like(tau_) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(self.cloud._scales.grad)
        
        print("Manually")
        with torch.no_grad():
            dL_dtau = torch.where( (tau_ - 0) < 0, -1, 1 ).float()
            # print(dL_dpix)
            
            # F_T = (tau_ * d_g.T - o_g.T ) / (d_g.T@d_g) # work
            # Y_T = (tau_ * o_g.T - tau_**2 * d_g.T ) / (d_g.T@d_g) # work
            
            F_T = tau_ * self.D_T - self.O_T
            Y_T = tau_ * self.O_T - tau_**2 * self.D_T
            
            dL_ds = ( F_T * o_g.T + Y_T * d_g.T ) * (1/self.cloud.scales).reshape(1,3) / -(tau_ - tau)
            dL_ds *= dL_dtau
            # activation function of size is exp!
            dL_ds *= self.cloud.scales
            
        print(dL_ds)

        for i in range(3):
            self.assertAlmostEqual( self.cloud._scales.grad.squeeze()[i], dL_ds.squeeze()[i], delta=1e-5 )
    
    @print_wrap
    def test_dtau_ds(self):
        """calculate s gradient for tau"""
        # use custom d_g leaf tensor
        o_g = self.o_g
        d_g = self.d_g # torch.rand(3, dtype=torch.float32, device=o_g.device).reshape(3,1)
        
        # d_g.requires_grad_(True)
        
        tau = (o_g.T @ d_g) / (d_g.T @ d_g)
        
        loss = self.loss_fn( tau, torch.zeros_like(tau) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(self.cloud._scales.grad)
        
        print("Manually")
        with torch.no_grad():
            dL_dtau = torch.where( (tau - 0) < 0, -1, 1 ).float()

            T_T = self.O_T - 2 * tau * self.D_T
            
            dL_ds = -( self.D_T * o_g.T + T_T * d_g.T ) * (1/self.cloud.scales).reshape(1,3)
            dL_ds *= dL_dtau
            # activation function of size is exp!
            dL_ds *= self.cloud.scales
            
        print(dL_ds)

        for i in range(3):
            self.assertAlmostEqual( self.cloud._scales.grad.squeeze()[i], dL_ds.squeeze()[i], delta=1e-5 )
    
    @print_wrap
    def test_dog_dq(self):
        """calculate quaternion gradient for o_g"""
        # o_g = (1/self.cloud.sizes) * Quaternion.rotate( Quaternion.inverse(self.cloud.quaternions), self.cloud.positions - self.org )[..., 1:4]
        # ARE YOU KIDDING ME, the code above does NOT work, since Quaternion.rotate introduces faulty gradients!
        o_g = (1/self.cloud.scales).reshape(-1,3,1) * torch.bmm( Quaternion.quaternions_to_rotation(Quaternion.inverse(self.cloud._quaternions)), (self.cloud.positions - self.org).reshape(-1,3,1) )
        o_g = o_g.reshape(3,1)
        loss = self.loss_fn( o_g, torch.zeros_like(self.o_g) )
        loss.backward()
        
        # print(loss)
        
        print("Autograd")
        print(self.cloud._quaternions.grad)
        
        print("Manually")
        with torch.no_grad():
            # 1/3 since 3 channels and only one value for l1 loss
            dL_dog = (1/3) * torch.where( (self.o_g - 0) < 0, -1, 1 ).float().reshape(1,3)
            # print(dL_dpix)
            
            q = self.cloud.quaternions  # r,i,j,k
            qr = q[...,0]
            qi = q[...,1]
            qj = q[...,2]
            qk = q[...,3]
            V0 = torch.zeros_like( self.cloud.densities )
            dR_dqr = 2 * torch.tensor([
                V0, -qk, qj, qk, V0, -qi, -qj, qi, V0
            ], dtype=torch.float32, device=GPU).reshape(-1,3,3)
            
            dR_dqi = 2 * torch.tensor([
                V0, qj, qk, qj, -2*qi, -qr, qk, qr, -2*qi
            ], dtype=torch.float32, device=GPU).reshape(-1,3,3)
            
            dR_dqj = 2 * torch.tensor([
                -2*qj, qi, qr, qi, V0, qk, -qr, qk, -2*qj
            ], dtype=torch.float32, device=GPU).reshape(-1,3,3)
            
            dR_dqk = 2 * torch.tensor([
                -2*qk, -qr, qi, qr, -2*qk, qj, qi, qj, V0
            ], dtype=torch.float32, device=GPU).reshape(-1,3,3)
            
            i_sizes = 1 / self.cloud.scales
            
            Rs = torch.tensor([
                i_sizes[:,0] * torch.sum( (self.cloud.positions-self.org) * dR_dqr[:,:,0], dim=-1 ),
                i_sizes[:,1] * torch.sum( (self.cloud.positions-self.org) * dR_dqr[:,:,1], dim=-1 ),
                i_sizes[:,2] * torch.sum( (self.cloud.positions-self.org) * dR_dqr[:,:,2], dim=-1 ),
                
                i_sizes[:,0] * torch.sum( (self.cloud.positions-self.org) * dR_dqi[:,:,0], dim=-1 ),
                i_sizes[:,1] * torch.sum( (self.cloud.positions-self.org) * dR_dqi[:,:,1], dim=-1 ),
                i_sizes[:,2] * torch.sum( (self.cloud.positions-self.org) * dR_dqi[:,:,2], dim=-1 ),
                
                i_sizes[:,0] * torch.sum( (self.cloud.positions-self.org) * dR_dqj[:,:,0], dim=-1 ),
                i_sizes[:,1] * torch.sum( (self.cloud.positions-self.org) * dR_dqj[:,:,1], dim=-1 ),
                i_sizes[:,2] * torch.sum( (self.cloud.positions-self.org) * dR_dqj[:,:,2], dim=-1 ),
                
                i_sizes[:,0] * torch.sum( (self.cloud.positions-self.org) * dR_dqk[:,:,0], dim=-1 ),
                i_sizes[:,1] * torch.sum( (self.cloud.positions-self.org) * dR_dqk[:,:,1], dim=-1 ),
                i_sizes[:,2] * torch.sum( (self.cloud.positions-self.org) * dR_dqk[:,:,2], dim=-1 ),
                
            ], dtype=torch.float32, device=GPU).reshape(4,3).swapdims(0,1)

            dL_dq = dL_dog @ Rs
            # activation function of size is exp!
            # dL_ddg *= self.cloud.sizes
            
        print(dL_dq)

        for i in range(3):
            self.assertAlmostEqual( self.cloud._quaternions.grad.squeeze()[i], dL_dq.squeeze()[i], delta=1e-6 )
    
    @print_wrap
    def test_quaternion_normalization(self):
        """assume already normalized Quaternion get's normalized again"""
        q = Quaternion.normalize( Quaternion( *np.random.random(4) ) )
        q = q.requires_grad_(True)
        print(f"Quaternion {q}, {q.square().sum().sqrt()}")
        
        q_norm = q / q.square().sum().sqrt() # Quaternion.normalize(q)
        q_norm.sum().backward()
        q_norm_grad = q.grad.clone()
        
        print("Autograd")
        print(q_norm_grad)
        
        print("Manually")
        q_norm_manual = 1 - q.square()
        # cross components (for sum loss)
        q_norm_manual[0] += -q[0] * (q[1] + q[2] + q[3])
        q_norm_manual[1] += -q[1] * (q[0] + q[2] + q[3])
        q_norm_manual[2] += -q[2] * (q[0] + q[1] + q[3])
        q_norm_manual[3] += -q[3] * (q[0] + q[1] + q[2])
        
        print(q_norm_manual)
        
        for i in range(4):
            self.assertAlmostEqual( q_norm_grad[i], q_norm_manual[i], delta=1e-6 )
    
    @print_wrap
    def test_dpixel_dalpha(self):
        alphas = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=torch.float32, requires_grad=True)
        albedos = torch.rand_like(alphas) / 2 + 0.5
        transmittance = 1.0
        color = 0
        
        for i in range(alphas.shape[0]):
            color += albedos[i] * alphas[i] * transmittance
            transmittance = transmittance * (1-alphas[i])

        color.backward()
        alpha_grad = alphas.grad.detach().clone()

        print("Autograd")
        print(alpha_grad)

        with torch.no_grad():
            new_transmittance = 1.0
            col_clone = color.detach().clone()
            dcol_dalpha = torch.zeros_like(alphas)

            for i in range(alphas.shape[0]):
                col_clone -= albedos[i] * alphas[i] * new_transmittance
                dcol_dalpha[i] = albedos[i] * new_transmittance - col_clone / (1-alphas[i])
                new_transmittance = new_transmittance * (1-alphas[i])
        
        print("Manually")
        print(dcol_dalpha)

        for i in range(alphas.shape[0]):
            self.assertAlmostEqual( alpha_grad[i], dcol_dalpha[i], delta=1e-6 )