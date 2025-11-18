from unittest import TestCase
from arguments import OptimizationParams
import argparse
from scene import GaussianCloud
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
        TestDepthGradients.set_up_class(args[0])
        results = func(*args, **kwargs)
        print('#'*150 + '\n')
        return results
    return _inner
    

class TestDepthGradients(TestCase):
    """
    Perform Unit-tests for Depth variance gradients. This requires the rgb gradients to be correct as well
    since components are reused!
    """        
    def set_up_class(self) -> None:
        """set up basic GaussianCloud and backprop necessities"""
        self.g_count = 1
        g = self.g_count
        self.cloud = GaussianCloud(self.g_count)
        
        self.cloud.add_gaussian(
            MU.float3( -0.2, 2, 0.3 ),
            MU.float3( 2,1,2 ),
            Quaternion(), # Quaternion.normalize( Quaternion(1,1,0,1) ),
            MU.float3( 1,1,0 ), # yellow
            0.5
        )
        opt, nmsp = self.setup_args()
        self.cloud.training_setup( opt.extract(nmsp) )
        
        self.org      = MU.float3(0,-1,0).reshape(1,3)
        self.view_dir = MU.normalize( MU.float3(0, 1, 0) ).reshape(1,3)
        
        # in Equations 'm'
        self.min_alpha_log = torch.log( MU.float1(0.01) )
        
        self.loss_fn      = torch.nn.functional.l1_loss
    
    def render(self) -> tuple[MU.Float1, MU.Float1, MU.Float1, MU.Float1, MU.Float1, MU.Float1]:
        """renders only one pixel using `self.view_dir`.
        Based on the original python forward render. Used to retrieve gradient using autograd.
        Here only depth variance is relevant and tested
        
        Returns: tuple[loss, depth_var, depth, depth2, tau, tau', o_g, d_g]
        """
        # We know there is an intersection with the only gaussian because we've set it so
        
        ids = torch.tensor([[0]], dtype=torch.int32, device=GPU)
        dist = self.cloud.maximum_response_distance( 
            self.org,
            self.view_dir,
            ids
        )
        ints = self.org + dist * self.view_dir
        
        alpha: torch.Tensor = self.cloud.particle_response_density( ints, ids )
        rgb: torch.Tensor = self.cloud.particle_response_albedo( ids, self.view_dir )
        
        transmission = 1.0
        img_rgb: torch.Tensor = MU.float3( 0,0,0 )
        
        weight: torch.Tensor = transmission * alpha
        img_rgb += (weight * rgb).squeeze()
        
        depth  = weight.squeeze() * dist.squeeze()
        
        # refer to Equation (TODO)
        # DON'T USE Quaternion.rotate, IT SCREWS UP THE GRADIENTS
        # o_g = (1/self.cloud.sizes) * Quaternion.rotate( Quaternion.inverse(self.cloud.quaternions), self.cloud.positions - self.org )[..., 1:4]
        # d_g = (1/self.cloud.sizes) * Quaternion.rotate( Quaternion.inverse(self.cloud.quaternions), self.view_dir )[..., 1:4]
        
        o_g = (1/self.cloud.scales).reshape(-1,3,1) * torch.bmm( Quaternion.quaternions_to_rotation(Quaternion.inverse(self.cloud.quaternions)), (self.cloud.positions - self.org).reshape(-1,3,1) )
        d_g = (1/self.cloud.scales).reshape(-1,3,1) * torch.bmm( Quaternion.quaternions_to_rotation(Quaternion.inverse(self.cloud.quaternions)), self.view_dir.reshape(-1,3,1) )
        o_g = o_g.reshape(3,1)
        d_g = d_g.reshape(3,1)

        boundary_distance = ( dist + torch.sqrt( 
            dist**2 - ( torch.sum(o_g*o_g, dim=0) + 
                       2*(self.min_alpha_log - 
                          torch.log(self.cloud.densities)) 
                      ) / torch.sum(d_g*d_g, dim=0)
        ) ).squeeze()
        
        depth2 = weight.squeeze() * boundary_distance**2
        
        transmission = transmission * ( 1.0 - alpha )
        
        # calculate gradient
        depth_var = depth2 - depth.square()
        
        # ideally depth variance of zero
        loss = self.loss_fn( depth_var, MU.float1(0).squeeze() )
        loss.backward()
        
        return loss, alpha, depth_var, depth, depth2, dist, boundary_distance, o_g, d_g
    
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
    
    def dVar_dalpha(self, depth: MU.Float1, depth2: MU.Float1, dist, _dist) -> MU.Float3:
        """returns depth variance gradient for alpha (assuming only one gaussian)
        dist  = \tau
        _dist = \tau'
        """
        transmission = 1.0
        return (transmission * _dist**2 - 2*depth * transmission * dist).reshape(-1,1)
    
    def D_T(self, d_g) -> torch.Tensor:
        return d_g.reshape(-1, 1, 3) / torch.bmm( d_g.reshape(-1,1,3), d_g.reshape(-1,3,1) ).reshape(-1,1,1)
    
    def O_T(self, o_g, d_g) -> torch.Tensor:
        return o_g.reshape(-1, 1, 3) / torch.bmm( d_g.reshape(-1,1,3), d_g.reshape(-1,3,1) ).reshape(-1,1,1)
    
    def F_T(self, tau__, o_g, d_g) -> torch.Tensor:
        return ( tau__ * self.D_T(d_g) - self.O_T(o_g, d_g) ).reshape(-1, 1, 3)
    
    def T_T(self, tau, o_g, d_g) -> torch.Tensor:
        return ( self.O_T(o_g, d_g) - 2*tau * self.D_T(d_g) ).reshape(-1, 1, 3)
    
    def Y_T(self, tau, tau__, o_g, d_g) -> torch.Tensor:
        return ( tau__ * self.O_T(o_g, d_g) - tau__**2 * self.D_T(d_g) ).reshape(-1, 1, 3)
    
    @property 
    def _M_T(self) -> torch.Tensor:
        sizes = self.cloud.scales.reshape(-1,3,1)
        M_T = (1/sizes) * Quaternion.quaternions_to_rotation(Quaternion.inverse(self.cloud.quaternions))
        return M_T
    
    def dtau_dp(self, d_g):
        """returns position gradient for tau (distance) (assuming only one gaussian for now)"""
        return torch.bmm( self.D_T(d_g), self._M_T )
    
    def d_tau_dp(self, tau, tau__, o_g, d_g):
        """returns position gradient for tau' (distance to boundary) (assuming only one gaussian for now)"""
        # return torch.bmm( self.F_T(tau__, o_g, d_g), self._M_T ) / ( tau__ - tau )
        # alternatively and more efficient to calculate (based on alpha pos gradient)
        W_T = (tau * d_g - o_g).reshape(-1,1,3)
        return torch.bmm( W_T, self._M_T ) / ( tau__ - tau ) + torch.bmm( d_g.reshape(-1,1,3), self._M_T )
    
    def dalpha_dp(self, alpha: MU.Float1) -> MU.Float3:
        """returns position gradient for alpha (assuming only one gaussian for now)"""
        # We know there is an intersection with the only gaussian because we've set it so
        ids = torch.tensor([[0]], dtype=torch.int32, device=GPU)
        dist = self.cloud.maximum_response_distance( 
            self.org,
            self.view_dir,
            ids
        )
        ints = self.org + dist * self.view_dir
        
        x = ints - self.cloud.positions
        
        sizes = self.cloud.scales.reshape(-1,3,1)
        
        W = ( (1/sizes).reshape(-1,3) * Quaternion.rotate(Quaternion.inverse(self.cloud.quaternions), x)[..., 1:4] ).reshape(-1,3,1)
        W_T = W.swapdims(1,2)
        # print( self.cloud.particle_response_density(ints, ids) )
        # print( self.cloud.densities * torch.exp( -0.5 * torch.bmm(W_T, W) ) )
        
        M = (1/sizes) * Quaternion.quaternions_to_rotation(Quaternion.inverse(self.cloud.quaternions))
        M_T = M.swapdims(1,2)
        # Sigma = torch.bmm( M_T, M )
        # print( torch.bmm( M_T, M ) )
        # print( self.cloud.get_inverse_covariances() )
        assert (torch.bmm( M_T, M ).round(decimals=3) == self.cloud.get_inverse_covariances().round(decimals=3) ).all()
        
        d   = self.view_dir.reshape(-1,3,1)
        dg   = ( (1/sizes).reshape(-1,3) * Quaternion.rotate(Quaternion.inverse(self.cloud.quaternions), d.reshape(-1,3))[..., 1:4] ).reshape(-1,3,1)
        d_T = self.view_dir.reshape(-1,1,3)
        Z   = torch.bmm( torch.bmm( d_T, M_T ), M )
        
        return -alpha * torch.bmm( W_T, ( -M + torch.bmm( dg, Z ) / torch.bmm( Z, d ) ) )
    
    def dtau_ds(self, tau, o_g, d_g):
        """returns size gradient for tau (distance) (assuming only one gaussian for now)"""
        return ( 
            -self.D_T(d_g) * o_g.reshape(-1,1,3) - self.T_T(tau, o_g, d_g) * d_g.reshape(-1,1,3) 
        ) / self.cloud.scales.reshape(-1,1,3)
        
    def d_tau_ds(self, tau, tau__, o_g, d_g):
        """returns size gradient for tau' (distance to boundary) (assuming only one gaussian for now)"""
        return ( 
            self.F_T(tau__, o_g, d_g) * o_g.reshape(-1,1,3) + self.Y_T(tau, tau__, o_g, d_g) * d_g.reshape(-1,1,3) 
        ) * (1/self.cloud.scales.reshape(-1,1,3)) / -(tau__ - tau)
    
    def dalpha_ds(self, alpha: MU.Float1) -> MU.Float3:
        """returns size gradient for alpha (assuming only one gaussian for now)"""
        # We know there is an intersection with the only gaussian because we've set it so
        ids = torch.tensor([[0]], dtype=torch.int32, device=GPU)
        dist = self.cloud.maximum_response_distance( 
            self.org,
            self.view_dir,
            ids
        )
        ints = self.org + dist * self.view_dir
        
        x = ints - self.cloud.positions
        
        sizes = self.cloud.scales.reshape(-1,3,1)
        
        W = ( (1/sizes).reshape(-1,3) * Quaternion.rotate(Quaternion.inverse(self.cloud.quaternions), x)[..., 1:4] ).reshape(-1,3,1)
        W_T = W.swapdims(1,2)
        
        d   = self.view_dir.reshape(-1,3,1)
        d_T = self.view_dir.reshape(-1,1,3)
        
        dg   = ( (1/sizes).reshape(-1,3) * Quaternion.rotate(Quaternion.inverse(self.cloud.quaternions), d.reshape(-1,3))[..., 1:4] ).reshape(-1,3,1)
        dg_T = dg.reshape(-1,1,3)
        
        og   = ( (1/sizes).reshape(-1,3) * Quaternion.rotate(
            Quaternion.inverse(self.cloud.quaternions),
            (self.cloud.positions - self.org)
            )[..., 1:4] ).reshape(-1,3,1)
        og0  = og.clone().reshape(-1,3); og0[:,1] = 0; og0[:,2] = 0
        og1  = og.clone().reshape(-1,3); og1[:,0] = 0; og1[:,2] = 0
        og2  = og.clone().reshape(-1,3); og2[:,0] = 0; og2[:,1] = 0
        
        dgRok = torch.tensor([
            torch.bmm(dg_T, ( Quaternion.rotate( self.cloud.quaternions, og0 )[..., 1:4] ).reshape(-1, 3, 1) ),
            torch.bmm(dg_T, ( Quaternion.rotate( self.cloud.quaternions, og1 )[..., 1:4] ).reshape(-1, 3, 1) ),
            torch.bmm(dg_T, ( Quaternion.rotate( self.cloud.quaternions, og2 )[..., 1:4] ).reshape(-1, 3, 1) ),
        ], device=GPU).reshape(-1,3,1) * (1/sizes)
        
        return (alpha * (1/sizes) * ( W**2 + (torch.bmm( W_T, dg ) / torch.bmm( dg_T, dg )) *
                         ( dgRok + og * dg - 2*dist * dg**2 )
                       )).reshape(-1,1,3)
    
    def dog_dq(self) -> torch.Tensor:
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
        
        return torch.tensor([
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
            
        ], dtype=torch.float32, device=GPU).reshape(-1,4,3)
    
    def ddg_dq(self) -> torch.Tensor:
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
        
        return torch.tensor([
            i_sizes[:,0] * torch.sum( (self.view_dir) * dR_dqr[:,:,0], dim=-1 ),
            i_sizes[:,1] * torch.sum( (self.view_dir) * dR_dqr[:,:,1], dim=-1 ),
            i_sizes[:,2] * torch.sum( (self.view_dir) * dR_dqr[:,:,2], dim=-1 ),
            
            i_sizes[:,0] * torch.sum( (self.view_dir) * dR_dqi[:,:,0], dim=-1 ),
            i_sizes[:,1] * torch.sum( (self.view_dir) * dR_dqi[:,:,1], dim=-1 ),
            i_sizes[:,2] * torch.sum( (self.view_dir) * dR_dqi[:,:,2], dim=-1 ),
            
            i_sizes[:,0] * torch.sum( (self.view_dir) * dR_dqj[:,:,0], dim=-1 ),
            i_sizes[:,1] * torch.sum( (self.view_dir) * dR_dqj[:,:,1], dim=-1 ),
            i_sizes[:,2] * torch.sum( (self.view_dir) * dR_dqj[:,:,2], dim=-1 ),
            
            i_sizes[:,0] * torch.sum( (self.view_dir) * dR_dqk[:,:,0], dim=-1 ),
            i_sizes[:,1] * torch.sum( (self.view_dir) * dR_dqk[:,:,1], dim=-1 ),
            i_sizes[:,2] * torch.sum( (self.view_dir) * dR_dqk[:,:,2], dim=-1 ),
            
        ], dtype=torch.float32, device=GPU).reshape(-1,4,3)
    
    def dtau_dq(self, tau, o_g, d_g):
        """returns quaternion gradient for tau (distance) (assuming only one gaussian for now)"""
        return (
            + torch.sum(self.D_T(d_g) * self.dog_dq(), dim=-1)
            + torch.sum(self.T_T(tau, o_g, d_g) * self.ddg_dq(), dim=-1)
        )
        
    def d_tau_dq(self, tau, tau__, o_g, d_g):
        """returns quaternion gradient for tau' (distance to boundary) (assuming only one gaussian for now)"""

        return ( 
            + torch.sum( self.F_T(tau__, o_g, d_g) * self.dog_dq(), dim=-1)
            + torch.sum( self.Y_T(tau, tau__, o_g, d_g) * self.ddg_dq(), dim=-1)
        ) / (tau__ - tau)
        
    def dalpha_dq(self, alpha: MU.Float1) -> MU.Float4:
        """returns quaternion gradient for alpha (assuming only one gaussian for now)"""
        # We know there is an intersection with the only gaussian because we've set it so
        ids = torch.tensor([[0]], dtype=torch.int32, device=GPU)
        dist = self.cloud.maximum_response_distance( 
            self.org,
            self.view_dir,
            ids
        )
        ints = self.org + dist * self.view_dir
        
        x = ints - self.cloud.positions
        
        sizes = self.cloud.scales.reshape(-1,3,1)
        
        W = ( (1/sizes).reshape(-1,3) * Quaternion.rotate(Quaternion.inverse(self.cloud.quaternions), x)[..., 1:4] ).reshape(-1,3,1)
        W_T = W.swapdims(1,2)
        
        d   = self.view_dir.reshape(-1,3,1)
        d_T = self.view_dir.reshape(-1,1,3)
        
        dg   = ( (1/sizes).reshape(-1,3) * Quaternion.rotate(Quaternion.inverse(self.cloud.quaternions), d.reshape(-1,3))[..., 1:4] ).reshape(-1,3,1)
        dg_T = dg.reshape(-1,1,3)
        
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
        
        SXqr = torch.stack([
            torch.sum( (1/sizes[:,0]) * x * dR_dqr[:,:,0], dim=1 ),
            torch.sum( (1/sizes[:,1]) * x * dR_dqr[:,:,1], dim=1 ),
            torch.sum( (1/sizes[:,2]) * x * dR_dqr[:,:,2], dim=1 ),
        ]).reshape(-1,3,1)
        
        SXqi = torch.stack([
            torch.sum( (1/sizes[:,0]) * x * dR_dqi[:,:,0], dim=1 ),
            torch.sum( (1/sizes[:,1]) * x * dR_dqi[:,:,1], dim=1 ),
            torch.sum( (1/sizes[:,2]) * x * dR_dqi[:,:,2], dim=1 ),
        ]).reshape(-1,3,1)

        SXqj = torch.stack([
            torch.sum( (1/sizes[:,0]) * x * dR_dqj[:,:,0], dim=1 ),
            torch.sum( (1/sizes[:,1]) * x * dR_dqj[:,:,1], dim=1 ),
            torch.sum( (1/sizes[:,2]) * x * dR_dqj[:,:,2], dim=1 ),
        ]).reshape(-1,3,1)

        SXqk = torch.stack([
            torch.sum( (1/sizes[:,0]) * x * dR_dqk[:,:,0], dim=1 ),
            torch.sum( (1/sizes[:,1]) * x * dR_dqk[:,:,1], dim=1 ),
            torch.sum( (1/sizes[:,2]) * x * dR_dqk[:,:,2], dim=1 ),
        ]).reshape(-1,3,1)
        
        M_T = (1/sizes) * Quaternion.quaternions_to_rotation(Quaternion.inverse(self.cloud.quaternions))
        M = M_T.swapdims(1,2)
        
        second_comp  = ( torch.bmm( W_T, dg ) / torch.bmm( dg_T, dg ) ).reshape(-1,1,1)
        second_comp  = second_comp * ( torch.bmm( d, (self.cloud.positions - self.org).reshape(-1,1,3) ) - dist.reshape(-1,1,1) * torch.bmm( d, d_T ) )
        second_comp  = torch.bmm( second_comp, (1/sizes) * ( M+M_T ) ).reshape(-1,3,3)
        
        # apply dR/dq for second component
        
        SCqr = torch.sum( (dR_dqr * second_comp.swapdims(1,2)).reshape(-1, 9), dim=1 ).reshape(-1,1,1)

        SCqi = torch.sum( (dR_dqi * second_comp.swapdims(1,2)).reshape(-1, 9), dim=1 ).reshape(-1,1,1)

        SCqj = torch.sum( (dR_dqj * second_comp.swapdims(1,2)).reshape(-1, 9), dim=1 ).reshape(-1,1,1)

        SCqk = torch.sum( (dR_dqk * second_comp.swapdims(1,2)).reshape(-1, 9), dim=1 ).reshape(-1,1,1)
        
        return -alpha * torch.stack([
            torch.bmm( W_T, SXqr ) + SCqr,
            torch.bmm( W_T, SXqi ) + SCqi,
            torch.bmm( W_T, SXqj ) + SCqj,
            torch.bmm( W_T, SXqk ) + SCqk
        ]).reshape(-1, 1, 4)
    
    def dalpha_ddens(self, alpha: MU.Float1) -> MU.Float1:
        """returns density/opacity gradient for alpha (assuming only one gaussian for now)"""
        return (alpha / self.cloud.densities).reshape(-1,1,1)
    
    @print_wrap
    def test_pos_gradient(self):
        """calculate position gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, alpha, depth_var, depth, depth2, tau, tau__, o_g, d_g = self.render()
        # print(loss)
        
        print("Autograd")
        print(self.cloud._positions.grad)
        # print(self.cloud._sizes.grad)
        # print(self.cloud._quaternions.grad)
        
        print("Manually")
        with torch.no_grad():
            da_dp   = self.dalpha_dp( alpha.squeeze() )
            dL_dvar = torch.where( (depth_var) < 0, -1, 1 ).float().reshape(-1,1)
            # print(dL_dpix)
            dvar_da = self.dVar_dalpha(depth, depth2, tau, tau__)
            
            # alpha component
            dL_dp = (dL_dvar * dvar_da * da_dp).squeeze()
            
            # tau component
            dtau_dp = self.dtau_dp(d_g)
            dvar_dtau = -2 * depth * 1.0 * alpha # transmission for first intersection is 1.0 
            dL_dp += (dL_dvar * dvar_dtau * dtau_dp).squeeze()
            
            # _tau component
            d_tau_dp = self.d_tau_dp(tau, tau__, o_g, d_g)
            dvar_dtau_ = 1.0 * 1.0 * alpha * 2 * tau__
            dL_dp += (dL_dvar * dvar_dtau_ * d_tau_dp).squeeze()
            
        print(dL_dp)

        for i in range(3):
            self.assertAlmostEqual( self.cloud._positions.grad.squeeze()[i], dL_dp.squeeze()[i], delta=1e-4 )
    
    @print_wrap
    def test_scale_gradient(self):
        """calculate size gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, alpha, depth_var, depth, depth2, tau, tau__, o_g, d_g = self.render()
        # print(loss)
        
        print("Autograd")
        print(self.cloud._scales.grad)
        # print(self.cloud._quaternions.grad)
        
        print("Manually")
        with torch.no_grad():
            da_ds   = self.dalpha_ds( alpha.squeeze() )
            dL_dvar = torch.where( (depth_var) < 0, -1, 1 ).float().reshape(-1,1)
            # print(dL_dpix)
            dvar_da = self.dVar_dalpha(depth, depth2, tau, tau__)
            
            # alpha component
            dL_ds = (dL_dvar * dvar_da * da_ds)
            
            # tau component
            dtau_ds = self.dtau_ds(tau, o_g, d_g)
            dvar_dtau = -2 * depth * 1.0 * alpha # transmission for first intersection is 1.0 
            dL_ds += (dL_dvar * dvar_dtau * dtau_ds)
            
            # _tau component
            d_tau_ds = self.d_tau_ds(tau, tau__, o_g, d_g)
            dvar_dtau_ = 1.0 * 1.0 * alpha * 2 * tau__
            dL_ds += (dL_dvar * dvar_dtau_ * d_tau_ds)
            
            # size activation function (exp)
            dL_ds *= self.cloud.scales
            
        print(dL_ds)

        for i in range(3):
            self.assertAlmostEqual( self.cloud._scales.grad.squeeze()[i], dL_ds.squeeze()[i], delta=1e-5 )
            
    @print_wrap
    def test_quaternion_gradient(self):
        """calculate quaternion gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, alpha, depth_var, depth, depth2, tau, tau__, o_g, d_g = self.render()
        # print(loss)
        
        print("Autograd")
        print(self.cloud._quaternions.grad)
        
        print("Manually")
        with torch.no_grad():
            da_dq   = self.dalpha_dq( alpha.squeeze() )
            dL_dvar = torch.where( (depth_var) < 0, -1, 1 ).float().reshape(-1,1)
            # print(dL_dpix)
            dvar_da = self.dVar_dalpha(depth, depth2, tau, tau__)
            
            # alpha component
            dL_dq = (dL_dvar * dvar_da * da_dq).squeeze()
            
            # tau component
            dtau_dq = self.dtau_dq(tau, o_g, d_g)
            dvar_dtau = -2 * depth * 1.0 * alpha # transmission for first intersection is 1.0 
            dL_dq += (dL_dvar * dvar_dtau * dtau_dq).squeeze()
            
            # _tau component
            d_tau_dq = self.d_tau_dq(tau, tau__, o_g, d_g)
            dvar_dtau_ = 1.0 * 1.0 * alpha * 2 * tau__
            dL_dq += (dL_dvar * dvar_dtau_ * d_tau_dq).squeeze()
            
        print(dL_dq)

        for i in range(4):
            self.assertAlmostEqual( self.cloud._quaternions.grad.squeeze()[i], dL_dq.squeeze()[i], delta=1e-6 )
            
    @print_wrap
    def test_density_gradient(self):
        """calculate quaternion gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, alpha, depth_var, depth, depth2, tau, tau__, o_g, d_g = self.render()
        # print(loss)
        
        print("Autograd")
        print(self.cloud._densities.grad)
        
        print("Manually")
        with torch.no_grad():
            da_ddens   = self.dalpha_ddens( alpha.squeeze() )
            dL_dvar = torch.where( (depth_var) < 0, -1, 1 ).float().reshape(-1,1)
            # print(dL_dpix)
            dvar_da = self.dVar_dalpha(depth, depth2, tau, tau__)
            
            # alpha component
            dL_ddens = (dL_dvar * dvar_da * da_ddens).reshape(-1,1)
            
            # tau not dependent on density (not dependent on alpha)
            
            # _tau component
            d_tau_ddens = 1 / ( (tau__-tau) * torch.sum(d_g**2, dim=0) * self.cloud.densities )
            dvar_dtau_ = 1.0 * 1.0 * alpha * 2 * tau__
            dL_ddens += (dL_dvar * dvar_dtau_ * d_tau_ddens).squeeze()
            
            # activation function of density is sigmoid!
            dL_ddens *= self.cloud.densities * (1-self.cloud.densities)
            
        print(dL_ddens)

        self.assertAlmostEqual( self.cloud._densities.grad.squeeze(), dL_ddens.squeeze(), delta=1e-6 )