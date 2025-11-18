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
        TestRadianceGradients.set_up_class(args[0])
        results = func(*args, **kwargs)
        print('#'*150 + '\n')
        return results
    return _inner
    

class TestRadianceGradients(TestCase):
    """
    Perform Unit-tests for Date
    """        
    def set_up_class(self) -> None:
        """set up basic GaussianCloud and backprop necessities"""
        self.g_count = 1
        g = self.g_count
        self.cloud = GaussianCloud(self.g_count)
        
        self.cloud.add_gaussian(
            MU.float3( -0.2, 0.2, 0.3 ), # MU.float3( -2.5,2,2.5 ),
            MU.float3( 0.2, 0.1, 0.2 ),
            Quaternion.normalize( Quaternion(1,1,0,1) ),
            MU.float3( 1,1,0 ), # yellow
            0.5
        )
        opt, nmsp = self.setup_args()
        self.cloud.training_setup( opt.extract(nmsp) )
        
        self.org      = MU.float3(0,-1,0).reshape(1,3)
        self.view_dir = MU.normalize( MU.float3(0, 1, 0) ).reshape(1,3)
        
        self.loss_fn      = torch.nn.functional.l1_loss
        self.target_pixel = MU.float3( 0,0,0.4 ) # dark blue
    
    def render(self) -> tuple[MU.Float1, MU.Float3, MU.Float1, MU.Float1, MU.Float1, MU.Float3]:
        """renders only one pixel using `self.view_dir`.
        Based on the original python forward render. Used to retrieve gradient using autograd.
        
        Returns: tuple[loss, pixel color, transmission, alpha, distance, rgb]
        """
        # We know there is an intersection with the only gaussian because we've set it so
        
        ids = torch.tensor([[0]], dtype=torch.int32, device=GPU)
        dist = self.cloud.maximum_response_distance( 
            self.org,
            self.view_dir,
            ids
        )
        ints = self.org + dist * self.view_dir
        
        alpha = self.cloud.particle_response_density( ints, ids )
        rgb = self.cloud.particle_response_albedo( ids, self.view_dir )
        
        transmission = 1.0
        img_rgb = MU.float3( 0,0,0 )
        
        
        weight = transmission * alpha
        img_rgb += (weight * rgb).squeeze()
        transmission = transmission * ( 1.0 - alpha )
        
        # calculate gradient
        loss = self.loss_fn( img_rgb, self.target_pixel )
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
    
    def dPixel_dalpha(self) -> MU.Float3:
        """returns pixel gradient for alpha (assuming only one gaussian)"""
        # We know there is an intersection with the only gaussian because we've set it so
        ids = torch.tensor([[0]], dtype=torch.int32, device=GPU)
        rgb = self.cloud.particle_response_albedo( ids, self.view_dir )
        
        transmission = 1.0
        
        return (transmission * rgb).reshape(-1,3,1) # TODO + following intersections
    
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
        dg_T   = dg.reshape(-1,1,3)
        d_T = self.view_dir.reshape(-1,1,3)
        
        # Z   = torch.bmm( torch.bmm( d_T, M_T ), M )
        # return -alpha * torch.bmm( W_T, ( -M + torch.bmm( dg, Z ) / torch.bmm( Z, d ) ) )
        
        # alternatively
        return alpha * torch.bmm( W_T, ( M - torch.bmm( dg, dg_T ) / torch.bmm( dg_T, dg ) ) )
    

    def dalpha_dp_simplified(self, alpha: MU.Float1) -> MU.Float3:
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

        return alpha * torch.bmm( W_T, M )

        # alternatively
        # return alpha * torch.bmm( self.cloud.get_inverse_covariances(), x.reshape(-1, 3, 1) ).reshape(-1,1,3)

    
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
        
        # dgRok = torch.tensor([
        #     torch.bmm(dg_T, ( Quaternion.rotate( self.cloud.quaternions, og0 )[..., 1:4] ).reshape(-1, 3, 1) ),
        #     torch.bmm(dg_T, ( Quaternion.rotate( self.cloud.quaternions, og1 )[..., 1:4] ).reshape(-1, 3, 1) ),
        #     torch.bmm(dg_T, ( Quaternion.rotate( self.cloud.quaternions, og2 )[..., 1:4] ).reshape(-1, 3, 1) ),
        # ], device=GPU).reshape(-1,3,1) * (1/sizes)

        # alternative implementation
        M = (1/sizes) * Quaternion.quaternions_to_rotation(Quaternion.inverse(self.cloud.quaternions))
        M_T = M.swapdims(1,2)
        dgRok = torch.tensor([
            torch.bmm(dg_T, ( M_T[..., 0] * og[..., 0, 0] ).reshape(-1,3,1) ),
            torch.bmm(dg_T, ( M_T[..., 1] * og[..., 1, 0] ).reshape(-1,3,1) ),
            torch.bmm(dg_T, ( M_T[..., 2] * og[..., 2, 0] ).reshape(-1,3,1) ),
        ], device=GPU).reshape(-1,3,1)
        
        # return (alpha * (1/sizes) * ( W**2 + (torch.bmm( W_T, dg ) / torch.bmm( dg_T, dg )) *
        #                  ( dgRok + og * dg - 2*dist * dg**2 )
        #                )).reshape(-1,1,3)
        
        # Alternatively (and easier)
        return (alpha * (1/sizes) * ( W**2 + (torch.bmm( W_T, dg ) / torch.bmm( dg_T, dg )) *
                         ( 2 * og * dg - 2*dist * dg**2 )
                       )).reshape(-1,1,3)
    
    def dalpha_ds_simplified(self, alpha: MU.Float1) -> MU.Float3:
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
    
        return (alpha * (1/sizes) * W**2 ).reshape(-1,1,3)

    def dalpha_dq(self, alpha: MU.Float1) -> MU.Float3:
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
        
        dalpha_dq = -alpha * torch.stack([
            torch.bmm( W_T, SXqr ) + SCqr,
            torch.bmm( W_T, SXqi ) + SCqi,
            torch.bmm( W_T, SXqj ) + SCqj,
            torch.bmm( W_T, SXqk ) + SCqk
        ]).reshape(-1, 1, 4)
        
        # normalization (if wanted, assuming normalized values q)
        dq_norm = dalpha_dq * ( 1 - q**2 )
        # cross components
        dq_norm[...,0] += -q[...,0] * (dalpha_dq[...,1] * q[...,1] + dalpha_dq[...,2] * q[...,2] + dalpha_dq[...,3] * q[...,3])
        dq_norm[...,1] += -q[...,1] * (dalpha_dq[...,0] * q[...,0] + dalpha_dq[...,2] * q[...,2] + dalpha_dq[...,3] * q[...,3])
        dq_norm[...,2] += -q[...,2] * (dalpha_dq[...,0] * q[...,0] + dalpha_dq[...,1] * q[...,1] + dalpha_dq[...,3] * q[...,3])
        dq_norm[...,3] += -q[...,3] * (dalpha_dq[...,0] * q[...,0] + dalpha_dq[...,1] * q[...,1] + dalpha_dq[...,2] * q[...,2])
        
        return dq_norm

    def dalpha_dq_simplified(self, alpha: MU.Float1) -> MU.Float3:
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
        
        dalpha_dq = -alpha * torch.stack([
            torch.bmm( W_T, SXqr ),
            torch.bmm( W_T, SXqi ),
            torch.bmm( W_T, SXqj ),
            torch.bmm( W_T, SXqk )
        ]).reshape(-1, 1, 4)
        
        # normalization (if wanted, assuming normalized values q)
        dq_norm = dalpha_dq * ( 1 - q**2 )
        # cross components
        dq_norm[...,0] += -q[...,0] * (dalpha_dq[...,1] * q[...,1] + dalpha_dq[...,2] * q[...,2] + dalpha_dq[...,3] * q[...,3])
        dq_norm[...,1] += -q[...,1] * (dalpha_dq[...,0] * q[...,0] + dalpha_dq[...,2] * q[...,2] + dalpha_dq[...,3] * q[...,3])
        dq_norm[...,2] += -q[...,2] * (dalpha_dq[...,0] * q[...,0] + dalpha_dq[...,1] * q[...,1] + dalpha_dq[...,3] * q[...,3])
        dq_norm[...,3] += -q[...,3] * (dalpha_dq[...,0] * q[...,0] + dalpha_dq[...,1] * q[...,1] + dalpha_dq[...,2] * q[...,2])
        
        return dq_norm
    
    def dalpha_ddens(self, alpha: MU.Float1) -> MU.Float1:
        """returns density/opacity gradient for alpha (assuming only one gaussian for now)"""
        return (alpha / self.cloud.densities).reshape(-1,1,1)
    
    @print_wrap
    def test_pos_gradient(self):
        """calculate position gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render()
        # print(loss)
        
        print("Autograd")
        print(self.cloud._positions.grad)
        # print(self.cloud._sizes.grad)
        # print(self.cloud._quaternions.grad)
        
        print("Manually")
        with torch.no_grad():
            da_dp   = self.dalpha_dp( alpha.squeeze() )
            # 1/3 since 3 color channels and only one target pixel for l1 loss
            dL_dpix = 1/(3) * \
                torch.where( (self.target_pixel - img_rgb) > 0, -1, 1 ).float().reshape(1,1,3)
            # print(dL_dpix)
            
            dL_dp = torch.bmm( dL_dpix, torch.bmm( self.dPixel_dalpha(), da_dp ) )
            
        print(dL_dp)

        for i in range(3):
            self.assertAlmostEqual( self.cloud._positions.grad.squeeze()[i], dL_dp.squeeze()[i], delta=1e-6 )

    @print_wrap
    def test_pos_gradient_simplified(self):
        """calculate position gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render()
        # print(loss)
        
        print("Autograd")
        print(self.cloud._positions.grad)
        # print(self.cloud._sizes.grad)
        # print(self.cloud._quaternions.grad)
        
        print("Manually")
        with torch.no_grad():
            da_dp   = self.dalpha_dp_simplified( alpha.squeeze() )
            # 1/3 since 3 color channels and only one target pixel for l1 loss
            dL_dpix = 1/(3) * \
                torch.where( (self.target_pixel - img_rgb) > 0, -1, 1 ).float().reshape(1,1,3)
            # print(dL_dpix)
            
            dL_dp = torch.bmm( dL_dpix, torch.bmm( self.dPixel_dalpha(), da_dp ) )
            
        print(dL_dp)

        for i in range(3):
            self.assertAlmostEqual( self.cloud._positions.grad.squeeze()[i], dL_dp.squeeze()[i], delta=1e-6 )

    @print_wrap
    def test_scale_gradient(self):
        """calculate size gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render()
        # print(loss)
        
        print("Autograd")
        print(self.cloud._scales.grad)
        # print(self.cloud._quaternions.grad)
        
        print("Manually")
        with torch.no_grad():
            da_ds   = self.dalpha_ds( alpha.squeeze() )
            # 1/3 since 3 color channels and only one target pixel for l1 loss
            dL_dpix = (1/(3)) * \
                torch.where( (self.target_pixel - img_rgb) > 0, -1, 1 ).float().reshape(1,1,3)
            # print(dL_dpix)
            
            dL_ds = torch.bmm( dL_dpix, torch.bmm( self.dPixel_dalpha(), da_ds ) )
            # activation function of sizes is exp, not sigmoid!
            dL_ds *= self.cloud.scales
            
        print(dL_ds)

        for i in range(3):
            self.assertAlmostEqual( self.cloud._scales.grad.squeeze()[i], dL_ds.squeeze()[i], delta=1e-8 )
    
    @print_wrap
    def test_scale_gradient_simplified(self):
        """calculate size gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render()
        # print(loss)
        
        print("Autograd")
        print(self.cloud._scales.grad)
        # print(self.cloud._quaternions.grad)
        
        print("Manually")
        with torch.no_grad():
            da_ds   = self.dalpha_ds_simplified( alpha.squeeze() )
            # 1/3 since 3 color channels and only one target pixel for l1 loss
            dL_dpix = (1/(3)) * \
                torch.where( (self.target_pixel - img_rgb) > 0, -1, 1 ).float().reshape(1,1,3)
            # print(dL_dpix)
            
            dL_ds = torch.bmm( dL_dpix, torch.bmm( self.dPixel_dalpha(), da_ds ) )
            # activation function of sizes is exp, not sigmoid!
            dL_ds *= self.cloud.scales
            
        print(dL_ds)

        for i in range(3):
            self.assertAlmostEqual( self.cloud._scales.grad.squeeze()[i], dL_ds.squeeze()[i], delta=1e-8 )

    @print_wrap
    def test_quaternion_gradient(self):
        """calculate quaternion gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render()
        # print(loss)
        
        print("Autograd")
        print(self.cloud._quaternions.grad)
        
        print("Manually")
        with torch.no_grad():
            da_dq   = self.dalpha_dq( alpha.squeeze() )
            # 1/3 since 3 color channels and only one target pixel for l1 loss
            dL_dpix = 1/(3) * \
                torch.where( (self.target_pixel - img_rgb) > 0, -1, 1 ).float().reshape(1,1,3)
            # print(dL_dpix)
            
            dL_dq = torch.bmm( dL_dpix, torch.bmm( self.dPixel_dalpha(), da_dq ) )
            
        print(dL_dq)

        for i in range(4):
            self.assertAlmostEqual( self.cloud._quaternions.grad.squeeze()[i], dL_dq.squeeze()[i], delta=1e-6 )
    
    @print_wrap
    def test_quaternion_gradient_simplified(self):
        """calculate quaternion gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render()
        # print(loss)
        
        print("Autograd")
        print(self.cloud._quaternions.grad)
        
        print("Manually")
        with torch.no_grad():
            da_dq   = self.dalpha_dq_simplified( alpha.squeeze() )
            # 1/3 since 3 color channels and only one target pixel for l1 loss
            dL_dpix = 1/(3) * \
                torch.where( (self.target_pixel - img_rgb) > 0, -1, 1 ).float().reshape(1,1,3)
            # print(dL_dpix)
            
            dL_dq = torch.bmm( dL_dpix, torch.bmm( self.dPixel_dalpha(), da_dq ) )
            
        print(dL_dq)

        for i in range(4):
            self.assertAlmostEqual( self.cloud._quaternions.grad.squeeze()[i], dL_dq.squeeze()[i], delta=1e-6 )

    @print_wrap
    def test_density_gradient(self):
        """calculate quaternion gradient based on Equation (TODO) and test if the same result is achieved
        as using autograd"""
        loss, img_rgb, transmission, alpha, dist, rgb = self.render()
        # print(loss)
        
        print("Autograd")
        print(self.cloud._densities.grad)
        
        print("Manually")
        with torch.no_grad():
            da_ddens   = self.dalpha_ddens( alpha.squeeze() )
            # 1/3 since 3 color channels and only one target pixel for l1 loss
            dL_dpix = 1/(3) * \
                torch.where( (self.target_pixel - img_rgb) > 0, -1, 1 ).float().reshape(1,1,3)
            # print(dL_dpix)
            
            dL_ddens = torch.bmm( dL_dpix, torch.bmm( self.dPixel_dalpha(), da_ddens ) )
            # activation function of density is sigmoid!
            dL_ddens *= self.cloud.densities * (1-self.cloud.densities)
            
        print(dL_ddens)

        self.assertAlmostEqual( self.cloud._densities.grad.squeeze(), dL_ddens.squeeze(), delta=1e-6 )