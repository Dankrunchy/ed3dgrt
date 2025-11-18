from unittest import TestCase
from pathlib import Path
from arguments import OptimizationParams
import argparse
from intersections import WORKSPACE_PATH
from scene import GaussianCloud
from utils import MathUtils as MU, GPU, TimeTracker as TT

import torch


class TestGaussianData(TestCase):
    """
    Perform Unit-tests for Date
    """
    @classmethod
    def setUpClass(cls) -> None:
        """set up basic GaussianCloud and test loading and writing capabilities"""
        cls.g_count = 10_000
        g = cls.g_count
        cls.cloud = GaussianCloud(cls.g_count, use_pbr=True)
        
        # keep values small to prevent rounding errors
        cls.cloud.add_gaussian_batch(
            torch.rand( g, 3, dtype=torch.float32, device=GPU )-0.5,
            torch.rand( g, 3, dtype=torch.float32, device=GPU ) + 0.1,
            torch.stack( [MU.float4( 1,0,0,0) ] * g, dim=0 ),
            # Quaternion.normalize( torch.rand( g, 4, dtype=torch.float32, device=GPU ) + 0.01 ),
            torch.rand( g, 3, dtype=torch.float32, device=GPU ),
            torch.rand( g, dtype=torch.float32, device=GPU ),
            shs_dc=torch.rand( g, 1, 3, dtype=torch.float32, device=GPU ),
            shs_rest=torch.rand( g, 15, 3, dtype=torch.float32, device=GPU ),
        )
        
        # create tmp folder with data
        cls.tmp_folder = Path( WORKSPACE_PATH, "tests", "tmp" )
        cls.tmp_folder.mkdir( exist_ok=True )
    
    def setup_args(self):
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

    def clone_cloud(self) -> GaussianCloud:
        cloud = GaussianCloud(self.g_count, use_pbr=True)
        cloud.add_gaussian_batch(
            self.cloud._positions.clone().detach(),
            self.cloud._scales.clone().detach(),
            self.cloud._quaternions.clone().detach(),
            self.cloud._albedos.clone().detach(),
            self.cloud._densities.clone().detach(),
            self.cloud._shs_dc.clone().detach(),
            self.cloud._shs_rest.clone().detach(),
            use_activation=False
        )

        opt, nmsp = self.setup_args()
        cloud.training_setup( opt.extract(nmsp) )
        return cloud
    
    def test_default_save(self):
        self.cloud.save_ply( self.tmp_folder )
        self.assertTrue( ( self.tmp_folder / "point_cloud.ply" ).exists() )
    
    def test_saving_and_reloading(self):
        cloud = self.clone_cloud()
        # save
        cloud.save_ply( self.tmp_folder / "test.ply" )
        self.assertTrue( ( self.tmp_folder / "test.ply" ).exists() )
        # reload
        new_cloud = GaussianCloud(use_pbr=True)
        new_cloud.load_ply( self.tmp_folder / "test.ply", self.g_count+10 )
        # assert data is ok
        self.assertTrue( (cloud.positions == new_cloud.positions).all() )
        self.assertTrue( (cloud.scales == new_cloud.scales).all() )
        self.assertTrue( (cloud.quaternions == new_cloud.quaternions).all() )
        
        self.assertTrue( (cloud.densities == new_cloud.densities).all() )
        self.assertTrue( (cloud.albedo == new_cloud.albedo).all() )
        self.assertTrue( (cloud.shs == new_cloud.shs).all() )
        
        # test if additional allocation works
        self.assertEqual(new_cloud._max_g, self.g_count+10)
        
    def test_reallocation(self):
        cloud = GaussianCloud()
        new_size = 1000
        cloud.reallocate_memory(new_size)
        
        self.assertEqual(cloud._max_g, new_size)

    def test_training_setup(self):
        """This test might fail occasionaly due to rounding errors"""
        cloud = self.clone_cloud()
        # set gradients to be 1 and update
        
        for tensor in ["_positions", "_scales", "_quaternions", "_shs_dc", "_shs_rest", "_densities"]:
            this_tensor = getattr(cloud, tensor)
            assertion_tensor = ( torch.round(this_tensor, decimals=6) == torch.round(getattr(self.cloud, tensor), decimals=6) )
            self.assertTrue( assertion_tensor.all(),
                            f"{tensor} has not the expected value, "
                            f"{this_tensor[~assertion_tensor]} <--> {getattr(self.cloud, tensor)[~assertion_tensor]}" )
            this_tensor.grad = torch.ones_like(this_tensor, dtype=torch.float32)
            
        cloud.step(update_cloud=False)  # required here for this to work
        # check that update worked (since gradient = 1, all values should be the same -1)
        for tensor in ["_positions", "_scales", "_quaternions", "_shs_dc", "_shs_rest", "_densities"]:
            this_tensor = getattr(cloud, tensor)
            # assertion_tensor = ( torch.round(this_tensor, decimals=2) == torch.round( getattr(self.cloud, tensor)-1.0, decimals=2 ) )
            # self.assertTrue( assertion_tensor.all(),
            #                 f"{tensor} gradient has not the expected value, "
            #                 f"{this_tensor[~assertion_tensor]} <--> {getattr(self.cloud, tensor)[~assertion_tensor]-1.0}" )

            # Use more stable but slower variant to compare values
            for val1, val2 in zip( list(this_tensor.detach().cpu().numpy().flatten()), list(getattr(self.cloud, tensor).detach().cpu().numpy().flatten()-1.0 * (GaussianCloud._sh_lr_hook.LR_COEFF if tensor == "_shs_rest" else 1) ) ):
                self.assertAlmostEqual(val1, val2, delta=1e-6, msg=f"{tensor} is not the same")
            
    def test_checkpointing(self):
        cloud = self.clone_cloud()
        
        # save
        iteration = 1001
        torch.save( (cloud.capture(), iteration), self.tmp_folder / "ckpt.pth" )
        self.assertTrue( ( self.tmp_folder / "ckpt.pth" ).exists() )
        
        # load checkpoint
        cloud = GaussianCloud()
        # tests if loaded iteration is correct
        self.assertEqual( cloud.create_from_ckpt( self.tmp_folder / "ckpt.pth", 1, restore_optimizer=True ), iteration )
        
        # compare values
        for tensor in ["_positions", "_scales", "_quaternions", "_shs_dc", "_shs_rest", "_densities"]:
            this_tensor = getattr(cloud, tensor)
            assertion_tensor = ( torch.round(this_tensor, decimals=3) == torch.round(getattr(cloud, tensor), decimals=3) )
            self.assertTrue( assertion_tensor.all(),
                            f"{tensor} has not the expected value, "
                            f"{this_tensor[~assertion_tensor]} <--> {getattr(cloud, tensor)[~assertion_tensor]}" )
            this_tensor.grad = torch.ones_like(this_tensor, dtype=torch.float32)
    
    def test_single_removal(self):
        cloud = self.clone_cloud()
        # make copy of last position
        pos = cloud._positions[self.g_count-1].clone()
        shs = cloud.shs[self.g_count-1].clone()
        
        # remove first entry
        cloud.remove_gaussian(0)
        cloud.rebundle()
        
        self.assertEqual(cloud.active_gaussians, self.g_count-1)
        
        # last value should be used to fill in hole 
        self.assertTrue( (pos == cloud._positions[0]).all() )
        self.assertTrue( (shs == cloud.shs[0]).all() )
        
    
    def test_batch_removal_1(self):
        """delete first 5 entries"""
        cloud = self.clone_cloud()
        # make copy of last position
        pos = cloud._positions[ self.g_count-5: ].clone()
        shs = cloud.shs[ self.g_count-5: ].clone()
        
        # remove first entries
        cloud.remove_gaussian_batch( torch.tensor([0,1,2,3,4], device=GPU) )
        cloud.rebundle()
        
        self.assertEqual(cloud.active_gaussians, self.g_count-5)

        # last values should be used to fill in hole 
        self.assertTrue( (pos == cloud._positions[0:5]).all() )
        self.assertTrue( (shs == cloud.shs[0:5]).all() )
    

    def test_batch_removal_2(self):
        """only removes items greater than new size limit (i.e. nothing should be copied)"""
        cloud = self.clone_cloud()
        # make copy of first positions
        pos = cloud._positions[ :self.g_count-5 ].clone()
        shs = cloud.shs[ :self.g_count-5 ].clone()
        
        # remove random entries
        cloud.remove_gaussian_batch( torch.tensor(range(self.g_count-5, self.g_count), device=GPU) )
        cloud.rebundle()
        
        self.assertEqual(cloud.active_gaussians, self.g_count-5)

        # last values should be used to fill in hole 
        self.assertTrue( (pos == cloud._positions[ : self.g_count-5]).all() )
        self.assertTrue( (shs == cloud.shs[ : self.g_count-5]).all() )


    def test_batch_removal_3(self):
        """removes random items position smaller than new size"""
        cloud = self.clone_cloud()
        r_c = cloud.active_gaussians // 2    # how many items to remove
        # remove random entries (must be sorted here, otherwise wrong assertions)
        rand_removals = torch.unique( torch.randint( 0, cloud.active_gaussians-r_c, (r_c,), device=GPU ) )
        r_c = rand_removals.shape[0]

        # make copy of last position
        pos = cloud._positions[ self.g_count-r_c: ].clone()
        shs = cloud.shs[ self.g_count-r_c: ].clone()
        
        cloud.remove_gaussian_batch( rand_removals )
        cloud.rebundle()
        
        self.assertEqual(cloud.active_gaussians, self.g_count-r_c)

        # last values should be used to fill in hole 
        self.assertTrue( (pos == cloud._positions[rand_removals]).all() )
        self.assertTrue( (shs == cloud.shs[rand_removals]).all() )
        print(cloud.shs.shape)

    
    def test_batch_removal_4(self):
        """removes random items position smaller than new size and some greater than new_size (should be omitted)"""
        cloud = self.clone_cloud()
        r_c = cloud.active_gaussians // 2    # how many items to remove
        # remove random entries (must be sorted here, otherwise wrons assertions)
        rand_removals = torch.unique( torch.randint( 0, cloud.active_gaussians-r_c, (r_c,), device=GPU ) )
        rand_removals[-1] = self.g_count - ( (r_c-1) // 2 )
        # print(rand_removals)
        r_c = rand_removals.shape[0]

        # make copy of last positions without last item from rand_removals since this is also to be deleted
        items_to_be_copied = list( range(self.g_count-r_c, self.g_count) )
        items_to_be_copied.remove( rand_removals[-1] )
        pos = cloud._positions[ items_to_be_copied ].clone()
        shs = cloud.shs[ items_to_be_copied ].clone()

        cloud.remove_gaussian_batch( rand_removals )
        cloud.rebundle()
        
        self.assertEqual(cloud.active_gaussians, self.g_count-r_c)

        # last values should be used to fill in hole 
        self.assertTrue( ( pos == cloud._positions[rand_removals[:-1]] ).all() )
        self.assertTrue( ( shs == cloud.shs[rand_removals[:-1]] ).all() )
        print(cloud.shs.shape)