"""
Adapted from Relightable 3D Gausians
"""
import glob
import json
import os
import torchvision.transforms
import dearpygui.dearpygui as dpg
# from scipy.spatial.transform import Rotation as R
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from utils import safe_state, MathUtils as MU, Quaternion
from scene import Camera, MultiViewCamera, Scene, GaussianCloud
from scene.camera import render
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams
# from scene.direct_light_map import DirectLightMap
from utils.graphics_utils import focal2fov, rgb_to_srgb

from typing import Callable


class OrbitCamera(Camera):
    def __init__(self, height: int, width: int, position = MU.float3(0,-1,0), 
                 look_at = MU.float3(0,0,0), fov: float = 60, up_axis = MU.float3(0,0,1)):
        super().__init__(height, width, position, look_at, fov, False)
        
        # calculate radius around center (0,0,0)
        self.radius = MU.length( look_at - position )
        # self.radius *= 2 # TODO why?
        
        # self.up = np.ndarray( [0.0, 1.0, 0.0] )
        self._up_axis = up_axis
        if not isinstance(self._up_axis, torch.Tensor):
            self._up_axis = torch.from_numpy(np.array(up_axis))
        self._up_axis = MU.normalize(self._up_axis.cuda())

        self.reset_rays(self._up_axis)

    @torch.no_grad
    def _rotation(self, to_numpy=True):
        U,V,W = self.uvw_frame(self._position, self._look_at, self._up_axis)
        if to_numpy:
            return torch.stack([MU.normalize(U), MU.normalize(V), MU.normalize(W)], dim=1).cpu().detach().numpy()
        else:
            return torch.stack([MU.normalize(U), MU.normalize(V), MU.normalize(W)], dim=1)

    @property
    def pose(self):
        # first move camera to radius
        res = np.eye(4, dtype=np.float32)
        res[2, 3] = self.radius
        # rotate
        rot = np.eye(4, dtype=np.float32)
        
        rot[:3, :3] = self._rotation()
        res = rot @ res
        # translate
        res[:3, 3] -= self._position.cpu().detach().numpy()
        return np.round(res, 3)

    @property
    def view(self):
        return np.linalg.inv(self.pose)

    @property
    def intrinsics(self):
        focal = self.width / (2 * np.tan(np.radians(self.fov) / 2))
        return np.array([focal, focal, self.width // 2, self.height // 2], dtype=np.float32)

    def orbit(self, dx: float, dy: float):
        # rotate along camera up/side axis! (y-axis)
        # side = self._rotation[:3, 0]  # why this is side --> ? # already normalized.
        # rotvec_x = self.up * np.radians(-0.05 * dx)
        # rotvec_y = side * np.radians(-0.05 * dy)
        # self.rot = R.from_rotvec(rotvec_x) * R.from_rotvec(rotvec_y) * self.rot
        
        # Use quaternions to rotate position, dx corresponds to y-axis rotation, dy to x-axis
        rel_pos = self._position - self._look_at
        cos_rads = (MU.dot(self._up_axis, rel_pos) / MU.length(rel_pos)).cpu().numpy()
        rads     = np.acos(cos_rads)
        speed = np.sin(rads)

        dx = (dx*0.1 / self.height) * speed
        dy = (dy*0.1 / self.width)

        if (speed < np.sin(np.pi / 100)):
            # to prevent gimbal lock issues while keeping an upright oriented camera, prevent dy to point further towards pole
            if np.sign(dy) == np.sign(np.pi*0.5 - rads):
                dy = 0
        
        d_rot = Quaternion.quaternions_to_rotation( 
            Quaternion.normalize(MU.float4(1, dy,dx, 0))
        )
        rot = self._rotation(False) # adjust for current rotation
        # FIXME gimbal lock
        self._position[...] = self.radius * (rot @ d_rot) @ (MU.float3(0,0,-1)) # (0,0,-1) is assumed default position (in a z up world)
        self._position[...] += self._look_at # adjust for current center to look at

        self.reset_origin()
        self.reset_rays(self._up_axis)
        
    def scale(self, delta):
        self.radius = max(0.01, self.radius * (1.1 ** (-delta)) )
        self._position[...] = self._look_at + self.radius * MU.normalize(self._position - self._look_at)
        self.reset_origin()
        self.reset_rays(self._up_axis)
    
    def pan(self, dx: float, dy: float, dz=0):
        # pan in camera coordinate system (careful on the sensitivity!)
        _offset = self.radius * 0.0001 * self._rotation(False)[:3, :3] @ MU.float3(-dx, dy, dz)
        self._position += _offset
        self._look_at += _offset
        self.reset_origin()
        self.reset_rays(self._up_axis)


class GUI:
    def __init__(self, camera: OrbitCamera, 
                 render_fn: Callable, render_kwargs: dict, hide_gui=False, mode="render", debug=True):
        self.W = camera.width
        self.H = camera.height
        self.debug = debug
        
        self.render_fn = render_fn
        self.render_kwargs = render_kwargs
        self.scene: Scene = render_kwargs["scene"]
        
        self.cam = camera

        self.render_buffer = np.zeros((self.H, self.W, 3), dtype=np.float32)
        self.resize_fn = torchvision.transforms.Resize((self.H, self.W), antialias=True)
        self.downsample = 1
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)

        self.interaction_buffer: list[Callable] = []

        self.should_exit = False
        self.need_update = True
        self.menu = None
        self.mode = None
        self.step()
        self.mode = mode if mode in self.menu else self.menu[0]
        self._hide_gui = hide_gui
        dpg.create_context()
        self.register_dpg()

    def exit(self, *args, **kwrgs):
        self.should_exit = True

    def __del__(self):
        dpg.destroy_context()

    def get_buffer(self, render_results: dict, mode=None):
        if render_results is None or mode is None:
            # print("not found")
            output = ( MU.float3(0xF7, 0x06, 0xDA) / 255 * torch.ones(self.H, self.W, 3, dtype=torch.float32, device='cuda') ).detach().cpu().numpy()
        else:
            # print("render")
            try:
                output = render_results[mode]
            except Exception as e:
                print(render_results.keys())
                raise e
            
            output = torch.nan_to_num(output.reshape(self.H, self.W, -1), -1)
            
            if mode == "depth":
                # environment intersections are defined as distance = 0
                # ignore!
                _min = max(output[output != 0].min(), 0)
                output = (output - _min) / (output.max() - _min)
            elif mode == "intersections":
                output = output.clamp_max(128) / 128
            elif mode == "normal":
                output = output * 0.5 + 0.5

            if output.shape[2] == 1:
                output = output.repeat(1, 1, 3)
            
            if (self.H, self.W) != tuple(output.shape[0:2]):
                output = self.resize_fn(output)

            output = output.contiguous().detach().cpu().numpy() # permute(1, 2, 0).
        return output

    @property
    def custom_cam(self) -> Camera:
        # w2c = self.cam.view
        # R = w2c[:3, :3].T
        # T = w2c[:3, 3]
        # down = self.downsample
        # H, W = self.H // down, self.W // down
        # fovy = self.cam.fovy * np.pi / 180
        # fovx = fovy * W / H
        # custom_cam = Camera(colmap_id=0, R=R, T=-T,
        #                     FoVx=fovx, FoVy=fovy, fx=None, fy=None, cx=None, cy=None,
        #                     image=torch.zeros(3, H, W), image_name=None, uid=0)
        # return custom_cam
        return self.cam

    @torch.no_grad
    def render(self):
        self.step()
        dpg.render_dearpygui_frame()
        if self.need_update:
            self.scene.gaussian_cloud.reset_cached_views()

    @torch.no_grad
    def step(self):
        self.start.record()
        render_pkg = self.render_fn(viewpoint_camera=self.custom_cam, mode=self.mode, **self.render_kwargs)
        self.end.record()
        torch.cuda.synchronize()
        t = self.start.elapsed_time(self.end)

        buffer1 = self.get_buffer(render_pkg, self.mode)
        self.render_buffer = buffer1

        if t == 0:
            fps = 0
        else:
            fps = int(1000 / t)

        if self.menu is None:
            # FIXME
            # self.menu = [k for k, v in render_pkg.items() if
            #              isinstance(v, torch.Tensor) and np.array(v.shape).prod() % (self.H * self.W) == 0]
            self.menu = ["render", "bbox", "normal", "depth", "transmittance", "intersections"]
        else:
            if not self._hide_gui:
                dpg.set_value("_log_infer_time", f'{t:.4f}ms ({fps} FPS)')
            dpg.set_value("_texture", self.render_buffer)
        
        # for improved runtime stability, apply input view changes only once rendering has finished!
        for _ in range(len(self.interaction_buffer)):
            self.interaction_buffer.pop(0)()
            self.need_update = True

        torch.cuda.synchronize()

    def register_dpg(self):
        ### register texture
        with dpg.texture_registry(show=False):
            dpg.add_raw_texture(self.W, self.H, self.render_buffer, format=dpg.mvFormat_Float_rgb, tag="_texture")

        ### register window
        # the rendered image, as the primary window
        with dpg.window(tag="_primary_window", width=self.W, height=self.H, pos=(0,0)):
            # add the texture
            dpg.add_image("_texture")

        dpg.set_primary_window("_primary_window", True)
        # dpg.set_frame_callback(0, lambda x: print(x))

        # control window
        if not self._hide_gui:
            with dpg.window(label="Control", tag="_control_window", width=300, height=200):

                # button theme
                with dpg.theme() as theme_button:
                    with dpg.theme_component(dpg.mvButton):
                        dpg.add_theme_color(dpg.mvThemeCol_Button, (23, 3, 18))
                        dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (51, 3, 47))
                        dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (83, 18, 83))
                        dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5)
                        dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 3, 3)

                with dpg.group(horizontal=True):
                    dpg.add_text("Infer time: ")
                    dpg.add_text("no data", tag="_log_infer_time")

                # rendering options
                with dpg.collapsing_header(label="Options", default_open=True):
                    # mode combo
                    def callback_change_mode(sender, app_data):
                        self.mode = app_data
                        self.need_update = True

                    dpg.add_combo(self.menu, label='mode', default_value=self.mode, callback=callback_change_mode)

                    def callback_set_downsample(sender, app_data):
                        self.downsample = app_data
                        self.need_update = True

                    # dpg.add_slider_int(label="Downsample", min_value=1, max_value=8, format="x%d",
                    #                 default_value=self.downsample, callback=callback_set_downsample)

                    # fov slider
                    def callback_set_fovx(sender, app_data):
                        self.cam.fov = app_data                        
                        self.interaction_buffer.append(lambda: self.cam.reset_rays())

                    dpg.add_slider_int(label="FoV (vertical)", min_value=1, max_value=120, format="%d deg",
                                    default_value=self.cam.fov, callback=callback_set_fovx)

                # debug info
                if self.debug:
                    with dpg.collapsing_header(label="Debug"):
                        # pose
                        dpg.add_separator()
                        dpg.add_text("Camera Pose:")
                        dpg.add_text(str(self.cam.pose), tag="_log_pose")
                        dpg.add_separator()
                        dpg.add_text(f"Total amount of Gaussians: {self.render_kwargs["scene"].gaussian_cloud.active_gaussians}")

        ### register camera handler
        def callback_camera_drag_rotate(sender, app_data):
            if not dpg.is_item_focused("_primary_window"):
                return

            dx = app_data[1]
            dy = app_data[2]

            self.interaction_buffer.append(lambda: self.cam.orbit(dx, dy))

            if self.debug:
                dpg.set_value("_log_pose", str(self.cam.pose))

        def callback_camera_wheel_scale(sender, app_data):
            if not dpg.is_item_focused("_primary_window"):
                return

            delta = app_data

            self.interaction_buffer.append(lambda: self.cam.scale(delta))

            if self.debug:
                dpg.set_value("_log_pose", str(self.cam.pose))

        def callback_camera_drag_pan(sender, app_data):
            if not dpg.is_item_focused("_primary_window"):
                return

            dx = app_data[1]
            dy = app_data[2]

            self.interaction_buffer.append(lambda: self.cam.pan(dx, dy))

            if self.debug:
                dpg.set_value("_log_pose", str(self.cam.pose))

        with dpg.handler_registry():
            dpg.add_mouse_drag_handler(button=dpg.mvMouseButton_Left, callback=callback_camera_drag_rotate)
            dpg.add_mouse_wheel_handler(callback=callback_camera_wheel_scale)
            dpg.add_mouse_drag_handler(button=dpg.mvMouseButton_Right, callback=callback_camera_drag_pan)

        dpg.create_viewport(title='3D Gaussian Rendering Viewer', width=self.W, height=self.H, resizable=False, disable_close=True)
        dpg.set_exit_callback(self.exit)

        ### global theme
        with dpg.theme() as theme_no_padding:
            with dpg.theme_component(dpg.mvAll):
                # set all padding to 0 to avoid scroll bar
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0, category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0, category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_CellPadding, 0, 0, category=dpg.mvThemeCat_Core)

        dpg.bind_item_theme("_primary_window", theme_no_padding)

        dpg.setup_dearpygui()
        dpg.show_viewport()


with torch.no_grad():
    if __name__ == '__main__':
        # Set up command line argument parser
        parser   = ArgumentParser(description="Testing script parameters")
        model    = ModelParams(parser)
        pipeline = PipelineParams(parser)
        parser.add_argument("--iteration", default=-1, type=int)
        parser.add_argument("--skip_train", action="store_true")
        parser.add_argument("--skip_test", action="store_true")
        parser.add_argument('-t', '--type', choices=['render','neilf'], default='render')
        parser.add_argument("--quiet", action="store_true")
        parser.add_argument("-c", "--checkpoint", type=str, default=None,
                            help="resume from checkpoint")
        parser.add_argument("--scale", type=int, default=1)
        parser.add_argument('--hdr2ldr', action="store_true")
        parser.add_argument("--hide_gui", action="store_true")
        parser.add_argument("--bounding_boxes", action="store_true")
        

        args = parser.parse_args()
        print("Rendering " + args.model_path)

        # Initialize system state (RNG)
        safe_state()
        dataset = model.extract(args)
        pipe = pipeline.extract(args)

        # load scene (without predefined camera views?)
        gaussians = GaussianCloud( max_sh_degree=dataset.sh_degree, train=False )
        
        checkpoints = glob.glob(os.path.join(args.model_path, "chkpnt*.pth"))
        if args.checkpoint is not None or len(checkpoints) > 0 and args.iteration < 0:
            if args.checkpoint is not None:
                checkpoint = args.checkpoint
            else:
                checkpoint = sorted(checkpoints, key=lambda x: int(x.split("chkpnt")[-1].split(".")[0]))[-1]
            (model_params, first_iter) = torch.load(checkpoint, weights_only=False)
            gaussians.create_from_ckpt(checkpoint, restore_optimizer=False)
            scene = Scene(gaussians)
        else:
            try:
                scene = Scene.load_scene(gaussians, dataset, load_iteration=args.iteration)
            except FileNotFoundError as e:
                # no model could be found, load random scene instead
                print(e)

                g_count = 2_000_000
                gaussians = GaussianCloud( allocate_objects=g_count, max_sh_degree=dataset.sh_degree, train=False )
                scene = Scene(gaussians)
                from utils import GPU

                spread = 1    # should be approx. same as camera -z
                gaussians.add_gaussian_batch(
                    MU.float3(1, 1, 0.5) * torch.rand( g_count, 3, dtype=torch.float32, device=GPU )*2*spread-spread + MU.float3(0, 0, 0),
                    (torch.ones( g_count, 3, dtype=torch.float32, device=GPU )+0.1)*0.01,# * 2 + 0.1,
                    Quaternion.normalize( torch.rand( g_count, 4, dtype=torch.float32, device=GPU ) + 0.01 ),
                    # None,
                    torch.rand( g_count, 3, dtype=torch.float32, device=GPU ) / 2 + 0.5,
                    torch.rand( g_count, dtype=torch.float32, device=GPU ) * 0.5 # 0.5 # random densities between 0.0 and 0.5
                )
        
        render_fn = render # render_fn_dict[args.type]
        background = MU.float3(1, 1, 1) if dataset.white_background else MU.float3(0, 0, 0)

        # load first camera from cameras.json if existing as initial state
        center = gaussians.positions.mean(dim=0)
        if os.path.exists( os.path.join(args.model_path, "cameras.json") ):
            with open(os.path.join(args.model_path, "cameras.json"), 'r') as file:
                camInfo = MultiViewCamera.JSON_to_cameraInfo(json.load(file)[0])

            # c2w = cam.c2w.detach().cpu().numpy()
            # H, W = int(cam.image_height / args.scale), int(cam.image_width / args.scale)
            fovx = camInfo.fov_x

            if fovx is None:
                fovx = focal2fov(camInfo.fx, camInfo.width)

            fovx = np.rad2deg(fovx)

            V = camInfo.R @ (0,1,0)

            up_axis = MU.float3(0,0,0)
            up_axis[np.argmax(V)] = 1

            camera = OrbitCamera(
                camInfo.height, camInfo.width, position=MU.float3(*camInfo.T), look_at=center, fov=fovx,
                up_axis=up_axis
            )     
        else:
            H, W = dataset.width if dataset.width > 0 else 800, dataset.height if dataset.height > 0 else 800
            fovx = 50 # * np.pi / 180
            
            # camera = OrbitCamera(H, W, MU.float3(0,-4,0), center, fovx, MU.float3(0,0,1))
            camera = OrbitCamera(H, W, MU.float3(0,0,-4), center, fovx, MU.float3(0,1,0))
        
        render_kwargs = {
            "scene": scene,
            "pipeline": pipe,
            "bg_color": background,
            "is_training": False
        }

        windows = GUI(
            camera,
            render_fn=render_fn, render_kwargs=render_kwargs,
            hide_gui=args.hide_gui,
            mode="bbox" if args.bounding_boxes else "render",
        ) # mode='pbr')
        
        while not windows.should_exit:
            windows.render()
