"""
Adapted from Relightable3DGaussians, added more typehints and documentation
"""
from argparse import ArgumentParser, Namespace, RawTextHelpFormatter
import sys
import os
import json


def DO_NO_TRACK():
    """import this file and call immediately at the beginning of an entry file
    to deactivate function time tracking
    """
    global TRACK_TIMES
    TRACK_TIMES = False

TRACK_TIMES = True


class ArgumentParserWithDefaults(ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs["formatter_class"] = RawTextHelpFormatter
        super().__init__(*args, **kwargs)
        
    def add_argument(self, *args, help=None, default=None, **kwargs):
        if help is not None:
            kwargs['help'] = help
            
        if default is not None and args[0] != '-h':
            kwargs['default'] = default
            # if help is not None:
            _help = kwargs.get('help', '')
            kwargs['help'] = f'{_help} Default: {default}'.strip()
        super().add_argument(*args, **kwargs)


class GroupParams:
    """Place holder class, arguments will be set by `extract()` using `setattr` directly"""
    pass


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none: bool = False):
        """Base Class for different Argument subsections of the program

        Args:
            parser (ArgumentParser): reference to the `ArgumentParser` that should have been created in the main
            name (str): Name of the Argument Group
            fill_none (bool, optional): sets all parsed arguments to `None` if `True`. Defaults to `False`.
        """
        group = parser.add_argument_group(name)
        # adds all `self.` variables as parameters
        for key, _value in vars(self).items():
            # add support for custom help messages
            if isinstance(_value, tuple):
                value, help_msg = _value
            else:
                value = _value
                help_msg = ""
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true" if value is False else "store_false", help=f"{help_msg} (Default: {value})".strip())
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t, help=f"{help_msg} (Default: {value})".strip())
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true" if value is False else "store_false", help=f"{help_msg} (Default: {value})".strip())
                else:
                    group.add_argument("--" + key, default=value, type=t, help=f"{help_msg} (Default: {value})".strip())

    def extract(self, args: Namespace) -> GroupParams:
        """extracts arguments from argparse Namespace and fills new class GroupParams with arguments.
        i.e.:
        ```bash
        python main.py --arg1 Hello -b World
        ```
        =>  
        ```python
        GroupParams.arg1 = "Hello"
        GroupParams.b    = "World"
        ```
        
        Args:
            args (Namespace): Namespace retrieved by using `argparse.parse_args`

        Returns:
            GroupParams: new class filled with arguments
        """
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group


class ModelParams(ParamGroup):
    def __init__(self, parser: ArgumentParser, sentinel: bool = False):
        """Sets default parameters for the Model, can be overwritten by argument parser.
        
        If variables start with '_' then this is to be interpreted as an "-" shorthand notation for argparse.  
        i.e.:
        ```python
        self._source_path
        ```
        =>  
        ```bash
        python main.py --source_path ...
        \t==
        python main.py -s ...
        ```

        Args:
            parser (ArgumentParser): reference to the `ArgumentParser` that should have been created in the main
            sentinel (bool, optional): sets all parsed arguments to `None` if `True`. Defaults to False.
        """
        self.sh_degree          = (3, "The maximum degree of Spherical Harmonics that will be used")
        self._source_path       = ("", "path to dataset to train")
        self._model_path        = ("output", "path from which to load/store trained model from/to")
        self._images            = "images"
        # FIXME, allow multiple resolutions?
        self._resolution        = (1.0, "scaling of original picture, takes precedence over width and height. Must be bigger than 0.0 (otherwise original resolution)")
        # TODO width and height is not used at the moment
        self.width              = (-1,  "-1 means resolution of input images is used as width, otherwise in pixels")
        self.height             = (-1,  "-1 means resolution of input images is used as height, otherwise in pixels")
        self.max_objects        = (1_000_000, "The upper limit on gaussians that can exist in one scene at the same time")
        self.extra_objects      = (0, "how many objects to add at initialization")
        
        self._white_background  = False
        self.random_background  = (False, "Takes precedence over `white_background`")
        self.data_device        = "cuda"
        self.eval               = False
        self.debug_tensors      = (False, "Enables tensor tracking, useful to find torch memory issues")
        # self.global_shs_degree  = 3
        # self.env_resolution     = 16
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args: Namespace) -> GroupParams:
        """extracts arguments from argparse Namespace and fills new class GroupParams with arguments.
        i.e.:
        ```bash
        python main.py --arg1 Hello -b World
        ```
        =>  
        ```python
        GroupParams.arg1 = "Hello"
        GroupParams.b    = "World"
        ```
        
        Args:
            args (Namespace): Namespace retrieved by using `argparse.parse_args`

        Returns:
            GroupParams: new class filled with arguments
        """
        g = super().extract(args)
        g.source_path = os.path.abspath( g.source_path )
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser: Namespace):
        """Sets default parameters for the Pipeline, can be overwritten by argument parser

        Args:
            parser (ArgumentParser): reference to the `ArgumentParser` that should have been created in the main
        """
        # self.compute_SHs_python          = False
        # self.compute_cov3D_python        = False
        # self.tracing                     = False
        # self.sample_num                  = 64
        self.debug                       = False
        self.no_histograms               = (False, "If enabled, no introspection histograms are created. Will make training faster and the run log files smaller.")
        self.no_hist_export              = (False, "If enabled, histogram (data) will not be written into folders. 'no_histograms' must not be set for this flag to have any effect.")
        self.save_training_vis           = False
        self.save_training_vis_iteration = 1000
        self.trace_depth                 = (16, "How many intersections are gathered in one optix trace up to a maximum of 16")
        self.stochastic_sampling         = (False, "If enabled, uses a randomly sampled subsection of the camera for evaluation. Please note that PSNR "
                                                   "cannot be used together with stochastic sampling. The rate of subsamples (proportional) can be set with '--stochastic_sample_rate'")
        self.stochastic_sample_rate      = (0.1, "How many pixels of the selected resolution will be selected for stochastic sampling. The training will be faster on cost of quality. Requires `--stochastic_sampling` to be set.")
        
        self.sh_pos_gradient             = (False, "If enabled, uses classical Spherical Harmonics gradients that also affect the position gradient.")
        self.depth_var_mod               = (False, "If enabled, uses modified depth variance, leading to flatter surfaces.")
        
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        """Sets default parameters for the Optimization, can be overwritten by argument parser

        Args:
            parser (ArgumentParser): reference to the `ArgumentParser` that should have been created in the main
        """
        self.iterations             = 30_000

        self.position_lr_init       = 0.00016   # 0.000016
        self.position_lr_final      = 0.0000016  # 0.0000016
        self.position_lr_delay_mult = 0.1
        self.position_lr_max_steps  = 30_000
        self.normal_lr              = 0.012
        self.sh_lr                  = 0.0025
        self.opacity_lr             = 0.025  # 0.05 also in Nvidia Paper
        self.scaling_lr             = 0.005 # 0.005
        self.rotation_lr            = 0.001 # 0.001
        # self.env_lr                 = 0.1
        # self.env_rest_lr            = 0.001

        self.albedo_lr              = 0.01
        self.roughness_lr           = 0.01
        self.emissivity_lr          = 0.01  # TODO
        # self.light_lr               = 0.001
        # self.light_rest_lr          = 0.0001
        # self.light_init             = 3.0
        # self.visibility_lr          = 0.0025
        # self.visibility_rest_lr     = 0.0025

        self.percent_dense          = (0.01, "If a gaussian exeeds this percentage of the scene size, it's not cloned anymore, but instead split (Default 1%).") # 0.001
        self.densification_interval = (100, "In what iteration interval densification will be done. Setting this to zero will use the amount of training images as the interval.")
        # self.pruning_interval       = (100, "In what iteration interval pruning will be done. Defaults to same interval as densification."
        #                                "This should be higher than the amount of pictures in a scene to prevent gaussians from being pruned that are specific to a certain viewpoint")
        self.opacity_reset_interval = 3000
        self.densify_from_iter      = 500
        self.densify_until_iter     = 10_000
        self.final_prune_at         = (self.iterations - 1_000, "When to do a final pruning do get rid of most useless floaters")
        
        self.minimal_procreation_age        = (0, "How many densification intervals must pass before a primitive is allowed to clone or split. Cannot be bigger than 127.")
        self.procreation_recovery           = (0, "How many densification intervals must pass before a primitive is allowed to clone after it cloned itself already. Cannot be bigger than 127.")
        self.image_contribution_threshold   = (0.0001, "How much a gaussian must at least contribute to the color value of a pixel during one training interval, otherwise it will be pruned due to insignificance.")

        # self.screen_occupancy_threshold    = (0.1 / (800*800*100), "How much weighted space/pixels of the image per <densification_interval> must hit the gaussian for it to not be pruned. "
        #                                                   "The value is achieved by calculating <weighted intersected_rays during the interval> / (<width>*<height>*<densification_interval>). "
        #                                                   "For the default value this would be a cumulated weight at least 0.1 over all images of one interval. This handles both minimum size, hidden gaussians (not reachable) as well as outliers. "
        #                                                   "Please note, that when using stochastic sampling this may lead to some issues and may require some tweaking.")
        
        self.densify_grad_threshold         = 0.0002 # 0.0002
        self.densify_grad_scale_threshold   = (3e-4, "For now only as a DEBUG visualization")
        self.densify_grad_quat_threshold    = (8e-6, "For now only as a DEBUG visualization") # 0.0002
        self.densify_grad_normal_threshold  = 2e-9
        self.normal_densify_from_iter       = 0
        
        self.lambda_depth                   = 0.0
        self.lambda_depth_smooth            = 0.0
        self.lambda_mask_entropy            = 0.0
        self.lambda_intersections           = (0.0, "Penalize the amount of intersections required for a pass. Use values smaller than 1e-4, this regularizer causes large gradients!")
        self.lambda_intersections_treshold  = (16, "Up to how many intersections are allowed per ray before it's penalized. Should be a multiple of `trace_depth`")
        
        self.lambda_opacity                 = 0.0
        self.lambda_opacity_start_iteration = 5000
        self.lambda_surface                 = 0.0
        
        self.lambda_normal_render_depth     = 0.0
        self.lambda_normal_mvs_depth        = 0.0
        self.lambda_normal_smooth           = 0.0
        self.lambda_point_entropy           = 0.0        
        self.lambda_density_cross_entropy   = 0.0
        self.lambda_orientation             = 0.0
        self.lambda_orientation_from_iter   = 5000
        self.lambda_depth_var               = 0.0
        self.lambda_scaling                 = 0.0
        
        self.lambda_dssim                   = 0.2
        self.lambda_pbr                     = 1
        # self.lambda_light               = 0.0
        # self.lambda_base_color          = 0.0
        # self.lambda_base_color_smooth   = 0.0
        # self.lambda_roughness_smooth    = 0.0
        # self.lambda_light_smooth        = 0.0
        # self.lambda_visibility_smooth   = 0.0
        # self.lambda_visibility          = 0.0
        # self.lambda_env_smooth          = 0.0

        super().__init__(parser, "Optimization Parameters")


def get_combined_args(parser: ArgumentParser) -> Namespace:
    """Retrieves predefined values from a config file that's located where the model is saved in `cfg_args`
    This requires the parameter `--model_path` to be present!  
    
    Parameters configured over the command line take priority over the config file!
    
    NOTE The file will be (re)created if not loaded from cfg_args! This is primarily useful for rerunning with optimal
    found values
    
    Args:
        parser (ArgumentParser): reference to the `ArgumentParser` that should have been created in the main

    Returns:
        Namespace: Merged Namespace between config file and parsed arguments
    """
    cmdlne_string = sys.argv[1:]
    args_cmdline: Namespace = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
            args_cfgfile: dict = json.loads(cfgfile_string)
            # args_cfgfile = eval(cfgfile_string) #  don't use eval..., bad practice! use json for dict loading instead
    except TypeError:
        print("Config file not found")
        args_cfgfile: dict = {}
    
    # merge Namespaces / only the dicts
    merged_dict = args_cfgfile.copy()  # vars(args_cfgfile).copy()
    
    for k, v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    
    return Namespace(**merged_dict)
