from __future__ import annotations
import warnings
import functools
from dataclasses import dataclass
import torch
from torch import Tensor, tensor
import torch.cuda as tc
from numpy.typing import NDArray
from numpy import ndarray
import numpy as np
import random
import os
import uuid
from datetime import datetime
import json
from pathlib import Path

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

from typing import Optional, NewType, TYPE_CHECKING

if TYPE_CHECKING:
    from argparse import Namespace


WORKSPACE_PATH = Path(__file__).parent.parent.absolute()


def deprecated(stacklevel=2):
    """This is a decorator which can be used to mark functions
    as deprecated. It will result in a warning being emitted
    when the function is used.
    https://stackoverflow.com/questions/2536307/decorators-in-the-python-standard-lib-deprecated-specifically#30253848
    
    If the stacklevel is negative, then the warning will be printed only once
    with the absolute level
    """
    def new_func(func):
        func.__called = False
        @functools.wraps(func)
        def _inner(*args, **kwargs):
            if stacklevel >= 0 or not func.__called:
                warnings.simplefilter('always', DeprecationWarning)  # turn off filter
                warnings.warn("Call to deprecated function {}.".format(func.__name__),
                            category=DeprecationWarning,
                            stacklevel=abs(stacklevel))
                warnings.simplefilter('default', DeprecationWarning)  # reset filter
                func.__called = True
            return func(*args, **kwargs)
        return _inner
    return new_func


def static_vars(**kwargs):
    """
    Static variables for functions. If used within a class use `<class>.<method>.<variable>`, not `self.<method>.<variable>`!\n
    Value will be the same for all instances of the same class!
    
    Usage:
    ```python
    @static_vars(counter=0)
    def foo():
        foo.counter += 1
        print "Counter is %d" % foo.counter
        
    class Test:
        @static_vars(counter=0)
        def foo(self):
            Test.foo.counter += 1
            print "Counter is %d" % Test.foo.counter
    ```
    """
    def decorate(func):
        for k in kwargs:
            setattr(func, k, kwargs[k])
        return func
    return decorate
    

# Global device shortcuts
# assumes CUDA device is available
GPU = torch.device("cuda:0")
CPU = torch.device("cpu")

def get_GPU_memory() -> tuple[int, int]:
    """returns free and total memory in bytes"""
    if tc.is_available():
        return tc.mem_get_info()
    else:
        return 0, 0
    
    
def get_GPU_memory_total() -> int:
    if tc.is_available():
        return tc.mem_get_info()[1]
    else:
        return 0


def get_GPU_memory_free() -> int:
    if tc.is_available():
        return tc.mem_get_info()[0]
    else:
        return 0


def safe_state():
    """
    sets seed to 0 for all relevant packages and sets default device to `GPU`
    """
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device( GPU )
    
    
def prepare_output_and_logger(args: Namespace) -> Optional[SummaryWriter]:
    """Returns Tensorboard `SummaryWriter` based on arguments given by argument parser
    from the `__main__` file.

    Creates logs into "./output" from CWD if not specified otherwise by `args.model_path`.  
    The Tensorboard log itself will be stored in a subfolder named `runs`.

    Args:
        args (Namespace): Namespace with all named attributes used for main task.  
                          `args.model_path` determines the output folder of the logs.

    Returns:
        Optional[SummaryWriter]: Tensorboard log writer if tensorboard is installed, otherwise `None`
    """
    if not args.model_path:
        args.model_path = "./output/"

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    
    # write json dict instead of Namespace that has to be `eval`ed
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        # cfg_log_f.write( str(Namespace(**vars(args))) )
        cfg_log_f.write( json.dumps( vars(args) ) )

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        run_date = datetime.now().strftime("%Y%m%d-%H%M%S")
        tb_writer = SummaryWriter( Path(args.model_path) / "runs" / run_date )
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


class MathUtils:
    """
    This class must **not** to instantiated, instead use it as `namespace` in C++ would be used.

    This means only staticmethods or classmethods are allowed here!  
    MathUtils operates on torch Tensors only!
    """
    Float1 = NewType( "Float1", Tensor )
    Float2 = NewType( "Float2", Tensor )
    Float3 = NewType( "Float3", Tensor )
    Float4 = NewType( "Float4", Tensor )
    
    Matrix3x3 = NewType( "Matrix3x3", Tensor )
    Matrix4x4 = NewType( "Matrix4x4", Tensor )
    
    def __new__(cls):
        raise RuntimeError("Don't instantiate the `MathUtils` class!")
    
    @staticmethod
    def float1(x, device: Optional[torch.device|str] = GPU) -> Float1:
        """creates a float32 Tensor with only one element"""
        return torch.tensor([x], dtype=torch.float32, device=device)
    
    @staticmethod
    def float2(x, y, device: Optional[torch.device|str] = GPU) -> Float2:
        """creates a flat float32 Tensor in a float2 style"""
        return torch.tensor([x,y], dtype=torch.float32, device=device)
    
    @staticmethod
    def float3(x, y, z, device: Optional[torch.device|str] = GPU) -> Float3:
        """creates a flat float32 Tensor in a float3 style"""
        return torch.tensor([x,y,z], dtype=torch.float32, device=device)
    
    @staticmethod
    def float4(w, x, y, z, device: Optional[torch.device|str] = GPU) -> Float4:
        """creates a flat float32 Tensor in a float4 style"""
        return torch.tensor([w, x,y,z], dtype=torch.float32, device=device)
    
    @staticmethod
    def matrix3x3(*args, device: Optional[torch.device|str] = GPU) -> Matrix3x3:
        """creates 3x3 float32 matrix with values of `args` (row first).  
        inserts 0.0 if too few arguments"""
        values = [ float(arg) for arg in args ]
        values.extend( [0.0]*9 )
        values = values[:9]
        return torch.tensor(values, dtype=torch.float32, device=device).reshape(3,3)
    
    @staticmethod
    def matrix4x4(*args, device: Optional[torch.device|str] = GPU) -> Matrix3x3:
        """creates 4x4 float32 matrix with values of `args` (row first).  
        inserts 0.0 if too few arguments"""
        values = [ float(arg) for arg in args ]
        values.extend( [0.0]*16 )
        values = values[:16]
        return torch.tensor(values, dtype=torch.float32, device=device).reshape(4,4)
    
    @staticmethod
    def dot(val1: Tensor, val2: Tensor, dim: int = None) -> Tensor:
        """allows to create dot products over multi-dimensional tensors (contrary to `torch.dot`)  
        if `dim == None` use all values"""
        return torch.sum( val1*val2, dim=dim )
    
    @staticmethod
    def length(values: Tensor, dim: int = None, eps=1e-12) -> Tensor:
        """returns euclidean lenght of vector.
        if `dim == None` use all values"""
        return torch.linalg.vector_norm(values, dim=dim)
        # return torch.sqrt( torch.sum( values*values, dim=dim ) + eps )
    
    @staticmethod
    def normalize(values: Tensor, dim=-1, eps=1e-12) -> Tensor:
        """normalize a tensor"""
        # return values / torch.sqrt( torch.sum(values*values, dim=dim, keepdim=True) + eps )
        return torch.nn.functional.normalize(values, dim=dim, eps=eps)
