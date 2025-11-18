"""
This might have to be changed depending on the system!
"""
from pathlib import Path
import os
import subprocess as sp
import re


WORKSPACE_PATH = Path(__file__).parent.parent.absolute()

# Execute install.sh to extract OptiX SDK appropriately
# Use install.sh to get correct version
__OPTIX_VERSION = ''
try:
    with open(WORKSPACE_PATH / "install.sh", "r") as file:
        _content = file.read()
        match = re.search(r'OPTIX_VERSION="((\d\.?)+)"', _content)
        if match:
            __OPTIX_VERSION = match.group(1)
except FileNotFoundError:
    print("'install.sh' which is used to extract the OptiX version could not be found.\n" \
            "Please restore an older version of the repository.")
    exit(1)

INCLUDE_PATH = Path( WORKSPACE_PATH, "submodules", f"NVIDIA-OptiX-SDK-{__OPTIX_VERSION}-linux64-x86_64", "include" )

match = re.search(r'release ((\d\.?)+)', sp.check_output("nvcc --version", shell=True, text=True))
if match:
    __CUDA_VERSION = match.group(1)
else:
    raise OSError("The NVCC Compiler could not be found. Please use the provided installation script.")

CONDA_PATH = os.environ.get("CONDA_PREFIX")
VIRTUAL_ENV = os.environ.get("VIRTUAL_ENV")
CUDA_TK_PATH=""
if CONDA_PATH and not VIRTUAL_ENV:
    # if installed with conda (conda exists and no virtual environment is active)
    CUDA_TK_PATH    = Path(CONDA_PATH) / Path( "targets", "x86_64-linux", "include" )
elif os.name == 'posix':
    CUDA_TK_PATH    = Path( "/usr", "local", f"cuda-{__CUDA_VERSION}", "include" )
elif os.name == 'nt':
    CUDA_TK_PATH    = Path( "C:/", "Program Files", "NVIDIA GPU Computing Toolkit", "CUDA", "include" )
else:
    raise OSError("iOS is not supported")

assert Path(INCLUDE_PATH).exists(), f"Set <INCLUDE_PATH> to the include folder of the OptiX-SDK, {INCLUDE_PATH} is not valid"
assert Path(CUDA_TK_PATH).exists(), f"Set <CUDA_TK_PATH> to the include folder of the CUDA kit, {CUDA_TK_PATH} is not valid"

INCLUDE_PATH = str( INCLUDE_PATH )
CUDA_TK_PATH = str( CUDA_TK_PATH )

print("Passed path checks")