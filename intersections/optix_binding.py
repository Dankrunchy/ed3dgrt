#!/usr/bin/env python3

#
# Copyright (c) 2021, NVIDIA CORPORATION. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
from __future__ import annotations
import optix # build optix package locally using 'https://github.com/NVIDIA/otk-pyoptix'
import os
import cupy as cp   # CUDA bindings
from cupy.typing import ArrayLike
import numpy as np  # Packing of structures in C-compatible format
from numpy.typing import NDArray
from torch import Tensor

import ctypes       # C interop helpers
from cuda.bindings import nvrtc 

from intersections import path_util
from utils import TimeTracker
from typing import Optional, Type, Union, NewType, TYPE_CHECKING

# if TYPE_CHECKING:
#     from scene import Scene
#     from intersections import IntersectionTrace


#-------------------------------------------------------------------------------
#
# Util 
#
#-------------------------------------------------------------------------------

# Additional TypeHints
PTX_Code        = NewType("PTX_Code",       str)
MemoryPointer   = NewType("MemoryPointer",  int)
CuArray         = Union[ArrayLike, NDArray]

DEBUG_PRINT = False
# set to false for more performance
DEBUG = False


def debug_print(*args):
    if DEBUG_PRINT:
        print(*args)


def checkNVRTC(result, prog = None):
    if result[0].value:
        if prog:
            (res, logsize) = nvrtc.nvrtcGetProgramLogSize(prog)
            if not res.value:
                log = b" " * logsize
                nvrtc.nvrtcGetProgramLog(prog, log)
                print(log.decode())
        raise RuntimeError("NVRTC error code={}({})".format(result[0].value, nvrtc.nvrtcGetErrorString(result[0])[1]))
    if len(result) == 1:
        return None
    elif len(result) == 2:
        return result[1]
    else:
        return result[1:]


class Logger:
    def __init__( self ):
        self.num_mssgs = 0

    def __call__( self, level, tag, mssg ):
        debug_print( "[{:>2}][{:>12}]: {}".format( level, tag, mssg ) )
        self.num_mssgs += 1


def log_callback( level, tag, mssg ):
    debug_print( "[{:>2}][{:>12}]: {}".format( level, tag, mssg ) )


def round_up( val: int, mult_of: int ) -> int:
    """
    rounds up to closest 'mult_of', i.e.
    round_up( 7,  32 )  == 32
    round_up( 33, 64 )  == 64
    """
    return val if val % mult_of == 0 else val + mult_of - (val % mult_of)


def get_aligned_itemsize( formats: list, alignment: int ) -> int:
    names = [ f'x{i}' for i in range(len(formats)) ]

    temp_dtype = np.dtype( { 
        'names'   : names,
        'formats' : formats, 
        'align'   : True
        } )
    return round_up( temp_dtype.itemsize, alignment )


def optix_version_gte( version: tuple[int, int, int] ):
    if optix.version()[0] >  version[0]:
        return True
    if optix.version()[0] == version[0] and optix.version()[1] >= version[1]:
        return True
    return False


def array_to_device_memory( array: NDArray|Tensor|None, stream=cp.cuda.Stream(), out_ptr: MemoryPointer = None ) -> MemoryPointer:
    """
    Copies a numpy `array` to the GPU/device and returns pointer to its location.  
    PyTorch also supports `__cuda_array_interface__`, so zero-copy data exchange between CuPy and PyTorch 
    can be achieved at no cost.  
    For PyTorch Tensors only the pointer to the data of `array` is returned.
    ```
    # convert a torch tensor to a cupy array
    a = torch.rand((4, 4), device='cuda')
    b = cp.asarray(a)
    p: MemoryPointer = b.data.ptr
    ```

    Args:
        array (NDArray | Tensor | None): data that's wanted on the device. if `array` is a torch Tensor, it *must* already be on the device. If `array` is `None` returns a nullpointer.
        stream (cuda Stream, optional): The cuda stream on which to launch the memcopy operations. Defaults to cp.cuda.Stream() aka the Default Stream 0.
        out_ptr (MemoryPointer, optional): Only used if `array` is a numpy array. Copies data inside `out_ptr`, which can lead to segmentation faults. Defaults to None.

    Returns:
        MemoryPointer: A void pointer to the first element of the data array
    """
    if type(array) is np.ndarray:
        byte_size = array.size * array.dtype.itemsize

        h_ptr: ctypes.c_void_p  = ctypes.c_void_p( array.ctypes.data )
        d_mem: MemoryPointer    = cp.cuda.memory.alloc( byte_size ) if out_ptr is None else out_ptr
        d_mem.copy_from_async( h_ptr, byte_size, stream )
    elif type(array) is cp.ndarray:
        return array.data.ptr
    elif type(array) is Tensor:
        # assume only other alternative is Tensor that is already on the device
        d_mem: MemoryPointer    = array.data_ptr()
    elif array is None:
        d_mem = 0
    else:
        # assume data is already a pointer
        d_mem = array
    return d_mem


def compile_optix( cuda_file: str, **preprocessor) -> PTX_Code:
    """
    Adds preprocessor macros to content of `cuda_file` and compiles into OptiX Assembly Code 

    Args:
        cuda_file (str): path to file to be compiled
        preprocessor (dict[str, Any]): will be used as #define {preprocessor.key()} {preprocessor.value()} inside the JIT compiled code

    Returns:
        PTX_Code: PTX assembly code

    Raises:
        `FileNotFoundError`
        `NVRTCException` if errors in cuda code
    """
    src = ( '\n'.join( [ f'#define {_key} {str(_val).lower()}' for _key, _val in preprocessor.items() ] ) + '\n' ).encode()
    with open( cuda_file, 'rb' ) as f:
        src += f.read()
    
    # nvrtc_dll = os.environ.get('NVRTC_DLL')
    # if nvrtc_dll is None:
    #     nvrtc_dll = ''
    # debug_print("NVRTC_DLL = {}".format(nvrtc_dll))

    compile_options = [
        b'-use_fast_math', # also deactivates doubles mostly!
        # b'--prec-div=true',
        b'--fmad=true',
        # b'-G', # no code optimizations
        # b'--gpu-architecture=compute_80', # specifically for RTX3090
        # b'--gpu-architecture=sm_80', # specifically for RTX3090
        # b'-lineinfo', # for nsight
        b'-default-device',
        b'-std=c++11',
        b'-rdc', b'true', # relocatable device code (rdc) = true
        b'--device-int128',  # required for fixed point numbers
        f'-I{path_util.CUDA_TK_PATH}'.encode(),
        f'-I{path_util.INCLUDE_PATH}'.encode(),
        f'-I{os.path.join(os.path.dirname(__file__), "optix_raycasting")}'.encode()   # include this path for headers
    ]
    # Optix 7.0 compiles need path to system stddef.h
    # the value of optix.stddef_path is compiled in constant. When building
    # the module, the value can be specified via an environment variable, e.g.
    #   export PYOPTIX_STDDEF_DIR="/usr/include/linux"
    if not optix_version_gte( (7,1) ):
        compile_options.append( f'-I{path_util.stddef_path}' )

    # Create program
    # nvrtcCreateProgram(char *src, char *name, int numHeaders, headers: Optional[Tuple[bytes] | List[bytes]], includeNames: Optional[Tuple[bytes] | List[bytes]])
    prog = checkNVRTC( nvrtc.nvrtcCreateProgram(src, cuda_file.encode(), 0, [], []) )

    # prog = Program( src.decode(), cuda_file,
    #                 lib_name= nvrtc_dll )
    # ptx = prog.compile( compile_options )

    # Compile program
    checkNVRTC(nvrtc.nvrtcCompileProgram(prog, len(compile_options), compile_options), prog)

    # Get PTX from compilation
    ptxSize = checkNVRTC(nvrtc.nvrtcGetPTXSize(prog))
    ptx = b" " * ptxSize
    checkNVRTC(nvrtc.nvrtcGetPTX(prog, ptx))

    return ptx


#-------------------------------------------------------------------------------
#
# Optix setup
#
#-------------------------------------------------------------------------------

# Additional TypeHints
DeviceContext               = NewType("DeviceContext",          None)
OptixTraversableHandle      = NewType("OptixTraversableHandle", int )   # for the BVH
PipelineOptions             = NewType("PipelineOptions",        None)
OptixModule                 = NewType("OptixModule",            None)
OptixProgramGroup           = NewType("OptixProgramGroup",      None)
OptixPipeline               = NewType("OptixPipeline",          None)
ShaderBindingTable          = NewType("ShaderBindingTable",     None)


def create_ctx( log_level: int = 4 ) -> DeviceContext:
    debug_print( "Creating optix device context ..." )

    # Note that log callback data is no longer needed.  We can
    # instead send a callable class instance as the log-function
    # which stores any data needed
    global logger
    logger = Logger()
    
    # OptiX param struct fields can be set with optional
    # keyword constructor arguments.
    ctx_options = optix.DeviceContextOptions( 
            logCallbackFunction = logger,
            logCallbackLevel    = log_level
            )

    # They can also be set and queried as properties on the struct
    if optix.version()[1] >= 2 and DEBUG: # assuming at least major version 7
        # activate this only for debugging!
        ctx_options.validationMode = optix.DEVICE_CONTEXT_VALIDATION_MODE_ALL 

    cu_ctx = 0 
    return optix.deviceContextCreate( cu_ctx, ctx_options )


def create_accel( ctx: DeviceContext, vertices: CuArray | Tensor, d_gas_output_buffer: MemoryPointer = None, d_temp_buffer_gas: MemoryPointer = None,
                  update: bool = False, fast_build: bool = False, 
                  stream=cp.cuda.Stream() ) -> tuple[OptixTraversableHandle, MemoryPointer, MemoryPointer]:
    """Create acceleration structure (BVH) for the given `DeviceContext`.
    Please note that currently only a Geometry Acceleration Structure (GAS) is created and not an
    Instance Acceleration Structure (IAS), the OptiX Code identifies the object index through modulo operations (as each object has the same amount of vertices)

    Args:
        ctx (DeviceContext): reference to device, use `create_ctx()`
        vertices (CuArray | Tensor): All geometry vertices.
        d_gas_output_buffer (MemoryPointer, optional): Pointer to allocated GAS memory.  
            If none, allocate new buffer (beware of memory leaks). Defaults to None.
        d_temp_buffer_gas (MemoryPointer, optional): Pointer to additional memory required for GAS building.  
            If none, allocate new buffer (beware of memory leaks) . Defaults to None.
        update (bool, optional): Allows updating the BVH instead of rebuilding it.  
            Must be True even when building the BVH from scratch (i.e. when the MemoryPointers are nullptrs) when eventual updating is required. Defaults to False.
        fast_build (bool, optional): If true builds fast, otherwise optimize for fast traces. Defaults to False.
        stream (cuda Stream, optional): The cuda stream on which to launch the memcopy operations. Defaults to cp.cuda.Stream() aka the Default Stream 0.

    Returns:
        tuple[OptixTraversableHandle, MemoryPointer, MemoryPointer]: tuple with: 
            - reference to BVH which must be forwarded to the OptiX Kernel Launch so it can be 
            used to detect intersections.
            - pointer to the allocated memory for the BVH. Use as input for this function when size stays the same to reuse memory.
            - pointer to the additional allocated memory required for BVH building. Use as input for this function when size stays the same to reuse memory.
    """
    
    # NOTE one can't change the build flags during an update! 
    accel_options = optix.AccelBuildOptions(
        buildFlags = ( int( optix.BUILD_FLAG_PREFER_FAST_BUILD ) if fast_build else int( optix.BUILD_FLAG_PREFER_FAST_TRACE ) ) | # int( optix.BUILD_FLAG_ALLOW_COMPACTION ) |
            int( optix.BUILD_FLAG_ALLOW_UPDATE ), #  | int( optix.BUILD_FLAG_ALLOW_RANDOM_VERTEX_ACCESS ),
        operation = optix.BUILD_OPERATION_UPDATE if update else optix.BUILD_OPERATION_BUILD
    )

    vertices = vertices.reshape(-1,3)
    triangle_input_flags         = [ optix.GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL ] # setting this flag prevents optix from intersecting the same triangle multiple times
    triangle_input               = optix.BuildInputTriangleArray()
    triangle_input.vertexFormat  = optix.VERTEX_FORMAT_FLOAT3
    triangle_input.numVertices   = vertices.shape[0]
    triangle_input.vertexBuffers = [ array_to_device_memory( vertices ) ]
    triangle_input.flags         = triangle_input_flags
    triangle_input.numSbtRecords = 1

    # TODO, calculate only on rebuild? i.e. not when using update
    gas_buffer_sizes = ctx.accelComputeMemoryUsage( [accel_options], [triangle_input] )

    if d_temp_buffer_gas is None or not update: # update condition should be enough for tempSize
        with stream:
            if d_temp_buffer_gas is not None:
                # to prevent memory leak!
                cp.cuda.runtime.free( d_temp_buffer_gas ) 
                del d_temp_buffer_gas
            
            # allocate memory if new structure or non existent yet
            # *don't* use
            # "d_temp_buffer_gas: MemoryPointer = cp.cuda.alloc( gas_buffer_sizes.tempSizeInBytes )"
            # as you can't properly free memory allocated with cp.cuda.alloc for some reason
            d_temp_buffer_gas: MemoryPointer    = cp.cuda.runtime.malloc( gas_buffer_sizes.tempSizeInBytes )
        stream.synchronize()
    
    if d_gas_output_buffer is None or not update:
        with stream:
            if d_gas_output_buffer is not None:
                # to prevent memory leak!!
                cp.cuda.runtime.free( d_gas_output_buffer ) 
                del d_gas_output_buffer

            # allocate memory if new structure or non existent yet
            # *don't* use
            # d_gas_output_buffer: MemoryPointer = cp.cuda.alloc( gas_buffer_sizes.outputSizeInBytes )
            # as you can't properly free memory allocated with cp.cuda.alloc for some reason
            d_gas_output_buffer: MemoryPointer = cp.cuda.runtime.malloc( gas_buffer_sizes.outputSizeInBytes )
        stream.synchronize()

    gas_handle: OptixTraversableHandle = ctx.accelBuild(
        stream.ptr,  # CUDA stream
        [ accel_options ],
        [ triangle_input ],
        d_temp_buffer_gas,
        gas_buffer_sizes.tempSizeInBytes,
        d_gas_output_buffer,
        gas_buffer_sizes.outputSizeInBytes,
        [] # emitted properties
    )

    return ( gas_handle, d_gas_output_buffer, d_temp_buffer_gas )


def set_pipeline_options(trace_depth: int = 1) -> PipelineOptions:
    """Initializes Optix so that Payload per Ray will be used for insertion sorting.
    Since only 32 Registers for payload and 2 values required for entry, maximum of 16

    Args:
        trace_depth (int, optional): maximum of 16 allowed. Defaults to 1.

    Returns:
        PipelineOptions: contains settings needed for module and pipeline creation, such as how much (stack) memory to reserve for payload and attributes of the programs

    """
    if optix.version()[1] >= 2 or optix.version()[0] >= 8:
        return optix.PipelineCompileOptions(
            usesMotionBlur      = False,
            # traversableGraphFlags = int( optix.TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING ),
            traversableGraphFlags = int( optix.TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS ),   # only one type of geometry
            numPayloadValues = 0 + trace_depth*2,
            numAttributeValues = 1+2,   # for triangle barycentric
            exceptionFlags = int( optix.EXCEPTION_FLAG_NONE ),
            pipelineLaunchParamsVariableName = "params",
            usesPrimitiveTypeFlags = optix.PRIMITIVE_TYPE_FLAGS_TRIANGLE
        )
    else:
        return optix.PipelineCompileOptions(
            usesMotionBlur      = False,
            traversableGraphFlags = int( optix.TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS ),
            numPayloadValues = 0 + trace_depth*2,
            numAttributeValues = 1+2,   # for triangle barycentric
            exceptionFlags = int( optix.EXCEPTION_FLAG_NONE ),
            pipelineLaunchParamsVariableName = "params",
        )


def create_module( ctx: DeviceContext, pipeline_options: PipelineOptions, compiled_ptx: PTX_Code ) -> OptixModule:
    """Modules are compiled OptiX programs (per file basis)

    Args:
        ctx (DeviceContext): reference to device, use `create_ctx()`
        pipeline_options (PipelineOptions): contains options about payloads and attributes. Returned by `set_pipeline_options`
        compiled_ptx (PTX_Code): self explanatory, use `compile_optix` to get ptx code

    Returns:
        OptixModule: compiled program/file packed as a OptiX Module
    """
    debug_print( "Creating OptiX module ..." )

    module_options = optix.ModuleCompileOptions(
        maxRegisterCount = optix.COMPILE_DEFAULT_MAX_REGISTER_COUNT,
        optLevel         = optix.COMPILE_OPTIMIZATION_DEFAULT,
        debugLevel       = optix.COMPILE_DEBUG_LEVEL_DEFAULT # COMPILE_DEBUG_LEVEL_NONE
        )

    module, log = ctx.moduleCreate(
        module_options,
        pipeline_options,
        compiled_ptx
        )
    debug_print( "\tModule create log: <<<{}>>>".format( log ) )
    return module


def create_program_groups( ctx, module: OptixModule ) -> list[OptixProgramGroup]:
    """
    Program groups can consist of several modules which are then integrated into the OptiX pipeline.
    This is similar to to the linking process during building a C program.

    For our use case we only have a single `module`, which implements all (required) stages in the pipeline
    
    The OptiX pipeline consists of:
    Ray generation
        The entry point into the ray tracing pipeline, invoked by the system in parallel for each
        pixel, sample, or other user-defined work assignment. See “Ray generation launches”
        (page 113).

    Intersection
        Implements a ray-primitive intersection test, invoked during traversal. See “Traversing
        the scene graph” (page 8) and “Ray information” (page 123).

    Any hit
        Called when a traced ray finds a new, potentially closest, intersection point, such as for
        shadow computation. See “Ray information” (page 123).

    Closest hit
        Called when a traced ray finds the closest intersection point, such as for material
        shading. See “Constructing a path tracer” (page 77).

    Miss
        Called when a traced ray misses all scene geometry. See “Constructing a path tracer” (page 77).
    
    Exception
        Exception handler, invoked for conditions such as stack overflow and other errors. See
        “Exceptions” (page 132).
    
    Direct callables
        Similar to a regular CUDA function call, direct callables are called immediately. See
        “Callables” (page 139).
    
    Continuation callables
        Unlike direct callables, continuation callables are executed by the scheduler. See
        “Callables” (page 139).

    Returns:
        list[OptixProgramGroup]: returns program group for ray generation programs, ray miss programs and ray hit (only anyhit) programs.
            These programs are all defined in the same module.
            NOTE: for mesh integration which is possible, multiple modules might be utilized 
    """
    debug_print( "Creating program groups ... " )

    raygen_program_desc                         = optix.ProgramGroupDesc()
    raygen_program_desc.raygenModule            = module
    raygen_program_desc.raygenEntryFunctionName = "__raygen__rg"
    raygen_prog_groups, log = ctx.programGroupCreate(
        [ raygen_program_desc ]
    )
    debug_print( "\tProgramGroup raygen create log: <<<{}>>>".format( log ) )

    miss_prog_group_desc                        = optix.ProgramGroupDesc()
    miss_prog_group_desc.missModule             = module
    miss_prog_group_desc.missEntryFunctionName  = "__miss__ms"
    miss_prog_groups, log = ctx.programGroupCreate(
        [ miss_prog_group_desc ]
    )
    debug_print( "\tProgramGroup mis create log: <<<{}>>>".format( log ) )

    hitgroup_prog_group_desc                             = optix.ProgramGroupDesc()
    # hitgroup_prog_group_desc.hitgroupModuleCH            = module
    # hitgroup_prog_group_desc.hitgroupEntryFunctionNameCH = "__closesthit__ch"
    hitgroup_prog_group_desc.hitgroupModuleAH            = module
    hitgroup_prog_group_desc.hitgroupEntryFunctionNameAH = "__anyhit__ah"
    hitgroup_prog_groups, log = ctx.programGroupCreate(
        [ hitgroup_prog_group_desc ]
    )
    debug_print( "\tProgramGroup hitgroup create log: <<<{}>>>".format( log ) )

    return [ raygen_prog_groups[0], miss_prog_groups[0], hitgroup_prog_groups[0] ]


def create_pipeline( ctx, program_groups: list[OptixProgramGroup], 
                    pipeline_compile_options: PipelineOptions ) -> OptixPipeline:
    """
    Creates Pipeline using the listed program groups and the pipeline compile options.
    This configures the required stack sizes for the programs.

    Returns:
        OptixPipeline: pipeline with required stack sizes configured 
    """
    debug_print( "Creating pipeline ... " )

    """
    https://github.com/owl-project/owl/discussions/168
    Re maxTraceDepth: maxTraceDepth is an optix flag the specifies how deeply you can nest optixTrace calls: 
    in optix, you can launch new rays in two places - raygen and closest hit program - and that flag configures
    the pipeline to specify how deep you can nest those calls. If you only ever trace rays in the raygen program,
    then your nesting depth is only 1; if you want to trace a ray from raygen, and want that ray's CH program 
    to trace another ray (say, a shadow ray) then you'll have depth of 2; if you want the CH program to implemen path
    tracing by recursively tracing more rays from CH programs, then you'll have to use even more of a depth.

    Note this is expensive, though, since optix has to keep some state around to realize this nesting/recursion.
    Usually (well, IMHO) it is usually better to realize any sort of recursion in the raygen program, using a while
    loop around a single, one-deep trace call in raygen.
    """
    max_trace_depth = 1
    pipeline_link_options                   = optix.PipelineLinkOptions()
    pipeline_link_options.maxTraceDepth     = max_trace_depth

    log = ""

    pipeline = ctx.pipelineCreate(
        pipeline_compile_options,
        pipeline_link_options,
        program_groups,
        log
    )
    
    stack_sizes = optix.StackSizes()
    for prog_group in program_groups:
        if optix_version_gte( (7,7) ):
            optix.util.accumulateStackSizes( prog_group, stack_sizes, pipeline )
        else: 
            optix.util.accumulateStackSizes( prog_group, stack_sizes )
    # dc = direct    call
    # cc = continued call
    ( dc_stack_size_from_trav, dc_stack_size_from_state, cc_stack_size ) = \
        optix.util.computeStackSizes(
            stack_sizes,
            max_trace_depth,
            0,  # maxCCDepth
            0   # maxDCDepth
        )

    pipeline.setStackSize(
            dc_stack_size_from_trav,
            dc_stack_size_from_state,
            cc_stack_size,
            1   # maxTraversableDepth
    )

    return pipeline


def create_sbt( prog_groups: list[OptixProgramGroup]) -> tuple[ShaderBindingTable, MemoryPointer, MemoryPointer, MemoryPointer]:
    """The shader binding table (SBT) is an array that contains information about the location of
    programs and their parameters (records).
    A record is an array element of the SBT that consists of a header and a data block

    Args:
        prog_groups (list[OptixProgramGroup]): takes in ProgramGroups of `create_program_groups()` and binds it into the SBT

    Returns:
        tuple[ShaderBindingTable, MemoryPointer, MemoryPointer, MemoryPointer]: reference to shader binding table and references to
            the allocated memory of the SBT program records. These have to be stored in order for cupy (the allocator) not to free the resources!
    """
    debug_print( "Creating sbt ... " )

    # FIXME adapt based on requirements!
    (raygen_prog_group, miss_prog_group, hitgroup_prog_group ) = prog_groups

    # Header size is 32Byte 
    header_format = '{}B'.format( optix.SBT_RECORD_HEADER_SIZE )

    #
    # raygen record, use pointers on device memory
    #
    formats = [ header_format, ] # 'u8', 'u8'
    itemsize = get_aligned_itemsize( formats, optix.SBT_RECORD_ALIGNMENT )
    dtype = np.dtype( {
        'names'     : [ 'header', ],
        'formats'   : formats,
        'itemsize'  : itemsize,
        'align'     : True  
    } )
    h_raygen_sbt = np.array( [ ( 0, ) ], dtype = dtype )
    optix.sbtRecordPackHeader( raygen_prog_group, h_raygen_sbt )
    d_raygen_sbt = array_to_device_memory( h_raygen_sbt )

    # TODO REMOVE ME
    # miss record TODO change to environment map or sth similar
    #
    formats = [ header_format, ]
    itemsize = get_aligned_itemsize( formats, optix.SBT_RECORD_ALIGNMENT )
    dtype = np.dtype( {
        'names'     : [ 'header', ],
        'formats'   : formats,
        'itemsize'  : itemsize,
        'align'     : True  
    } )
    h_miss_sbt = np.array( [ (0, ) ], dtype = dtype )
    optix.sbtRecordPackHeader( miss_prog_group, h_miss_sbt )
    d_miss_sbt = array_to_device_memory( h_miss_sbt )

    #
    # hitgroup record, use pointers on device memory
    formats = [ header_format, ]
    itemsize = get_aligned_itemsize( formats, optix.SBT_RECORD_ALIGNMENT )
    dtype = np.dtype( {
        'names'     : [ 'header', ],
        'formats'   : formats,
        'itemsize'  : itemsize,
        'align'     : True  
        } )
    h_hitgroup_sbt = np.array( [ ( 0, ) ], dtype=dtype )
    optix.sbtRecordPackHeader( hitgroup_prog_group, h_hitgroup_sbt )
    d_hitgroup_sbt = array_to_device_memory( h_hitgroup_sbt )

    return optix.ShaderBindingTable(
        raygenRecord                = d_raygen_sbt.ptr,
        missRecordBase              = d_miss_sbt.ptr,
        missRecordStrideInBytes     = h_miss_sbt.dtype.itemsize,
        missRecordCount             = 1,
        hitgroupRecordBase          = d_hitgroup_sbt.ptr,
        hitgroupRecordStrideInBytes = h_hitgroup_sbt.dtype.itemsize,
        hitgroupRecordCount         = 1
    ), d_raygen_sbt, d_miss_sbt, d_hitgroup_sbt


#-------------------------------------------------------------------------------
#
# main
#
#-------------------------------------------------------------------------------
from pathlib import Path

class OptiXBinding:
    """
    Keeps track of device memory OptiX requires and provides interface to launch the OptiX pipeline.
    There should be 2 `OptiXBinding` Instances, one for the forward pass, and one for backward.
    """
    def __init__( self, ctx: DeviceContext = None ):
        """declares most variables and initializes device context

        Args:
            ctx (DeviceContext, optional): If no existing device reference is provided, a new 
                context is created through `create_ctx()`. Defaults to None.
        """
        self.ctx: DeviceContext                 = ctx if ctx else create_ctx()
        self.raytrace_ptx: Optional[PTX_Code]   = None
        self.param_ptr: MemoryPointer           = None
        self.d_gas_output_buffer: MemoryPointer = None  # required for BVH updates without causing memory leaks
        self.d_temp_buffer_gas: MemoryPointer   = None  # required for BVH updates without causing memory leaks
        self.stream                             = cp.cuda.Stream()
        
        self.pipeline:      OptixPipeline       = None
        self.module:        OptixModule         = None
        self.prog_groups:   OptixProgramGroup   = None
        self.sbt:           ShaderBindingTable  = None
        

    def compile(self, forward=True, training=True, for_torch=False, **preprocessor):
        """compile code based on requirements, needs to be called only once.
        **preprocessor will be used as `#define {preprocessor.key()} {preprocessor.value()}` added to the top of the file.

        Args:
            forward (bool, optional): if `False` compile backward pass otherwise forward pass. Defaults to `True`.
            training (bool, optional): if training code shall be used. Can only be `False` for forward pass.
                The non training code is more optimized, returning/filling less values. Defaults to `True`.
            for_torch(bool, optional): Set to `True` only if you want to use the pytorch render pipeline.
                In that case only the sorted IDs of the intersections (batch wise) and the distance to the mesh are
                provided. Defaults to `False`.
        """
        if not self.raytrace_ptx or preprocessor != self._prepro:
            self._prepro = preprocessor
            if for_torch:
                forward_cu = "intersects.cu"
            else:
                forward_cu = f"forward{'_only' if not training else ''}.cu"
            raytrace_cu = os.path.join(os.path.dirname(__file__), 'optix_raytracing', forward_cu if forward else 'backward.cu')
            self.raytrace_ptx         = compile_optix( raytrace_cu, **preprocessor )

    def prepare_pipeline(self, trace_depth: int):
        """prepare OptiX modules and pipeline (no need to call as long the trace_depth stays the same).  
        SBT is using the allocated memory in `IntersectionTrace`  
        
        Args:
            trace_depth (int): How many intersections are registered and sorted per trace call.  
                Maximum of 16 allowed (and usually also most efficient).

        NOTE:
            The OptiX binding does currently **NOT** support the freeing of ressources, so if this method is called
            often, it **WILL** lead to **memory leaks**! So please use sparingly and optimally only once.
        
        NOTE:
            It might be beneficial to introduce an OptiX based Ray generation that doesn't require
            as much memory (Currently rays are created in python using pytorch).
            In that case, create a new camera.cu file and implement a `__device__`
            function casting the rays and append the file in a similar matter as with the primitives! 
        """
        # check if pipeline already exists and destroy it to prevent memory leaks
        # NOTE these functions exist in the C-API but are apparently not mapped to the python interface
        # In other words, DO NOT CREATE LOADS OF PIPELINE!
        if self.pipeline is not None and False: # uncomment `and False` once these functions are supported
            optix.pipelineDestroy( self.pipeline )
            optix.programGroupDestroy( self.prog_groups )
            optix.moduleDestroy( self.module )
        
        pipeline_options    = set_pipeline_options( trace_depth )
        self.module         = create_module( self.ctx, pipeline_options, self.raytrace_ptx )
        
        self.prog_groups    = create_program_groups( self.ctx, self.module )
        self.pipeline       = create_pipeline( self.ctx, self.prog_groups, pipeline_options )

    def prepare_sbt(self):
        """Prepare Shader Binding Table, this has to be done every time a new pipeline is created.
        """
        self.sbt, self.d_raygen_sbt, self.d_miss_sbt, self.d_hitgroup_sbt = create_sbt(self.prog_groups)
        # self.d_raygen_sbt, self.d_miss_sbt, self.d_hitgroup_sbt 
        # have to be stored, otherwise these values might get overwritten thorugh the cupy garbage collector and will lead to crashes!
    
    def build_acceleration_structure(self, ctx: DeviceContext, vertices: NDArray, update: bool = False, fast_build: bool = False) -> OptixTraversableHandle:
        """Creates new acceleration structure (BVH) using vertices or updates existing one.  
        For the latter case the vertices array must have the same structure as the previous GAS.

        Args:
            ctx (DeviceContext): Device Context so that GAS can be built for multiple instances of 
                `OptixBinding` at the same time.
            vertices (NDArray): Cupy Array with all vertices of the bounding box structure
            update (bool, optional): Set to `True` only if there was no change to the amount of primitives, otherwise (`update == False`) a rebuild is peformed. Defaults to False.
            fast_build (bool, optional): Faster building time but slower tracing. Might be advantageous during training
                where BVH has to be rebuilt/updated every iteration. Defaults to False.

        Returns:
            OptixTraversableHandle: Pointer to the Handle that is given to optixLaunch
        """
        # NOTE updating is also possible!
        TimeTracker.start_tracking("acceleration structure")
        self.gas_handle, self.d_gas_output_buffer, self.d_temp_buffer_gas = create_accel( ctx, vertices, self.d_gas_output_buffer, self.d_temp_buffer_gas, update, fast_build, self.stream )
        self.stream.synchronize()   # not required and less asynchronous, but for tracking time
        TimeTracker.stop_tracking("acceleration structure")

        return self.gas_handle

    def launch(self, params: list[tuple[str, str, MemoryPointer|int]], amount_rays: int):
        """Launches OptiX raytracing. Uses and updates the tensors specified inside `params`.

        Args:
            params (list[tuple[str, str, MemoryPointer | int]]): list of all parameters in numpy compatible format. This specifically means a list of:
                - data format specifiying type and size in bytes, e.g. u8 -> unsigned 64 bit integer (i.e pointer), u4 -> unsingned 32 bit integer, f8 -> double 
                - name of the variable (should be the same as in CUDA)
                - either pointer (stored as integer or MemoryPointer) to the data on the device or the appropriate value as a c_type compatible variable
                Please watch out for memory alignment, which must be a multiple of 64 bit for the entire structure (when only using pointers, this is always the case)
            amount_rays (int): The total amount of rays (threads) to launch. The ray directions must be retrieved through `params`.
        """
        TimeTracker.start_tracking("preparing optix launch")
        # self.stream.synchronize()

        formats = [ x[0] for x in params ]
        names   = [ x[1] for x in params ]
        values  = [ x[2] for x in params ]
        itemsize = get_aligned_itemsize( formats, 8 )
        params_dtype = np.dtype( {
            'names'   : names,
            'formats' : formats,
            'itemsize': itemsize,
            'align'   : True 
            } )
        h_params = np.array( [ tuple(values) ], dtype=params_dtype )
        
        # stream = cp.cuda.Stream()
        d_params = array_to_device_memory( h_params, self.stream, out_ptr=self.param_ptr )
        
        self.stream.synchronize()    # this costs too much time currently
        TimeTracker.stop_tracking("preparing optix launch")
        
        TimeTracker.start_tracking("optix_execution")
        optix.launch(
            self.pipeline,
            self.stream.ptr,
            d_params.ptr,
            h_params.dtype.itemsize,
            self.sbt,
            amount_rays, # height
            1, # width,
            1  # depth
        )    
        self.stream.synchronize()
        TimeTracker.stop_tracking("optix_execution")