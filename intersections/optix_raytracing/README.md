## OptiX Ray Tracing
This (optix_raytracing) folder contains the code for ray_generation, miss and other programs **except** for the intersection program which is defined by the primitives.
Each `.cu` file takes a bunch of C Preprocessor directives for JIT-compiling the current requirements into the Code.
The most important ones, that exist in each file are
`TRIANGLES_PER_OBJECT` and `BUFFER_SIZE`.

`TRIANGLES_PER_OBJECT` defines the amount of vertices per bounding box/mesh of a particle as an integer and is an early and naive solution to not using a TLAS. For the Icosahedron mesh, this should default to 20.

`BUFFER_SIZE` defines the amount of intersections that can be stored per trace and is limited by the amount of registers/payloads available for each OptiX program.
There are a total of 32 available registers, per entry we need to store the distance (for odering) and the particle's index.  
3DGRT has already shown that using 16 is the ideal size in terms of speed, so this number fits nicely.  
If training were to converge so efficiently, that less than 16 intersections are required per pixel on average, then decreasing this buffer size will also increase render/inference speed.

There are multiple files which depict older states of the project and support different purposes  

### Forward Pass
#### `intersects.cu`
Contains the functionality required for the PyTorch renderer using OptiX retrieved intersection ID retrieval. Python must provide a Tensor of shape (height, width, configured buffer size = `b`) which is then filled by the program. If there are less than `b` intersections per pixel, the remaining entries are filled with the ID `-1`.

A fully torch based intersection retrieval is also supported wihtout using OptiX, but in that case no BVH structure can be used and each pixel must iterate over all objects, it is therefore very slow. 

#### `forward.cu`
The forward pass/inference that should only be used during training. There are additional calls that are used for analyzing/debugging the training progress, such as a reprojection of the accumulated position gradient.

Calculates the RGB image and all other views required for the loss calculation.

Add `#define STABLE_GRADIENT true` as one of the preprocessor macros for better numerical stability

#### `forward_only.cu`
The same as `forward.cu`, but more optimized and without training specific subroutines.



### Backward Pass
#### `backward_naive.cu`
As the name implies, this file contains a very early and naive implementation of the backward pass, where the inference and backpropagation component are still separated and uses buffer values for calculating intermediate losses.

This file should **not** be used anymore and is only left inside the project as its structure is more similar to the manual derivations.
For more detailed informations, please regard `backward.cu` where the comments are also more recent. 

#### `backward.cu`
Mostly the same as `backward_naive.cu`, but more optimizations and algorithm simplifications.

At the beginning of the file one can define additional boolean macros controlling which components of the depth variance gradients are applied, and whether the original depth variance or the modified version shall be used.

Add `#define STABLE_GRADIENT true` as one of the preprocessor macros for better numerical stability

#### `backward_fixpoint.cu`
To analyze the numerical instabilities encountered during development, this variant was created using a custom fixed point number library that can be found in `utils/fixed_point_number.h`. It supports up to 128 bit integer operations and can be analyzed more easiliy due to its monolithic and entirely local application.  
Contrary to floating point numbers, the precision can be manually chosen and adapted to the value range the number is going to be in.

This file is also deprecated and might not contain all optimizations done in `backward.cu`.