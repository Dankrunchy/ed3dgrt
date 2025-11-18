#pragma once

struct Params
{
    // this will hold the same values as in RayGenData (if the SBT was filled, currently nullptr)
    float3*       __restrict__  origins;
    float3*       __restrict__  directions;
    
    // geometry information, this will only be used for gaussians, mesh interoperability must be thought about!
    float3*       __restrict__  positions;
    float3*       __restrict__  scales;
    Quaternion*   __restrict__  quaternions;

    float3*       __restrict__  shs;
    float*        __restrict__  densities;

    unsigned int                active_sh_degree;
    unsigned int                max_sh_coeffs;   // already squared max_degree, i.e. total amount of coefficients for max degree
    
    // To be filled
    float3*       __restrict__  image;
    float*        __restrict__  transmittance;
    float*        __restrict__  T_sum;          // sum of each individual transmittance (required for amount of intersection loss)
    float3*       __restrict__  normals;
    float3*       __restrict__  bbox;
    float*        __restrict__  depth;
    float*        __restrict__  depth2;
    float*        __restrict__  ids_weight;     // per gaussian object
    float*        __restrict__  intersections;  // how many gaussians per ray
    float*        __restrict__  ray_accum_grad; // per ray, weighted accumulated gradient (criteria for cloning)
    
    float*        __restrict__  ray_scale_grad; // TEST, per ray accumulated scale gradient
    float*        __restrict__  ray_quat_grad;  // TEST, per ray accumulated scale quaternion

    float*        __restrict__  accum_grad;     // per gaussian object
    float*        __restrict__  accum_scale;    // per gaussian object
    float*        __restrict__  accum_quat;     // per gaussian object
    float*        __restrict__  radii;          // per gaussian object

    // image information
    float3*       __restrict__  bg_color;
    // unsigned int                image_width;
    // unsigned int                image_height;
    float                       scene_extent;   // deprecated, don't use
    unsigned int                amount_rays;    // deprecated, don't use

    float*        __restrict__  max_distance;  // per ray, only used by backward pass, can be nullptr

    OptixTraversableHandle      handle;
};


struct RayGenData
{
};
