#pragma once

struct Params
{
    float3*       __restrict__  origins;
    float3*       __restrict__  directions; 
    
    // geometry information, this will only be used for gaussians, mesh interoperability must be thought about!
    float3*       __restrict__  positions;
    float3*       __restrict__  scales;
    Quaternion*   __restrict__  quaternions;

    float3*       __restrict__  shs;    // the coefficients
    float*        __restrict__  densities;

    unsigned int                active_sh_degree;
    unsigned int                max_sh_coeffs;   // already squared max_degree, i.e. total amount of coefficients for max degree
    
    // image information
    float3*       __restrict__  image;
    float3*       __restrict__  bg_color;
    float*        __restrict__  final_T;        // for each pixel what transmittance has been reached
    float*        __restrict__  final_T_sum;    // for each pixel what T_sum has been reached (counts from transmittance = 1.0f)
    float*        __restrict__  final_depth;    // for each pixel what depth 
    float*        __restrict__  final_depth2;   // for each pixel what depth2
    float                       scene_extent;   // deprecated!
    unsigned int                amount_rays;    // unsused but needed for memory alignment
    // unsigned int                image_width;
    // unsigned int                image_height;

    float*      __restrict__    max_distance;  // given by forward pass, contains optix_distance to last intersection (plus offset), might be zero

    OptixTraversableHandle      handle;

    // gradients
    float3*       __restrict__  dL_dpos;
    float3*       __restrict__  dL_dscales;
    Quaternion*   __restrict__  dL_dquats;
    float3*       __restrict__  dL_dshs;
    float*        __restrict__  dL_ddens;
    
    // image gradient, can be appended only once the gradient is created
    float3*       __restrict__  dL_dpixels;
    float*        __restrict__  dL_dtransmittance;
    float*        __restrict__  dL_dintersections;
    float*        __restrict__  dL_ddepth;
    float*        __restrict__  dL_ddepth2;
};
