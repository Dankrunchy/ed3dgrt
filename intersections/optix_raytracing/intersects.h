#pragma once

struct Params
{
    float3* __restrict__    origins;
    float3* __restrict__    directions; 
    float*  __restrict__    t_min;

    int*    __restrict__    primitive_ids;
    // float3* __restrict__    intersections;
    float*  __restrict__    distances;
    int*    __restrict__    masks; 

    OptixTraversableHandle  handle;
};


struct RayGenData
{
};
