/**
 * @file forward_only.cu
 * @author Daniel Kerezsy
 * @brief Mostly same as forward.cu, but more optimized for rendering without backward pass
 * @version 0.1
 * @date 2025-03-11
 * 
 * @copyright Copyright (c) 2025
 * 
 */
#ifndef TRIANGLES_PER_OBJECT
    #error The Macro `TRIANGLES_PER_OBJECT` was not defined. This is required for the intersection sorting to work! \
        Alternatively one could define a indexBuffer array during GAS creation, but since all objects share the same \
        amount of triangles this can be calculated on the fly 
    #define TRIANGLES_PER_OBJECT 1   // just for the IDE
#elif TRIANGLES_PER_OBJECT < 1
    #error `TRIANGLES_PER_OBJECT` must be at least 1!
#endif

#ifndef BUFFER_SIZE
    #error The Macro `BUFFER_SIZE` was not defined. This is required for the buffer to work!
    #define BUFFER_SIZE 1   // just for the IDE
#elif BUFFER_SIZE < 1
    #error `BUFFER_SIZE` must be at least 1!
#elif BUFFER_SIZE > 16
    #error `BUFFER_SIZE` can be 16 at max! (while using faster payloads)
#endif

#include <optix.h>

#include "constants.h"
#include "utils/vec_math.h"
#include "utils/rotations.h"
#include "utils/sh.h"
#include "utils/macro_boiler.h"

#include "forward.h"
// #include "helpers.h"
/* For the intersection program append this file with the code from the primitives OptiX code */

#include <cuda_runtime.h> // only for debugging to use printf

// Set of colors used for bbox rendering
__device__ __constant__ float3 BBOX_COLORS[] = {
	float3{ 1.f, 0.f, 0.f },
    float3{ 0.f, 1.f, 0.f },
    float3{ 0.f, 0.f, 1.f },
    float3{ 1.f, 1.f, 0.f },
    float3{ 0.f, 1.f, 1.f },
    float3{ 1.f, 0.f, 1.f },
    float3{ 1.f, 1.f, 1.f },
};
constexpr __device__ unsigned int BBOX_COLORS_LEN = 7U;

extern "C" {
__constant__ Params params;
}

/**
 * @brief Starts optix trace for a single ray and fills `indices` and `distances` buffer
 * 
 * @param handle reference to Acceleration Structure (AS)
 * @param ray_origin 
 * @param ray_direction 
 * @param tmin minimum ray distance for an intersection
 * @param tmax maximum ray distance for an intersection
 */
static __forceinline__ __device__ void trace(
        OptixTraversableHandle handle,
        float3                 ray_origin,
        float3                 ray_direction,
        float                  tmin,
        float                  tmax,
        unsigned int           (&indices)[BUFFER_SIZE],
        unsigned int           (&distances)[BUFFER_SIZE]
        )
{

    optixTrace(
            handle,
            ray_origin,
            ray_direction,
            tmin,
            tmax,
            0.0f,                // rayTime
            OptixVisibilityMask( 1 ),
            OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES,    // OPTIX_RAY_FLAG_NONE
            0,                   // SBT offset
            0,                   // SBT stride
            0,                   // missSBTIndex
            // primitive ids
            #if BUFFER_SIZE >= 1
                indices[0],
            #endif
            #if BUFFER_SIZE >= 2
                indices[1],
            #endif
            #if BUFFER_SIZE >= 3
                indices[2],
            #endif
            #if BUFFER_SIZE >= 4
                indices[3],
            #endif
            #if BUFFER_SIZE >= 5
                indices[4],
            #endif
            #if BUFFER_SIZE >= 6
                indices[5],
            #endif
            #if BUFFER_SIZE >= 7
                indices[6],
            #endif
            #if BUFFER_SIZE >= 8
                indices[7],
            #endif
            #if BUFFER_SIZE >= 9
                indices[8],
            #endif
            #if BUFFER_SIZE >= 10
                indices[9],
            #endif
            #if BUFFER_SIZE >= 11
                indices[10],
            #endif
            #if BUFFER_SIZE >= 12
                indices[11],
            #endif
            #if BUFFER_SIZE >= 13
                indices[12],
            #endif
            #if BUFFER_SIZE >= 14
                indices[13],
            #endif
            #if BUFFER_SIZE >= 15
                indices[14],
            #endif
            #if BUFFER_SIZE >= 16
                indices[15],
            #endif
            
            // distances
            #if BUFFER_SIZE >= 1
                distances[0]
            #endif
            #if BUFFER_SIZE >= 2
                ,distances[1]
            #endif
            #if BUFFER_SIZE >= 3
                ,distances[2]
            #endif
            #if BUFFER_SIZE >= 4
                ,distances[3]
            #endif
            #if BUFFER_SIZE >= 5
                ,distances[4]
            #endif
            #if BUFFER_SIZE >= 6
                ,distances[5]
            #endif
            #if BUFFER_SIZE >= 7
                ,distances[6]
            #endif
            #if BUFFER_SIZE >= 8
                ,distances[7]
            #endif
            #if BUFFER_SIZE >= 9
                ,distances[8]
            #endif
            #if BUFFER_SIZE >= 10
                ,distances[9]
            #endif
            #if BUFFER_SIZE >= 11
                ,distances[10]
            #endif
            #if BUFFER_SIZE >= 12
                ,distances[11]
            #endif
            #if BUFFER_SIZE >= 13
                ,distances[12]
            #endif
            #if BUFFER_SIZE >= 14
                ,distances[13]
            #endif
            #if BUFFER_SIZE >= 15
                ,distances[14]
            #endif
            #if BUFFER_SIZE >= 16
                ,distances[15]
            #endif
            );
} 


extern "C" __global__ void __raygen__rg()
{
    const uint3 idx             = optixGetLaunchIndex();
    const uint3 dim             = optixGetLaunchDimensions();
    // instead of `params.image_height` one could also use `dim`
    // const unsigned int idx_flat = idx.y * params.image_height + idx.x;
    const unsigned int idx_flat = idx.x;

    // const RayGenData* rt_data = reinterpret_cast<RayGenData*>( optixGetSbtDataPointer() );

    const float3 origin    = params.origins[ idx_flat ];
    const float3 direction = params.directions[ idx_flat ];
    float last_distance    = 0.0f;

    float3 intersection;
    float transmittance = 1.0f;
    float3 img_rgb { 0, 0, 0 };

    float3 normal { 0, 0, 0 };
    float3 bbox { 0, 0, 0 };
    float bbox_t       = 1.0f;
    float depth        = 0.0f;
    bool exit_condition = false;
    int i = 0;
    int intersections_counter = 0; // In case the exit condition should not be reached (should NEVER happen)

    // ray payloads, assuming CUDA rules hold true this is not true local memory (stack) but allocated in global memory and performance might suffer sligthly
    // taking a look at the compiled assembly code however it seems this is already completely stored within the registers
    unsigned int indices[BUFFER_SIZE];
    unsigned int distances[BUFFER_SIZE];

    do
    {
        // fill data with default values
        #pragma unroll
        for (i = 0; i < BUFFER_SIZE; ++i)
        {
            indices[i] = -1;
            distances[i] = INFINITY_INT;
        }
        
        trace( params.handle,
            origin,
            direction,
            last_distance, // tmin
            1e16f,         // tmax
            indices,
            distances
            );

        #pragma unroll
        for ( i = 0; i < BUFFER_SIZE; ++i )
        {
            int index = (int)indices[i]; // index of intersected gaussian in tensor
            if ( index < 0 )
            {
                exit_condition = true;
                break;
            }
            last_distance = __int_as_float( distances[i] );

            // retrieve required parameters
            // TODO is it faster to give the values in activated form?
            const float3 i_size         = expf( -params.scales[ index ] ); // 1.0f / expf( scales[ primitive_id ] ); but divison is slow so use compacted version
            // const float3 i_size         = params.scales[ index ];
            const float density         = sigmoidf( params.densities[ index ] );
            const Quaternion quaternion = params.quaternions[ index ];
            
            // Matrix3f inv_rot;
            // quaternion_to_rotation_matrix_T( quaternion, inv_rot );

            // // apply inverse scales onto rotation matrix: S^-1 @ inv_rot_T 
            // inv_rot(0) *= i_size.x;
            // inv_rot(1) *= i_size.y;
            // inv_rot(2) *= i_size.z;
            
            // // float distance = maximumResponseDistance( origin, direction, index, intersection, params.quaternions, params.positions, i_size );
            // float3 o_g      = matrix_vector_mul( inv_rot, (pos - origin) );
            // float3 d_g      = matrix_vector_mul( inv_rot, direction );

            // use more efficient quaternion rotation and apply inverse scale afterwards
            #if (STABLE_GRADIENT == true)
            const float3 p_o        = params.positions[ index ] - fmaf3( direction, last_distance, origin );
            const float3 ray_origin = float3{ 0, 0, 0 };    // in contrast to camera origin, but ray origin will be used for calculations to remain in stable regions
            const float3 pos        = p_o;  // gaussian position shifted based on camera ray 
            #else
            const float3 pos        = params.positions[ index ];
            float3 p_o              = (pos - origin);
            const float3 ray_origin = origin;
            #endif
            
            float3 o_g = i_size * static_cast<float3>( quaternion_rotate_inverse( quaternion, p_o ) );
            float3 d_g = i_size * static_cast<float3>( quaternion_rotate_inverse( quaternion, direction ) );

            float distance  = dot( o_g, d_g ) / dot( d_g, d_g );

            // intersection    = ray_origin + distance * direction;
            // intersection    = fmaf3( direction, distance, ray_origin );
            
            // float alpha = particleResponseDensity( index, intersection, params.quaternions, params.positions, i_size, params.densities );

            // Sigma(^-1) is symmetric, we can reuse S^-1 @ R^-1 @ x!
            // float3 W = matrix_vector_mul( inv_rot, ( intersection - pos ) );
            // float3 x_hit_gaus = ( intersection - pos );
            // float3 W = i_size * static_cast<float3>( quaternion_rotate_inverse( quaternion, x_hit_gaus ) );
            float3 W = fmaf3( d_g, distance, -o_g ); // using faster W = -o_g + tau * d_g

            // returns alpha value
            float alpha = fminf( 0.99f, density * expf( -0.5f * dot( W, W ) ) );
            
            // float3 rgb = sigmoidf( params.albedos[ index ] );
            float3 rgb;
            sh_coeffs_to_color_fast( 
                params.active_sh_degree, 
                #if ( SH_POS_GRADIENT == true )
                    params.positions[ index ] - origin /* gaussian position based */, 
                #else
                    direction /* view direction based */,
                #endif
                &params.shs[ index * params.max_sh_coeffs ], 
                &rgb 
            );
            rgb.x += 0.5f;  rgb.y += 0.5f;  rgb.z += 0.5f;
            // clamp RGB colors to positive values
            rgb.x = max( 0.0f, rgb.x );
            rgb.y = max( 0.0f, rgb.y );
            rgb.z = max( 0.0f, rgb.z );

            // calculate image values (NOTE for now assuming that only one trace is required, eventually all traces will be launched from within raygen!)
            float weight = transmittance * alpha;
            
            #ifndef MAXIMUM_PERFORMANCE
                #if (STABLE_GRADIENT == true) 
                    distance += last_distance; // to retrieve non shifted actual distance to MRD
                #endif
                depth += weight * distance;
                
                bbox    = fmaf3( bbox, density, BBOX_COLORS[ index % BBOX_COLORS_LEN ]);
                
                // retrieve shortest axis and rotate it, that is the normal
                float3 scale        = params.scales[index];
                int shortest_axis   = scale.x < scale.z ? (int)(scale.x >= scale.y) : (scale.z < scale.y ? 2 : 1);
                float _ax[3]        = {0,0,0};
                _ax[shortest_axis]  = 1.0f;
                float3 ax           = *reinterpret_cast<float3*>(_ax);
                ax                  = static_cast<float3>( quaternion_rotate( params.quaternions[ index ], ax ) );

                normal = fmaf3( normal, weight, ax );
            #endif /* MAXIMUM_PERFORMANCE */

            // img_rgb += weight * rgb;
            img_rgb = fmaf3( rgb, weight, img_rgb );

            transmittance = transmittance * ( 1.0f - alpha );
            
            #ifndef MAXIMUM_PERFORMANCE
                bbox_t = bbox_t * ( 1.0f - density );
            #endif /* MAXIMUM_PERFORMANCE */

            // exit condition
            if ( transmittance < MINIMAL_TRANSMITTANCE_INFERENCE || ++intersections_counter > 100000 )
            {
                exit_condition = true;
                break;
            }
        }
        *reinterpret_cast<unsigned int*>(&last_distance) += DISTANCE_MANTISSA_OFFSET;
    } while ( !exit_condition );
    
    if (params.bg_color)
       img_rgb = fmaf3(*params.bg_color, transmittance, img_rgb); // img_rgb += transmittance * *params.bg_color;

    params.image[ idx_flat ]            = img_rgb;
    #ifndef MAXIMUM_PERFORMANCE
        params.transmittance[ idx_flat ]    = transmittance;
        params.normals[ idx_flat ]          = normal * rsqrtf( dot(normal, normal) );
        params.bbox[ idx_flat ]             = bbox;
        params.depth[ idx_flat ]            = depth;
        params.intersections[ idx_flat]     = static_cast<float>(intersections_counter);
    #endif /* MAXIMUM_PERFORMANCE */

    if (intersections_counter > 100000)
    {
        printf("INVESTIGATE forward_only.cu IMMEDIATELY!");
        optixThrowException(1234);
    }
}


extern "C" __global__ void __miss__ms()
{
    // is not used
}


// is defined in and given to preprocessor by python
// #define BUFFER_SIZE 16 (e.g) 
/* inspired by nvidias 3DGRT hit buffer solution */
extern "C" __global__ void __anyhit__ah()
{
    // only sample backfaces since they will be seen even if front face is behind camera
    // if ( optixIsFrontFaceHit() == true )
    //     optixIgnoreIntersection();
    // not required as long as OPTIX_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES is set

    // Use insertion sort
    const float  t_const    = optixGetRayTmax();
    float        t          = t_const;
    float        tmp_t;
    // use integer division to get true Primitive ID (and not just the triangle id)
    unsigned int prim_index = optixGetPrimitiveIndex() / TRIANGLES_PER_OBJECT;
    unsigned int tmp_index;
    // if (idx.x == 255 && idx.y == 255) {
    //     printf("%f, %d\n", t_const, optixIsBackFaceHit());
    // }

    // manually unrolled insertion sort loop 
    // additionally, use last id buffer entry as indicator for insertion loop for early exit (since its initialized with -1), use negative
    // values as indicator, -> 2**31 bit for indices, still 107 Million Gaussians identifieable
    // tests show this is not really faster, so maybe rollback the commit
    if ( t_const <= GET_T( LAST_BUFFER_INDEX ) ) 
    {
    #if BUFFER_SIZE >= 1
        tmp_t      = GET_T(0);
        if ( t < tmp_t )
        {
            // swap distance
            SET_T(0, t);
            t          = tmp_t;
            // swap index
            tmp_index  = GET_ID(0);
            SET_ID(0, prim_index);
            prim_index = tmp_index;
        }
    #endif
    #if BUFFER_SIZE >= 2
        // const bool reuse_last = ( GET_T(LAST_BUFFER_INDEX) == __int_as_float(INFINITY_INT) );
        // int filled_elements = reuse_last ? -( GET_ID(LAST_BUFFER_INDEX) ) : 0x7FFFFFFF;
        // filled_elements = 0x7FFFFFFFF; // 1<<31 - 1, activating this should theoretically cause the optimizer to remove all if checks 

        tmp_t = GET_T(1);
        if ( t < tmp_t )
        {
            // swap distance
            SET_T(1, t);
            t          = tmp_t;
            // swap index
            tmp_index  = GET_ID(1);
            SET_ID(1, prim_index);
            prim_index = tmp_index;
            // filled_elements |= 0x2; // 0b10
        }
    #endif
    #if BUFFER_SIZE >= 3
        // if ( filled_elements & 0x2 ) 
        // {
            tmp_t = GET_T(2);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(2, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(2);
                SET_ID(2, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x4; //0b100
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 3
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 4
        // if ( filled_elements & 0x4 ) 
        // {
            tmp_t = GET_T(3);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(3, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(3);
                SET_ID(3, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x8; //0b1000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 4
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 5
        // if ( filled_elements & 0x8 ) 
        // {
            tmp_t = GET_T(4);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(4, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(4);
                SET_ID(4, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x10; //0b1_0000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 5
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 6
        // if ( filled_elements & 0x10 ) 
        // {
            tmp_t = GET_T(5);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(5, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(5);
                SET_ID(5, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x20; //0b10_0000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 6
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 7
        // if ( filled_elements & 0x20 ) 
        // {
            tmp_t = GET_T(6);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(6, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(6);
                SET_ID(6, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x40; //0b100_0000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 7
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 8
        // if ( filled_elements & 0x40 ) 
        // {
            tmp_t = GET_T(7);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(7, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(7);
                SET_ID(7, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x80; //0b1000_0000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 8
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 9
        // if ( filled_elements & 0x80 ) 
        // {
            tmp_t = GET_T(8);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(8, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(8);
                SET_ID(8, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x100; //0b1_0000_0000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 9
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 10
        // if ( filled_elements & 0x100 ) 
        // {
            tmp_t = GET_T(9);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(9, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(9);
                SET_ID(9, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x200; //0b10_0000_0000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 10
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 11
        // if ( filled_elements & 0x200 ) 
        // {
            tmp_t = GET_T(10);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(10, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(10);
                SET_ID(10, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x400; //0b100_0000_0000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 11
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 12
        // if ( filled_elements & 0x400 ) 
        // {
            tmp_t = GET_T(11);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(11, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(11);
                SET_ID(11, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x800; //0b1000_0000_0000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 12
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 13
        // if ( filled_elements & 0x800 ) 
        // {
            tmp_t = GET_T(12);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(12, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(12);
                SET_ID(12, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x1000; //0b1_0000_0000_0000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 13
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 14
        // if ( filled_elements & 0x1000 ) 
        // {
            tmp_t = GET_T(13);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(13, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(13);
                SET_ID(13, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x2000; //0b10_0000_0000_0000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 14
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 15
        // if ( filled_elements & 0x2000 ) 
        // {
            tmp_t = GET_T(14);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(14, t);
                t          = tmp_t;
                // swap index
                tmp_index  = GET_ID(14);
                SET_ID(14, prim_index);
                prim_index = tmp_index;
                // filled_elements |= 0x4000; //0b100_0000_0000_0000
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        //     #if BUFFER_SIZE != 15
        //         optixIgnoreIntersection();
        //         return;
        //     #endif
        // }
    #endif
    #if BUFFER_SIZE >= 16
        // if ( filled_elements & 0x4000 ) 
        // {
            tmp_t      = GET_T(15);
            if ( t < tmp_t )
            {
                // swap distance
                SET_T(15, t);
                // t          = tmp_t;
                // swap index
                // tmp_index  = GET_ID(15);
                SET_ID(15, prim_index);
                // prim_index = tmp_index;
                // ++filled_elements;
            }
        // } else {
        //     SET_ID(LAST_BUFFER_INDEX, -filled_elements);
        // }
    #endif
        // using BUFFER_SIZE-1 requires correct initialization which is needed for IntersectionTrace anyway
        optixIgnoreIntersection(); //needs only to be called for distances smaller than the biggest one in array
    }
}

extern "C" __global__ void __closesthit__ch()
{
    // is not used!
}
