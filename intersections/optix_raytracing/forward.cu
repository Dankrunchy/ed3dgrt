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


/**
 * @brief calculates distance for maximum response (for gaussians) and fills `intersection`
 * 
 * @param ray_origin 
 * @param ray_direction 
 * @param primitive_id 
 * @param intersection
 * @param quaternions 
 * @param positions 
 * @param scales 
 */
static __forceinline__ __device__ float maximumResponseDistance(
        const float3        ray_origin,
        const float3        ray_direction,
        unsigned int        primitive_id,
        float3&             intersection,
        const Quaternion&   quaternion,
        const float3&       position,
        const float3&       i_scale
        )
{
    // const float3 pos    = positions[ primitive_id ];
    const float3 pos    = position;
    // TODO maybe already activated value will be given
    // const float3 i_scale = expf( -scales[ primitive_id ] ); // 1.0f / expf( scales[ primitive_id ] ); but divison is slow so use compacted version
    // const float3 i_scale = scales[ primitive_id ];

    // Matrix3f inv_rot_T;
    // quaternion_to_rotation_matrix_T( quaternions[ primitive_id ], inv_rot_T );

    // // apply inverse scales onto rotation matrix: S^-1 @ inv_rot_T 
    // inv_rot_T(0) *= i_scale.x;
    // inv_rot_T(1) *= i_scale.y;
    // inv_rot_T(2) *= i_scale.z;
    // // inv_rot_T(0, 0) *= i_scale.x;      inv_rot_T(0, 1) *= i_scale.x;      inv_rot_T(0, 2) *= i_scale.x;
    // // inv_rot_T(1, 0) *= i_scale.y;      inv_rot_T(1, 1) *= i_scale.y;      inv_rot_T(1, 2) *= i_scale.y;
    // // inv_rot_T(2, 0) *= i_scale.z;      inv_rot_T(2, 1) *= i_scale.z;      inv_rot_T(2, 2) *= i_scale.z;

    // // todo reuse o_g/d_g? is it faster to reference this data than to recalculate it? probably after a while
    // float3 o_g      = matrix_vector_mul( inv_rot_T, (pos - ray_origin) );
    // float3 d_g      = matrix_vector_mul( inv_rot_T, ray_direction );

    // use more efficient quaternion rotation and apply inverse scale afterwards
    float3 p_o = (pos - ray_origin);
    float3 o_g = i_scale * static_cast<float3>( quaternion_rotate_inverse( quaternion, p_o ) );
    float3 d_g = i_scale * static_cast<float3>( quaternion_rotate_inverse( quaternion, ray_direction ) );

    float distance  = dot( o_g, d_g ) / dot( d_g, d_g );

    intersection = ray_origin + distance * ray_direction;
    return distance;
}

/**
 * @brief calculates response density alpha for all gaussians listed in `ids`.  
 *      
 *      Based on Nvidia 3DRT Paper

 *      Args:
 *          intersections (Tensor): the 3d point at which density is to be retrieved, shape (height, width, depth, 3)
 *          ids (Tensor): which gaussians have been intersected, shape (height, width, depth)
 *          unique_ids (Tensor): which gaussians have been intersected, each gaussian only once and sorted, shape (x,)
 *              if value not given then calculated on the fly

 *      Returns:
 *          Tensor: density per depth layer, shape (height, width, depth)
 * 
 * @param primitive_id 
 * @param intersection the 3d point at which density is to be retrieved
 * @param quaternions 
 * @param positions 
 * @param scales 
 * @param densities 
 * @return __forceinline__ 
 */
static __forceinline__ __device__ float particleResponseDensity(
        unsigned int        primitive_id,
        const float3&       intersection,
        const Quaternion&   quaternion,
        const float3&       position,
        const float3&       i_scale,
        const float&        density
        )
{   
    // const float3 pos    = positions[ primitive_id ];
    const float3 pos    = position;
    // TODO maybe already activated inverse value will be given
    // const float3 i_scale = expf( -1 * scales[ primitive_id ] ); // 1.0f / expf( scales[ primitive_id ] ); but divison is slow so use compacted version
    // const float3 i_scale = scales[ primitive_id ];
    
    // get inverse covariance
    // Matrix3f inv_rot;
    // quaternion_to_inverse_matrix( quaternions[ primitive_id ], inv_rot );

    // // apply scale onto inv_cov: S^-1 @ inv_rot
    // inv_rot(0) *= i_scale.x;
    // inv_rot(1) *= i_scale.y;
    // inv_rot(2) *= i_scale.z;
    // inv_rot(0,0) *= i_scale.x;     inv_rot(0,1) *= i_scale.x;     inv_rot(0,2) *= i_scale.x;
    // inv_rot(1,0) *= i_scale.y;     inv_rot(1,1) *= i_scale.y;     inv_rot(1,2) *= i_scale.y;
    // inv_rot(2,0) *= i_scale.z;     inv_rot(2,1) *= i_scale.z;     inv_rot(2,2) *= i_scale.z;

    // Sigma(^-1) is symmetric, we can reuse S^-1 @ R^-1 @ x!
    // float3 x_hit_gaus = matrix_vector_mul( inv_rot, ( intersection - pos ) );

    // use more efficient quaternion rotation and apply inverse scale afterwards
    float3 x_hit_gaus = ( intersection - pos );
    x_hit_gaus = i_scale * static_cast<float3>( quaternion_rotate_inverse( quaternion, x_hit_gaus ) );

    // returns alpha value
    return fminf( 0.99f, density * expf( -0.5f * dot( x_hit_gaus, x_hit_gaus ) ) );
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
    float3 img_rgb      { 0, 0, 0 };
    float3 normal       { 0, 0, 0 };
    float3 bbox         { 0, 0, 0 };
    float transmittance = 1.0f;
    float T_sum        = 0.0f;
    float bbox_t       = 1.0f;
    float depth        = 0.0f;
    float depth2       = 0.0f;
    bool exit_condition = false;

    float weighted_grad         = 0.0f;
    float weighted_scale_grad   = 0.0f;
    float weighted_quat_grad    = 0.0f;

    const unsigned int idx_depth_flat = idx.y * (dim.x * BUFFER_SIZE) + idx.x * (BUFFER_SIZE);    
    int i = 0;
    int int_cnt = 0; // how many intersections per ray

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

        // set values in global memory              
        #define CUR_INDEX ( i + idx_depth_flat )

        #pragma unroll
        for ( i = 0; i < BUFFER_SIZE; ++i )
        {
            int index = (int)indices[i]; // current gaussian index
            if ( index < 0 )
            {
                // params.primitive_ids[ CUR_INDEX ] = -1;
                exit_condition = true;
                break;
            }
            last_distance = __int_as_float( distances[i] );
            
            ++int_cnt;

            // retrieve required parameters
            const float3 i_scale        = expf( -params.scales[ index ] ); // 1.0f / expf( scales[ primitive_id ] ); but divison is slow so use compacted version
            const Quaternion quaternion = params.quaternions[ index ];
            const float density         = sigmoidf( params.densities[ index ] );
            
            #if (STABLE_GRADIENT == true)
            const float3 ray_origin     = make_float3(0);
            const float3 position       = params.positions[ index ] - fmaf3( direction, last_distance, origin );
            #else
            const float3 ray_origin     = origin;
            const float3 position       = params.positions[ index ];
            #endif

            float distance = maximumResponseDistance( ray_origin, direction, index, intersection, quaternion, position, i_scale );
            float alpha = particleResponseDensity( index, intersection, quaternion, position, i_scale, density );

            if ( alpha < (1.f / 255.f) ) {
                continue;
            }
            const float new_T = transmittance * ( 1.0f - alpha );
            // exit condition
            if ( new_T < MINIMAL_TRANSMITTANCE_TRAINING )
            {
                exit_condition = true;
                break;
            }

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

            // calculate image values
            float weight = transmittance * alpha;
            atomicAdd( &params.ids_weight[ index ], weight );
            
            // add to counter of how many rays intersected this object
            atomicAdd( &params.radii[ index ], 1.0f );
            
            /*
             * Please note that for the depth variance the distance to the *intersection* is used!
             * With the depth variance regularizer active, this should lead to a more condensed surface
             * since the backside of a face is traced.
             * 
             * Imagine 2 gaussians that are supposed to model a plane, but you have limited views for training (only from above).
             * The ray will intersect both gaussians.
             * When using the `maximumResponseDistance`, then the mean of both gaussians will be at the same z-level,
             * but the size/covariance along z might vary greatly since it would not be seen from a top down view since the maximum
             * density is used. When viewed from the side this might lead to big blobs. 
             * 
             * When using the distance to the icosahedron mesh, this behavior will be penalized and thus
             * will lead to flatter gaussians, adapting better to most shapes.
             */
            #if (PRECISE_TAU == true)
                // See Equation (8.8)
                // TODO optimize this ( as in forward_only.cu )
                int max_2exp        = max( float2Exponent( max(i_scale) ), 0 ) + 1;
                float _scaling      = power2ToFloat( -max_2exp );

                float3 p_o = (position - ray_origin);
                float3 o_g_scaled = (i_scale * _scaling) * static_cast<float3>( quaternion_rotate_inverse( params.quaternions[index], p_o ) );
                float3 d_g_scaled = (i_scale * _scaling) * static_cast<float3>( quaternion_rotate_inverse( params.quaternions[index], direction ) );
                
                float i_d_g_dot_scaled = dot( d_g_scaled, d_g_scaled ); 
                i_d_g_dot_scaled = (i_d_g_dot_scaled == 0.0f) ? 0.0 : (1.0f / i_d_g_dot_scaled); // scaling^-2
                float i_d_g_dot = i_d_g_dot_scaled * _scaling * _scaling;

                // tau'
                // using density for tau' leads to unwanted transparency to make boundary smaller
                float inner_root = distance*distance - (dot(o_g_scaled, o_g_scaled) * i_d_g_dot_scaled + 2.0f * ( LOG_MINIMAL_OPACITY - logf(density) ) * i_d_g_dot );
                // float inner_root = distance*distance - (dot(o_g_scaled, o_g_scaled) * i_d_g_dot_scaled + (2.0f*LOG_TAU_PRIME_BOUNDARY) * i_d_g_dot );
                #if (STABLE_GRADIENT == true)
                float ellipsoid_distance = last_distance + distance + (inner_root > 0 ? sqrtf(inner_root) : 0.0f);
                #else
                float ellipsoid_distance = distance + (inner_root > 0 ? sqrtf(inner_root) : 0.0f);
                #endif
                // instead of last-distance use elliposid_distance for unit tests
            #else
                float ellipsoid_distance = last_distance; // DEPRECATED!
                // float i_size_mul = SQRT1_2f * rsqrtf( -log( 1.0f + expf( -density ) ) + LOG_MINIMAL_OPACITY );
                // float ellipsoid_distance = distance + (last_distance - distance) * i_size_mul; // approximately 1 sigma
            #endif
            
            #if (STABLE_GRADIENT == true)
                distance += last_distance;
            #endif

            depth  += weight * distance; // maybe use last_distance as well for easier derivation
            
            // subtract minimum allowed size from tau__ to prevent numerical instabilities
            // ellipsoid_distance = max( distance, ellipsoid_distance - 1e-5f );
            #if (DEPTH_VAR_MOD == true)
                depth2 += weight * ellipsoid_distance * ellipsoid_distance;
            #else
                depth2 += weight * distance * distance;
            #endif
            bbox   += density * bbox_t * BBOX_COLORS[ index % BBOX_COLORS_LEN ];
            
            // retrieve shortest axis and rotate it, that is the normal
            float3 scale        = params.scales[index];
            // int shortest_axis   = max(scale.x, scale.y) < scale.z ? (int)(scale.x > scale.y) : 2;
            int shortest_axis   = scale.x < scale.z ? (int)(scale.x >= scale.y) : (scale.z < scale.y ? 2 : 1);
            float _ax[3]        = {0,0,0};
            _ax[shortest_axis]  = 1.0f;
            float3 ax           = *reinterpret_cast<float3*>(_ax);
            ax                  = static_cast<float3>( quaternion_rotate( params.quaternions[ index ], ax ) );
            
            normal      += weight * ax;
            img_rgb     += weight * rgb;
            
            // ONLY FOR INTROSPECTION (this will slow down the forward pass) !
            weighted_grad       += weight * params.accum_grad[ index ];
            weighted_scale_grad += weight * params.accum_scale[ index ];
            weighted_quat_grad  += weight * params.accum_quat[ index ];
            
            T_sum       += transmittance;
            transmittance = new_T;
            bbox_t       = bbox_t * (1.0f - density);
        }
        // stop after first trace
        // exit_condition = true;
        *reinterpret_cast<unsigned int*>(&last_distance) += DISTANCE_MANTISSA_OFFSET;
    } while ( !exit_condition );
    
    if (params.bg_color)
        img_rgb += transmittance * *params.bg_color;
    
    // // add remaining transmittance onto depth so that a single intersection does not mean variance is extremely high
    // // i.e. if only one intersection with weight = 0.1 at distance 10, so that not 90% of the Expected Value is zero
    // depth  += transmittance * last_distance;
    // depth2 += transmittance * last_distance * last_distance;

    // // scale weights so that accumulated 'probability' equals 1
    // Note, now done in python
    // float expected_mult             = (transmittance == 1.0f) ? 1.f : ( 1.f / (1.0f - transmittance) );
    // depth                          *= expected_mult;
    // depth2                         *= expected_mult;

    params.image[ idx_flat ]        = img_rgb;
    params.transmittance[ idx_flat ] = transmittance;
    params.T_sum[ idx_flat]         = T_sum;
    params.normals[ idx_flat ]      = normal * rsqrtf( dot(normal, normal) ); // normalize accumulated normal
    params.bbox[ idx_flat ]         = bbox;
    params.depth[ idx_flat ]        = depth;
    params.depth2[ idx_flat ]       = depth2;

    params.intersections[ idx_flat ]= static_cast<float>( int_cnt );

    if (params.max_distance != nullptr)
    {
        params.max_distance[ idx_flat ] = __int_as_float( __float_as_int(last_distance) + 4*DISTANCE_MANTISSA_OFFSET );
    }

    // DEBUG
    params.ray_accum_grad[ idx_flat ] = weighted_grad;
    params.ray_scale_grad[ idx_flat ] = weighted_scale_grad;
    params.ray_quat_grad [ idx_flat ] = weighted_quat_grad;

    #undef CUR_INDEX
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
    // tests show using else after each call is not really faster, so maybe rollback the commit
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
