// DEPRECATED, ONLY EXISTS SINCE IT DOESN'T HAVE CODE OPTIMIZATIONS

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
#include "utils/utils.h"
#include "utils/rotations.h"
#include "utils/sh.h"
#include "utils/macro_boiler.h"

#include "backward.h"
// #include "helpers.h"
/* For the intersection program append this file with the code from the primitives OptiX code */

#include <cuda_runtime.h> // only for debugging to use printf

extern "C" {
__constant__ Params params;
}

typedef struct Matrix3x3<float, float3> Matrix3f;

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
            OPTIX_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES,    // OPTIX_RAY_FLAG_NONE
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
 * @brief calculates distance for maximum response (for gaussians)
 * 
 * @param ray_origin 
 * @param ray_direction 
 * @param primitive_id 
 * @param quaternions 
 * @param positions 
 * @param scales 
 * @return float 
 */
static __forceinline__ __device__ float maximumResponseDistance(
        const float3                ray_origin,
        const float3                ray_direction,
        unsigned int                primitive_id,
        Quaternion* __restrict__    quaternions,
        float3* __restrict__        positions,
        float3* __restrict__        scales
        )
{
    // TODO optimize the shit out of this
    const float3 pos    = positions[ primitive_id ];
    // TODO maybe already activated value will be given
    const float3 i_size = expf( -scales[ primitive_id ] ); // 1.0f / expf( scales[ primitive_id ] ); but divison is slow so use compacted version
    
    Matrix3f inv_rot_T;

    // TODO it will be beneficial to keep this precomputed
    quaternion_to_rotation_matrix_T( quaternions[ primitive_id ], inv_rot_T );

    // apply inverse scales onto rotation matrix: S^-1 @ inv_rot_T 
    inv_rot_T(0) *= i_size.x;
    inv_rot_T(1) *= i_size.y;
    inv_rot_T(2) *= i_size.z;

    // todo reuse o_g/d_g? is it faster to reference this data than to recalculate it? probably after a while
    float3 o_g      = matrix_vector_mul( inv_rot_T, (pos - ray_origin) );
    float3 d_g      = matrix_vector_mul( inv_rot_T, ray_direction );

    float distance  = dot( o_g, d_g ) / dot( d_g, d_g );

    return distance;
    // intersection = ray_origin + distance * ray_direction;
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
        unsigned int                primitive_id,
        float3&                     intersection,
        Quaternion* __restrict__    quaternions,
        float3* __restrict__        positions,
        float3* __restrict__        scales,
        float*  __restrict__        densities
        )
{   
    // TODO optimize the shit out of this, call this function per index instead of per buffer? YES
    const float3 pos    = positions[ primitive_id ];
    // TODO maybe already activated inverse value will be given
    const float3 i_size = expf( -1 * scales[ primitive_id ] ); // 1.0f / expf( scales[ primitive_id ] )^2; but divison is slow so use compacted version
    const float density = sigmoidf( densities[ primitive_id ] );
    
    // get inverse covariance
    Matrix3f inv_rot;
    quaternion_to_inverse_matrix( quaternions[ primitive_id ], inv_rot );

    // apply scale onto inv_cov: S^-1 @ inv_rot
    inv_rot(0,0) *= i_size.x;     inv_rot(0,1) *= i_size.x;     inv_rot(0,2) *= i_size.x;
    inv_rot(1,0) *= i_size.y;     inv_rot(1,1) *= i_size.y;     inv_rot(1,2) *= i_size.y;
    inv_rot(2,0) *= i_size.z;     inv_rot(2,1) *= i_size.z;     inv_rot(2,2) *= i_size.z;

    // Sigma is symmetric, we can reuse S^-1 @ R^-1 @ x!
    float3 x_hit_gaus = matrix_vector_mul( inv_rot, ( intersection - pos ) );

    // returns alpha value
    return density * expf( -0.5f * dot( x_hit_gaus, x_hit_gaus ) );
}


extern "C" __global__ void __raygen__rg()
{
    const uint3 idx             = optixGetLaunchIndex();
    const uint3 dim             = optixGetLaunchDimensions();
    // instead of `params.image_height` one could also use `dim`
    // idx_flat references a pixel in the frame
    // const unsigned int idx_flat = idx.y * params.image_height + idx.x;
    const unsigned int idx_flat = idx.x;

    // const RayGenData* rt_data = reinterpret_cast<RayGenData*>( optixGetSbtDataPointer() );

    const float3 origin    = params.origins[ idx_flat ];
    const float3 direction = params.directions[ idx_flat ];
    float last_distance    = 0.0f;

    float  transmittance    = 1.0f;
    bool   exit_condition  = false;
    float3 intersection;
    float3 img_rgb{ 0,0,0 };

    int i = 0;

    // gradients
    float3 dL_dpixel    = params.dL_dpixels[ idx_flat ];       // gradient on a pixel/ray level
    float  dL_dtrans    = params.dL_dtransmittance[ idx_flat ]; // gradient on a transmittance/ray level
    float  dL_ddepth    = params.dL_ddepth[ idx_flat ];
    float  dL_ddepth2   = params.dL_ddepth2[ idx_flat ];

    float3 dL_dpos { 0,0,0 }; 
    float3 dL_dsize{ 0,0,0 };
    float4 dL_dquat{ 0,0,0,0 };
    float  dL_dden = 0.0f;

    // ray payloads, assuming CUDA rules hold true this is not true local memory (stack) but allocated in global memory and performance might suffer sligthly
    // taking a look at the compiled assembly code however it seems this is already completely stored within the registers
    unsigned int indices[BUFFER_SIZE];
    unsigned int distances[BUFFER_SIZE];

    // values required during gradient calculation 
    // (this is the naive implementation, OPTIMIZE THIS)
    float  alpha_buffer[BUFFER_SIZE];
    float  transmittance_buffer[BUFFER_SIZE];
    float3 color_buffer[BUFFER_SIZE];
    float3 accum_color_buffer[BUFFER_SIZE];
    bool3  clamped_buffer[BUFFER_SIZE];
    float  accum_depth_buffer[BUFFER_SIZE];
    float  accum_depth2_buffer[BUFFER_SIZE];

    do
    {
        // fill data with default values
        #pragma unroll
        for (int i = 0; i < BUFFER_SIZE; ++i)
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

        // -------------------------------------------------------------------------------
        // FORWARD ACCUMULATION
        // -------------------------------------------------------------------------------
        float depth  = 0;
        float depth2 = 0;
        
        #pragma unroll
        for ( i = 0; i < BUFFER_SIZE; ++i )
        {
            int index = (int)indices[i];
            if ( index < 0 ) // == -1
            {
                exit_condition = true;
                break;
            }
            last_distance = __int_as_float( distances[i] );
            
            // retrieve required parameters
            // TODO is it faster to give the values in activated form?
            const float3 pos            = params.positions[ index ];
            const float3 i_size         = expf( -params.scales[ index ] ); // 1.0f / expf( scales[ primitive_id ] ); but divison is slow so use compacted version
            const float density         = sigmoidf( params.densities[ index ] );
            const Quaternion quaternion = params.quaternions[ index ];

            // use more efficient quaternion rotation and apply inverse scale afterwards
            float3 p_o = (pos - origin);
            float3 o_g = i_size * static_cast<float3>( quaternion_rotate_inverse( quaternion, p_o ) );
            float3 d_g = i_size * static_cast<float3>( quaternion_rotate_inverse( quaternion, direction ) );

            float distance  = dot( o_g, d_g ) / dot( d_g, d_g );
            // either use faster but inprecise bbox mesh distance (last_distance) or calculate (must be same as in forward function!)
            #if (PRECISE_TAU == True)
                // use theoretical exact distance for tau'
                const float tau__ = distance + sqrtf( distance*distance - ( dot(o_g, o_g) + 2*( LOG_MINIMAL_OPACITY - logf(density) ) ) / dot( d_g, d_g ) );
            #else
                // use bbox intersection as distance for tau', faster but less precise
                const float tau__ = last_distance; 
            #endif

            intersection = origin + distance * direction;

            // Sigma(^-1) is symmetric, we can reuse S^-1 @ R^-1 @ x!
            // float3 x_hit_gaus = matrix_vector_mul( inv_rot, ( intersection - pos ) );
            float3 x_hit_gaus = ( intersection - pos );
            x_hit_gaus = i_size * static_cast<float3>( quaternion_rotate_inverse( quaternion, x_hit_gaus ) );

            // returns alpha value
            float alpha = density * expf( -0.5f * dot( x_hit_gaus, x_hit_gaus ) );

            // float3 rgb = sigmoidf( params.albedos[ index ] );
            float3 rgb;
            sh_coeffs_to_color_fast( 
                params.active_sh_degree, 
                direction, 
                &params.shs[ index * params.max_sh_coeffs ], 
                &rgb
            );
            rgb.x += 0.5f;  rgb.y += 0.5f;  rgb.z += 0.5f;
            
            // -------------------------------------------------------------------------------
            // has to be moved here before clamping applied
            clamped_buffer[i]      = (rgb >= 0.0f) && (rgb <= 1.0f);  // we want a 1 if not clamped to remove one operation
            // -------------------------------------------------------------------------------

            // clamp values to 0, it can still be checked if it was clamped
            rgb.x = min( max( 0.0f, rgb.x ), 1.0f );
            rgb.y = min( max( 0.0f, rgb.y ), 1.0f );
            rgb.z = min( max( 0.0f, rgb.z ), 1.0f );

            // calculate image values (NOTE for now assuming that only one trace is required, eventually all traces will be launched from within raygen!)
            float weight = transmittance * alpha;
            img_rgb     += weight * rgb;
            depth       += weight * distance;
            // depth2      += weight * tau__ * tau__;
            depth2      += weight * distance * distance;

            // -------------------------------------------------------------------------------
            // BACKWARD COMPONENT
            // -------------------------------------------------------------------------------
            alpha_buffer[i]        = alpha;
            color_buffer[i]        = rgb;
            accum_color_buffer[i]  = img_rgb;
            transmittance_buffer[i] = transmittance;  // always 1.0 for i==0
            accum_depth_buffer[i]  = depth;
            accum_depth2_buffer[i] = depth2;
            // clamped_buffer[i]      = rgb >= 0;   // we want a 1 if not clamped to remove one operation
            

            transmittance = transmittance * ( 1.0f - alpha );
            // exit condition
            if ( transmittance < MINIMAL_TRANSMITTANCE_TRAINING )
            {
                exit_condition = true;
                ++i; // required for consistent i for both exit conditions
                break;
            }
        }
        *reinterpret_cast<unsigned int*>(&last_distance) += DISTANCE_MANTISSA_OFFSET;
        
        // -------------------------------------------------------------------------------
        // BACKWARD PASS 
        // FIXME THIS CAN BE COMBINED WITH THE FORWARD PASS USING LESS BUFFER VALUES
        // AND OVERALL LESS OPERATIONS
        // -------------------------------------------------------------------------------
        const float3 ray_color_backward = params.image[ idx_flat ];
        const float  ray_T              = params.final_T[ idx_flat ];
        const float  ray_depth          = params.final_depth[ idx_flat ];
        const float  ray_depth2         = params.final_depth2[ idx_flat ];
        
        // required for quaternion gradient, but stays same for each object
        const Matrix3f dd_T = vector_vector_mul<float>(direction);
        
        for ( int j = 0; j < i; ++j )
        {
            const int index          = (int)indices[j]; // primitive id
            const float alpha        = alpha_buffer[j];
            transmittance             = transmittance_buffer[j];
            // TODO give pointer to already activated density?
            const float density = sigmoidf( params.densities[ index ] ); // already activated!
            
            // prepare reusable parameters
            const float3 pos    = params.positions[ index ];
            const float3 i_size = expf( -params.scales[ index ] ); // 1.0f / expf( scales[ primitive_id ] ); but divison is slow so use compacted version
            
            Matrix3f _M_T; // S^-1 @ R.T == (R @ S^-1).T, See M'T in Equations.
            quaternion_to_rotation_matrix_T( params.quaternions[ index ], _M_T );
            // Matrix3f R = _M_T.T();

            // apply inverse scales onto rotation matrix: S^-1 @ R.T 
            _M_T(0) *= i_size.x;
            _M_T(1) *= i_size.y;
            _M_T(2) *= i_size.z;
            
            const float3 p_o = (pos - origin);
            const float3 o_g = matrix_vector_mul( _M_T, p_o );
            const float3 d_g = matrix_vector_mul( _M_T, direction );
            float i_d_g_dot  = 1.0f / dot(d_g, d_g); // 1 / (d_g.T @ d_g), usually required in divison

            const float tau  = dot( o_g, d_g ) * i_d_g_dot; // distance
            // either use faster but inprecise bbox mesh distance (last_distance) or calculate (must be same as in forward function!)
            #if (PRECISE_TAU == True)
                // use theoretical exact distance for tau'
                const float tau__ = tau + sqrtf( tau*tau - ( dot(o_g, o_g) + 2*( LOG_MINIMAL_OPACITY - logf(density) ) ) * i_d_g_dot );
            #else
                // use bbox intersection as distance for tau', faster but less precise
                const float tau__ = __int_as_float( distances[j] ); 
            #endif

            const float3 X   = ( origin + tau * direction ) - pos;
            const float3 W   = matrix_vector_mul( _M_T, X );
            
            // Substitutions that are reused often (same abbreviations as in Paper)
            const float3 D_T = d_g * i_d_g_dot;
            const float3 O_T = o_g * i_d_g_dot;
            const float3 T_T = O_T - 2 * tau * D_T;
            const float3 F_T = tau__ * D_T - O_T;
            const float3 Y_T = tau__ * O_T - (tau__*tau__) * D_T;

            // 1 / (tau' - tau)
            const float i_tau__tau = (tau__ - tau) == 0 ? 0.0f : 1.f / ( tau__ - tau );

            //////////////////////////////////////////////////////////////////////////////
            // Spherical Harmonics Gradient
            //////////////////////////////////////////////////////////////////////////////
            float3 dL_dcolor_j = dL_dpixel * alpha * transmittance;

            dL_sh_coeffs_to_color_fast( 
                params.active_sh_degree, 
                direction, 
                &params.shs[ index * params.max_sh_coeffs ], 
                dL_dcolor_j, 
                clamped_buffer[j],
                &dL_dpos,    // not required/altered currently!
                &params.dL_dshs[ index * params.max_sh_coeffs ]
            );

            //////////////////////////////////////////////////////////////////////////////
            // Alpha Gradient
            //////////////////////////////////////////////////////////////////////////////
            // using accumulated color value for faster calculation, See Equation TODO
            float dL_dalpha;
            // 1 / (1 - alpha)
            float i_trans_comp = (1.0f - alpha);
            i_trans_comp = ( i_trans_comp == 0.f ? 0.f : ( 1.f / i_trans_comp ) );
            {
                if (params.bg_color)
                {
                    dL_dalpha = dot(
                        dL_dpixel,
                        color_buffer[j] * transmittance - // current SH contribution
                        (ray_color_backward - accum_color_buffer[j]) * i_trans_comp - // contribution of other SHs along ray
                        ray_T * *params.bg_color * i_trans_comp   // background color consideration
                    );
                } else {
                    dL_dalpha = dot(
                        dL_dpixel,
                        color_buffer[j] * transmittance - // current SH contribution
                        (ray_color_backward - accum_color_buffer[j]) * i_trans_comp // contribution of other SHs along ray
                    );
                }
            }
            {
                // transmittance loss component
                // float dT_dalpha = (alpha == 1.0f) ? 0.0f : ray_T * (alpha - 1.f);
                float dT_dalpha = ray_T * -i_trans_comp;
                dL_dalpha      += dT_dalpha * dL_dtrans;
            }
            float dLdepth_alpha;
            {
                // depth, depth2 loss component (actual depth variance and not adapted one)
                // use accumulative buffer subtraction to get remaining ray components
                float ddepth_dalpha  = transmittance * tau - ( ray_depth - accum_depth_buffer[j] ) * i_trans_comp;
                ddepth_dalpha       += ray_T * params.scene_extent * i_trans_comp;
                // float ddepth2_dalpha = transmittance * tau__ * tau__ - ( ray_depth2 - accum_depth2_buffer[j] ) * i_trans_comp;
                float ddepth2_dalpha = transmittance * tau* tau - ( ray_depth2 - accum_depth2_buffer[j] ) * i_trans_comp;
                ddepth2_dalpha      += ray_T * params.scene_extent * params.scene_extent * i_trans_comp;

                dLdepth_alpha = dL_ddepth * ddepth_dalpha + dL_ddepth2 * ddepth2_dalpha;
                dL_dalpha += dLdepth_alpha;
            }
            
            // depth gradient
            float dL_dtau    = dL_ddepth  * transmittance * alpha;
            // for depth variance only dependent on tau
            dL_dtau         += dL_ddepth2 * transmittance * alpha * 2 * tau;

            float dL_dtau__  = dL_ddepth2 * transmittance * alpha * 2 * tau__;

            //////////////////////////////////////////////////////////////////////////////
            // Position Gradient
            //////////////////////////////////////////////////////////////////////////////
            float i_d_g_dir_dot = dot(d_g, direction);
            i_d_g_dir_dot = ( i_d_g_dir_dot == 0.f ? 0.f : ( 1.f / i_d_g_dir_dot ) );
            
            float3 dalpha_dpos = alpha * vector_matrix_mul<float>( 
                W, ( _M_T - vector_vector_mul<float>( d_g, vector_matrix_mul( d_g, _M_T ) ) * i_d_g_dir_dot )
            );
            
            dL_dpos  = dL_dalpha * dalpha_dpos;
            // params.dL_dpos[index] += dL_dpos;
            
            // depth_var regularizer 
            // tau
            dL_dpos += dL_dtau * vector_matrix_mul(D_T, _M_T);
            // tau'
            // dL_dpos += (dL_dtau__ * i_tau__tau) * vector_matrix_mul(F_T, _M_T);

            atomicAdd( &params.dL_dpos[index], dL_dpos );

            //////////////////////////////////////////////////////////////////////////////
            // Scale/Size Gradient
            //////////////////////////////////////////////////////////////////////////////
            // TODO See Equation ( TODO )
            float3 dgTRogKsk = float3{
                dot( d_g, _M_T(0) * o_g.x * i_size.x ),
                dot( d_g, _M_T(1) * o_g.y * i_size.y ),
                dot( d_g, _M_T(2) * o_g.z * i_size.z )
            };

            float W_dg_block = dot(W, D_T);

            float3 dalpha_dsize = alpha * /* activation function exp(s) -> size * i_size = 1.0 */ 
            (
                W*W + W_dg_block * (
                    dgTRogKsk +
                    o_g * d_g -
                    2*tau * d_g * d_g
                )
            ); 
            
            #ifndef D_VAR_POS_ONLY
            dL_dsize = dL_dalpha * dalpha_dsize;
            #else
            dL_dsize = (dL_dalpha-dLdepth_alpha) * dalpha_dsize;
            #endif
            // params.dL_dscales[index] += dL_dsize;

            // depth_var regularizer ( + activation function exp(s) -> size * i_size = 1.0 )
            #ifndef D_VAR_POS_ONLY
            // tau
            dL_dsize += dL_dtau * -( D_T * o_g + T_T * d_g );
            // tau'
            // dL_dsize += (dL_dtau__ * -i_tau__tau) * ( F_T * o_g + Y_T * d_g );
            #endif // #ifndef D_VAR_POS_ONLY
            atomicAdd( &params.dL_dscales[index], dL_dsize );

            //////////////////////////////////////////////////////////////////////////////
            // Rotation Gradient
            //////////////////////////////////////////////////////////////////////////////
            // TODO reuse _M_T for Equation( TODO ) S^-1 @ (M' + M'.T)
            _M_T.add_transposed();
            _M_T(0) *= i_size.x;
            _M_T(1) *= i_size.y;
            _M_T(2) *= i_size.z;

            Matrix3f quat_block = matrix_matrix_mul<float>(
                (
                    vector_vector_mul<float>( direction, p_o ) - 
                    dd_T * tau
                ),
                _M_T
            ) * W_dg_block;
            
            float4 dalpha_dquat;
            float qr = params.quaternions[ index ].w;
            float qi = params.quaternions[ index ].x;
            float qj = params.quaternions[ index ].y;
            float qk = params.quaternions[ index ].z;

            // dalpha/dqr
            {
                float3 SXqr{
                    i_size.x * 2 * ( X.y * qk - X.z * qj ),
                    i_size.y * 2 * (-X.x * qk + X.z * qi ),
                    i_size.z * 2 * ( X.x * qj - X.y * qi ) 
                };

                dalpha_dquat.x = dot( W, SXqr ) + 2 * 
                (
                    - quat_block(1,0) * qk
                    + quat_block(2,0) * qj
                    + quat_block(0,1) * qk
                    - quat_block(2,1) * qi
                    - quat_block(0,2) * qj
                    + quat_block(1,2) * qi
                );
            }
            // dalpha/dqi
            {
                float3 SXqi{
                    i_size.x * 2 * ( (X.y * qj) +                  (X.z * qk     ) ),
                    i_size.y * 2 * ( (X.x * qj) - (X.y * qi * 2) + (X.z * qr     ) ),
                    i_size.z * 2 * ( (X.x * qk) - (X.y * qr    ) - (X.z * qi * 2 ) ) 
                };
                dalpha_dquat.y = dot( W, SXqi ) + 2 * 
                (
                    + quat_block(1,0) * qj
                    + quat_block(2,0) * qk
                    + quat_block(0,1) * qj
                    - quat_block(1,1) * qi * 2
                    - quat_block(2,1) * qr
                    + quat_block(0,2) * qk
                    + quat_block(1,2) * qr
                    - quat_block(2,2) * qi * 2
                );
            }
            // dalpha/dqj
            {
                float3 SXqj{
                    i_size.x * 2 * (-(X.x * qj * 2) + (X.y * qi) - (X.z * qr    ) ),
                    i_size.y * 2 * ( (X.x * qi)     +              (X.z * qk    ) ),
                    i_size.z * 2 * (-(X.x * qr)     - (X.y * qk) - (X.z * qj * 2) ) 
                };
                dalpha_dquat.z = dot( W, SXqj ) + 2 * 
                (
                    - quat_block(0,0) * qj * 2
                    + quat_block(1,0) * qi
                    + quat_block(2,0) * qr
                    + quat_block(0,1) * qi
                    + quat_block(2,1) * qk
                    - quat_block(0,2) * qr
                    + quat_block(1,2) * qk
                    - quat_block(2,2) * qj * 2
                );
            }
            // dalpha/dqk
            {
                float3 SXqk{
                    i_size.x * 2 * (-(X.x * qk * 2) + (X.y * qr    ) + (X.z * qi) ),
                    i_size.y * 2 * (-(X.x * qr)     + (X.y * qk * 2) + (X.z * qj) ),
                    i_size.z * 2 * ( (X.x * qi)     + (X.y * qj    )              ) 
                };
                dalpha_dquat.w = dot( W, SXqk ) + 2 * 
                (
                    - quat_block(0,0) * qk * 2
                    - quat_block(1,0) * qr
                    + quat_block(2,0) * qi
                    + quat_block(0,1) * qr
                    - quat_block(1,1) * qk * 2
                    + quat_block(2,1) * qj
                    + quat_block(0,2) * qi
                    + quat_block(1,2) * qj
                );
            }
            dalpha_dquat *= -alpha;

            #ifndef D_VAR_POS_ONLY
            dL_dquat = dL_dalpha * dalpha_dquat;
            #else
            dL_dquat = (dL_dalpha-dLdepth_alpha) * dalpha_dquat;
            #endif
            
            // params.dL_dquats[index] += *reinterpret_cast<Quaternion*>( &dL_dquat );
            
            // depth_var regularizer ( + activation function exp(s) -> size * i_size = 1.0 )
            #ifndef D_VAR_POS_ONLY
            float4 dtau_dquat;      // tau
            float4 dtau___dquat;    // tau'
            // dtau(')/dq_r
            {
                float3 dog_dqr{
                    i_size.x * 2 * ( p_o.y * qk - p_o.z * qj ),
                    i_size.y * 2 * (-p_o.x * qk + p_o.z * qi ),
                    i_size.z * 2 * ( p_o.x * qj - p_o.y * qi ) 
                };
                float3 ddg_dqr{
                    i_size.x * 2 * ( direction.y * qk - direction.z * qj ),
                    i_size.y * 2 * (-direction.x * qk + direction.z * qi ),
                    i_size.z * 2 * ( direction.x * qj - direction.y * qi ) 
                };
                dtau_dquat.x    = dot( D_T, dog_dqr ) + dot( T_T, ddg_dqr );
                dtau___dquat.x  = dot( F_T, dog_dqr ) + dot( Y_T, ddg_dqr );
            }
            // dtau(')/dq_i
            {
                float3 dog_dqi{
                    i_size.x * 2 * ( (p_o.y * qj) +                    (p_o.z * qk     ) ),
                    i_size.y * 2 * ( (p_o.x * qj) - (p_o.y * qi * 2) + (p_o.z * qr     ) ),
                    i_size.z * 2 * ( (p_o.x * qk) - (p_o.y * qr    ) - (p_o.z * qi * 2 ) ) 
                };
                float3 ddg_dqi{
                    i_size.x * 2 * ( (direction.y * qj) +                          (direction.z * qk     ) ),
                    i_size.y * 2 * ( (direction.x * qj) - (direction.y * qi * 2) + (direction.z * qr     ) ),
                    i_size.z * 2 * ( (direction.x * qk) - (direction.y * qr    ) - (direction.z * qi * 2 ) ) 
                };
                dtau_dquat.y    = dot( D_T, dog_dqi ) + dot( T_T, ddg_dqi );
                dtau___dquat.y  = dot( F_T, dog_dqi ) + dot( Y_T, ddg_dqi );
            }
            // dtau(')/dq_j
            {
                float3 dog_dqj{
                    i_size.x * 2 * (-(p_o.x * qj * 2) + (p_o.y * qi) - (p_o.z * qr    ) ),
                    i_size.y * 2 * ( (p_o.x * qi)     +                (p_o.z * qk    ) ),
                    i_size.z * 2 * (-(p_o.x * qr)     - (p_o.y * qk) - (p_o.z * qj * 2) ) 
                };
                float3 ddg_dqj{
                    i_size.x * 2 * (-(direction.x * qj * 2) + (direction.y * qi) - (direction.z * qr    ) ),
                    i_size.y * 2 * ( (direction.x * qi)     +                      (direction.z * qk    ) ),
                    i_size.z * 2 * (-(direction.x * qr)     - (direction.y * qk) - (direction.z * qj * 2) ) 
                };
                dtau_dquat.z    = dot( D_T, dog_dqj ) + dot( T_T, ddg_dqj );
                dtau___dquat.z  = dot( F_T, dog_dqj ) + dot( Y_T, ddg_dqj );
            }
            // dtau(')/dq_k
            {
                float3 dog_dqk{
                    i_size.x * 2 * (-(p_o.x * qk * 2) + (p_o.y * qr    ) + (p_o.z * qi) ),
                    i_size.y * 2 * (-(p_o.x * qr)     + (p_o.y * qk * 2) + (p_o.z * qj) ),
                    i_size.z * 2 * ( (p_o.x * qi)     + (p_o.y * qj    )              ) 
                };
                float3 ddg_dqk{
                    i_size.x * 2 * (-(direction.x * qk * 2) + (direction.y * qr    ) + (direction.z * qi) ),
                    i_size.y * 2 * (-(direction.x * qr)     + (direction.y * qk * 2) + (direction.z * qj) ),
                    i_size.z * 2 * ( (direction.x * qi)     + (direction.y * qj    )              ) 
                };
                dtau_dquat.w    = dot( D_T, dog_dqk ) + dot( T_T, ddg_dqk );
                dtau___dquat.w  = dot( F_T, dog_dqk ) + dot( Y_T, ddg_dqk );
            }

            // tau
            dL_dquat += dL_dtau * dtau_dquat;
            // tau'
            // dL_dquat += (dL_dtau__ * -i_tau__tau) * dtau___dquat;
            #endif // #ifndef D_VAR_POS_ONLY

            atomicAdd( &params.dL_dquats[index], dL_dquat );
            
            //////////////////////////////////////////////////////////////////////////////
            // Opacity/Density Gradient
            //////////////////////////////////////////////////////////////////////////////
            // activation function sigmoid
            // dL_dden = dL_dalpha * ( alpha / density ) * (density * (1.0f - density));
            #ifndef D_VAR_POS_ONLY
                dL_dden = dL_dalpha * ( alpha * (1.0f - density) );
            #else
                // Depth variance depth shall NOT affect density
                dL_dden = (dL_dalpha-dLdepth_alpha) * ( alpha * (1.0f - density) );
            #endif
            
            // depth_var regularizer (+ activation)
            // dL_dden += ddepth_dtau__ * i_tau__tau * i_d_g_dot * (1.f / density) /* activation */* (density * (1.0f - density));
            #ifdef D_VAR_POS_ONLY
                // we don't(?) want this regularizer to affect the density, so only
                // included for completeness (TODO DL_dalpha is also affected)
                dL_dden += dL_dtau__ * i_tau__tau * i_d_g_dot * (1.0f - density);
            #endif
            // params.dL_ddens[index] += dL_dden;
            atomicAdd( &params.dL_ddens[index], dL_dden );
        }

    } while ( !exit_condition );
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
    
    // const HitBufferData* hit_data = reinterpret_cast<HitBufferData*>( optixGetSbtDataPointer() );

    // const uint3 idx                 = optixGetLaunchIndex();
    // const uint3 dim                 = optixGetLaunchDimensions();
    // hit_data shape (width, height, depth)
    // const unsigned int idx_flat     = idx.y * (dim.x * BUFFER_SIZE) + idx.x * (BUFFER_SIZE);    
    // const unsigned int total_size   = dim.x * dim.y;
    // float* __restrict__ t_buffer = hit_data->ts[  ];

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
    /*
    #define CUR_INDEX ( i + idx_flat )

    #pragma unroll
    for ( int i = 0; i < BUFFER_SIZE; ++i )
    {
        if ( t < hit_data->ts[ CUR_INDEX ] )
        {
            // swap distance
            tmp_t                               = hit_data->ts[ CUR_INDEX ];
            hit_data->ts[ CUR_INDEX ]           = t;
            t                                   = tmp_t;
            
            //swap index
            tmp_index                           = hit_data->id_buffer[ CUR_INDEX ];
            hit_data->id_buffer[ CUR_INDEX ]    = prim_index;
            prim_index                          = tmp_index;
        }
    }
    #undef CUR_INDEX
    */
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
