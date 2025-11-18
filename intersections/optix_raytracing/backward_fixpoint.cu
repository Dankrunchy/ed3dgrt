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
#include "utils/fixed_point_number.h"
#include "utils/rotations.h"
#include "utils/fixed_point_matrices.h"
#include "utils/sh.h"
#include "utils/macro_boiler.h"

#include "backward.h"
// #include "helpers.h"
/* For the intersection program append this file with the code from the primitives OptiX code */

#include <cuda_runtime.h> // only for debugging to use printf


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

// datatypes to be used for backward pass
// typedef float   __float;
// typedef float3  __float3;

// typedef struct f_float<32,32, unsigned long long, long long> f_float_32_32;
typedef f_float<30,34, unsigned long long, long long>  __float; // <28,36> works <30,34> as well
typedef f_float3<30,34, unsigned long long, long long> __float3;

constexpr int PRECISION_I = 18; // 18 for precision of scale 1e-5
constexpr int PRECISION_F = 46; // 46
typedef f_float<PRECISION_I, PRECISION_F, unsigned long long, long long>  __float_precision;
typedef f_float3<PRECISION_I,PRECISION_F, unsigned long long, long long> __float3_precision;


constexpr int H_PRECISION_I = 6; // 4 (too small, leads to overflows)
constexpr int H_PRECISION_F = 58; // 60
typedef f_float<H_PRECISION_I, H_PRECISION_F, unsigned long long, long long>  __float_high_precision;
typedef f_float3<H_PRECISION_I, H_PRECISION_F, unsigned long long, long long> __float3_high_precision;

// typedef f_float_dynamic<long long> __float_dynamic;
// typedef f_float3_dynamic<long long> __float3_dynamic;

typedef struct Matrix3x3<__float, __float3> __Matrix3f;
typedef struct Matrix3x3<__float_precision, __float3_precision> __Matrix3f_precision;

typedef struct Matrix3x3<float, float3> Matrix3f;


// void quaternion_gradient(
//     int index,
//     float dL_dalpha,
//     float dL_dtau,
//     float dL_dtau__,
//     __float_high_precision const& i_d_g_dot,
//     __float3_precision const& __i_size,
//     __float3_high_precision const& W,
//     const __float_precision W_dg,
//     Matrix3x3<__float_high_precision, __float3_high_precision>& _M_T_p,
//     __float3_high_precision const& D_T_p,
//     __float3_precision const& T_T,
//     __float3_precision const& F_T,
//     __float3_precision const& Y_T,
//     float3 const& direction,
//     float3 const& p_o,
//     float3 const& X, // intersection - position
//     float3 const& __size,
//     const float tau,
//     const float alpha,
//     const int max_2exp,
//     volatile int* unused
// );


extern "C" __global__ void __raygen__rg()
{
    const uint3 idx        = optixGetLaunchIndex();
    const uint3 dim        = optixGetLaunchDimensions();
    // idx_flat references a pixel in the frame
    // const unsigned int idx_flat = idx.y * params.image_height + idx.x;
    const unsigned int idx_flat = idx.x;

    /* exists only to enforce compiler optimization limitations 
     * this value MUST be modified in guarded segments that are unreachable 100%
     * of the time, but in a way that is not statically assertable!
     * 
     * In other words, this value must ALWAYS stay zero, but for the compiler
     * it has to look like it could change!
     */
    volatile int unused = 0;

    // const RayGenData* rt_data = reinterpret_cast<RayGenData*>( optixGetSbtDataPointer() );

    const float3 origin    = params.origins[ idx_flat ];
    const float3 direction = params.directions[ idx_flat ];
    float last_distance    = 0.0f;

    float  transmittance    = 1.0f;
    bool   exit_condition  = false;
    float3 intersection;
    bool3  clamped;

    // gradients
    float3 dL_dpixel    = params.dL_dpixels[ idx_flat ];       // gradient on a pixel/ray level
    float  dL_dT        = params.dL_dtransmittance[ idx_flat ]; // gradient on a transmittance/ray level
    float  dL_dI        = params.dL_dintersections[ idx_flat ]; // gradient on a intersections/ray level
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
    // these are incrementally updated to represent the remaining values along the ray, gathered from the forward pass
    // i.e. at the first iteration ray_T has a value of the transmittance achieved in the forward pass and in the last 0
    float3 ray_color    = params.image[ idx_flat ];           // remaining accumulated color 
    float  ray_depth    = params.final_depth[ idx_flat ];     // remaining accumulated depth
    float  ray_depth2   = params.final_depth2[ idx_flat ];    // remaining accumulated depth2
    float  ray_T_sum    = params.final_T_sum[ idx_flat ];     // remaining accumulated transmittance sum
    const float  ray_T  = params.final_T[ idx_flat ];         // total accumulated transmittance
    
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
        #pragma unroll
        for ( int i = 0; i < BUFFER_SIZE; ++i )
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
            // printf( "i_size_float: %f, %f, %f\n", expf( -params.scales[ index ] ).x, expf( -params.scales[ index ] ).y, expf( -params.scales[ index ] ).z );
            // const __float3 __i_size     = __float3( expf( -params.scales[ index ] ) ); // 1.0f / expf( scales[ primitive_id ] ); but divison is slow so use compacted version

            // const __float3 __i_size     = expf( __float3( -params.scales[ index ] ) );
            // const __float3_precision __size     = __float3_precision( expf( params.scales[ index ] ) ); 
            // const __float3_precision __i_size   = 1.f / __size; // can get up to 1e5 (or higher (can be stored with higher precision format))
            
            const float3 __size = expf( params.scales[ index ] ); 
            const __float3_precision __i_size = __float3_precision( expf( -params.scales[ index ] ) );

            // printf("i_size_fix: %ld, %ld, %ld\n", __i_size.x.fixed_point, __i_size.y.fixed_point, __i_size.z.fixed_point);

            // float3 __tmp = expf( params.scales[ index ] );
            // float3 __tmp2 = expf( -params.scales[ index ] );
            // printf("size_to_float: %f, %f, %f\n", float(__tmp.x), float(__tmp.y), float(__tmp.z));
            // printf("_size_to_float: %f, %f, %f\n", float(__tmp2.x), float(__tmp2.y), float(__tmp2.z));
            // printf("i_size_fix_to_float: %f, %f, %f\n", float(__i_size.x), float(__i_size.y), float(__i_size.z));


            const float density         = sigmoidf( params.densities[ index ] );
            const Quaternion quaternion = params.quaternions[ index ];

            // use more efficient quaternion rotation and apply inverse scale afterwards
            float3 p_o                      = (pos - origin);
            // direction is normalized, can be stored
            __float3_precision d_g          = __float3_precision( static_cast<float3>( quaternion_rotate_inverse( quaternion, direction ) ) ) * __i_size;  // S^-1 @ R^-1 @ direction
            // reformulate to be more stable (i.e. require less integer bits for dot), can otherwise NOT be stored with precision float
            // __float_precision _scaling( 1LL << (PRECISION_F - 18) ); // == 2^-14 
           
            int max_2exp = max( __i_size.max().integer_msb(), 1 );
            // printf("max_2exp %d\n", max_2exp);

            __float_high_precision _scaling = __float_high_precision( 1LL << (H_PRECISION_F-max_2exp) ); // 2^-(60-40) == 2^-20
            
            // NOTE this is a soft upper limit for the maximum size!! Use volumes < 9!
            __float3_high_precision d_g_scaled_p =  multiply( _scaling, d_g ); // scaling^1

            __float_high_precision d_g_dot_scaled = dot( d_g_scaled_p, d_g_scaled_p );
            __float_high_precision i_d_g_dot = __float_high_precision( 1LL << (H_PRECISION_F-2*max_2exp) ) / d_g_dot_scaled; // 1 / (d_g.T @ d_g), usually required in divison
            
            // _scaling^-2
            __float_high_precision i_d_g_dot_scaled = __float_high_precision(1.0f) / d_g_dot_scaled;



            // in most cases o_g is required in combination with i_d_g_dot, apply now so that it can be stored!
            __float3_precision o_g_tmp           = __float3_precision( static_cast<float3>( quaternion_rotate_inverse( quaternion, p_o ) ) );
            __float3_precision o_g_dd_precise  = o_g_tmp * ( multiply(__i_size, i_d_g_dot) ); // S^-1 @ R^-1 @ (p-o) / (dg^T @ dg)
            // apply scale onto o_g so that it's actually correct
            // p_o has bigger values than d_g, so it will result in overflows faster
            // give o_g 2 more integer bits to prevent overflows (this is a balance between i_size and p-o, in most cases this should be fine)
            f_float3<PRECISION_I+2, PRECISION_F-2, unsigned long long, long long> o_g = 
                multiply_to<PRECISION_I+2, PRECISION_F-2>( __i_size, o_g_tmp ); 
            // __float3 o_g_rough              = static_cast<float3>(o_g_dd_precise);
            
            __float3_precision o_g_scaled = o_g_tmp * multiply( __i_size, _scaling ); // _scaling^1

            const float tau                 = static_cast<float>( dot( o_g_dd_precise, d_g ) ); // maximum response distance (this is mostly unaffected by numerical instability)
            // either use faster but inprecise bbox mesh distance (last_distance) or calculate (must be same as in forward function!)
            #if (PRECISE_TAU == true)
                #error PRECISE_TAU can not be used currently as it suffers from numerical instability!
                // use theoretical exact distance for tau'
                // using density for tau' leads to unwanted transparency to make boundary smaller
                // float inner_root  = tau*tau - ( static_cast<float>( multiply(dot(o_g_scaled, o_g_scaled), i_d_g_dot_scaled) ) + 2.0f * ( LOG_MINIMAL_OPACITY - logf(density) ) * static_cast<float>( i_d_g_dot ) );
                float inner_root = tau*tau - ( static_cast<float>( multiply(dot(o_g_scaled, o_g_scaled), i_d_g_dot_scaled) ) + ( 2.0f * LOG_TAU_PRIME_BOUNDARY ) * static_cast<float>( i_d_g_dot ) );
                
                float tau__ = tau + (inner_root > 0 ? sqrtf(inner_root) : 0.0f);
                // const float tau__ = tau + sqrtf( tau*tau - ( static_cast<float>( dot(o_g, o_g) ) + 2.0f * ( LOG_MINIMAL_OPACITY - logf(density) ) ) * static_cast<float>( i_d_g_dot ) );
            #else
                // use bbox intersection as distance for tau', faster but less precise]
                float tau__ = last_distance; 
                // float tau__ = tau + (last_distance - tau); // approximately 1 sigma
            #endif
            // subtract minimum allowed size from tau__ to prevent numerical instabilities and
            // be able to actually achieve a variance of zero (theoretically)
            // tau__ = max( tau, tau__ - 5e-5f ); 

            intersection = origin + tau * direction;

            // DEBUG prints
            // printf("scaling: %.20f\n", float(_scaling));
            
            // printf("d_g_dot: %.20f\n", float(dot( multiply(_scaling, d_g), multiply(_scaling, d_g) )));
            
            // printf("i_d_g_dot: %.20f -- %lld\n", float(i_d_g_dot), i_d_g_dot.fixed_point);
            // printf("tau: %f\n", float(tau));
            // printf("intersection: %f, %f, %f\n", float(intersection.x), float(intersection.y), float(intersection.z));
            // END DEBUG prints

            // Sigma(^-1) is symmetric, we can reuse S^-1 @ R^-1 @ x!
            // float3 x_hit_gaus = matrix_vector_mul( inv_rot, ( intersection - pos ) );
            const   float3 X = intersection - pos; // intersection - position of gaussian
            const __float3_high_precision W = multiply( __float3_high_precision( static_cast<float3>( quaternion_rotate_inverse( quaternion, X ) ) ), __i_size ); // S^-1 @ R^-1 @ x
            const __float3_high_precision W_scaled = multiply( W, _scaling ); // S^-1 @ R^-1 @ x, scaling^1

            // printf("W: %f, %f, %f\n", float(W.x), float(W.y), float(W.z));
            
            // returns alpha value
            const float alpha = density * expf( -0.5f *  static_cast<float>( dot( W, W ) ) );

            // printf("d_g: %f, %f, %f\n", float(d_g.x), float(d_g.y), float(d_g.z));
            // printf("o_g: %f, %f, %f\n", float(o_g_dd_precise.x), float(o_g_dd_precise.y), float(o_g_dd_precise.z));
            
            // printf("alpha: %f\n", float(alpha));
            

            // float3 rgb = sigmoidf( params.albedos[ index ] );
            float3 rgb; // dependent on view direction
            sh_coeffs_to_color_fast( 
                params.active_sh_degree, 
                #if ( SH_POS_GRADIENT == true )
                    p_o /* gaussian position based */, 
                #else
                    direction /* view direction based */,
                #endif
                &params.shs[ index * params.max_sh_coeffs ], 
                &rgb
            );
            rgb.x += 0.5f;  rgb.y += 0.5f;  rgb.z += 0.5f;
            clamped = (rgb >= 0.0f) && (rgb <= 1.0f);  // we want a 1 if NOT clamped to remove one operation

            // clamp values to 0, 1
            rgb.x = min( max( 0.0f, rgb.x ), 1.0f );
            rgb.y = min( max( 0.0f, rgb.y ), 1.0f );
            rgb.z = min( max( 0.0f, rgb.z ), 1.0f );

            // calculate image values
            float weight = transmittance * alpha;

            // -------------------------------------------------------------------------------
            // BACKWARD COMPONENT
            // -------------------------------------------------------------------------------

            // prepare reusable parameters
            __Matrix3f_precision _M_T; // S^-1 @ R.T == (R @ S^-1).T, See M'T in Equations.
            // TODO check if this causes issues
            quaternion_to_rotation_matrix_T( quaternion, _M_T );
            // Matrix3f R = _M_T.T();

            // apply inverse scales onto rotation matrix: S^-1 @ R.T 
            _M_T(0) *= __i_size.x;
            _M_T(1) *= __i_size.y;
            _M_T(2) *= __i_size.z;
                        
            // Substitutions that are reused often (same abbreviations as in Paper)
            const __float3_precision D_T = multiply(d_g, i_d_g_dot); // d_g^T * (d_g^T * d_g)^-1
            const __float3_high_precision D_T_p = multiply(i_d_g_dot, d_g); // d_g^T * (d_g^T * d_g)^-1
            const __float3_high_precision D_T_scaled = multiply(i_d_g_dot_scaled, d_g_scaled_p); // d_g^T * (d_g^T * d_g)^-1, _scaling^-1
            
            const __float3_precision O_T = o_g_dd_precise; // o_g^T * (d_g^T * d_g)^-1
            const __float3_precision O_T_scaled = multiply(o_g_scaled, i_d_g_dot_scaled); // o_g^T * (d_g^T * d_g)^-1, _scaling^-1

            const __float3_precision T_T = O_T - (2 * tau) * D_T; //O^T - 2\tau * D^T
            const __float3_precision T_T_scaled = T_T * (1LL << max_2exp); // _scaling^-1

            const __float3_precision F_T = (tau__ * D_T - O_T);
            const __float3_precision F_T_scaled = F_T * (1LL << max_2exp); // _scaling^-1

            const __float3_precision Y_T = tau__ * O_T - (tau__*tau__) * D_T;
            const __float3_precision Y_T_scaled = Y_T * (1LL << max_2exp); // _scaling^-1

            // DEBUG PRINTS
            // printf("D_T_p %.20f, %.20f, %.20f\n", float(D_T_p.x), float(D_T_p.y), float(D_T_p.z));
            // printf("O_T %.20f, %.20f, %.20f\n", float(O_T.x), float(O_T.y), float(O_T.z));
            // printf("T_T %.20f, %.20f, %.20f\n", float(T_T.x), float(T_T.y), float(T_T.z));
            // printf("F_T %.20f, %.20f, %.20f\n", float(F_T.x), float(F_T.y), float(F_T.z));
            // printf("Y_T %.20f, %.20f, %.20f\n", float(Y_T.x), float(Y_T.y), float(Y_T.z));

            // END DEBUG PRINTS

            // 1 / (tau' - tau)
            const float i_tau__tau = (tau__ - tau) == 0 ? 0.0f : 1.f / ( tau__ - tau );

            //////////////////////////////////////////////////////////////////////////////
            // Spherical Harmonics Gradient
            //////////////////////////////////////////////////////////////////////////////
            float3 dL_dcolor_i = dL_dpixel * alpha * transmittance;

            dL_sh_coeffs_to_color_fast( 
                params.active_sh_degree, 
                #if ( SH_POS_GRADIENT == true )
                    p_o /* gaussian position based */, 
                #else
                    direction /* view direction based */,
                #endif
                &params.shs[ index * params.max_sh_coeffs ], 
                dL_dcolor_i, 
                clamped,
                &dL_dpos,
                &params.dL_dshs[ index * params.max_sh_coeffs ]
            );

            //////////////////////////////////////////////////////////////////////////////
            // Alpha Gradient
            //////////////////////////////////////////////////////////////////////////////
            // using accumulated color value for faster calculation
            float dL_dalpha;
            // 1 / (1 - alpha)
            float i_trans_comp = (1.0f - alpha);
            i_trans_comp = is_zero(i_trans_comp) ? 0.f : ( 1.f / i_trans_comp );
            {
                // Radiance loss component //
                // update remaining color component
                ray_color = ( ray_color - rgb * weight ); // == Pixel_{i+1}^n

                if (params.bg_color) // might be nullptr
                {
                    dL_dalpha = dot(
                        dL_dpixel,
                        rgb * transmittance -                        // current SH contribution
                        ( ray_color -                               // contribution of other SHs along ray
                        ray_T * *params.bg_color )  * i_trans_comp  // background color consideration
                    );
                } else {
                    dL_dalpha = dot(
                        dL_dpixel,
                        rgb * transmittance -        // current SH contribution
                        ray_color * i_trans_comp    // contribution of other SHs along ray
                    );
                }
            }
            {
                // transmittance loss component 
                // mask entropy
                // float dT_dalpha = (alpha == 1.0f) ? 0.0f : ray_T * (alpha - 1.f);
                float dT_dalpha = ray_T * -i_trans_comp;

                dL_dalpha      += dL_dT * dT_dalpha;
            }
            float dLdepth_alpha;
            {
                // depth, depth2 loss component (actual depth variance and not adapted one) //
                // update remaining depth(2) components
                ray_depth  = ( ray_depth - weight * tau );           // == depth_{i+1}^n
                #if (DEPTH_VAR_MOD == true)
                    ray_depth2 = ( ray_depth2 - weight * tau__ * tau__ ); // == depth2_{i+1}^n modified depth variance
                #else
                    ray_depth2 = ( ray_depth2 - weight * tau * tau ); // == depth2_{i+1}^n standard depth variance
                #endif

                float ddepth_dalpha  = transmittance * tau - ray_depth * i_trans_comp;
                
                #if (DEPTH_VAR_MOD == true)
                    float ddepth2_dalpha = transmittance * tau__ * tau__ - ray_depth2 * i_trans_comp; // modified depth var
                #else
                    float ddepth2_dalpha = transmittance * tau * tau - ray_depth2 * i_trans_comp; // standard depth var
                #endif
                
                dLdepth_alpha = dL_ddepth * ddepth_dalpha + dL_ddepth2 * ddepth2_dalpha;
                dL_dalpha    += dLdepth_alpha;
            }
            {
                // Intersections loss component
                // amount of intersections

                ray_T_sum        -= transmittance; // update remaining T_sum

                // dI_dT IS MATHEMATICALLY NOT CORRECT, BUT DIRAC IMPULSE WON'T BE USEFUL, SO ASSUME
                // THAT THE GRADIENT OF IVERSON BRACKET IS THE IVERSON BRACKET (i.e. always 1 here since otherwise loop exit)
                float dI_dT       = 1.0f; // 1.0f - transmittance * (1.0f - alpha); 
                float dT_dalpha   = -ray_T_sum * i_trans_comp;
                dL_dalpha        += dL_dI * dI_dT * dT_dalpha;
            }
            
            // depth gradient
            float dL_dtau    = dL_ddepth  * transmittance * alpha;
            // for standard depth variance only dependent on tau
            dL_dtau         += dL_ddepth2 * transmittance * alpha * 2 * tau;

            float dL_dtau__  = dL_ddepth2 * transmittance * alpha * 2 * tau__;

            //////////////////////////////////////////////////////////////////////////////
            // Position Gradient
            //////////////////////////////////////////////////////////////////////////////
            float3 dalpha_dpos{ 0, 0, 0 };
            __float_precision d_g_dir_dot = dot(d_g, direction); // most likely abs(d_g_dir_dot) >>>> 1 or 0 (but can be very small as well)
            
            // but since d_g is usually very big (because of i_size), even if d_g is almost orthogonal to direction the abs() will most likely be > 1
            // since direction is normalized, d_g_dir_dot cannot hold a greater value than any axes of d_g

            // __float d_g_dir_dot_pow = d_g_dir_dot * d_g_dir_dot * d_g_dir_dot;
            
            // if ( abs(d_g_dir_dot) > 1)
            // {
                // // TODO FIXME this is curently custom tailored based on the assumption that d_g has no rotation and aligns with direction
                // __float_high_precision i_d_g_dir_dot = ( is_zero(d_g_dir_dot) ? __float_high_precision(0) : ( divide( __float_high_precision(1.0f), d_g_dir_dot ) ) );
                // // __float i_d_g_dir_dot_pow = ( is_zero(d_g_dir_dot) ? __float(0) : ( 1.f / d_g_dir_dot_pow ) );

                // // FIXME this is numerically unstable
                // // __float3 dalpha_dpos = alpha * vector_matrix_mul( 
                // //     W, ( _M_T - vector_vector_mul<__float>( d_g, vector_matrix_mul( d_g, _M_T ) ) * i_d_g_dir_dot )
                // // );
                
                // // TODO FIXME somehow this needs to be even more precise!
                // __float3_high_precision d_g_scaled = multiply( i_d_g_dir_dot, d_g );
                
                // double i_d_g_dir_dot = 0.0;
                // if ( fabsf( float( d_g_dir_dot ) ) > 0.15f ) { // since 1/0.15 <= 7 which can be depicted with 4 integer bits
                //     i_d_g_dir_dot = static_cast<double>( divide( __float_high_precision(1.0f), d_g_dir_dot ) ); // smaller than 1, high precision with double
                // } else {
                //     i_d_g_dir_dot = is_zero(d_g_dir_dot) ? 0.0 : ( 1.0 / static_cast<double>( d_g_dir_dot ) ); // d_g_dir_dot smaller than 1, high precision with double 
                // }
                // same error rates
                // __float_high_precision i_d_g_dir_dot = is_zero(d_g_dir_dot) ? __float_high_precision(0) : divide( __float_high_precision(1.0f), d_g_dir_dot );
                // printf("i_d_g_dir_dot %f\n", float(i_d_g_dir_dot));
                
                // printf("d_g_scaled_p: %f, %f, %f\n", float(d_g_scaled_p.x), float(d_g_scaled_p.y), float(d_g_scaled_p.z));
                
                Matrix3x3<__float_high_precision, __float3_high_precision> _M_T_scaled = multiply( _scaling, _M_T ); // _M_T, scaling^1
                
                // __float3_high_precision W_scaled = multiply( _scaling, W );

                // dalpha_dpos = ( alpha * static_cast<float3>(
                //     ( vector_matrix_mul_vector_precision( 
                //         W, 
                //         ( _M_T_scaled * _scaling ) 
                //         - ( vector_vector_mul<__float_high_precision>(
                //             d_g_scaled_p,
                //             vector_matrix_mul_vector_precision( d_g_scaled_p, _M_T_scaled )
                //         ) * ( (1LL << max_2exp) * i_d_g_dir_dot) )  // * (1LL << max_2exp) // inverse _scaling
                //         )
                //     )
                // ) * (1LL << max_2exp) ) * (1LL << max_2exp);

                // dalpha_dpos = ( static_cast<float3>(
                //     ( 
                //         vector_matrix_mul_vector_precision( W, _M_T_scaled ) 
                //         -
                //         vector_matrix_mul_vector_precision( 
                //             W,
                //             vector_vector_mul<__float_high_precision>(
                //                 d_g_scaled_p,
                //                 vector_matrix_mul_vector_precision( d_g_scaled_p, _M_T_scaled )
                //             ) * ( (1LL << max_2exp) * i_d_g_dot ) 
                //         ) * (1LL << max_2exp) // inverse _scaling
                //     ) /* * ( (alpha*0.015625f) * (1LL << max_2exp)) */
                // ) ) * alpha * (1LL << max_2exp) /* * 64 */; // move alpha outside of cast to get a more linear log offset
                
                __float_high_precision W_dg_scaled = dot(W, d_g_scaled_p); // scaling^1

                // Numerically stable variant!
                dalpha_dpos = ( static_cast<float3>(
                    ( 
                        vector_matrix_mul_vector_precision( W, _M_T_scaled ) 
                        -
                        (
                            W_dg_scaled
                            *
                            vector_matrix_mul_vector_precision( multiply(i_d_g_dot_scaled, d_g_scaled_p), _M_T_scaled )
                        )
                    ) // inverse _scaling
                ) ) * alpha * float(1LL << max_2exp);
                

                /* Add linear drift compensation (happening after a scale of 10^-3) */
                // log linear scalar was gathered heuristically from tests
                // dalpha_dpos = sign(dalpha_dpos) * pow10( log10( abs(dalpha_dpos) ) - (-2.f) * min(log10(__size) + 3, 0) );
                // float volume = __size.x * __size.y * __size.z;
                // dalpha_dpos = sign(dalpha_dpos) * pow10( log10( abs(dalpha_dpos) ) - (-2.f) * min(log10f(volume) + 4.0f, 0.0f) );
                
                // clamp values
                // dalpha_dpos = max( min( dalpha_dpos, 1.f ), -1.f );
                // dalpha_dpos = max( min( dalpha_dpos, .1f ), -.1f );

                // DEBUG prints
                // Matrix3x3<__float_high_precision, __float3_high_precision> __tmp = // ( _M_T_scaled ) 
                // /*-*/ ( vector_vector_mul<__float_high_precision>(
                //     d_g_scaled_p,
                //     vector_matrix_mul_vector_precision( d_g_scaled_p, _M_T_scaled )
                // ) * ( (1LL << max_2exp) * i_d_g_dir_dot) ); // * (1LL << max_2exp);
                
                // __float3_high_precision _ftmp = ( 
                //     vector_matrix_mul_vector_precision( W, _M_T_scaled ) 
                //     -
                //     vector_matrix_mul_vector_precision( 
                //         W,
                //         vector_vector_mul<__float_high_precision>(
                //             d_g_scaled_p,
                //             vector_matrix_mul_vector_precision( d_g_scaled_p, _M_T_scaled )
                //         ) * ( (1LL << max_2exp) * i_d_g_dir_dot) 
                //     ) * (1LL << max_2exp) // inverse _scaling
                //     );

                // printf("vec x vex scaled: %f, %f, %f, %f, %f, %f, %f, %f, %f\n", float(__tmp(0,0)), float(__tmp(0,1)), float(__tmp(0,2)), float(__tmp(1,0)), float(__tmp(1,1)), float(__tmp(1,2)), float(__tmp(2,0)), float(__tmp(2,1)), float(__tmp(2,2))) ;
                // printf("vec - vec scaled: %f, %f, %f\n", float(_ftmp.x), float(_ftmp.y), float(_ftmp.z));
                // END DEBUG prints 

                // another double attempt (more accurate than previous double attempt, but still worse)
                // double i_d_g_dir_dot;
                // if ( abs(d_g_dir_dot) > 1) {
                //     i_d_g_dir_dot = static_cast<double>( 1.0f / d_g_dir_dot ); // smaller than 1, high precision with double
                // } else {
                //     i_d_g_dir_dot = is_zero(d_g_dir_dot) ? 0.0 : ( 1.0 / static_cast<double>( d_g_dir_dot ) ); // d_g_dir_dot smaller than 1, high precision with double 
                // }
                // __float_high_precision high_precision_scaler = __float_high_precision( 1LL << 40 ); // 2^-(60-40) == 2^-20
                // __float3_high_precision d_g_scaled_p =  multiply( high_precision_scaler, d_g );
                // double3 d_g_scaled = static_cast<double3>( d_g_scaled_p );
                
                // printf("precision scalar %.20f\n", float(high_precision_scaler));
                // printf("d_g_scaled %.20f, %.20f, %.20f\n", d_g_scaled.x, d_g_scaled.y, d_g_scaled.z);

                // dalpha_dpos = alpha * toFloat3(
                //     vector_matrix_mul( 
                //         static_cast<double3>( W ), 
                //         ( static_cast<Matrix3x3<double, double3>>( multiply(high_precision_scaler, _M_T) * high_precision_scaler ) 
                //         - vector_vector_mul<double>( 
                //             static_cast<double3>( i_d_g_dir_dot * d_g_scaled_p ), 
                //             static_cast<double3>( vector_matrix_mul_vector_precision( d_g_scaled_p, _M_T ) )
                //         ) ) * (1<<20)
                //     )
                // ) * (1<<20);    
                // );

                // __float_dynamic i_d_g_dir_dot = ( is_zero(d_g_dir_dot) ? __float_dynamic(0, 0, 0) : ( __float_dynamic(1.0f) / __float_dynamic(d_g_dir_dot) ) );
                // // __float i_d_g_dir_dot_pow = ( is_zero(d_g_dir_dot) ? __float(0) : ( 1.f / d_g_dir_dot_pow ) );

                // // FIXME this is numerically unstable
                // // __float3 dalpha_dpos = alpha * vector_matrix_mul( 
                // //     W, ( _M_T - vector_vector_mul<__float>( d_g, vector_matrix_mul( d_g, _M_T ) ) * i_d_g_dir_dot )
                // // );
                
                // // TODO FIXME somehow this needs to be even more precise!
                // __float_dynamic d_g_scaled = i_d_g_dir_dot * __float3_dynamic(d_g);
                
                // dalpha_dpos = alpha * static_cast<float3>(
                //     multiply( multiply( vector_matrix_mul( 
                //         W, 
                //         ( multiply( i_d_g_dir_dot, _M_T ) * i_d_g_dir_dot ) 
                //         - vector_vector_mul<__float_high_precision>( d_g_scaled, vector_matrix_mul( d_g_scaled, multiply( i_d_g_dir_dot, _M_T ) ) ) 
                //         ), d_g_dir_dot
                //     ), d_g_dir_dot) 
                // );

            // } 
            // else
            // {
            //     /* d_g_dir_dot is < 1 => i_d_g_dir_dot is bigger than 1 and will most likely lead to unstable results when using the equation above */
            //     __float_precision i_d_g_dir_dot = ( is_zero(d_g_dir_dot) ? __float_precision(0) : ( 1.0f / d_g_dir_dot ) );

            //     dalpha_dpos = alpha * static_cast<float3>(
            //         vector_matrix_mul( 
            //             W, ( _M_T - vector_vector_mul<__float>( d_g, vector_matrix_mul( d_g, _M_T ) ) * i_d_g_dir_dot )
            //         )
            //     );
            // }
            
            // // use intermediate doubles, same result/problem
            // double3 double_dg = toDouble3( float3(d_g) );
            // Matrix3x3<double, double3> double_M_T = static_cast<Matrix3x3<double, double3>>( _M_T );
            // float3* _non_const_W = reinterpret_cast<float3*>( const_cast<__float3_high_precision*>( &W ) );
            // double3 double_W = toDouble3( *_non_const_W );

            // double3 dalpha_dpos_double = vector_matrix_mul( 
            //     double_W, ( 
            //         double_M_T - 
            //         vector_vector_mul<double>( 
            //             double_dg, 
            //             vector_matrix_mul( double_dg * double(i_d_g_dir_dot), double_M_T ) 
            //         )
            //     )
            // );
            // dalpha_dpos = alpha * toFloat3( dalpha_dpos_double );
            
            dL_dpos  = dL_dalpha * static_cast<float3>( dalpha_dpos );
            
            // depth_var regularizer 
            // tau
            dL_dpos += dL_dtau * static_cast<float3>( vector_matrix_mul(D_T_scaled, _M_T_scaled) );
            #if (DEPTH_VAR_MOD == true)
                // tau'
                dL_dpos += (dL_dtau__ * i_tau__tau) * static_cast<float3>( vector_matrix_mul(F_T, _M_T) );
            #endif

            // DEBUG
            // __float3 tmp = vector_matrix_mul( d_g * i_d_g_dir_dot, _M_T );
            // printf("i_d_g_dir_dot: %.20f\n", float(i_d_g_dir_dot));
            // printf("d_g * i_d_g_dir_dot: %f, %f, %f\n", float( (i_d_g_dir_dot * d_g).x), float( (i_d_g_dir_dot * d_g).y), float( (i_d_g_dir_dot * d_g).z));
            // printf("i_size: %f, %f, %f\n", float(__i_size.x), float(__i_size.y), float(__i_size.z));
            // printf("d_g: %f, %f, %f\n", float(d_g.x), float(d_g.y), float(d_g.z));
            // printf("o_g: %f, %f, %f\n", float(o_g.x), float(o_g.y), float(o_g.z));
            // printf("W: %f, %f, %f\n", float(W.x), float(W.y), float(W.z));
            // printf("_M_T_scaled: %f, %f, %f, %f, %f, %f, %f, %f, %f\n", float(_M_T_scaled(0,0)), float(_M_T_scaled(0,1)), float(_M_T_scaled(0,2)), float(_M_T_scaled(1,0)), float(_M_T_scaled(1,1)), float(_M_T_scaled(1,2)), float(_M_T_scaled(2,0)), float(_M_T_scaled(2,1)), float(_M_T_scaled(2,2))) ;
            // printf("vector_matrix_mul( d_g * i_d_g_dir_dot, _M_T ): %f, %f, %f\n", float(tmp.x), float(tmp.y), float(tmp.z));

            // printf("dL_dalpha: %f\n", float(dL_dalpha));
            // printf("dalpha_dpos: %f, %f, %f\n", float(dalpha_dpos.x), float(dalpha_dpos.y), float(dalpha_dpos.z));
            // DEBUG END

            atomicAdd( &params.dL_dpos[index], dL_dpos );

            //////////////////////////////////////////////////////////////////////////////
            // Scale/Size Gradient
            //////////////////////////////////////////////////////////////////////////////
            // float W_dg_block = dot(float3(W), float3(D_T_p)); // dot(W, D_T), scalar for second derivative component
            // // printf( "W_dg_block: %.20f\n", float(W_dg_block) );

            // // this is numerically very unstable 
            // float3 dgTRogKsk = float3 {
            //     dot( float3(d_g), float3(_M_T(0)) * float(o_g.x) ),
            //     dot( float3(d_g), float3(_M_T(1)) * float(o_g.y) ),
            //     dot( float3(d_g), float3(_M_T(2)) * float(o_g.z) )
            // };
            
            // float3 dalpha_dsize = static_cast<float3>( alpha * /* activation function exp(s) -> size * i_size = 1.0 */ 
            // (
            //     float3(W)*float3(W) + W_dg_block * (
            //         dgTRogKsk +
            //         float3(o_g) * float3(d_g) -
            //         2*tau * float3(d_g) * float3(d_g)
            //     )
            // ) ); 
            
            __float_precision W_dg = dot(d_g, W); // W^T @ d_g
            // // printf( "W_dg: %.20f\n", float(W_dg) );

            // f_float3<PRECISION_I+2, PRECISION_F-2, unsigned long long, long long> D_T_M_o_g =
            //     multiply( o_g,
            //         __float3_high_precision {
            //             dot( D_T_p, _M_T_scaled(0) ),
            //             dot( D_T_p, _M_T_scaled(1) ),
            //             dot( D_T_p, _M_T_scaled(2) )
            //         }
            //     );

            // /* activation function exp(s) -> size * i_size = 1.0 */ 
            // float3 dalpha_dsize = alpha * static_cast<float3>(
            //     add(
            //         add(
            //             multiply( W_dg, D_T_M_o_g )
            //             ,
            //             ( 
            //                 multiply( d_g_scaled_p, W_dg * O_T )
            //                 -
            //                 multiply( 2 * tau * multiply(D_T_p, d_g_scaled_p), W_dg )
            //             )
            //         ) * (1LL << max_2exp),
            //         W*W
            //     ) 
            // );

            // // scaling^1
            // __float3_high_precision D_T_M_o_g =
            //     multiply( 
            //         __float3_high_precision {
            //             dot( D_T_scaled, _M_T_scaled(0) ),
            //             dot( D_T_scaled, _M_T_scaled(1) ),
            //             dot( D_T_scaled, _M_T_scaled(2) )
            //         },
            //         o_g_scaled
            //     );
            
            // /* activation function exp(s) -> size * i_size = 1.0 */ 
            // float3 dalpha_dsize = alpha * static_cast<float3>(
            //     add(
            //         add(
            //             multiply( W_dg_scaled, D_T_M_o_g ) * (1LL << max_2exp) // scaling^1
            //             ,
            //             ( 
            //                 multiply( d_g_scaled_p, multiply(W_dg_scaled, O_T_scaled) ) // scaling^1
            //                 -
            //                 multiply( multiply(D_T_scaled, d_g_scaled_p), 2 * tau * W_dg_scaled ) // scaling^1
            //             ) // scaling ^ 1
            //         ) * (1LL << max_2exp),
            //         W*W
            //     ) 
            // );
            
            float3 dalpha_dsize = alpha * static_cast<float3>(
                add(
                    ( 
                        multiply( d_g_scaled_p, multiply(W_dg_scaled, O_T_scaled) ) // scaling^1
                        -
                        multiply( multiply(D_T_scaled, d_g_scaled_p), tau * W_dg_scaled ) // scaling^1
                    ) << (max_2exp+1),
                    W*W
                ) 
            );

            /* Add linear drift compensation (happening after a scale of 10^-1.7) */
            // log linear scalar was gathered heuristically from tests
            // dalpha_dsize = sign(dalpha_dsize) * pow10( log10( abs(dalpha_dsize) ) - (-1.2f) * min(log10f(float(i_d_g_dot)) + 1.0f, 0.f) );
            
            // clamp values
            // dalpha_dsize = max( min( dalpha_dsize, 0.1f ), -0.1f );

            #if ( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_SCALE == true )
                dL_dsize = dL_dalpha * dalpha_dsize;
            #else
                dL_dsize = (dL_dalpha-dLdepth_alpha) * dalpha_dsize;
            #endif

            // depth_var regularizer ( + activation function exp(s) -> size * i_size = 1.0 )
            #if ( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_SCALE == true )
                // tau
                // float3 dtau_dsize = -static_cast<float3>( ( multiply( D_T, o_g ) + multiply( T_T, d_g ) ) );
                float3 dtau_dsize = -static_cast<float3>( ( multiply( o_g_scaled, D_T_scaled ) + multiply( T_T, d_g ) ) );
                // clamp values
                // dtau_dsize = max( min( dtau_dsize, 0.1f ), -0.1f );
                dL_dsize += dL_dtau * dtau_dsize;
                #if (DEPTH_VAR_MOD == true)
                    // tau'
                    dL_dsize += (dL_dtau__ * -i_tau__tau) * static_cast<float3>( (multiply(F_T, o_g_scaled) + multiply(Y_T, d_g_scaled_p)) << max_2exp );
                #endif
            #endif // #if D_VAR_POS_ONLY != true
            atomicAdd( &params.dL_dscales[index], dL_dsize );


            //////////////////////////////////////////////////////////////////////////////
            // Rotation Gradient
            //////////////////////////////////////////////////////////////////////////////
            // this is numerically unstable!
            // _M_T.add_transposed();
            // _M_T(0) *= __i_size.x;
            // _M_T(1) *= __i_size.y;
            // _M_T(2) *= __i_size.z;
            
            float4 dL_dquat {0, 0, 0, 0};

            // so instead use scaled _M_T (_M_T_scaled and use i_d_g_dot directly)
            __float3_high_precision S_dgdg = multiply( i_d_g_dot, __i_size );

            _M_T_scaled.add_transposed();    
            _M_T_scaled(0) *= S_dgdg.x;
            _M_T_scaled(1) *= S_dgdg.y;
            _M_T_scaled(2) *= S_dgdg.z;

            Matrix3f quat_block = matrix_matrix_mul(
                // (
                //     vector_vector_mul( direction, p_o ) - 
                //     dd_T * tau
                // ),
                // TODO align onto f_float if needed
                ( // does the same as above but doesn't require dd_T and less overall memory and operations
                    vector_vector_mul<float>( direction, ( p_o - tau * direction ) )
                ),
                static_cast<Matrix3f>( _M_T_scaled )  // transposed already added onto M'
            ) * static_cast<float>( W_dg );
            
            // remove scaling of _M_T_scaled
            // quat_block *= ( 1LL << max_2exp );
            
            float4 dalpha_dquat { 0, 0, 0, 0 };
            
            float qr = quaternion.w;
            float qi = quaternion.x;
            float qj = quaternion.y;
            float qk = quaternion.z;

            const float3 i_size_scaled = static_cast<float3>( multiply(_scaling, __i_size) );
            const float3 W_f           = static_cast<float3>( W );
            // dalpha/dqr
            {
                float3 SXqr{
                    i_size_scaled.x * 2 * ( X.y * qk - X.z * qj ),
                    i_size_scaled.y * 2 * (-X.x * qk + X.z * qi ),
                    i_size_scaled.z * 2 * ( X.x * qj - X.y * qi ) 
                };
                dalpha_dquat.x = static_cast<float>( dot( W_f, SXqr ) ) + 2 * 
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
                    i_size_scaled.x * 2 * (              (X.y * qj)     + (X.z * qk     ) ),
                    i_size_scaled.y * 2 * ( (X.x * qj) - (X.y * qi * 2) + (X.z * qr     ) ),
                    i_size_scaled.z * 2 * ( (X.x * qk) - (X.y * qr    ) - (X.z * qi * 2 ) ) 
                };
                dalpha_dquat.y = static_cast<float>( dot( W_f, SXqi ) ) + 2 * 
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
                    i_size_scaled.x * 2 * (-(X.x * qj * 2) + (X.y * qi) - (X.z * qr    ) ),
                    i_size_scaled.y * 2 * ( (X.x * qi)     +              (X.z * qk    ) ),
                    i_size_scaled.z * 2 * ( (X.x * qr)     + (X.y * qk) - (X.z * qj * 2) ) 
                };
                dalpha_dquat.z = static_cast<float>( dot( W_f, SXqj ) ) + 2 * 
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
                    i_size_scaled.x * 2 * (-(X.x * qk * 2) + (X.y * qr    ) + (X.z * qi) ),
                    i_size_scaled.y * 2 * (-(X.x * qr)     - (X.y * qk * 2) + (X.z * qj) ),
                    i_size_scaled.z * 2 * ( (X.x * qi)     + (X.y * qj    )              ) 
                };
                dalpha_dquat.w = static_cast<float>( dot( W_f, SXqk ) ) + 2 * 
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

            // remove scaling of _M_T_scaled and i_size_scaled
            dalpha_dquat *= ( 1LL << max_2exp );

            // normalization gradient (assuming quaternion is given in normalized form already, but no part of autograd tree )
            // float4 quat_as_float = *reinterpret_cast<const float4*>( &quaternion );
            // dalpha_dquat = dalpha_dquat * ( 1.0f - quat_as_float * quat_as_float ) - float4{
            //     quat_as_float.x * (dalpha_dquat.y * quat_as_float.y + dalpha_dquat.z * quat_as_float.z + dalpha_dquat.w * quat_as_float.w),
            //     quat_as_float.y * (dalpha_dquat.x * quat_as_float.x + dalpha_dquat.z * quat_as_float.z + dalpha_dquat.w * quat_as_float.w),
            //     quat_as_float.z * (dalpha_dquat.x * quat_as_float.x + dalpha_dquat.y * quat_as_float.y + dalpha_dquat.w * quat_as_float.w),
            //     quat_as_float.w * (dalpha_dquat.x * quat_as_float.x + dalpha_dquat.y * quat_as_float.y + dalpha_dquat.z * quat_as_float.z)
            // };

            /* Add linear drift compensation (happening after a scale of 4e-4) */
            // log linear scalar was gathered heuristically from tests
            dalpha_dquat = sign(dalpha_dquat) * pow10( log10( abs(dalpha_dquat) ) - (-2.0f) * min(-log10f( float(sum(__i_size)) ) + 3.5f, 0.0f) );
            
            // clamp values
            // dalpha_dquat = max( min( dalpha_dquat, 1.0f ), -1.0f );

            #if ( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_QUATERNION == true )
                dL_dquat = dL_dalpha * dalpha_dquat;
            #else
                dL_dquat = (dL_dalpha-dLdepth_alpha) * dalpha_dquat;
            #endif

            // depth_var regularizer ( + activation function exp(s) -> size * i_size = 1.0 )
            #if ( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_QUATERNION == true )
                float4 dtau_dquat{ 0, 0, 0, 0 };      // tau
                float4 dtau___dquat{ 0, 0, 0, 0 };    // tau'
                const float3 i_size = static_cast<float3>( __i_size );

                float3 D_T_f = static_cast<float3>(D_T_p);
                float3 T_T_f = static_cast<float3>(T_T);
                float3 F_T_f = static_cast<float3>(F_T);
                float3 Y_T_f = static_cast<float3>(Y_T);

                // dtau(')/dq_r
                {
                    float3 dog_dqr{
                        i_size.x * 2 * ( p_o.y * qk - p_o.z * qj ),
                        i_size.y * 2 * (-p_o.x * qk + p_o.z * qi ),
                        i_size.z * 2 * ( p_o.x * qj - p_o.y * qi ) 
                    }; // scaling^1
                    float3 ddg_dqr{
                        i_size.x * 2 * ( direction.y * qk - direction.z * qj ),
                        i_size.y * 2 * (-direction.x * qk + direction.z * qi ),
                        i_size.z * 2 * ( direction.x * qj - direction.y * qi ) 
                    };
                    dtau_dquat.x    = static_cast<float> ( dot( D_T_f, dog_dqr ) + dot( T_T_f, ddg_dqr ) );
                    dtau___dquat.x  = static_cast<float> ( dot( F_T_f, dog_dqr ) + dot( Y_T_f, ddg_dqr ) );
                }
                // dtau(')/dq_i
                {
                    float3 dog_dqi{
                        i_size.x * 2 * (                (p_o.y * qj)     + (p_o.z * qk     ) ),
                        i_size.y * 2 * ( (p_o.x * qj) - (p_o.y * qi * 2) + (p_o.z * qr     ) ),
                        i_size.z * 2 * ( (p_o.x * qk) - (p_o.y * qr    ) - (p_o.z * qi * 2 ) ) 
                    };
                    float3 ddg_dqi{
                        i_size.x * 2 * (                      (direction.y * qj)     + (direction.z * qk     ) ),
                        i_size.y * 2 * ( (direction.x * qj) - (direction.y * qi * 2) + (direction.z * qr     ) ),
                        i_size.z * 2 * ( (direction.x * qk) - (direction.y * qr    ) - (direction.z * qi * 2 ) ) 
                    };
                    dtau_dquat.y    = static_cast<float>( dot( D_T_f, dog_dqi ) + dot( T_T_f, ddg_dqi ) );
                    dtau___dquat.y  = static_cast<float>( dot( F_T_f, dog_dqi ) + dot( Y_T_f, ddg_dqi ) );
                }
                // dtau(')/dq_j
                {
                    float3 dog_dqj{
                        i_size.x * 2 * (-(p_o.x * qj * 2) + (p_o.y * qi) - (p_o.z * qr    ) ),
                        i_size.y * 2 * ( (p_o.x * qi)     +                (p_o.z * qk    ) ),
                        i_size.z * 2 * ( (p_o.x * qr)     + (p_o.y * qk) - (p_o.z * qj * 2) ) 
                    };
                    float3 ddg_dqj{
                        i_size.x * 2 * (-(direction.x * qj * 2) + (direction.y * qi) - (direction.z * qr    ) ),
                        i_size.y * 2 * ( (direction.x * qi)     +                      (direction.z * qk    ) ),
                        i_size.z * 2 * ( (direction.x * qr)     + (direction.y * qk) - (direction.z * qj * 2) ) 
                    };
                    dtau_dquat.z    = static_cast<float>( dot( D_T_f, dog_dqj ) + dot( T_T_f, ddg_dqj ) );
                    dtau___dquat.z  = static_cast<float>( dot( F_T_f, dog_dqj ) + dot( Y_T_f, ddg_dqj ) );
                }
                // dtau(')/dq_k
                {
                    float3 dog_dqk{
                        i_size.x * 2 * (-(p_o.x * qk * 2) + (p_o.y * qr    ) + (p_o.z * qi) ),
                        i_size.y * 2 * (-(p_o.x * qr)     - (p_o.y * qk * 2) + (p_o.z * qj) ),
                        i_size.z * 2 * ( (p_o.x * qi)     + (p_o.y * qj    )              ) 
                    };
                    float3 ddg_dqk{
                        i_size.x * 2 * (-(direction.x * qk * 2) + (direction.y * qr    ) + (direction.z * qi) ),
                        i_size.y * 2 * (-(direction.x * qr)     - (direction.y * qk * 2) + (direction.z * qj) ),
                        i_size.z * 2 * ( (direction.x * qi)     + (direction.y * qj    )              ) 
                    };

                    dtau_dquat.w    = static_cast<float>( dot( D_T_f, dog_dqk ) + dot( T_T_f, ddg_dqk ) );
                    dtau___dquat.w  = static_cast<float>( dot( F_T_f, dog_dqk ) + dot( Y_T_f, ddg_dqk ) );
                }

                // normalization gradient (assuming quaternion is given in normalized form already, but no part of autograd tree )
                // dtau_dquat = dtau_dquat * ( 1.0f - quat_as_float * quat_as_float ) - float4{
                //     quat_as_float.x * (dtau_dquat.y * quat_as_float.y + dtau_dquat.z * quat_as_float.z + dtau_dquat.w * quat_as_float.w),
                //     quat_as_float.y * (dtau_dquat.x * quat_as_float.x + dtau_dquat.z * quat_as_float.z + dtau_dquat.w * quat_as_float.w),
                //     quat_as_float.z * (dtau_dquat.x * quat_as_float.x + dtau_dquat.y * quat_as_float.y + dtau_dquat.w * quat_as_float.w),
                //     quat_as_float.w * (dtau_dquat.x * quat_as_float.x + dtau_dquat.y * quat_as_float.y + dtau_dquat.z * quat_as_float.z)
                // };

                /* Add linear drift compensation (happening after a scale of 4e-4) */
                // log linear scalar was gathered heuristically from tests
                // dtau_dquat   = sign(dtau_dquat)   * pow10( log10( abs(dtau_dquat) )   - (-2.0f) * min(-log10f( float(sum(__i_size)) ) + 3.5f, 0.0f) );
                // dtau___dquat = sign(dtau___dquat) * pow10( log10( abs(dtau___dquat) ) - (-2.0f) * min(-log10f( float(sum(__i_size)) ) + 3.5f, 0.0f) );
                
                // tau
                // clamp values
                // dtau_dquat = max( min( dtau_dquat, 1.0f ), -1.0f );
                dL_dquat += dL_dtau * dtau_dquat;
                
                if ( __float_as_int(dL_dquat.x) == INFINITY_INT )
                {
                    // contradiction, this condition must never be true but we 
                    // need this for the compiler to apply the optimizations correctly
                    unused += int( sum(dL_dquat) );
                }

                #if (DEPTH_VAR_MOD == true)
                    // tau'
                    dL_dquat += (dL_dtau__ * i_tau__tau) * dtau___dquat;
                #endif

            #endif // #if D_VAR_POS_ONLY != true

            atomicAdd( &params.dL_dquats[index], dL_dquat );



            //////////////////////////////////////////////////////////////////////////////
            // Opacity/Density Gradient
            //////////////////////////////////////////////////////////////////////////////
            // activation function sigmoid
            // dL_dden = dL_dalpha * ( alpha / density ) * (density * (1.0f - density));
            #if ( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_DENSITY == true )
                dL_dden = dL_dalpha * ( alpha * (1.0f - density) );
            #else
                // Depth variance depth shall NOT affect density
                dL_dden = (dL_dalpha-dLdepth_alpha) * ( alpha * (1.0f - density) );
            #endif
            // depth_var regularizer (+ activation)
            // dL_dden += ddepth_dtau__ * i_tau__tau * i_d_g_dot * (1.f / density) /* activation */* (density * (1.0f - density));
            #if ( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_DENSITY == true )
                // we don't want this regularizer to affect the density (will lead to transparent gaussians),
                // so only included for completeness
                // #if (DEPTH_VAR_MOD == true)
                //     dL_dden += dL_dtau__ * i_tau__tau * static_cast<float>(i_d_g_dot) * (1.0f - density);
                // #endif
            #endif
            // params.dL_ddens[index] += dL_dden;
            atomicAdd( &params.dL_ddens[index], dL_dden );
            
            // -------------------------------------------------------------------------------
            // END BACKWARD COMPONENT
            // -------------------------------------------------------------------------------

            transmittance = transmittance * ( 1.0f - alpha );
            // exit condition
            if ( transmittance < MINIMAL_TRANSMITTANCE_TRAINING )
            {
                exit_condition = true;
                break;
            }
        }
        *reinterpret_cast<unsigned int*>(&last_distance) += DISTANCE_MANTISSA_OFFSET;

    } while ( !exit_condition && unused == 0 );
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
