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

#ifndef D_VAR_POS
    #define D_VAR_POS false
#endif

#ifndef D_VAR_SCALE
    #define D_VAR_SCALE false
#endif

#ifndef D_VAR_QUATERNION
    #define D_VAR_QUATERNION false
#endif

#ifndef D_VAR_DENSITY
    #define D_VAR_DENSITY false
#endif

#ifndef DEPTH_VAR_MOD
    #define DEPTH_VAR_MOD false
#endif

#ifndef D_VAR_GRADIENT
    #define D_VAR_GRADIENT ( (D_VAR_POS == true) || (D_VAR_SCALE == true) || (D_VAR_QUATERNION == true) || (D_VAR_DENSITY == true) )
#endif

#include <optix.h>

#include "constants.h"
#include "utils/vec_math.h"
#include "utils/utils.h"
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


extern "C" __global__ void __raygen__rg()
{
    const uint3 idx        = optixGetLaunchIndex();
    const uint3 dim        = optixGetLaunchDimensions();
    // idx_flat references a pixel in the frame
    // const unsigned int idx_flat = idx.y * params.image_height + idx.x;
    const unsigned int idx_flat = idx.x;

    // const RayGenData* rt_data = reinterpret_cast<RayGenData*>( optixGetSbtDataPointer() );

    const float3 origin    = params.origins[ idx_flat ];    // camera position / ray origin
    const float3 direction = params.directions[ idx_flat ]; // ray direction
    float optix_distance   = 0.0f;  // distance to mesh intersection point

    const float tmax       = (params.max_distance != nullptr) ? params.max_distance[ idx_flat ] : 1e16f;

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
    const float ray_T   = params.final_T[ idx_flat ];         // total accumulated transmittance
    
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
            optix_distance, // tmin
            tmax,           // tmax
            indices,
            distances
            );

        // -------------------------------------------------------------------------------
        // FORWARD ACCUMULATION
        // -------------------------------------------------------------------------------        
        #pragma unroll
        for ( int i = 0; i < BUFFER_SIZE; ++i )
        {
            int index = (int)indices[i]; // the id of the gaussian in the tensor
            if ( index < 0 ) // == -1
            {
                exit_condition = true;
                break;
            }
            optix_distance = __int_as_float( distances[i] );
            
            // As using position and camera as is even in a normalized scene leads to numerical instabilities pretty early on, we're 
            // instead going to translate the ray origin to the mesh intersection point (i.e. ray origin to zero and gaussian position accordingly). 
            // This should reduce the numerical instabilties as the ULP should shift to somewhere between 2^-23 and smaller.
            const float3 org_gaus_pos       = params.positions[ index ];
            
            #if (STABLE_GRADIENT == true)
            const float3 optix_intersection = fmaf3( direction, optix_distance, origin ); // origin + optix_distance * direction;
            
            // The vector between the optix intersection and the gaussian position will be the new (position - origin) vector after normalization
            const float3 p_o                = org_gaus_pos - optix_intersection;
            const float3 ray_origin         = float3{ 0, 0, 0 };    // in contrast to camera origin, but ray origin will be used for calculations to remain in stable regions
            const float3 pos                = p_o;  // gaussian position shifted based on camera ray 
            #else
            const float3 pos                = org_gaus_pos; // gaussian position
            const float3 p_o                = (pos - origin);
            const float3 ray_origin         = origin;
            #endif
            const float3 true_p_o           = (org_gaus_pos - origin); // independent of shifting
            // retrieve required parameters
            // TODO is it faster to give the values in activated form? requires more memory though
            // const float3 pos    = params.positions[ index ];
            const float3 i_size = expf( -params.scales[ index ] );
            // const float3 i_size = params.scales[ index ];

            const __float3 __i_size = __float3( i_size );

            const double3 i_size_d = double3{
                exp( double(-params.scales[ index ].x) ),
                exp( double(-params.scales[ index ].y) ),
                exp( double(-params.scales[ index ].z) )
            };

            const float density         = sigmoidf( params.densities[ index ] );
            const Quaternion quaternion = params.quaternions[ index ];

            Matrix3f R_T; // required for backpropagation anyway, so overhead of converting will be compensated by amount of times R_T is required
            quaternion_to_rotation_matrix_T(quaternion, R_T);

            // use more efficient quaternion rotation and apply inverse scale afterwards
            // direction is normalized, can be stored
            // See Equation (A.15)
            // float3 d_g                  = static_cast<float3>( quaternion_rotate_inverse( quaternion, direction ) ) * i_size;  // S^-1 @ R^-1 @ direction
            float3 d_g                  = matrix_vector_mul( R_T, direction ) * i_size;  // S^-1 @ R^-1 @ direction
            double3 d_g_d               = static_cast<double3>( quaternion_rotate_inverse( quaternion, direction ) ) * i_size_d;
            // double3 d_g_d               = toDouble3(direction) * i_size_d;
            // double3 d_g_d               = toDouble3(d_g);
           
            // int max_2exp = max( __i_size.max().integer_msb(), 1 );
            int max_2exp = max( float2Exponent( max(i_size) ), 0 ) + 1;
            // printf("max_2exp %d\n", max_2exp);

            // __float_high_precision _scaling = __float_high_precision( 1LL << (H_PRECISION_F-max_2exp) ); // 2^-(60-40) == 2^-20
            float _scaling   = power2ToFloat( -max_2exp );
            float _i_scaling = power2ToFloat( max_2exp );

            float3 d_g_scaled = _scaling * d_g; // scaling^1
            double3 d_g_scaled_d = double(_scaling) * d_g_d; // scaling^1

            float d_g_dot_scaled = dot( d_g_scaled, d_g_scaled ); // scaling^2
            // __float_high_precision i_d_g_dot      = __float_high_precision( 1LL << (H_PRECISION_F-2*max_2exp) ) / d_g_dot_scaled; // 1 / (d_g.T @ d_g), usually required in divison
            // float i_d_g_dot      = ( _scaling / d_g_dot_scaled ) * _scaling; // 1 / (d_g.T @ d_g), usually required in divison
            float i_d_g_dot      = 1.0f / dot(d_g, d_g); // 1 / (d_g.T @ d_g), usually required in divison
            // double i_d_g_dot_d   = ( double(_scaling) / dot(d_g_scaled_d, d_g_scaled_d) ) * double(_scaling);
            double i_d_g_dot_d   = 1.0 / dot(d_g_d, d_g_d);

            // _scaling^-2
            // __float_high_precision i_d_g_dot_scaled = __float_high_precision(1.0f) / d_g_dot_scaled;
            float i_d_g_dot_scaled = 1.0f / d_g_dot_scaled;

            // in most cases o_g is required in combination with i_d_g_dot, apply now so that it can be stored!
            // See Equation (A.15)
            // float3 o_g_tmp          = static_cast<float3>( quaternion_rotate_inverse( quaternion, p_o ) );
            const float3 o_g_tmp          = matrix_vector_mul( R_T, p_o ) ;
            const float3 o_g_dd_precise   = o_g_tmp * ( i_size * i_d_g_dot ); // S^-1 @ R^-1 @ (p-o) / (dg^T @ dg)
            // apply scale onto o_g so that it's actually correct
            const float3 o_g              = i_size * o_g_tmp;
            const double3 o_g_d           = i_size_d * toDouble3(o_g_tmp);
            
            const float3 o_g_scaled       = o_g_tmp * ( i_size * _scaling ); // _scaling^1
            
            const double3 o_g_dd_precise_d = toDouble3(o_g_tmp) * ( i_size_d * i_d_g_dot_d );
            // DEBUG assume no rotation
            // See Equation (A.13)
            // double3 o_g_dd_precise_d = (toDouble3(pos) - toDouble3(ray_origin)) * ( i_size_d * i_d_g_dot_d );
            // const float tau         = dot( o_g_dd_precise, d_g ); // maximum response distance (this is mostly unaffected by numerical instability)
            // const double tau        = dot( (toDouble3(pos) - toDouble3(ray_origin)) * i_size_d, d_g_d * i_d_g_dot_d); // maximum response distance (this is mostly unaffected by numerical instability)
            const double tau        = dot( o_g_dd_precise_d, d_g_d ); // maximum response distance (double)
            // either use faster but inprecise bbox mesh distance (optix_distance) or calculate (must be same as in forward function!)
            #if (D_VAR_GRADIENT == true)
            #if (PRECISE_TAU == true)
                // See Equation (8.8)
                // use theoretical exact distance for tau'
                // using density for tau' leads to unwanted transparency to make boundary smaller
                float inner_root  = tau*tau - ( dot(o_g_scaled, o_g_scaled) * i_d_g_dot_scaled + 2.0f * ( LOG_MINIMAL_OPACITY - logf(density) ) * i_d_g_dot );
                // float inner_root = tau*tau - ( dot(o_g_scaled, o_g_scaled) * i_d_g_dot_scaled + ( 2.0f * LOG_TAU_PRIME_BOUNDARY ) * i_d_g_dot );
                #if (STABLE_GRADIENT == true)
                float tau__ = optix_distance + tau + (inner_root > 0 ? sqrtf(inner_root) : 0.0f); // adjusted for shift, but sqrt of inner root should return almost zero
                #else
                float tau__ = tau + (inner_root > 0 ? sqrtf(inner_root) : 0.0f); // adjusted for shift, but sqrt of inner root should return almost zero
                #endif
                // const float tau__ = tau + sqrtf( tau*tau - ( static_cast<float>( dot(o_g, o_g) ) + 2.0f * ( LOG_MINIMAL_OPACITY - logf(density) ) ) * static_cast<float>( i_d_g_dot ) );
            #else
                // use bbox intersection as distance for tau', faster but less precise]
                // FIXME with shift adjustment this would be simply zero
                float tau__ = optix_distance; // DEPRECATED!
                // float i_size_mul = SQRT1_2f * rsqrtf( -log( 1.0f + expf( -density ) ) + LOG_MINIMAL_OPACITY );
                // float tau__ = tau + (optix_distance - tau) * i_size_mul; // approximately 1 sigma
            #endif
            #endif
            // subtract minimum allowed size from tau__ to prevent numerical instabilities and
            // be able to actually achieve a variance of zero (theoretically)
            // tau__ = max( tau, tau__ - 5e-5f ); 

            // intersection = origin + tau * direction;
            // intersection = fmaf3(direction, tau, origin);
            // const double3 intersection_d = toDouble3(origin) + double(tau) * toDouble3(direction); // worse result than using fmad3!
            const double3 intersection_d = fmad3( toDouble3(direction), double(tau), toDouble3(ray_origin) ); // higher precision helps with quaternion gradient
            intersection = toFloat3( intersection_d );

            // Sigma(^-1) is symmetric, we can reuse S^-1 @ R^-1 @ x!
            const float3 X          = intersection - pos; // intersection - position of gaussian
            // const float3 W          = static_cast<float3>( quaternion_rotate_inverse( quaternion, X ) ) * i_size; // S^-1 @ R^-1 @ x
            // const float3 W          = matrix_vector_mul( R_T, X ) * i_size; // S^-1 @ R^-1 @ x
            
            const double3 W_d       = fmad3( d_g_d, tau, -o_g_d );
            const float3 W_fast     = toFloat3( W_d ); // -o_g + tau * d_g, same as above but reformulated, better precision
            // const float3 W_fast     = fmaf3( d_g, tau, -o_g ); // -o_g + tau * d_g, same as above but reformulated, faster to calculate
            
            // const float3 W_scaled   = static_cast<float3>( quaternion_rotate_inverse( quaternion, X ) ) * (i_size * _scaling); // S^-1 @ R^-1 @ x, scaling^1
            // const float3 W_scaled   = matrix_vector_mul( R_T, X ) * (i_size * _scaling); // S^-1 @ R^-1 @ x, scaling^1

            // printf("W: %f, %f, %f\n", float(W.x), float(W.y), float(W.z));
            
            // returns alpha value
            // See Equation (A.10)
            const float alpha = fminf( density * expf( -0.5f * dot( W_fast, W_fast ) ), 0.99f); // for numerical stability
            // const float alpha = density * expf( -0.5f * _i_scaling * _i_scaling * dot( W_scaled, W_scaled ) );
            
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
            float3 rgb; // dependent on view direction
            sh_coeffs_to_color_fast( 
                params.active_sh_degree, 
                #if ( SH_POS_GRADIENT == true )
                    // p_o /* gaussian position based */, 
                    true_p_o /* gaussian position based, accounted for normalization shift */,
                #else
                    direction /* view direction based */,
                #endif
                &params.shs[ index * params.max_sh_coeffs ], 
                &rgb
            );
            rgb.x += 0.5f;  rgb.y += 0.5f;  rgb.z += 0.5f;
            // clamped = (rgb >= 0.0f) && (rgb <= 1.0f);  // we want a 1 if NOT clamped to remove one operation
            clamped = (rgb >= 0.0f);  // we want a 1 if NOT clamped to remove one operation

            // clamp RGB colors to positive values
            rgb.x = max( 0.0f, rgb.x );
            rgb.y = max( 0.0f, rgb.y );
            rgb.z = max( 0.0f, rgb.z );

            // calculate image values
            float weight = transmittance * alpha;

            // -------------------------------------------------------------------------------
            // BACKWARD COMPONENT
            // -------------------------------------------------------------------------------

            // prepare reusable parameters
            // __Matrix3f_precision _M_T; // S^-1 @ R.T == (R @ S^-1).T, See M'T in Equation (A.16).
            Matrix3f _M_T; // S^-1 @ R.T == (R @ S^-1).T, See M'T in Equation (A.16).
            // TODO check if this causes issues
            // quaternion_to_rotation_matrix_T( quaternion, _M_T );
            _M_T = R_T.copy();

            // apply inverse scales onto rotation matrix: S^-1 @ R.T 
            _M_T(0) *= i_size.x;
            _M_T(1) *= i_size.y;
            _M_T(2) *= i_size.z;

            // See Equation (A.24)
            const float3 W_T_M_T = static_cast<float3>( vector_matrix_mul( W_fast, _M_T ) ); // pos gradient and required for depth var

            #if D_VAR_GRADIENT
            const float true_tau    = optix_distance + tau;
            // due to position shift, tau__ - true_tau = tau__ - ( optix_distance + tau ) == -tau
            #if (PRECISE_TAU == true)
                const float  tp_t       = tau__ - ( optix_distance + tau );
            #else
                const float  tp_t       = -tau; // deprecated
            #endif
            const float3 dg_M_T     = vector_matrix_mul( d_g, _M_T );

            // Substitutions that are reused often, see Equation (A.46)
            const float3 D_T        = d_g * i_d_g_dot; // d_g^T * (d_g^T * d_g)^-1
            const float3 D_T_scaled = i_d_g_dot_scaled * d_g_scaled; // d_g^T * (d_g^T * d_g)^-1, _scaling^-1
                        
            // Acount for position shift (i.e make O_T obsolete as much as possible)
            // See Equation (A.56)
            // const float3 O_T        = o_g_dd_precise; // o_g^T * (d_g^T * d_g)^-1
            // const float3 O_T_scaled = o_g_scaled * i_d_g_dot_scaled; // o_g^T * (d_g^T * d_g)^-1, _scaling^-1
            const float3 o_g_true_scaled = matrix_vector_mul(_M_T, true_p_o * _scaling );
            const float3 O_T_scaled = o_g_true_scaled * i_d_g_dot_scaled;
            
            // See Equation (A.47)
            // const float3 T_T        = O_T - (2 * tau) * D_T; //O^T - 2\tau * D^T
            // const float3 T_T        = fmaf3( D_T, (-2 * true_tau), O_T ); //O^T - 2\tau * D^T
            const float3 T_T        = fmaf3( W_fast, -i_d_g_dot, -true_tau * D_T ); // independent of position shift except for true_tau

            // const float3 T_T_scaled = O_T_scaled - (2 * tau) * D_T_scaled; // _scaling^-1
            // const float3 T_T_scaled = fmaf3( D_T_scaled, (-2 * true_tau), O_T_scaled ); // _scaling^-1
            const float3 T_T_scaled = fmaf3( W_fast, -i_d_g_dot * _i_scaling, -true_tau * D_T_scaled ); // _scaling^-1

            // See Equation (A.57)
            // const float3 F_T        = (tau__ * D_T - O_T);
            // const float3 F_T        = fmaf3(D_T, tau__, -O_T);
            const float3 F_T        = fmaf3( W_fast, i_d_g_dot, tp_t * D_T ); // independent of position shift except for tp_t = tau' - tau

            // const float3 F_T_scaled = tau__ * D_T_scaled - O_T_scaled; // _scaling^-1
            // const float3 F_T_scaled = fmaf3(D_T_scaled, tau__, -O_T_scaled); // _scaling^-1
            const float3 F_T_scaled = fmaf3( W_fast, i_d_g_dot * _i_scaling, tp_t * D_T_scaled  ); // _scaling^-1, independent of position shift except for true_tau

            // See Equation (A.61)
            // const float3 Y_T        = tau__ * O_T - (tau__*tau__) * D_T;
            // const float3 Y_T        = fmaf3( O_T, tau__, (-tau__*tau__) * D_T );
            // const float3 Y_T        = -tau__ * fmaf3( W_fast, i_d_g_dot, tp_t * D_T ); // alternative implementation
            const float3 Y_T        = -tau__ * F_T; // alternative implementation

            // const float3 Y_T_scaled = tau__ * O_T_scaled - (tau__*tau__) * D_T_scaled; // _scaling^-1
            // const float3 Y_T_scaled = fmaf3( O_T_scaled, tau__, (-tau__*tau__) * D_T_scaled ); // _scaling^-1
            const float3 Y_T_scaled = -tau__ * F_T_scaled; // _scaling^-1, alternative implementation

            // 1 / (tau' - tau)
            // const float i_tau__tau = (tau__ - true_tau) == 0.0f ? 0.0f : 1.f / ( tau__ - true_tau );
            const float i_tau__tau = (tp_t == 0.0f) ? 0.0f : 1.f / tp_t;
            #endif

            //////////////////////////////////////////////////////////////////////////////
            // Spherical Harmonics Gradient
            //////////////////////////////////////////////////////////////////////////////
            float3 dL_dcolor_i = dL_dpixel * alpha * transmittance;

            dL_sh_coeffs_to_color_fast( 
                params.active_sh_degree, 
                #if ( SH_POS_GRADIENT == true )
                    // p_o /* gaussian position based */, 
                    true_p_o /* gaussian position based, accounted for normalization shift */,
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
            // using accumulated color value for faster calculation, See Equation (A.3)
            float dL_dalpha;
            // 1 / (1 - alpha)
            // alpha is clamped to 0.99 so no zero division
            const float i_trans_comp = 1.0f / (1.0f - alpha);
            // float i_trans_comp = (1.0f - alpha);
            // i_trans_comp = is_zero(i_trans_comp) ? 0.f : ( 1.f / i_trans_comp );
            {
                // Radiance loss component
                // update remaining color component
                // ray_color = ( ray_color - rgb * weight ); // == Pixel_{i+1}^n
                ray_color = fmaf3( rgb, -weight, ray_color ); // == Pixel_{i+1}^n

                if (params.bg_color) // might be nullptr
                {
                    // dL_dalpha = dot(
                    //     dL_dpixel,
                    //     // See Equation (A.13)
                    //     rgb * transmittance -                        // current SH contribution
                    //     ( ray_color -                               // contribution of other SHs along ray
                    //     ray_T * *params.bg_color ) * i_trans_comp   // background color consideration
                    // );
                    dL_dalpha = dot(
                        dL_dpixel,
                        // See Equation (A.3)
                        fmaf3( rgb, transmittance,                       // current SH contribution
                            fmaf3(*params.bg_color, -ray_T, ray_color ) // background color consideration
                            * -i_trans_comp
                        )
                    );
                } else {
                    // dL_dalpha = dot(
                    //     dL_dpixel,
                    //     // See Equation (A.3)
                    //     rgb * transmittance -        // current SH contribution
                    //     ray_color * i_trans_comp    // contribution of other SHs along ray
                    // );
                    dL_dalpha = dot(
                        dL_dpixel,
                        // See Equation (A.3)
                        fmaf3( rgb, transmittance,       // current SH contribution
                            ray_color * -i_trans_comp ) // contribution of other SHs along ray
                    );
                }
            }
            {
                // transmittance loss component 
                // mask entropy
                // float dT_dalpha = (alpha == 1.0f) ? 0.0f : ray_T * (alpha - 1.f);
                float dT_dalpha = ray_T * -i_trans_comp;

                // dL_dalpha      += dL_dT * dT_dalpha;
                dL_dalpha       = fmaf( dT_dalpha, dL_dT, dL_dalpha );
            }

            #if D_VAR_GRADIENT
            float dLdepth_alpha;
            {
                // account for normalization shift using true_tau

                // depth, depth2 loss component (actual depth variance and not adapted one) //
                // update remaining depth(2) components
                // See Equation (A.35)
                ray_depth  = ( ray_depth - weight * true_tau );           // == depth_{i+1}^n
                #if (DEPTH_VAR_MOD == true)
                    // See Equation (A.52)
                    ray_depth2 = ( ray_depth2 - weight * tau__ * tau__ ); // == depth2_{i+1}^n modified depth variance
                #else
                    // See Equation (A.36)
                    ray_depth2 = ( ray_depth2 - weight * true_tau * true_tau ); // == depth2_{i+1}^n standard depth variance
                #endif
                
                // See Equation (A.42)
                float ddepth_dalpha  = transmittance * true_tau - ray_depth * i_trans_comp;
                
                #if (DEPTH_VAR_MOD == true)
                    // See Equation (A.41), using modified tau'
                    float ddepth2_dalpha = transmittance * tau__ * tau__ - ray_depth2 * i_trans_comp; // modified depth var
                #else
                    // See Equation (A.41)
                    float ddepth2_dalpha = transmittance * true_tau * true_tau - ray_depth2 * i_trans_comp; // standard depth var
                #endif
                
                // See Equation (A.40)
                // dLdepth_alpha = dL_ddepth * ddepth_dalpha + dL_ddepth2 * ddepth2_dalpha;
                dLdepth_alpha = fmaf( dL_ddepth, ddepth_dalpha, dL_ddepth2 * ddepth2_dalpha );
                dL_dalpha    += dLdepth_alpha;
            }
            #endif
            {
                // Intersections loss component
                // amount of intersections

                ray_T_sum        -= transmittance; // update remaining T_sum

                // dI_dT IS MATHEMATICALLY NOT CORRECT, BUT DIRAC IMPULSE WON'T BE USEFUL, SO ASSUME
                // THAT THE GRADIENT OF IVERSON BRACKET IS THE IVERSON BRACKET (i.e. always 1 here since otherwise loop exit)
                float dI_dT       = 1.0f; // 1.0f - transmittance * (1.0f - alpha); 
                float dT_dalpha   = -ray_T_sum * i_trans_comp;
                // dL_dalpha        += dL_dI * dI_dT * dT_dalpha;
                dL_dalpha         = fmaf( dL_dI * dI_dT, dT_dalpha, dL_dalpha );
            }
            
            #if D_VAR_GRADIENT
                // depth gradient, see Equation (A.43 + A.44)
                float dL_dtau   = dL_ddepth * transmittance * alpha;
                #if ( DEPTH_VAR_MOD == false )
                    // for standard depth variance only dependent on tau
                    // see Equation (A.43 + A.45)
                    dL_dtau        += dL_ddepth2 * transmittance * alpha * 2 * true_tau;
                #else
                    // See Equation (A.53 + A.54)
                    float dL_dtau__ = dL_ddepth2 * transmittance * alpha * 2 * tau__;
                #endif
            #endif
            //////////////////////////////////////////////////////////////////////////////
            // Position Gradient
            //////////////////////////////////////////////////////////////////////////////
            float3 dalpha_dpos{ 0, 0, 0 };

            // float d_g_dir_dot = dot(d_g, direction); // most likely abs(d_g_dir_dot) >>>> 1 or 0 (but can be very small as well)
            // float i_d_g_dir_dot = ( is_zero(d_g_dir_dot) ? 0.0f : ( 1.0f / d_g_dir_dot ) );
            // float3 dalpha_dpos = alpha * vector_matrix_mul( 
            //     W, ( _M_T - vector_vector_mul<__float>( d_g, vector_matrix_mul( d_g, _M_T ) ) * i_d_g_dir_dot )
            // );
            
            // // Numerically stable variant! (slower, W * dg should always be zero, but it isn't and cancels out some instabilties!)
            // float W_dg_scaled = dot(W_fast, d_g_scaled); // scaling^1
            // Matrix3f _M_T_scaled = _M_T * _scaling; // _M_T, scaling^1
            // dalpha_dpos = ( static_cast<float3>(
            //     ( 
            //         vector_matrix_mul( W_fast, _M_T_scaled ) 
            //         -
            //         (
            //             W_dg_scaled
            //             *
            //             vector_matrix_mul( i_d_g_dot_scaled * d_g_scaled, _M_T_scaled )
            //         )
            //     ) // inverse _scaling
            // ) ) * alpha * _i_scaling;
            
            // See Equation (mixture of A.21 and A.24)
            dalpha_dpos = (
                W_T_M_T - dot(W_fast, d_g) * vector_matrix_mul( i_d_g_dot * d_g, _M_T )
            ) * alpha;
            
            // See Equation (A.24)
            // dalpha_dpos = (
            //     W_T_M_T // more unstable than found method (using doubles doesn't improve)
            // ) * alpha;

            // See Equation (A.5)
            dL_dpos = dL_dalpha * static_cast<float3>( dalpha_dpos );

            // depth_var regularizer 
            #if (D_VAR_POS == true)
                // tau, see Equation (A.20 revisited)
                // Matrix3f _M_T_scaled = _M_T * _scaling; // _M_T, scaling^1
                // dL_dpos += dL_dtau * static_cast<float3>( vector_matrix_mul(D_T_scaled, _M_T_scaled) );
                dL_dpos += dL_dtau * dg_M_T * i_d_g_dot; // efficient alternative
                #if (DEPTH_VAR_MOD == true)
                    // tau', see Equation (A.60)
                    // dL_dpos += (dL_dtau__ * i_tau__tau) * static_cast<float3>( vector_matrix_mul(F_T_scaled, _M_T_scaled) );
                    // alternative more efficient implementation
                    dL_dpos += dL_dtau__ * fmaf3( W_T_M_T, i_tau__tau * i_d_g_dot, dg_M_T * i_d_g_dot);
                #endif
            #endif

            atomicAdd( &params.dL_dpos[index], dL_dpos );

            //////////////////////////////////////////////////////////////////////////////
            // Scale/Size Gradient
            //////////////////////////////////////////////////////////////////////////////

            // DEPRECATED
            // // See Equation (A.23) 
            // float W_dg_block = dot(float3(W), float3(D_T_p)); // dot(W, D_T), scalar for second derivative component
            // // this is numerically very unstable (See Equation (A.26))
            // float3 dgTRogKsk = float3 {
            //     dot( float3(d_g), float3(_M_T(0)) * float(o_g.x) ),
            //     dot( float3(d_g), float3(_M_T(1)) * float(o_g.y) ),
            //     dot( float3(d_g), float3(_M_T(2)) * float(o_g.z) )
            // };
            // // See Equation (A.29)
            // float3 dalpha_dsize = static_cast<float3>( alpha * /* activation function exp(s) -> size * i_size = 1.0 */ 
            // (
            //     float3(W)*float3(W) + W_dg_block * (
            //         dgTRogKsk +
            //         float3(o_g) * float3(d_g) -
            //         2*tau * float3(d_g) * float3(d_g)
            //     )
            // ) ); 
               
            // // inefficient but stable, second component should always be zero (See Equation (A.29))
            // float3 dalpha_dsize = alpha * static_cast<float3>(
            //     add(
            //         ( 
            //             ( d_g_scaled * (W_dg_scaled * O_T_scaled) ) // scaling^1
            //             -
            //             ( (D_T_scaled * d_g_scaled) * (tau * W_dg_scaled) ) // scaling^1
            //         ) * _i_scaling, // undo scaling
            //         W*W
            //     ) 
            // );

            // See Equation (A.29), s^-1 not applied due to activation function of scale (exp)
            // float3 dalpha_dsize = alpha * static_cast<float3>(W * W);
            float3 dalpha_dsize = alpha * static_cast<float3>(W_fast * W_fast); // more stable than W!

            // See Equation (A.6)
            #if (( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_SCALE == true )) || ( D_VAR_GRADIENT == false )
                dL_dsize = dL_dalpha * dalpha_dsize;
            #else
                dL_dsize = (dL_dalpha-dLdepth_alpha) * dalpha_dsize;
            #endif

            // depth_var regularizer ( + activation function exp(s) -> size * i_size = 1.0 )
            #if ( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_SCALE == true )
                // tau, see Equation (A.48)
                // float3 dtau_dsize = -static_cast<float3>( ( ( o_g * D_T ) + ( T_T * d_g ) ) );
                // float3 dtau_dsize = -static_cast<float3>( ( ( o_g_scaled * D_T_scaled ) + ( T_T_scaled * d_g_scaled ) ) );
                float3 dtau_dsize = 2.0f * D_T * W_fast; // alternative implementation, faster and simpler
                // clamp values
                // dtau_dsize = max( min( dtau_dsize, 0.1f ), -0.1f );
                dL_dsize += dL_dtau * dtau_dsize;
                #if (DEPTH_VAR_MOD == true)
                    // tau', see Equation (A.62)
                    // dL_dsize += (dL_dtau__ * -i_tau__tau) * static_cast<float3>( ((F_T * o_g_scaled) + (Y_T * d_g_scaled)) * _i_scaling );
                    dL_dsize += (dL_dtau__ * -i_tau__tau) * static_cast<float3>( ((F_T_scaled * o_g_true_scaled) + (Y_T_scaled * d_g_scaled)) );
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

            // float W_dg = dot(d_g, W); // W^T @ d_g
            // See Equation (A.32/A.33), left side
            // Matrix3f quat_block = matrix_matrix_mul(
            //     // (
            //     //     vector_vector_mul( direction, p_o ) - 
            //     //     dd_T * tau
            //     // ),
            //     ( // does the same as above but doesn't require dd_T and less overall memory and operations
            //         vector_vector_mul<float>( direction, ( p_o - tau * direction ) )
            //     ),
            //     _M_T_scaled  // transposed already added onto M'
            // ) * static_cast<float>( W_dg );

            // W_dg_scaled is always zero, unnecessary! // See Equation (A.34)
            // Matrix3f quat_block = matrix_matrix_mul(
            //     // (
            //     //     vector_vector_mul( direction, p_o ) - 
            //     //     dd_T * tau
            //     // ),
            //     ( // does the same as above but doesn't require dd_T and less overall memory and operations
            //         vector_vector_mul<float>( direction, ( p_o - tau * direction ) )
            //     ),
            //     _M_T_scaled  // transposed already added onto M'
            // ) * static_cast<float>( W_dg_scaled );

            // _M_T_scaled is now scaling^0

            // remove scaling of _M_T_scaled
            // quat_block *= _i_scaling;
            
            float4 dalpha_dquat { 0, 0, 0, 0 };
            
            const float qr = quaternion.w;
            const float qi = quaternion.x;
            const float qj = quaternion.y;
            const float qk = quaternion.z;
                        
            // printf("%.8f, \t%.8f, \t%.8f \n", X.x, X.y, X.z);
            
            // For alternative implementation
            const float3 SWX1 = (i_size.x * W_fast.x) * X;
            const float3 SWX2 = (i_size.y * W_fast.y) * X;
            const float3 SWX3 = (i_size.z * W_fast.z) * X;

            // dalpha/dqr, see Equation (A.31 + A.32 + A.34)
            {
                // float3 SXqr{
                //     i_size.x * (2 * ( X.y * qk - X.z * qj )),
                //     i_size.y * (2 * (-X.x * qk + X.z * qi )),
                //     i_size.z * (2 * ( X.x * qj - X.y * qi )) 
                // };
                // dalpha_dquat.x = dot( W_fast, SXqr );
                // // + 2 * 
                // // (
                // //     - quat_block(1,0) * qk
                // //     + quat_block(2,0) * qj
                // //     + quat_block(0,1) * qk
                // //     - quat_block(2,1) * qi
                // //     - quat_block(0,2) * qj
                // //     + quat_block(1,2) * qi
                // // );

                // alternatively, same result \(theoretically\), just different execution order (and is a bit more stable)
                dalpha_dquat.x = 2.f * (
                    + dot( SWX1, float3{   0,  qk, -qj } )
                    + dot( SWX2, float3{ -qk,   0,  qi } )
                    + dot( SWX3, float3{  qj, -qi,   0 } )
                );
            }
            // dalpha/dqi, see Equation (A.31 + A.32 + A.34)
            {
                // float3 SXqi{
                //     i_size.x * (2 * (              (X.y * qj)     + (X.z * qk     ) )),
                //     i_size.y * (2 * ( (X.x * qj) - (X.y * qi * 2) + (X.z * qr     ) )),
                //     i_size.z * (2 * ( (X.x * qk) - (X.y * qr    ) - (X.z * qi * 2 ) )) 
                // };
                // dalpha_dquat.y = dot( W_fast, SXqi );
                // // + 2 * 
                // // (
                // //     + quat_block(1,0) * qj
                // //     + quat_block(2,0) * qk
                // //     + quat_block(0,1) * qj
                // //     - quat_block(1,1) * qi * 2
                // //     - quat_block(2,1) * qr
                // //     + quat_block(0,2) * qk
                // //     + quat_block(1,2) * qr
                // //     - quat_block(2,2) * qi * 2
                // // );
                
                // alternatively, same result \(theoretically\), just different execution order (and is a bit more stable)
                dalpha_dquat.y = 2.f * (
                    + dot( SWX1, float3{   0,      qj,     -qj } )
                    + dot( SWX2, float3{  qj, -2 * qi,      qr } )
                    + dot( SWX3, float3{  qk,     -qr, -2 * qi } )
                );
            }
            // dalpha/dqj, see Equation (A.31 + A.32 + A.34)
            {
                // float3 SXqj{
                //     i_size.x * (2 * (-(X.x * qj * 2) + (X.y * qi) - (X.z * qr    ) )),
                //     i_size.y * (2 * ( (X.x * qi)     +              (X.z * qk    ) )),
                //     i_size.z * (2 * ( (X.x * qr)     + (X.y * qk) - (X.z * qj * 2) )) 
                // };
                // dalpha_dquat.z = dot( W_fast, SXqj );
                // // + 2 * 
                // // (
                // //     - quat_block(0,0) * qj * 2
                // //     + quat_block(1,0) * qi
                // //     + quat_block(2,0) * qr
                // //     + quat_block(0,1) * qi
                // //     + quat_block(2,1) * qk
                // //     - quat_block(0,2) * qr
                // //     + quat_block(1,2) * qk
                // //     - quat_block(2,2) * qj * 2
                // // );

                // alternatively, same result \(theoretically\), just different execution order (and is a bit more stable)
                dalpha_dquat.z = 2.f * (
                    + dot( SWX1, float3{ -2 * qj,  qi,     -qr } )
                    + dot( SWX2, float3{      qi,   0,      qk } )
                    + dot( SWX3, float3{      qr,  qk, -2 * qj } )
                );
            }
            // dalpha/dqk, see Equation (A.31 + A.32 + A.34)
            {
                // float3 SXqk{
                //     i_size.x * (2 * (-(X.x * qk * 2) + (X.y * qr    ) + (X.z * qi) )),
                //     i_size.y * (2 * (-(X.x * qr)     - (X.y * qk * 2) + (X.z * qj) )),
                //     i_size.z * (2 * ( (X.x * qi)     + (X.y * qj    )              )) 
                // };

                // dalpha_dquat.w = dot( W_fast, SXqk );
                // //  + 2 * 
                // // (
                // //     - quat_block(0,0) * qk * 2
                // //     - quat_block(1,0) * qr
                // //     + quat_block(2,0) * qi
                // //     + quat_block(0,1) * qr
                // //     - quat_block(1,1) * qk * 2
                // //     + quat_block(2,1) * qj
                // //     + quat_block(0,2) * qi
                // //     + quat_block(1,2) * qj
                // // );

                // alternatively, same result \(theoretically\), just different execution order (and is a bit more stable)
                dalpha_dquat.w = 2.f * (
                    + dot( SWX1, float3{ -2 * qk,      qr,  qi } )
                    + dot( SWX2, float3{     -qr, -2 * qk,  qj } )
                    + dot( SWX3, float3{      qi,      qj,   0 } )
                );
            }
            dalpha_dquat *= -alpha;

            // remove scaling of _M_T_scaled and i_size
            // dalpha_dquat *= _i_scaling;

            // normalization gradient (assuming quaternion is given in normalized form already, but no part of autograd tree )
            // float4 quat_as_float = *reinterpret_cast<const float4*>( &quaternion );
            // dalpha_dquat = dalpha_dquat * ( 1.0f - quat_as_float * quat_as_float ) - float4{
            //     quat_as_float.x * (dalpha_dquat.y * quat_as_float.y + dalpha_dquat.z * quat_as_float.z + dalpha_dquat.w * quat_as_float.w),
            //     quat_as_float.y * (dalpha_dquat.x * quat_as_float.x + dalpha_dquat.z * quat_as_float.z + dalpha_dquat.w * quat_as_float.w),
            //     quat_as_float.z * (dalpha_dquat.x * quat_as_float.x + dalpha_dquat.y * quat_as_float.y + dalpha_dquat.w * quat_as_float.w),
            //     quat_as_float.w * (dalpha_dquat.x * quat_as_float.x + dalpha_dquat.y * quat_as_float.y + dalpha_dquat.z * quat_as_float.z)
            // };

            // See Equation (A.7)
            #if (( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_QUATERNION == true )) || ( D_VAR_GRADIENT == false )
                dL_dquat = dL_dalpha * dalpha_dquat;
            #else
                dL_dquat = (dL_dalpha-dLdepth_alpha) * dalpha_dquat;
            #endif

            // depth_var regularizer ( + activation function exp(s) -> size * i_size = 1.0 )
            #if ( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_QUATERNION == true )
                float4 dtau_dquat{ 0, 0, 0, 0 };      // tau
                float4 dtau___dquat{ 0, 0, 0, 0 };    // tau'

                // dtau(')/dq_r
                {
                    // See Equation (A.49)
                    float3 dog_dqr{
                        i_size.x * (2 * ( true_p_o.y * qk - true_p_o.z * qj )),
                        i_size.y * (2 * (-true_p_o.x * qk + true_p_o.z * qi )),
                        i_size.z * (2 * ( true_p_o.x * qj - true_p_o.y * qi )) 
                    }; // scaling^1
                    // See Equation (A.50)
                    float3 ddg_dqr{
                        i_size.x * (2 * ( direction.y * qk - direction.z * qj )),
                        i_size.y * (2 * (-direction.x * qk + direction.z * qi )),
                        i_size.z * (2 * ( direction.x * qj - direction.y * qi )) 
                    };
                    // See Equation (A.51)
                    dtau_dquat.x    = static_cast<float> ( dot( D_T, dog_dqr ) + dot( T_T, ddg_dqr ) );
                    // See Equation (A.63)
                    dtau___dquat.x  = static_cast<float> ( dot( F_T, dog_dqr ) + dot( Y_T, ddg_dqr ) );
                }
                // dtau(')/dq_i
                {
                    // See Equation (A.49)
                    float3 dog_dqi{
                        i_size.x * (2 * (                     (true_p_o.y * qj    ) + (true_p_o.z * qk     ) )),
                        i_size.y * (2 * ( (true_p_o.x * qj) - (true_p_o.y * qi * 2) + (true_p_o.z * qr     ) )),
                        i_size.z * (2 * ( (true_p_o.x * qk) - (true_p_o.y * qr    ) - (true_p_o.z * qi * 2 ) )) 
                    };
                    // See Equation (A.50)
                    float3 ddg_dqi{
                        i_size.x * (2 * (                      (direction.y * qj    ) + (direction.z * qk     ) )),
                        i_size.y * (2 * ( (direction.x * qj) - (direction.y * qi * 2) + (direction.z * qr     ) )),
                        i_size.z * (2 * ( (direction.x * qk) - (direction.y * qr    ) - (direction.z * qi * 2 ) )) 
                    };
                    // See Equation (A.51)
                    dtau_dquat.y    = static_cast<float>( dot( D_T, dog_dqi ) + dot( T_T, ddg_dqi ) );
                    // See Equation (A.63)
                    dtau___dquat.y  = static_cast<float>( dot( F_T, dog_dqi ) + dot( Y_T, ddg_dqi ) );
                }
                // dtau(')/dq_j
                {
                    // See Equation (A.49)
                    float3 dog_dqj{
                        i_size.x * (2 * (-(true_p_o.x * qj * 2) + (true_p_o.y * qi) - (true_p_o.z * qr    ) )),
                        i_size.y * (2 * ( (true_p_o.x * qi)     +                     (true_p_o.z * qk    ) )),
                        i_size.z * (2 * ( (true_p_o.x * qr)     + (true_p_o.y * qk) - (true_p_o.z * qj * 2) )) 
                    };
                    // See Equation (A.50)
                    float3 ddg_dqj{
                        i_size.x * (2 * (-(direction.x * qj * 2) + (direction.y * qi) - (direction.z * qr    ) )),
                        i_size.y * (2 * ( (direction.x * qi)     +                      (direction.z * qk    ) )),
                        i_size.z * (2 * ( (direction.x * qr)     + (direction.y * qk) - (direction.z * qj * 2) )) 
                    };
                    // See Equation (A.51)
                    dtau_dquat.z    = static_cast<float>( dot( D_T, dog_dqj ) + dot( T_T, ddg_dqj ) );
                    // See Equation (A.63)
                    dtau___dquat.z  = static_cast<float>( dot( F_T, dog_dqj ) + dot( Y_T, ddg_dqj ) );
                }
                // dtau(')/dq_k
                {
                    // See Equation (A.49)
                    float3 dog_dqk{
                        i_size.x * (2 * (-(true_p_o.x * qk * 2) + (true_p_o.y * qr    ) + (true_p_o.z * qi) )),
                        i_size.y * (2 * (-(true_p_o.x * qr)     - (true_p_o.y * qk * 2) + (true_p_o.z * qj) )),
                        i_size.z * (2 * ( (true_p_o.x * qi)     + (true_p_o.y * qj    )                     )) 
                    };
                    // See Equation (A.50)
                    float3 ddg_dqk{
                        i_size.x * (2 * (-(direction.x * qk * 2) + (direction.y * qr    ) + (direction.z * qi) )),
                        i_size.y * (2 * (-(direction.x * qr)     - (direction.y * qk * 2) + (direction.z * qj) )),
                        i_size.z * (2 * ( (direction.x * qi)     + (direction.y * qj    )                      ))
                    };
                    // See Equation (A.51)
                    dtau_dquat.w    = static_cast<float>( dot( D_T, dog_dqk ) + dot( T_T, ddg_dqk ) );
                    // See Equation (A.63)
                    dtau___dquat.w  = static_cast<float>( dot( F_T, dog_dqk ) + dot( Y_T, ddg_dqk ) );
                }

                // normalization gradient (assuming quaternion is given in normalized form already, but no part of autograd tree )
                // dtau_dquat = dtau_dquat * ( 1.0f - quat_as_float * quat_as_float ) - float4{
                //     quat_as_float.x * (dtau_dquat.y * quat_as_float.y + dtau_dquat.z * quat_as_float.z + dtau_dquat.w * quat_as_float.w),
                //     quat_as_float.y * (dtau_dquat.x * quat_as_float.x + dtau_dquat.z * quat_as_float.z + dtau_dquat.w * quat_as_float.w),
                //     quat_as_float.z * (dtau_dquat.x * quat_as_float.x + dtau_dquat.y * quat_as_float.y + dtau_dquat.w * quat_as_float.w),
                //     quat_as_float.w * (dtau_dquat.x * quat_as_float.x + dtau_dquat.y * quat_as_float.y + dtau_dquat.z * quat_as_float.z)
                // };

                // tau
                // clamp values
                // dtau_dquat = max( min( dtau_dquat, 1.0f ), -1.0f );
                dL_dquat += dL_dtau * dtau_dquat;

                #if (DEPTH_VAR_MOD == true)
                    // tau'
                    dL_dquat += (dL_dtau__ * i_tau__tau) * dtau___dquat;
                #endif

            #endif // #if D_VAR_POS_ONLY != true

            atomicAdd( &params.dL_dquats[index], dL_dquat );


            //////////////////////////////////////////////////////////////////////////////
            // Opacity/Density Gradient
            //////////////////////////////////////////////////////////////////////////////
            // See Chapter (A.1.5)
            // included sigmoid activation function 
            // dL_dden = dL_dalpha * ( alpha / density ) * (density * (1.0f - density));
            // 
            // See Equation (A.4)
            #if ( ( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_DENSITY == true ) ) || ( D_VAR_GRADIENT == false )
                dL_dden = dL_dalpha * ( alpha * (1.0f - density) );
            #else
                // Depth variance depth shall NOT affect density
                dL_dden = (dL_dalpha - dLdepth_alpha) * ( alpha * (1.0f - density) );
            #endif
            // depth_var regularizer (+ activation)
            // dL_dden += ddepth_dtau__ * i_tau__tau * i_d_g_dot * (1.f / density) /* activation */* (density * (1.0f - density));
            #if ( ( not defined D_VAR_POS_ONLY ) || ( D_VAR_POS_ONLY != true ) ) && ( D_VAR_DENSITY == true )
                // we don't want this regularizer to affect the density (will lead to transparent gaussians),
                // so only included for completeness
                #if (DEPTH_VAR_MOD == true) && false
                    dL_dden += dL_dtau__ * i_tau__tau * static_cast<float>(i_d_g_dot) * (1.0f - density);
                #endif
            #endif
            // params.dL_ddens[index] += dL_dden;
            atomicAdd( &params.dL_ddens[index], dL_dden );
            
            // -------------------------------------------------------------------------------
            // END BACKWARD COMPONENT
            // -------------------------------------------------------------------------------

            transmittance = new_T;
        }
        // stop after first trace
        // exit_condition = true;
        *reinterpret_cast<unsigned int*>(&optix_distance) += DISTANCE_MANTISSA_OFFSET;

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
