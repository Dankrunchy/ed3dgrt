// Simple Spherical Harmonics Calculation Operations contained in a single file
// adaped from gsplat and described by Efficient Spherical Harmonic Evaluation, Peter-Pike
// Sloan, JCGT 2013 See https://jcgt.org/published/0002/02/06/ for reference implementation

#pragma once
#include "vec_math.h"
#include "utils.h"

/**
 * @brief calculates color based on viewing direction dir 
 * 
 * @param degree 
 * @param dir 
 * @param coeffs 
 * @param colors 
 */
__forceinline__ __device__ void sh_coeffs_to_color_fast(
    const unsigned int         degree,  // degree of SH to be evaluated [0, 4]
    const float3&              dir,     // [3]
    const float3* __restrict__ coeffs,  // [K, 3]
    // output
    float3* __restrict__       colors  // [3]
) {
    float3 result = 0.2820947917738781f * coeffs[0];
    if (degree >= 1) {
        #if ( SH_POS_GRADIENT == true )
            float inorm = rsqrtf(dot(dir, dir));
        #else
            // WE ASSUME THAT THE DIRECTION IS ALREADY NORMALIZED!
            float inorm = 1.0f;
        #endif
        float x = dir.x * inorm;
        float y = dir.y * inorm;
        float z = dir.z * inorm;

        result +=
            0.48860251190292f * (-y * coeffs[1] +
                                 z * coeffs[2] - x * coeffs[3]);
        if (degree >= 2) {
            float z2 = z * z;

            float fTmp0B = -1.092548430592079f * z;
            float fC1    = x * x - y * y;
            float fS1    = 2.f * x * y;
            float pSH6   = (0.9461746957575601f * z2 - 0.3153915652525201f);
            float pSH7   = fTmp0B * x;
            float pSH5   = fTmp0B * y;
            float pSH8   = 0.5462742152960395f * fC1;
            float pSH4   = 0.5462742152960395f * fS1;

            result += pSH4 * coeffs[4] + pSH5 * coeffs[5] +
                      pSH6 * coeffs[6] + pSH7 * coeffs[7] +
                      pSH8 * coeffs[8];
            if (degree >= 3) {
                float fTmp0C = -2.285228997322329f * z2 + 0.4570457994644658f;
                float fTmp1B = 1.445305721320277f * z;
                float fC2    = x * fC1 - y * fS1;
                float fS2    = x * fS1 + y * fC1;
                float pSH12  = z * (1.865881662950577f * z2 - 1.119528997770346f);
                float pSH13  = fTmp0C * x;
                float pSH11  = fTmp0C * y;
                float pSH14  = fTmp1B * fC1;
                float pSH10  = fTmp1B * fS1;
                float pSH15  = -0.5900435899266435f * fC2;
                float pSH9   = -0.5900435899266435f * fS2;

                result +=
                    pSH9  * coeffs[9]  + pSH10 * coeffs[10] +
                    pSH11 * coeffs[11] + pSH12 * coeffs[12] +
                    pSH13 * coeffs[13] + pSH14 * coeffs[14] +
                    pSH15 * coeffs[15];

                if (degree >= 4) {
                    float fTmp0D =
                        z * (-4.683325804901025f * z2 + 2.007139630671868f);
                    float fTmp1C = 3.31161143515146f * z2 - 0.47308734787878f;
                    float fTmp2B = -1.770130769779931f * z;
                    float fC3 = x * fC2 - y * fS2;
                    float fS3 = x * fS2 + y * fC2;
                    float pSH20 =
                        (1.984313483298443f * z * pSH12 -
                         1.006230589874905f * pSH6);
                    float pSH21 = fTmp0D * x;
                    float pSH19 = fTmp0D * y;
                    float pSH22 = fTmp1C * fC1;
                    float pSH18 = fTmp1C * fS1;
                    float pSH23 = fTmp2B * fC2;
                    float pSH17 = fTmp2B * fS2;
                    float pSH24 = 0.6258357354491763f * fC3;
                    float pSH16 = 0.6258357354491763f * fS3;

                    result += pSH16 * coeffs[16] +
                              pSH17 * coeffs[17] +
                              pSH18 * coeffs[18] +
                              pSH19 * coeffs[19] +
                              pSH20 * coeffs[20] +
                              pSH21 * coeffs[21] +
                              pSH22 * coeffs[22] +
                              pSH23 * coeffs[23] +
                              pSH24 * coeffs[24];
                }
            }
        }
    }
    *colors = result;
}


static float3 dnormvdv(float3 const& v, float3 const& dv);


/**
 * @brief 
 * 
 * @param degree 
 * @param dir 
 * @param coeffs 
 * @param dL_dcolor 
 * @param clamped the value is 1 if NOT clamped, that way no inversion is required  
 * @param dL_dpos 
 * @param dL_dsh 
 */
__forceinline__ __device__ void dL_sh_coeffs_to_color_fast(
    const unsigned int         degree,    // degree of SH to be evaluated [0, 4]
    const float3&              dir,       // [3]
    const float3* __restrict__ coeffs,    // [K, 3]
    const float3&              dL_dcolor, // [3]
    const bool3&               clamped,   // [3]
    // output (gradients)
    float3* __restrict__       dL_dpos,   // [3], might not be needed here (dependent on SH_POS_GRADIENT)!
    float3* __restrict__       dL_dsh     // [K, 3]
) {
    // Use PyTorch rule for clamping: if clamping was applied,
	// gradient becomes 0.
    float3 dL_dRGB = dL_dcolor * clamped;
    // dL_dsh[0] = 0.2820947917738781f * dL_dRGB;
    atomicAddf( &dL_dsh[0], dL_dRGB * 0.2820947917738781f );

    #if ( SH_POS_GRADIENT == true )
        float3 dRGB_dx{ 0, 0, 0 };
        float3 dRGB_dy{ 0, 0, 0 };
        float3 dRGB_dz{ 0, 0, 0 };
    #endif

    if (degree >= 1) {
        #if ( SH_POS_GRADIENT == true )
            float inorm = rsqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
        #else
            // WE ASSUME THAT THE DIRECTION IS ALREADY NORMALIZED!
            float inorm = 1.0f;
        #endif
        float x = dir.x * inorm;
        float y = dir.y * inorm;
        float z = dir.z * inorm;

        // dL_dsh[1] =  0.48860251190292f * -y * dL_dRGB;
        // dL_dsh[2] =  0.48860251190292f *  z * dL_dRGB;
        // dL_dsh[3] =  0.48860251190292f * -x * dL_dRGB;
        atomicAddf( &dL_dsh[1], 0.48860251190292f * -y * dL_dRGB );
        atomicAddf( &dL_dsh[2], 0.48860251190292f *  z * dL_dRGB );
        atomicAddf( &dL_dsh[3], 0.48860251190292f * -x * dL_dRGB );

        #if ( SH_POS_GRADIENT == true )
            dRGB_dx = 0.48860251190292f * -coeffs[1];
            dRGB_dz = 0.48860251190292f *  coeffs[2];
            dRGB_dy = 0.48860251190292f * -coeffs[3];
        #endif

        if (degree >= 2) {
            float xx = x * x;
            float yy = y * y;
            float zz = z * z;
            

            float fTmp0B = -1.092548430592079f * z;
            float fC1    = xx - yy;
            float fS1    = 2.f * x * y;
            float pSH6   = (0.9461746957575601f * zz - 0.3153915652525201f);
            float pSH7   = fTmp0B * x;
            float pSH5   = fTmp0B * y;
            float pSH8   = 0.5462742152960395f * fC1;
            float pSH4   = 0.5462742152960395f * fS1;

            // dL_dsh[4] =  pSH4 * dL_dRGB;
            // dL_dsh[5] =  pSH5 * dL_dRGB;
            // dL_dsh[6] =  pSH6 * dL_dRGB;
            // dL_dsh[7] =  pSH7 * dL_dRGB;
            // dL_dsh[8] =  pSH8 * dL_dRGB;

            atomicAddf( &dL_dsh[4], pSH4 * dL_dRGB );
            atomicAddf( &dL_dsh[5], pSH5 * dL_dRGB );
            atomicAddf( &dL_dsh[6], pSH6 * dL_dRGB );
            atomicAddf( &dL_dsh[7], pSH7 * dL_dRGB );
            atomicAddf( &dL_dsh[8], pSH8 * dL_dRGB );

            // use macro here so that const multiplications can be more easily optimized by compiler
            #define dzz 2 * z
            float2 dfC1  = make_float2( (2 * x), (-2 * y) ); // for x and y
            float2 dfS1  = 2 * make_float2( y, x ); // for x and y
            
            #if ( SH_POS_GRADIENT == true )
                float2 dpSH4 = 2 * 0.5462742152960395f * make_float2( y, x ); // for x and y
                float2 dpSH5 = make_float2( fTmp0B, -1.092548430592079f * y );     // for y and z
                float  dpSH6 = 0.9461746957575601f * dzz;                     // only for z
                float2 dpSH7 = make_float2( fTmp0B, -1.092548430592079f * x );     // for x and z
                float2 dpSH8 = 0.5462742152960395f * dfC1;                    // for x and y

                dRGB_dx += dpSH4.x * coeffs[4] + dpSH7.x * coeffs[7] + dpSH8.x * coeffs[8];
                dRGB_dy += dpSH4.y * coeffs[4] + dpSH5.x * coeffs[5] + dpSH8.y * coeffs[8];
                dRGB_dz += dpSH5.y * coeffs[5] + dpSH6   * coeffs[6] + dpSH7.y * coeffs[7];
            #endif

            if (degree >= 3) {
                float fTmp0C = -2.285228997322329f * zz + 0.4570457994644658f;
                float fTmp1B = 1.445305721320277f * z;
                float fC2 = x * fC1 - y * fS1;
                float fS2 = x * fS1 + y * fC1;
                float pSH12 = z * (1.865881662950577f * zz - 1.119528997770346f);
                float pSH13 = fTmp0C * x;
                float pSH11 = fTmp0C * y;
                float pSH14 = fTmp1B * fC1;
                float pSH10 = fTmp1B * fS1;
                float pSH15 = -0.5900435899266435f * fC2;
                float pSH9 = -0.5900435899266435f * fS2;

                // dL_dsh[9]  =  pSH9  * dL_dRGB;
                // dL_dsh[10] =  pSH10 * dL_dRGB;
                // dL_dsh[11] =  pSH11 * dL_dRGB;
                // dL_dsh[12] =  pSH12 * dL_dRGB;
                // dL_dsh[13] =  pSH13 * dL_dRGB;
                // dL_dsh[14] =  pSH14 * dL_dRGB;
                // dL_dsh[15] =  pSH15 * dL_dRGB;
                
                atomicAddf( &dL_dsh[9],  pSH9  * dL_dRGB );
                atomicAddf( &dL_dsh[10], pSH10 * dL_dRGB );
                atomicAddf( &dL_dsh[11], pSH11 * dL_dRGB );
                atomicAddf( &dL_dsh[12], pSH12 * dL_dRGB );
                atomicAddf( &dL_dsh[13], pSH13 * dL_dRGB );
                atomicAddf( &dL_dsh[14], pSH14 * dL_dRGB );
                atomicAddf( &dL_dsh[15], pSH15 * dL_dRGB );

                // d/dy (x * fC1) == -fS1, d/dy (y * fS1) == 2*fS1
                float2 dfC2    = make_float2( (3 * xx - yy) - (2 * yy), -3 * fS1 ); // only for x and y
                // d/dx (x * fS1) == 2*fS1, d/dx (y * fC1) == fS1
                float2 dfS2    = make_float2( (3 * fS1), (2 * xx) + (xx - 3*yy) ); // only for x and y
                
                #if ( SH_POS_GRADIENT == true )
                    float2 dpSH9  = -0.5900435899266435f * dfS2; // for x and y
                    float3 dpSH10 = 1.445305721320277f * make_float3( 
                        z * dfS2.x,
                        z * dfS2.y,
                        fS1
                    ); // for x,y,z
                    float2 dpSH11 = make_float2( fTmp0C, y * (-2.285228997322329f * dzz) ); // for y,z
                    float  dpSH12 = 3 * 1.865881662950577f * zz - 1.119528997770346f; // for z
                    float2 dpSH13 = make_float2( fTmp0C, x * (-2.285228997322329f * dzz) ); // for x and z
                    float3 dpSH14 = 1.445305721320277f * make_float3(
                        z * dfC1.x,
                        z * dfC1.y,
                        fC1
                    ); // for x,y,z
                    float2 dpSH15 = -0.5900435899266435f * dfC2; // for x and y

                    dRGB_dx += 
                        dpSH9.x  * coeffs[9]  + dpSH10.x * coeffs[10] +
                        dpSH13.x * coeffs[13] + dpSH14.x * coeffs[14] +
                        dpSH15.x * coeffs[15];

                    dRGB_dy += 
                        dpSH9.y  * coeffs[9]  + dpSH10.y * coeffs[10] +
                        dpSH11.x * coeffs[11] + dpSH14.y * coeffs[14] +
                        dpSH15.y * coeffs[15];

                    dRGB_dz += 
                        dpSH10.z * coeffs[10] + dpSH11.y * coeffs[11] + 
                        dpSH12   * coeffs[12] + dpSH13.y * coeffs[13] +
                        dpSH14.z * coeffs[14];
                #endif

                if (degree >= 4) {
                    float fTmp0D = z * (-4.683325804901025f * zz + 2.007139630671868f);
                    float fTmp1C = 3.31161143515146f * zz - 0.47308734787878f;
                    float fTmp2B = -1.770130769779931f * z;
                    float fC3 = x * fC2 - y * fS2;
                    float fS3 = x * fS2 + y * fC2;
                    float pSH20 = 1.984313483298443f * z * pSH12 - 1.006230589874905f * pSH6;
                    float pSH21 = fTmp0D * x;
                    float pSH19 = fTmp0D * y;
                    float pSH22 = fTmp1C * fC1;
                    float pSH18 = fTmp1C * fS1;
                    float pSH23 = fTmp2B * fC2;
                    float pSH17 = fTmp2B * fS2;
                    float pSH24 = 0.6258357354491763f * fC3;
                    float pSH16 = 0.6258357354491763f * fS3;

                    // dL_dsh[16] =  pSH16 * dL_dRGB;
                    // dL_dsh[17] =  pSH17 * dL_dRGB;
                    // dL_dsh[18] =  pSH18 * dL_dRGB;
                    // dL_dsh[19] =  pSH19 * dL_dRGB;
                    // dL_dsh[20] =  pSH20 * dL_dRGB;
                    // dL_dsh[21] =  pSH21 * dL_dRGB;
                    // dL_dsh[22] =  pSH22 * dL_dRGB;
                    // dL_dsh[23] =  pSH23 * dL_dRGB;
                    // dL_dsh[24] =  pSH24 * dL_dRGB;

                    atomicAddf( &dL_dsh[16], pSH16 * dL_dRGB );
                    atomicAddf( &dL_dsh[17], pSH17 * dL_dRGB );
                    atomicAddf( &dL_dsh[18], pSH18 * dL_dRGB );
                    atomicAddf( &dL_dsh[19], pSH19 * dL_dRGB );
                    atomicAddf( &dL_dsh[20], pSH20 * dL_dRGB );
                    atomicAddf( &dL_dsh[21], pSH21 * dL_dRGB );
                    atomicAddf( &dL_dsh[22], pSH22 * dL_dRGB );
                    atomicAddf( &dL_dsh[23], pSH23 * dL_dRGB );
                    atomicAddf( &dL_dsh[24], pSH24 * dL_dRGB );
                    
                    #if ( SH_POS_GRADIENT == true )
                        // It was at this point that I found the backward pass in gsplat
                        float fTmp0D_z, fTmp1C_z, fTmp2B_z, fC3_x, fC3_y, fS3_x, fS3_y, pSH20_z,
                        pSH21_x, pSH21_z, pSH19_y, pSH19_z, pSH22_x, pSH22_y, pSH22_z, pSH18_x,
                        pSH18_y, pSH18_z, pSH23_x, pSH23_y, pSH23_z, pSH17_x, pSH17_y, pSH17_z,
                        pSH24_x, pSH24_y, pSH16_x, pSH16_y;

                        fTmp0D_z = 3.f * -4.683325804901025f * zz + 2.007139630671868f;
                        fTmp1C_z = 2.f * 3.31161143515146f * z;
                        fTmp2B_z = -1.770130769779931f;
                        fC3_x = fC2 + x * dfC2.x - y * dfS2.x;
                        fC3_y = x * dfC2.y - fS2 - y * dfS2.y;
                        fS3_x = fS2 + y * dfC2.x + x * dfS2.x;
                        fS3_y = x * dfS2.y + fC2 + y * dfC2.y;
                        pSH20_z = 1.984313483298443f * (pSH12 + z * dpSH12) +
                                -1.006230589874905f * dpSH6;
                        pSH21_x = fTmp0D;
                        pSH21_z = fTmp0D_z * x;
                        pSH19_y = fTmp0D;
                        pSH19_z = fTmp0D_z * y;
                        pSH22_x = fTmp1C * dfC1.x;
                        pSH22_y = fTmp1C * dfC1.y;
                        pSH22_z = fTmp1C_z * fC1;
                        pSH18_x = fTmp1C * dfS1.x;
                        pSH18_y = fTmp1C * dfS1.y;
                        pSH18_z = fTmp1C_z * fS1;
                        pSH23_x = fTmp2B * dfC2.x;
                        pSH23_y = fTmp2B * dfC2.y;
                        pSH23_z = fTmp2B_z * fC2;
                        pSH17_x = fTmp2B * dfS2.x;
                        pSH17_y = fTmp2B * dfS2.y;
                        pSH17_z = fTmp2B_z * fS2;
                        pSH24_x = 0.6258357354491763f * fC3_x;
                        pSH24_y = 0.6258357354491763f * fC3_y;
                        pSH16_x = 0.6258357354491763f * fS3_x;
                        pSH16_y = 0.6258357354491763f * fS3_y;

                        dRGB_dx += pSH16_x * coeffs[16] + pSH24_x * coeffs[24] +
                                pSH17_x * coeffs[17] + pSH23_x * coeffs[23] +
                                pSH18_x * coeffs[18] + pSH22_x * coeffs[22] +
                                pSH21_x * coeffs[21];
                        
                        dRGB_dy += pSH16_y * coeffs[16] + pSH24_y * coeffs[24] +
                                pSH17_y * coeffs[17] + pSH23_y * coeffs[23] +
                                pSH18_y * coeffs[18] + pSH22_y * coeffs[22] +
                                pSH19_y * coeffs[19];
                        
                        dRGB_dz += pSH20_z * coeffs[20] + pSH21_z * coeffs[21] +
                                pSH19_z * coeffs[19] + pSH22_z * coeffs[22] +
                                pSH18_z * coeffs[18] + pSH23_z * coeffs[23] +
                                pSH17_z * coeffs[17];
                    #endif
                }
            }
        }
    }
    #undef dz2
    
    #if ( SH_POS_GRADIENT == true )
        // The view direction is an input to the computation. View direction
        // is influenced by the Gaussian's mean, so SHs gradients
        // must propagate back into 3D position.
        float3 dL_ddir = make_float3( dot(dRGB_dx, dL_dRGB), dot(dRGB_dy, dL_dRGB), dot(dRGB_dz, dL_dRGB) );

        // Account for normalization of direction (but here we assume normalized input anyway?)
        // Gradients of loss w.r.t. Gaussian means, but only the portion 
        // that is caused because the mean affects the view-dependent color.
        // Additional mean gradient is accumulated in other methods.
        *dL_dpos += dnormvdv( dir, dL_ddir );
    #endif
}


__forceinline__ __device__ float3 dnormvdv(float3 const& v, float3 const& dv)
{
    float sum2 = dot(v, v); // v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = rsqrtf(sum2 * sum2 * sum2);

	float3 dnormvdv;
	dnormvdv.x = ((+sum2 - v.x * v.x) * dv.x - v.y * v.x * dv.y - v.z * v.x * dv.z) * invsum32;
	dnormvdv.y = (-v.x * v.y * dv.x + (sum2 - v.y * v.y) * dv.y - v.z * v.y * dv.z) * invsum32;
	dnormvdv.z = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdv;
}