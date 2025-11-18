/**
 * @file icosahedron_bbox.cu
 * @author Daniel Kerezsy
 * @brief file that is to be loaded as a RawKernel using cupy.
 *  Calculates the bounding icosahedron mesh that is faster than the 
 *  python based cupy code
 * @version 0.1
 * @date 2025-03-11
 * 
 * @copyright Copyright (c) 2025
 * 
 */

#include "rotations.h"
// copied from <math.h>
# define M_SQRT2f	1.41421356237309504880f

/**
 * @brief fills vertices with the clamped icosahedron meshes. Assumes the activation function of scale to be exp()
 * and of density to be sigmoid!
 * 
 * @param vertices float3 array, shape (allocate_objects, 20, 3) (20 faces, each with 3 vertices)
 * @param icosahedron_base float3 array with the vertices of a standard unit icosahedron, shape (20, 3)
 * @param positions float3 array, shape (allocate_objects)
 * @param scales float3 array, not activated, shape (allocate_objects)
 * @param densities float3 array, not activated, shape (allocate_objects)
 * @param quaternion Quaternion array, normalized, shape (allocate_objects)
 * @param amount_objects integer, how many objects in total
 * @param LOG_I_A_MIN float for optimized size function, based on minimum alpha required
 */
extern "C" __global__ void get_icosahedron_mesh(
    float3*             __restrict__ vertices,
    const float3*       __restrict__ icosahedron_base,
    const float3*       __restrict__ positions,
    const float3*       __restrict__ scales,
    const float*        __restrict__ densities,
    const Quaternion*   __restrict__ quaternion,
    const int amount_objects,
    const float LOG_I_A_MIN
) 
{ 
    const int object_id = blockIdx.x * blockDim.y + threadIdx.y;

    if (object_id < amount_objects)
    {
        // optimized size transform (for all faces) of one object
        float3 size_mul = expf( scales[object_id] );
        size_mul       *= M_SQRT2f * sqrtf( fmaxf( -log( 1.0f + expf( -densities[object_id] ) ) + LOG_I_A_MIN, 0.001f ) );
        // cp.sqrt( 2 * cp.log( cp.asarray( self.densities[:, None, None, :].detach() ) * _i_a_min ) )
        // size_mul       *= sqrtf( 2.0f * fmaxf( logf( densities[object_id] * (1.f / 0.01f)) , 0.001f ) );

        // triangle face is threadIdx.x
        // use data locality and optimize warp access 
        #pragma unroll
        for (int i = 0; i < 3; ++i)
        {
            // copy 
            float3 vertex = icosahedron_base[ threadIdx.x * 3 + i ];
            
            // transform size based on minimum alpha
            vertex *= size_mul;

            // rotate icosahedron around center
            vertex = static_cast<float3>( quaternion_rotate( quaternion[object_id], vertex ) );
            
            // Matrix3x3<float, float3> R_T;
            // quaternion_to_inverse_matrix( quaternion[object_id], R_T );
            
            // vertex = matrix_vector_mul(R_T, vertex);
            
            // translate to icosa to position
            vertex += positions[object_id];

            vertices[ object_id * 60 + threadIdx.x * 3 + i ] = vertex;
        }
    }
}