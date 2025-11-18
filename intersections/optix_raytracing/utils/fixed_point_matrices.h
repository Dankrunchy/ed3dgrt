/**
 * @file fixed_point_matrices.h
 * @author Daniel Kerezsy (daniel.k2399avg@gmail.com)
 * @brief 
 * @version 0.1
 * @date 2025-03-31
 * 
 * @copyright Copyright (c) 2025
 * 
 */

 #pragma once
 #include "fixed_point_number.h"
 #include "rotations.h"


/**
 * @brief vector `x` (1x3) Matrix `A` (3x3) and are multiplicated to return new vector 
 * 
 * @param vec transposed vector
 * @param mat Matrix3x3
 * @return T3 (3x1): ```x.T @ A```
 */
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ f_float3<I,F,U,S> vector_matrix_mul(const f_float3<I,F,U,S>& vec, const Matrix3x3<f_float<I,F,U,S>, f_float3<I,F,U,S>>& mat)
{
    // FIXME
    f_float<I,F,U,S> result[3] { f_float<I,F,U,S>( 0 ), f_float<I,F,U,S>( 0 ), f_float<I,F,U,S>( 0 ) };
    const f_float<I,F,U,S>* _vec = reinterpret_cast<const f_float<I,F,U,S>*>( &vec ); // for index based addressing
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            result[i] += _vec[j] * mat( j, i ); 
        }
    }
    return *reinterpret_cast<f_float3<I,F,U,S>*>( &result ); // make_float3(result[0], result[1], result[2]);
}


/**
 * @brief vector `vec` (1x3) Matrix `MAT` (3x3) and are multiplicated to return new vector, while also shifting the precision level 
 * to the one of the Matric
 * 
 * @tparam I 
 * @tparam F 
 * @tparam U 
 * @tparam S 
 * @param vec transposed vector
 * @param mat Matrix3x3
 * @return f_float3 (3x1): ```vec.T @ MAT``` 
 */
template <int I1, int F1, int I2, int F2, typename U, typename S>
__forceinline__ __device__ f_float3<I2,F2,U,S> vector_matrix_mul_matrix_precission(const f_float3<I1,F1,U,S>& vec, const Matrix3x3<f_float<I2,F2,U,S>, f_float3<I2,F2,U,S>>& mat)
{
    f_float<I2,F2,U,S> result[3] { f_float<I2,F2,U,S>( 0 ), f_float<I2,F2,U,S>( 0 ), f_float<I2,F2,U,S>( 0 ) };
    const f_float<I1,F1,U,S>* _vec = reinterpret_cast<const f_float<I1,F1,U,S>*>( &vec ); // for index based addressing
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            result[i] += multiply( mat( j, i ), _vec[j] ); 
        }
    }
    return *reinterpret_cast<f_float3<I2,F2,U,S>*>( &result ); // make_float3(result[0], result[1], result[2]);
}


/**
 * @brief vector `vec` (1x3) Matrix `MAT` (3x3) and are multiplicated to return new vector, while also shifting the precision level 
 * to the one of the vector
 * 
 * @tparam I 
 * @tparam F 
 * @tparam U 
 * @tparam S 
 * @param vec transposed vector
 * @param mat Matrix3x3
 * @return f_float3 (3x1): ```vec.T @ MAT``` 
 */
template <int I1, int F1, int I2, int F2, typename U, typename S>
__forceinline__ __device__ f_float3<I1,F1,U,S> vector_matrix_mul_vector_precision(const f_float3<I1,F1,U,S>& vec, const Matrix3x3<f_float<I2,F2,U,S>, f_float3<I2,F2,U,S>>& mat)
{
    f_float<I1,F1,U,S> result[3] { f_float<I1,F1,U,S>( 0 ), f_float<I1,F1,U,S>( 0 ), f_float<I1,F1,U,S>( 0 ) };
    const f_float<I1,F1,U,S>* _vec = reinterpret_cast<const f_float<I1,F1,U,S>*>( &vec ); // for index based addressing
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            result[i] += multiply( _vec[j], mat( j, i ) ); 
        }
    }
    return *reinterpret_cast<f_float3<I1,F1,U,S>*>( &result ); // make_float3(result[0], result[1], result[2]);
}


/**
 * @brief vector `vec` (1x3) Matrix `MAT` (3x3) and are multiplicated to return new vector, while also shifting the precision level 
 * to the one of the matrix
 * 
 * @tparam I 
 * @tparam F 
 * @tparam U 
 * @tparam S 
 * @param vec transposed vector
 * @param mat Matrix3x3
 * @return f_float3 (3x1): ```vec.T @ MAT``` 
 */
template <int I1, int F1, int I2, int F2, typename U, typename S>
__forceinline__ __device__ f_float3<I2,F2,U,S> vector_matrix_mul_matrix_precision(const f_float3<I1,F1,U,S>& vec, const Matrix3x3<f_float<I2,F2,U,S>, f_float3<I2,F2,U,S>>& mat)
{
    f_float<I2,F2,U,S> result[3] { f_float<I2,F2,U,S>( 0 ), f_float<I2,F2,U,S>( 0 ), f_float<I2,F2,U,S>( 0 ) };
    const f_float<I2,F2,U,S>* _vec = reinterpret_cast<const f_float<I2,F2,U,S>*>( &vec ); // for index based addressing
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            result[i] += multiply( mat( j, i ), _vec[j] ); 
        }
    }
    return *reinterpret_cast<f_float3<I2,F2,U,S>*>( &result ); // make_float3(result[0], result[1], result[2]);
}


/**
 * @brief Element wise scalar multiplication while also shifting the precision level
 * 
 * @tparam I1 
 * @tparam F1 
 * @tparam I2 
 * @tparam F2 
 * @tparam U 
 * @tparam S 
 * @param a 
 * @param m 
 * @return Matrix3x3 with precision level of `a`
 */
template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ struct Matrix3x3<f_float<I1,F1,U,S>, f_float3<I1,F1,U,S>> multiply(
    const f_float<I1,F1,U,S> a, 
    const Matrix3x3<f_float<I2,F2,U,S>, f_float3<I2,F2,U,S>>& m
)
{
    Matrix3x3<f_float<I1,F1,U,S>, f_float3<I1,F1,U,S>> new_m;

    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        new_m.data[i] = multiply( a, m.data[i] );
    }
    return new_m;
}


/**
 * @brief Element wise scalar multiplication while also shifting the precision level
 * 
 * @tparam I1 
 * @tparam F1 
 * @tparam I2 
 * @tparam F2 
 * @tparam U 
 * @tparam S 
 * @param a 
 * @param m 
 * @return Matrix3x3 with precision level of a
 */
template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ struct Matrix3x3<f_float<I1,F1,U,S>, f_float3<I1,F1,U,S>> multiply(
    const Matrix3x3<f_float<I1,F1,U,S>, f_float3<I1,F1,U,S>> m,
    const f_float<I2,F2,U,S> a
)
{
    Matrix3x3<f_float<I1,F1,U,S>, f_float3<I1,F1,U,S>> new_m;

    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        new_m.data[i] = multiply( m.data[i], a );
    }
    return new_m;
}


// template <int I1, int F1, int I2, int F2, typename U, typename S> 
// __forceinline__ Matrix3x3 subtract( const Matrix3x<>3& m1 ) const
//     {
//         Matrix3x3 new_m;
        
//         #pragma unroll
//         for (int i = 0; i < 9; ++i) {
//             new_m.data[i] = data[i] - other.data[i];
//         }
//         return new_m;
//     }