// Simple Quaternion Operations contained in a single file

#pragma once
#include "vec_math.h"
#include "fixed_point_number.h"
// #include <type_traits> // doesn't compile using OptiX I guess?


//////////////////////////////////////////////////////////////////////////////
//////              3x3 Matrix                                          //////
//////////////////////////////////////////////////////////////////////////////

/**
 * @brief 3x3 Matrix allowing access and operations
 * 
 * @tparam T use either float or f_float<INTEGER_BITS, FRACTION_BITS>
 */
template<typename T1, typename T3>
struct Matrix3x3 
{
    T1 data[9];

    /* allows more natural access of the matrix, `i` being the row and `j` the column */
    __forceinline__ __device__ T1& operator()( int i, int j )
    {
        return data[ i*3 + j ];
    }

    __forceinline__ __device__ T1 const& operator()( int i, int j ) const
    {
        return data[ i*3 + j ];
    }

    __forceinline__ __device__ T1& d( int i, int j )
    {
        return data[ i*3 + j ];
    }

    /* allows rowwise access i.e. Matrix3x3 d; d(0) returns first row (all columns) as T3 reference */
    __forceinline__ __device__ T3& operator()( int i )
    {
        return *reinterpret_cast<T3*>( &data[ i*3 ] );
    }

    template<typename O>
    __forceinline__ __device__ Matrix3x3 operator/( const O other ) const // as long as O is an item with a single element only (float, int, double)
    {
        Matrix3x3 new_m;
        
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            new_m.data[i] = data[i] / other;
        }
        return new_m;
    }

    template<typename O>
    __forceinline__ __device__ void operator/=( const O other ) // as long as O is an item with a single element only (float, int, double)
    {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            data[i] /= other;
        }
    }

    template<typename O>
    __forceinline__ __device__ Matrix3x3 operator*( const O other ) const // as long as O is an item with a single element only (float, int, double)
    {
        Matrix3x3 new_m;
        
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            new_m.data[i] = data[i] * other;
        }
        return new_m;
    }

    template<typename O>
    __forceinline__ __device__ void operator*=( const O other ) // as long as O is an item with a single element only (float, int, double)
    {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            data[i] *= other;
        }
    }
    
    // Elementwise
    __forceinline__ __device__ Matrix3x3 operator*( const Matrix3x3& other ) const
    {
        Matrix3x3 new_m;
        
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            new_m.data[i] = data[i] * other.data[i];
        }
        return new_m;
    }

    __forceinline__ __device__ void operator*=( const Matrix3x3& other )
    {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            data[i] *= other.data[i];
        }
    }

    // This does the same as in torch `float3(1,3) * Matrix(3,3)` would do
    __forceinline__ __device__ Matrix3x3 operator*( const T3& other ) const
    {
        Matrix3x3 new_m;
        
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            new_m(i) = *reinterpret_cast<const T3*>( &data[ i*3 ] ) * other;
        }
        return new_m;
    }

    // This does the same as in torch `float3(1,3) * Matrix(3,3)` would do
    __forceinline__ __device__ void operator*=( const T3& other )
    {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            *reinterpret_cast<T3*>( &data[ i*3 ] ) *= other;
        }
    }

    // Elementwise
    __forceinline__ __device__ Matrix3x3 operator+( const Matrix3x3& other ) const
    {
        Matrix3x3 new_m;
        
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            new_m.data[i] = data[i] + other.data[i];
        }
        return new_m;
    }

    __forceinline__ __device__ void operator+=( Matrix3x3 const& other )
    {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            data[i] += other.data[i];
        }
    }

    __forceinline__ __device__ Matrix3x3 operator-( const Matrix3x3& other ) const
    {
        Matrix3x3 new_m;
        
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            new_m.data[i] = data[i] - other.data[i];
        }
        return new_m;
    }

    __forceinline__ __device__ void operator-=( Matrix3x3 const& other )
    {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            data[i] -= other.data[i];
        }
    }

    /**
     * returns transposed as new matrix
     */
    __forceinline__ __device__ Matrix3x3 T() const
    {
        Matrix3x3 new_m;

        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                new_m.data[i*3 + j] = data[i + j*3]; 
            }
        }
        return new_m;
    }

    /**
     * returns copy as new matrix
     */
    __forceinline__ __device__ Matrix3x3 copy() const
    {
        Matrix3x3 new_m;

        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            new_m.data[i] = data[i];
        }
        return new_m;
    }


    /**
     * @brief very custom function that adds the transposed onto itself (M = M + M.T).
     * 
     * This function is only to be used for the Quaternion gradient calculation and ONLY if the
     * original Matrix is not needed anymore!
     */
    __forceinline__ __device__ void add_transposed()
    {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j) {
                d(i,j) += d(j,i);
                d(j,i)  = d(i,j);
            }
        }
    }

    /**
     * @brief converts Matrix into the same matrix of a different datatype
     * 
     * @tparam T1_NEW float, f_float or double
     * @tparam T3_NEW float3, f_float3 or double3
     * @return Matrix3x3<T1_NEW, T3_NEW> 
     */
    template<typename T1_NEW, typename T3_NEW>
    explicit __forceinline__ __device__ operator Matrix3x3<T1_NEW, T3_NEW>()
    {
        Matrix3x3<T1_NEW, T3_NEW> new_m;
        
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            new_m.data[i] = static_cast<T1_NEW>( data[i] );
        }

        return new_m;
    }
};


/**
 * @brief simple matrix multiplication, no optimizations are done here except for loop unrolling
 * 
 * @tparam T1 float or f_float
 * @tparam T3 struct with 3 T1
 * @param mat1 Matrix3x3
 * @param mat2 Matrix3x3
 * @return Matrix3x3
 */
template<typename T1, typename T3>
__forceinline__ __device__ struct Matrix3x3<T1, T3> matrix_matrix_mul(const struct Matrix3x3<T1, T3>& mat1, const struct Matrix3x3<T1, T3>& mat2)
{
    Matrix3x3<T1, T3> new_mat{ T1(0), T1(0), T1(0), T1(0), T1(0), T1(0), T1(0), T1(0), T1(0) };

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                // use more precise fused multiply and add function (FMA)
                // new_mat(i, j) += mat1(i, k) * mat2(k, j); 
                new_mat(i, j) = fmaf( mat1(i, k), mat2(k, j), new_mat(i, j) ); // FIXME this won't work for fixed point or doubles
            }
        }
    }
    return new_mat;
}

/**
 * @brief Matrix `A` (3x3) and vector `x` (3x1) are multiplicated to return new vector 
 * 
 * @tparam T1 float or f_float
 * @tparam T3 struct with 3 T1
 * @param mat 
 * @param vec 
 * @return float3 (3x1): ```A@x```
 */
template<typename T1, typename T3>
__forceinline__ __device__ T3 matrix_vector_mul(const struct Matrix3x3<T1, T3>& mat, const T3& vec)
{
    T1 result[3] { T1(0), T1(0), T1(0) };
    const T1* _vec = reinterpret_cast<const T1*>(&vec); // for index based addressing
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            // use more precise fused multiply and add function (FMA)
            // result[i] += mat( i, j ) * _vec[j];
            result[i] = fmaf( mat( i, j ), _vec[j], result[i] ); // FIXME this won't work for fixed point or doubles
        }
    }
    return *reinterpret_cast<T3*>(&result); // make_float3(result[0], result[1], result[2]);
}

/**
 * @brief vector `x` (1x3) Matrix `A` (3x3) and are multiplicated to return new vector 
 * 
 * @tparam T1 float or f_float
 * @tparam T3 struct with 3 T1
 * @param vec transposed vector
 * @param mat Matrix3x3
 * @return T3 (3x1): ```x.T @ A```
 */
template<typename T1, typename T3>
__forceinline__ __device__ T3 vector_matrix_mul(const T3& vec, const Matrix3x3<T1, T3>& mat)
{
    T1 result[3] { T1(0), T1(0), T1(0) };
    const T1* _vec = reinterpret_cast<const T1*>(&vec); // for index based addressing
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            // use more precise fused multiply and add function (FMA)
            // result[i] += _vec[j] * mat( j, i ); 
            result[i] = fmaf( _vec[j], mat( j, i ), result[i] ); // FIXME this won't work for fixed point or doubles
        }
    }

    // // use data locality of matrix
    // #pragma unroll
    // for (int i = 0; i < 3; ++i) {
    //     #pragma unroll
    //     for (int j = 0; j < 3; ++j) {
    //         result[j] += _vec[i] * mat( i, j ); 
    //     }
    // }
    return *reinterpret_cast<T3*>(&result); // make_float3(result[0], result[1], result[2]);
}

/**
 * @brief vector `x` (1x3) Matrix `A` (3x3) and are multiplicated to return new vector 
 * 
 * @tparam T1 float or f_float
 * @tparam T3 struct with 3 T1
 * @param vec transposed vector
 * @param mat Matrix3x3
 * @return double3 (3x1): ```x.T @ A```
 */
template<typename T1, typename T3>
__forceinline__ __device__ double3 vector_matrix_mul(const double3& vec, const Matrix3x3<T1, T3>& mat)
{
    double result[3] { 0, 0, 0 };
    const double* _vec = reinterpret_cast<const double*>(&vec); // for index based addressing
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            // use more precise fused multiply and add function (FMA)
            // result[i] += _vec[j] * mat( j, i ); 
            result[i] = fma( _vec[j], static_cast<double>( mat( j, i ) ), result[i] );
        }
    }

    // // use data locality of matrix
    // #pragma unroll
    // for (int i = 0; i < 3; ++i) {
    //     #pragma unroll
    //     for (int j = 0; j < 3; ++j) {
    //         result[j] += _vec[i] * mat( i, j ); 
    //     }
    // }
    return *reinterpret_cast<double3*>(&result); // make_float3(result[0], result[1], result[2]);
}

/**
 * @brief creates a Matrix from 2 vectors i.e. `v_1 @ v_2^T`. For `v_1^T @ v_2` use the `dot` function!
 * 
 * @tparam T1 float or f_float
 * @tparam T3 struct with 3 T1
 * @param vec vector_1 (3x1)
 * @param vec_T transposed vector_2 (1x3)
 * @return Matrix3x3
 */
template<typename T1, typename T3>
__forceinline__ __device__ Matrix3x3<T1, T3> vector_vector_mul(const T3& vec, const T3& vec_T)
{
    return Matrix3x3<T1, T3> {
        vec.x * vec_T.x,    vec.x * vec_T.y,    vec.x * vec_T.z,
        vec.y * vec_T.x,    vec.y * vec_T.y,    vec.y * vec_T.z, 
        vec.z * vec_T.x,    vec.z * vec_T.y,    vec.z * vec_T.z
    };
}

/**
 * @brief creates a Matrix from 2 vectors i.e. `v @ v^T`. For `v^T @ v` use the `dot` function!
 * This function is faster than `vector_vector_mul(v, v.T)` since the resulting matrix is symmetric
 * and thus less operations overall are required to create it.
 * 
 * @tparam T1 float or f_float
 * @tparam T3 struct with 3 T1
 * @param vec vector (1x3)
 * @return Matrix3x3. Note that this Matrix is symmetric, M == M.T!
 */
template<typename T1, typename T3>
__forceinline__ __device__ Matrix3x3<T1, T3> vector_vector_mul(const T3& vec)
{   
    T1 xy = vec.x * vec.y;
    T1 xz = vec.x * vec.z;
    T1 yz = vec.y * vec.z;

    return Matrix3x3<T1, T3> {
        vec.x * vec.x,      xy,                 xz,
        xy,                 vec.y * vec.y,      yz, 
        xz,                 yz,                 vec.z * vec.z
    };
}


/* copied and adapted from https://stackoverflow.com/questions/983999/simple-3x3-matrix-inverse-code-c#18504573 */
template<typename T1, typename T3>
__forceinline__ __device__ Matrix3x3<T1, T3> matrix_inverse(Matrix3x3<T1, T3>& m)
{
    // computes the inverse of a matrix m
    T1 det = + m(0, 0) * (m(1, 1) * m(2, 2) - m(2, 1) * m(1, 2))
             - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
             + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));

    T1 invdet = 1.0f / det;

    Matrix3x3<T1, T3> minv; // inverse of matrix m
    minv(0, 0) = (m(1, 1) * m(2, 2) - m(2, 1) * m(1, 2)) * invdet;
    minv(0, 1) = (m(0, 2) * m(2, 1) - m(0, 1) * m(2, 2)) * invdet;
    minv(0, 2) = (m(0, 1) * m(1, 2) - m(0, 2) * m(1, 1)) * invdet;
    minv(1, 0) = (m(1, 2) * m(2, 0) - m(1, 0) * m(2, 2)) * invdet;
    minv(1, 1) = (m(0, 0) * m(2, 2) - m(0, 2) * m(2, 0)) * invdet;
    minv(1, 2) = (m(1, 0) * m(0, 2) - m(0, 0) * m(1, 2)) * invdet;
    minv(2, 0) = (m(1, 0) * m(2, 1) - m(2, 0) * m(1, 1)) * invdet;
    minv(2, 1) = (m(2, 0) * m(0, 1) - m(0, 0) * m(2, 1)) * invdet;
    minv(2, 2) = (m(0, 0) * m(1, 1) - m(1, 0) * m(0, 1)) * invdet;
    return minv;
}


//////////////////////////////////////////////////////////////////////////////
//////              Quaternion                                          //////
//////////////////////////////////////////////////////////////////////////////


typedef struct Quaternion
{
    float w, x, y, z;

    /**
     * @brief multiplies this Quaternion with another
     * 
     *   t = r*s  
     *   (t0, t1, t2, t3) = (r0, r1, r2, r3) ✕ (s0, s1, s2, s3)  
     *
     *   Is defined as:  
     *   
     *   t0 = (r0s0 - r1s1 - r2s2 - r3s3)  
     *   
     *   t1 = (r0s1 + r1s0 - r2s3 + r3s2)  
     *   
     *   t2 = (r0s2 + r1s3 + r2s0 - r3s1)  
     *   
     *   t3 = (r0s3 - r1s2 + r2s1 + r3s0)  
     *   
     *   https://danceswithcode.net/engineeringnotes/quaternions/quaternions.html
     * 
     * @param other Quaternion to be multiplied with
     * @return new Quaternion that is the product of this and the other Quaternion
     */
    __forceinline__ Quaternion operator*( const Quaternion& other ) const
    {
        return Quaternion
        {
            w * other.w - x * other.x - y * other.y - z * other.z,
            w * other.x + x * other.w - y * other.z + z * other.y,
            w * other.y + x * other.z + y * other.w - z * other.x,
            w * other.z - x * other.y + y * other.x + z * other.w
        };
    }

    /**
     * @brief same as above but using a 3D Point instead of Quaternion
     * 
     * @tparam T3 either float3 or f_float3
     * @param other a 3D Point interpreted as an Quaternion with w = 0.0f
     * @return  new Quaternion that is the product of this and the other point 
     */
    template<typename T3>
    __forceinline__ Quaternion operator*( const T3& other ) const
    {
        // optimizer should get rid of the zeroes
        return Quaternion
        {
                0.0f    - x * other.x - y * other.y - z * other.z,
            w * other.x +     0.0f    - y * other.z + z * other.y,
            w * other.y + x * other.z +     0.0f    - z * other.x,
            w * other.z - x * other.y + y * other.x +     0.0f   
        };
    }

    /**
     * @brief converts `Quaternion` into `float3`, ignores the real component w (assuming it's 0).  
     * 
     * This supports only explicit conversions and is particularly useful and should probably only 
     * be used for `quaternion_rotate` and `quaternion_rotate_inverse`
     *
     * ```C++
     * Quaternion q;
     * float3 point = static_cast<float3>( q );
     * ```
     * 
     * @return float3 
     */
    __forceinline__ explicit operator float3() const
    {
        return float3{ x, y, z };
    }

    __forceinline__ explicit operator double3() const
    {
        return double3{ x, y, z };
    }

    /**
     * @brief converts `Quaternion` into `f_float3`, ignores the real component w (assuming it's 0).  
     * 
     * This supports only explicit conversions and is particularly useful and should probably only 
     * be used for `quaternion_rotate` and `quaternion_rotate_inverse`
     *
     * ```C++
     * Quaternion q;
     * float3 point = static_cast<float3>( q );
     * ```
     * 
     * @return f_float3 
     */
    template<int INTEGER_BITS, int FRACTIONAL_BITS, typename UNSIGNED, typename SIGNED>
    __forceinline__ explicit operator f_float3<INTEGER_BITS, FRACTIONAL_BITS, UNSIGNED, SIGNED>() const
    {
        return f_float3<INTEGER_BITS, FRACTIONAL_BITS, UNSIGNED, SIGNED>( x, y, z );
    }
} Quaternion;


/* fills the 3x3 Matrix `m` based on rotation quaternion 
 * 
 * @tparam T1 float or f_float
 * @tparam T3 struct with 3 T1
 */
template<typename T1, typename T3>
__forceinline__ __device__ void quaternion_to_rotation_matrix(const Quaternion& q, Matrix3x3<T1, T3>& m)
{
    m(0,0) = 1 - 2 * (q.y*q.y + q.z*q.z);    m(0,1) = 2 * (q.x*q.y - q.w*q.z);        m(0,2) = 2 * (q.x*q.z + q.w*q.y);
    m(1,0) = 2 * (q.x*q.y + q.w*q.z);        m(1,1) = 1 - 2 * (q.x*q.x + q.z*q.z);    m(1,2) = 2 * (q.y*q.z - q.w*q.x);
    m(2,0) = 2 * (q.x*q.z - q.w*q.y);        m(2,1) = 2 * (q.y*q.z + q.w*q.x);        m(2,2) = 1 - 2 * (q.x*q.x + q.y*q.y);
}

/* fills the 3x3 Matrix `m` based on rotation quaternion as transposed.
 * Is the same as inverse rotation! (assuming q is normalized)
 * 
 * @tparam T1 float or f_float
 * @tparam T3 struct with 3 T1
*/
template<typename T1, typename T3>
__forceinline__ __device__ void quaternion_to_rotation_matrix_T(const Quaternion& q, Matrix3x3<T1, T3>& m)
{
    m(0,0) = 1 - 2 * (q.y*q.y + q.z*q.z);    m(1,0) = 2 * (q.x*q.y - q.w*q.z);        m(2,0) = 2 * (q.x*q.z + q.w*q.y);
    m(0,1) = 2 * (q.x*q.y + q.w*q.z);        m(1,1) = 1 - 2 * (q.x*q.x + q.z*q.z);    m(2,1) = 2 * (q.y*q.z - q.w*q.x);
    m(0,2) = 2 * (q.x*q.z - q.w*q.y);        m(1,2) = 2 * (q.y*q.z + q.w*q.x);        m(2,2) = 1 - 2 * (q.x*q.x + q.y*q.y);
}

__forceinline__ __device__ Quaternion quaternion_inverse(const Quaternion& q)
{
    return Quaternion { q.w, -q.x, -q.y, -q.z };
}

/**
 * @brief rotates a (Quaternion) point `p` using Quaternion q.
 * 
 * @tparam T either f_float3, float3 or Quaternion
 * @param q Quaternion used for the rotation
 * @param p Point to be rotated. Can either be a `Quaternion` or a `float3`
 * @return new Quaternion/Point `p` that's rotated using `q`
 */
template <typename T> /* , typename std::enable_if<
    std::is_same<T, Quaternion>::value || std::is_same<T, float3>::value, int>::type = 0> */
__forceinline__ __device__ Quaternion quaternion_rotate(const Quaternion& q, const T& p)
{
    return ( quaternion_inverse(q) * p ) * q;
}

/**
 * @brief rotates a (Quaternion) point `p` using the inverse of Quaternion q.
 * 
 * @param q Quaternion used for the rotation
 * @param p Point to be rotated. Can either be a `Quaternion` or a `float3`
 * @return new Quaternion/Point `p` that's rotated using inverse of `q`
 */
template <typename T> /* , typename std::enable_if<
    std::is_same<T, Quaternion>::value || std::is_same<T, float3>::value, int>::type = 0> */
__forceinline__ __device__ Quaternion quaternion_rotate_inverse(const Quaternion& q, const T& p)
{
    return ( q * p ) * quaternion_inverse(q);
}

/*
Fills the 3x3 matrix m with the inverse.  
Does the same as 
```
matrix_inverse( quaternion_to_rotation_matrix(quaternion, matrix1), matrix2 )
```
would do, but requires less memory since only one matrix is required instead of 2! 
*/
template<typename T1, typename T3>
__forceinline__ __device__ void quaternion_to_inverse_matrix(const Quaternion& q, Matrix3x3<T1, T3>& m)
{
    // quaternion_to_rotation_matrix( quaternion_inverse(q), m );
    // since R^-1 == R.T, assuming q is normalized
    quaternion_to_rotation_matrix_T(q, m);
}


//////////////////////////////////////////////////////////////////////////////
//////              Additional Utilities                                //////
//////////////////////////////////////////////////////////////////////////////

// Add additional atomicAdd Operations for float3 and Quaternions so that it's more compact
__forceinline__ __device__ void atomicAdd(float3 *address, float3& val)
{
    atomicAdd( &(address->x), val.x );
    atomicAdd( &(address->y), val.y );
    atomicAdd( &(address->z), val.z );
}

// for Spherical Harmonics, at least until rewriting
__forceinline__ __device__ void atomicAddf(float3 *address, float3 val)
{
    atomicAdd( &(address->x), val.x );
    atomicAdd( &(address->y), val.y );
    atomicAdd( &(address->z), val.z );
}

__forceinline__ __device__ void atomicAdd(Quaternion *address, Quaternion& val)
{
    atomicAdd( &(address->w), val.w );
    atomicAdd( &(address->x), val.x );
    atomicAdd( &(address->y), val.y );
    atomicAdd( &(address->z), val.z );
}


__forceinline__ __device__ void atomicAdd(Quaternion *address, float4& val)
{
    atomicAdd( &(address->w), val.x );
    atomicAdd( &(address->x), val.y );
    atomicAdd( &(address->y), val.z );
    atomicAdd( &(address->z), val.w );
}