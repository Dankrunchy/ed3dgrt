#pragma once
#include "vec_math.h"
#include "fixed_point_number.h"

/**
 * @brief Fused Multiply and Add (FMA) for float3 with a scalar (m1 * m2 + a)
 * 
 * @param m1 first multiplicand (float3)
 * @param m2 second multiplicand (float)
 * @param a add (float3)
 * @return float3 
 */
__forceinline__ __device__ float3 fmaf3(const float3& m1, const float m2, const float3& a)
{
    return float3{
        fmaf(m1.x, m2, a.x),
        fmaf(m1.y, m2, a.y),
        fmaf(m1.z, m2, a.z)
    };
}


/**
 * @brief Fused Multiply and Add (FMA) for double3 with a scalar (m1 * m2 + a)
 * 
 * @param m1 first multiplicand (double3)
 * @param m2 second multiplicand (float)
 * @param a add (double3)
 * @return double3 
 */
__forceinline__ __device__ double3 fmad3(const double3& m1, const double m2, const double3& a)
{
    return double3{
        fma(m1.x, m2, a.x),
        fma(m1.y, m2, a.y),
        fma(m1.z, m2, a.z)
    };
}


/**
 * @brief returns a precise float for a power of 2 using the exponent of the IEEE-754 format without 
 * complex and thus only using fast calculations. Will return unwanted results for exponent = -128 and 
 * will return 0.0f if exponent = -127
 * 
 * @param exponent must be a signed char depiciting the exponent to the base of 2. Can be negative.
 * using a signed char automatically limits the range from -128 to 127 which is whay IEEE-754 can depict
 * @return float 2^(exponent)
 */
__forceinline__ __device__ float power2ToFloat(char exponent)
{
    int _float = ( static_cast<int>( exponent ) + 127 ) << 23;
    return __int_as_float( _float );
}


/**
 * @brief returns integer log to basis of 2 of value, i.e. 9.0 -> 3, 15.9 -> 3, 16.0 -> 4
 * 
 * @param value 
 * @return int int( ln(value) )
 */
__forceinline__ __device__ int float2Exponent(float value)
{
    int exponent_plus_sign = static_cast<int>( __float_as_uint(value) >> 23 );

    return ( (exponent_plus_sign & 0xFF) - 127);
}   

/**
 * @brief Calculates Sigmoid for a specific value
 * 
 * @param val float, float2, float3, float4, f_float3
 * @return sigmoid avtivated value of `val`
 */
template <typename T>
__forceinline__ __device__ T sigmoidf( T val )
{
    return 1.0f / ( 1.0f + expf( -val ) );
}

template <int I, int F, typename U, typename S>
__forceinline__ __device__ f_float<I,F,U,S> sum(f_float3<I,F,U,S> const& v)
{
    return v.x + v.y + v.z;
}

__forceinline__ __device__ float sum(float3 const& v)
{
    return v.x + v.y + v.z;
}

__forceinline__ __device__ float sum(float4 const& v)
{
    return v.x + v.y + v.z + v.w;
}

__forceinline__ __device__ bool is_zero(float x)
{
    return x == 0.0f;
}

/**
 * @brief returns signs for all values of a float3, returns 1 for positive and negative zero
 * return -1 for all values smaller than 0
 * 
 * @param v float3 where sign is needed
 * @return __forceinline__ 
 */
__forceinline__ __device__ float3 sign(const float3& v)
{
    return float3 {
        v.x < 0 ? -1.0f : 1.0f,
        v.y < 0 ? -1.0f : 1.0f,
        v.z < 0 ? -1.0f : 1.0f
    };
}


/**
 * @brief returns signs for all values of a float4, returns 1 for positive and negative zero
 * return -1 for all values smaller than 0
 * 
 * @param v float4 where sign is needed
 * @return __forceinline__ 
 */
__forceinline__ __device__ float4 sign(const float4& v)
{
    return float4 {
        v.x < 0 ? -1.0f : 1.0f,
        v.y < 0 ? -1.0f : 1.0f,
        v.z < 0 ? -1.0f : 1.0f,
        v.w < 0 ? -1.0f : 1.0f
    };
}


template <typename T>
__forceinline__ __device__ float3 min(const float3& v, T t)
{
    return float3 {
        v.x < t ? v.x : float(t),
        v.y < t ? v.y : float(t),
        v.z < t ? v.z : float(t)
    };
}


template <typename T>
__forceinline__ __device__ float3 max(const float3& v, T t)
{
    return float3 {
        v.x > t ? v.x : float(t),
        v.y > t ? v.y : float(t),
        v.z > t ? v.z : float(t)
    };
}


/**
 * @brief returns biggest float in float3 structure
 * 
 * @param v 
 * @return float 
 */
__forceinline__ __device__ float max(const float3& v)
{
    bool y_bigger = v.y > v.z;
    return v.x > v.y ? (y_bigger ? v.x : v.z) : (y_bigger ? v.y : v.z);
}

template <typename T>
__forceinline__ __device__ float4 min(const float4& v, T t)
{
    return float4 {
        v.x < t ? v.x : float(t),
        v.y < t ? v.y : float(t),
        v.z < t ? v.z : float(t),
        v.w < t ? v.w : float(t),
    };
}


template <typename T>
__forceinline__ __device__ float4 max(const float4& v, T t)
{
    return float4 {
        v.x > t ? v.x : float(t),
        v.y > t ? v.y : float(t),
        v.z > t ? v.z : float(t),
        v.w > t ? v.w : float(t),
    };
}

/**
 * @brief returns log10 for each element of float3. 
 * Values <= 0 are replaced with -inf (so that 10^(x <= 0) == 0)
 * 
 * @param v float3
 * @return log10 for v
 */
__forceinline__ __device__ float3 log10(const float3& v) 
{
    return float3 {
        v.x > 0 ? log10f(v.x) : __int_as_float(NEG_INFINITY_INT),
        v.y > 0 ? log10f(v.y) : __int_as_float(NEG_INFINITY_INT),
        v.z > 0 ? log10f(v.z) : __int_as_float(NEG_INFINITY_INT)
    };
}


/**
 * @brief returns log10 for each element of float4. 
 * Values <= 0 are replaced with -inf (so that 10^(x <= 0) == 0)
 * 
 * @param v float4
 * @return log10 for v
 */
__forceinline__ __device__ float4 log10(const float4& v) 
{
    return float4 {
        v.x > 0 ? log10f(v.x) : __int_as_float(NEG_INFINITY_INT),
        v.y > 0 ? log10f(v.y) : __int_as_float(NEG_INFINITY_INT),
        v.z > 0 ? log10f(v.z) : __int_as_float(NEG_INFINITY_INT),
        v.w > 0 ? log10f(v.w) : __int_as_float(NEG_INFINITY_INT)
    };
}


/**
 * @brief returns pow10 for each element of float3 (i.e. 10^v). 
 * 
 * @param v float3
 * @return float3 10^v
 */
__forceinline__ __device__ float3 pow10(const float3& v) 
{
    return float3 {
        powf(10.f, v.x),
        powf(10.f, v.y),
        powf(10.f, v.z)
    };
}


/**
 * @brief returns pow10 for each element of float4 (i.e. 10^v). 
 * 
 * @param v float4
 * @return float4 10^v
 */
__forceinline__ __device__ float4 pow10(const float4& v) 
{
    return float4 {
        powf(10.f, v.x),
        powf(10.f, v.y),
        powf(10.f, v.z),
        powf(10.f, v.w)
    };
}


/**
 * @brief return absolute of float3 (for each component individually)
 * 
 * @tparam T3 either float3 or any other <>3 component
 * @param v vector of which absolute is required 
 * @return absolute of v
 */
template <typename T3>
__forceinline__ __device__ T3 abs(T3 const& v)
{
    return T3 {
        abs(v.x),
        abs(v.y),
        abs(v.z)
    };
}


/**
 * @brief return absolute of float3. Not done by T3 abs, since `abs` has some not well defined declarations
 * 
 * @param v float3 of which absolute is required 
 * @return absolute of v
 */
__forceinline__ __device__ float3 abs(float3 const& v)
{
    return float3 {
        fabsf(v.x),
        fabsf(v.y),
        fabsf(v.z)
    };
}


/**
 * @brief return absolute of float4 (for each component individually)
 * 
 * @param v vector of which absolute is required 
 * @return absolute of v
 */
__forceinline__ __device__ float4 abs(float4 const& v)
{
    return float4 {
        fabsf(v.x),
        fabsf(v.y),
        fabsf(v.z),
        fabsf(v.w)
    };
}


template<int INTEGER_BITS, int FRACTIONAL_BITS, typename UNSIGNED, typename SIGNED>
__forceinline__ bool is_zero(f_float<INTEGER_BITS, FRACTIONAL_BITS, UNSIGNED, SIGNED> x) {
    return x.fixed_point == 0;
}

/**
 * @brief simple type for float3 comparisons (used for SH clamping)
 * 
 */
typedef struct bool3
{
    bool x, y, z;
    __forceinline__ bool3 operator!() const
    {
        return bool3 { !x, !y, !z };
    }
} bool3;

/**
 * @brief to get a boolean for each value of the float3, i.e. (float3(1,-1,3) <= 0) = (0,1,0)
 * 
 * @tparam T single digit param, either int or float
 * @tparam T3 3 times T1
 * @param f3 float3 or f_float3
 * @param val T1, integer or float
 * @return bool3 
 */
template<typename T1, typename T3>
__forceinline__ bool3 operator<=(const T3& f3, const T1 val)
{
    return bool3 {
        f3.x <= val,
        f3.y <= val,
        f3.z <= val
    };
}


/**
 * @brief to get a boolean for each value of the float3, i.e. (float3(1,-1,3) >= 0) = (1,0,1)
 * 
 * @tparam T single digit param, either int or float
 * @tparam T3 3 times T1
 * @param f3 float3 or f_float3
 * @param val T1, integer or float
 * @return bool3 
 */
template<typename T1, typename T3>
__forceinline__ bool3 operator>=(const T3& f3, const T1 val)
{
    return bool3 {
        f3.x >= val,
        f3.y >= val,
        f3.z >= val
    };
}

/**
 * @brief to get a boolean 'and' of two bool3s
 * 
 * @param b1 first bool3
 * @param b2 second bool3
 * @return bool3 
 */
__forceinline__ bool3 operator&&(const bool3& b1, const bool3& b2)
{
    return bool3 {
        b1.x && b2.x,
        b1.y && b2.y,
        b1.z && b2.z
    };
}

__forceinline__ float3 operator*(const float3& f3, const bool3& val)
{
    return float3 {
        f3.x * val.x,
        f3.y * val.y,
        f3.z * val.z
    };
}


__forceinline__ float3 operator*(const bool3& val, const float3& f3)
{
    return float3 {
        f3.x * val.x,
        f3.y * val.y,
        f3.z * val.z
    };
}