/**
 * @file fixed_point_number.h
 * @author Daniel Kerezsy (daniel.k2399avg@gmail.com)
 * @brief 
 * @version 0.1
 * @date 2025-03-28
 * 
 * @copyright Copyright (c) 2025
 * 
 */

#pragma once
#include "vec_math.h"

// TODO support interchangeable precisions!

/**
 * @brief to be used for more precise initializations
 * 
 */
template <typename FLOAT_TYPE>
struct __f_float_init {
    signed int integer;
    // fraction MUST be between [0, 1[ otherwise this will cause issues!
    FLOAT_TYPE fraction;
};

typedef struct __f_float_init<float>  f_float_init;
typedef struct __f_float_init<double> f_double_init;


/**
 * @brief compile time function that returns the absolute value
 * 
 * @tparam T float, int, ...
 * @param x 
 * @return constexpr T absolute
 */
template <typename T>
static constexpr T __abs(T x)
{
    return x < 0 ? -x : x;
}

/**
 * @brief Has to be moved out of f_float for OptiX because it can't handle it
 * 
 * @tparam INTEGER_BITS 
 * @tparam FRACTION_BITS 
 * @tparam UNSIGNED 
 */
template <int INTEGER_BITS, int FRACTION_BITS, typename UNSIGNED> 
struct __FIX_POINT
{
    UNSIGNED __fraction: FRACTION_BITS; // DUE TO LITTLE ENDIAN FRACTION MUST BE DEFINED FIRST!
    UNSIGNED __integer:  INTEGER_BITS;   // stored as complement of 2
};

/**
 * @brief Fixed point number structure that allows compile-time dynamic precision
 * 
 * @tparam INTEGER_BITS must be <= 32 if sizeof(SIGNED) = 4, otherwise <= 64
 * @tparam FRACTION_BITS must be <= 32 if sizeof(SIGNED) = 4, otherwise <= 64
 * @tparam UNSIGNED MUST be an unsigned integer type! I.e. unsigned (char, short, int, long long). MUST be the unsigned counterpart to `SIGNED`
 * @tparam SIGNED MUST be an signed integer type! I.e. signed (char, short, int, long long). MUST be the signed counterpart to `UNSIGNED `
 */
template <int INTEGER_BITS, int FRACTION_BITS, typename UNSIGNED, typename SIGNED> 
struct alignas(sizeof(SIGNED)) f_float {
    static_assert( sizeof(UNSIGNED) == sizeof(SIGNED), "These integer types must have the same size!");
    union
    {
        __FIX_POINT<INTEGER_BITS, FRACTION_BITS, UNSIGNED> __if;
        SIGNED fixed_point;
    };
    static_assert( 
        INTEGER_BITS + FRACTION_BITS == ( sizeof(fixed_point) == 4 ? 32 : 64 ),
        "There must be a total amount of 32 bits when using integer and 64 bits when using long integer!"
    );
    static_assert( INTEGER_BITS > 0, "There must be at least 1 bit for the integer component!" );
    static_assert( INTEGER_BITS > 0, "There must be at least 1 bit for the fraction component!" );

    // 32-9 because 32bit per float, 9bit for sign and exponent (this assumes we're only initializing with floats)
    // we have to check however if we have more fraction bits than there is mantissa in float!
    static constexpr signed int __FLOAT_BIT_OFFSET = 32-9 - FRACTION_BITS;
    static constexpr unsigned int FLOAT_BIT_OFFSET = __abs(__FLOAT_BIT_OFFSET); // the absolute offset, might be lshift or rshift
    static constexpr unsigned int FLOAT_FRACTION_MASK = 0x007FFFFFU; // == ( (1<<23) - 1 )

    // doubles have 12 bit exponent and sign and 52 bit mantissa (overall 64 bits)
    static constexpr signed int __DOUBLE_BIT_OFFSET = 64-12 - FRACTION_BITS;
    static constexpr unsigned int DOUBLE_BIT_OFFSET = __abs(__DOUBLE_BIT_OFFSET); // the absolute offset, might be lshift or rshift
    static constexpr unsigned long long DOUBLE_FRACTION_MASK = 0x000FFFFFFFFFFFFFULL; // == ( (1<<52) - 1 )

    // dependent on the size of `fixed_point`, so MSB is either unsigned int or unsigned long long
    static constexpr UNSIGNED MSB = (sizeof(fixed_point) == 4) ? 0x80000000U : 0x8000000000000000ULL;


    // unchecked constructor
    __forceinline__ __device__ f_float() { /* empty */ }
    
    // basically a copy instruction
    __forceinline__ __device__ f_float( int _fixed_point )
    {
        fixed_point = SIGNED(_fixed_point);
    }

    __forceinline__ __device__ f_float( long long _fixed_point )
    {
        fixed_point = SIGNED(_fixed_point);
    }

    // unchecked constructor
    __forceinline__ __device__ f_float( UNSIGNED _integer, UNSIGNED _fraction )
    {
        __if.__integer = _integer;
        __if.__fraction = _fraction;
    }

    __forceinline__ __device__ f_float( f_float_init params )
    {
        __if.__integer = static_cast<UNSIGNED>( abs( params.integer ) );

        // This might loose some precision
        float _fraction = params.fraction + 1;
        // this in itself will round down to the next lowest fraction, this might be farther away from the actual value however
        if ( __FLOAT_BIT_OFFSET < 0 ) { // optix doesn't support constexpr for whatever reason
            // lshift
            __if.__fraction = static_cast<UNSIGNED>( *reinterpret_cast<unsigned int*>( &_fraction ) & FLOAT_FRACTION_MASK ) << FLOAT_BIT_OFFSET;
        } else {
            // rshift
            __if.__fraction = static_cast<UNSIGNED>( *reinterpret_cast<unsigned int*>( &_fraction ) & FLOAT_FRACTION_MASK ) >> FLOAT_BIT_OFFSET;
        }
        // We can check however if it makes sense to round up.
        if ( ( *reinterpret_cast<unsigned int*>( &_fraction ) & ( (1U << FLOAT_BIT_OFFSET)-1 ) ) >= ( 1U << (FLOAT_BIT_OFFSET-1) ) )
            ++fixed_point;
        
        // treat f_float as signed integer and convert to complement of twos if negative
        if (params.integer < 0)
        {
            fixed_point = -fixed_point; // complement of 2
        }
    }

    __forceinline__ __device__ f_float( float number ) {
        // printf("INIT %.20f\n", number);
        __if.__integer = static_cast<UNSIGNED>( fabs(number) );

        // This might loose some precision
        float _fraction = fabsf(number) - __if.__integer + 1;
        // printf("FRACTION %.20f\n", _fraction);
        // this in itself will round down to the next lowest fraction, this might be farther away from the actual value however
        if ( __FLOAT_BIT_OFFSET < 0 ) {
            // lshift
            __if.__fraction = static_cast<UNSIGNED>( *reinterpret_cast<unsigned int*>( &_fraction ) & FLOAT_FRACTION_MASK ) << FLOAT_BIT_OFFSET;
        } else {
            // rshift
            __if.__fraction = static_cast<UNSIGNED>( *reinterpret_cast<unsigned int*>( &_fraction ) & FLOAT_FRACTION_MASK ) >> FLOAT_BIT_OFFSET;
        }
        // We can check however if it makes sense to round up.
        if ( ( *reinterpret_cast<unsigned int*>( &_fraction ) & ( (1U << FLOAT_BIT_OFFSET)-1 ) ) >= ( 1U << (FLOAT_BIT_OFFSET-1) ) )
            ++fixed_point;
        
        // treat f_float as signed integer and convert to complement of twos if negative
        if (number < 0)
        {
            fixed_point = -fixed_point; // complement of 2
        }
    }
    
    __forceinline__ __device__ f_float( f_double_init params )
    {
        __if.__integer = static_cast<UNSIGNED>( abs( params.integer ) );

        // This might loose some precision
        double _fraction = params.fraction + 1.0;
        // this in itself will round down to the next lowest fraction, this might be farther away from the actual value however
        if ( __DOUBLE_BIT_OFFSET < 0 ) {
            // lshift
            __if.__fraction = static_cast<UNSIGNED>( *reinterpret_cast<unsigned long long*>( &_fraction ) & FLOAT_FRACTION_MASK ) << DOUBLE_BIT_OFFSET;
        } else {
            // rshift
            __if.__fraction = static_cast<UNSIGNED>( *reinterpret_cast<unsigned long long*>( &_fraction ) & FLOAT_FRACTION_MASK ) >> DOUBLE_BIT_OFFSET;
        }
        // We can check however if it makes sense to round up.
        if ( ( *reinterpret_cast<unsigned long long*>( &_fraction ) & ( (1ULL << DOUBLE_BIT_OFFSET)-1 ) ) >= ( 1ULL << (DOUBLE_BIT_OFFSET-1) ) )
            ++fixed_point;
        
        // treat f_float as signed integer and convert to complement of twos if negative
        if (params.integer < 0)
        {
            fixed_point = -fixed_point; // complement of 2
        }
    }

    __forceinline__ __device__ f_float( double number ) {
        __if.__integer = static_cast<UNSIGNED>( __abs(number) );

        // This might loose some precision
        double _fraction = __abs(number) - double(__if.__integer) + 1.0;
        // printf("FRACTION %.20f\n", _fraction);
        // this in itself will round down to the next lowest fraction, this might be farther away from the actual value however
        if ( __DOUBLE_BIT_OFFSET < 0 ) {
            // lshift
            __if.__fraction = static_cast<UNSIGNED>( *reinterpret_cast<unsigned long long*>( &_fraction ) & DOUBLE_FRACTION_MASK ) << DOUBLE_BIT_OFFSET;
        } else {
            // rshift
            __if.__fraction = static_cast<UNSIGNED>( *reinterpret_cast<unsigned long long*>( &_fraction ) & DOUBLE_FRACTION_MASK ) >> DOUBLE_BIT_OFFSET;
        }
        
        // We can check however if it makes sense to round up.
        if ( ( *reinterpret_cast<unsigned long long*>( &_fraction ) & ( (1ULL << DOUBLE_BIT_OFFSET)-1ULL ) ) >= ( 1ULL << (DOUBLE_BIT_OFFSET-1) ) )
            ++fixed_point;
        
        // treat f_float as signed integer and convert to complement of twos if negative
        if (number < 0)
        {
            fixed_point = -fixed_point; // complement of 2
        }
    }

    __forceinline__ __device__ float fraction_as_float() const
    {
        float result = 0.0f;
        if (__if.__fraction)
        {
            // pretend fraction = <1.fraction> as it's then the same as in IEEE-754,
            // subtract 1 afterwards, 2 if the stored number is negative
            unsigned int _fraction_bits = 0x3f800000;
            
            if ( __FLOAT_BIT_OFFSET > 0 ) {
                // lshift
                _fraction_bits |= __if.__fraction << FLOAT_BIT_OFFSET;
            } else {
                // rshift
                _fraction_bits |= __if.__fraction >> FLOAT_BIT_OFFSET;
            }
            
            result = *reinterpret_cast<float*>(&_fraction_bits) - ( ( fixed_point & MSB ) ? 2.0f : 1.0f ); 
        }
        return result;
    }

    __forceinline__ __device__ float fraction_as_double() const
    {
        double result = 0.0;
        if (__if.__fraction)
        {
            // pretend fraction = <1.fraction> as it's then the same as in double precision IEEE-754,
            // subtract 1 afterwards, 2 if the stored number is negative
            unsigned long long _fraction_bits = 0x3FF0000000000000ULL;
            
            if ( __DOUBLE_BIT_OFFSET > 0 ) {
                // lshift
                _fraction_bits |= static_cast<unsigned long long>( __if.__fraction ) << DOUBLE_BIT_OFFSET;
            } else {
                // rshift
                _fraction_bits |= static_cast<unsigned long long>( __if.__fraction ) >> DOUBLE_BIT_OFFSET;
            }
            
            result = *reinterpret_cast<double*>(&_fraction_bits) - ( ( fixed_point & MSB ) ? 2.0 : 1.0 ); 
        }
        return result;
    }

    // to be used only for conversion into float
    __forceinline__ __device__ SIGNED _calc_int() const
    {
        // SIGNED result = __if.__integer;

        // // check if negative number, calculate 2 complement
        // if ( fixed_point & MSB ) // __integer & (1<<INTEGER_BITS-1)
        // {
        //     result |= ~( (UNSIGNED(1) << INTEGER_BITS) - 1 );
        //     // result = ~result;
        // }

        return fixed_point >> FRACTION_BITS;
    }

    // for outside access, mostly same as _calc_int()
    __forceinline__ __device__ SIGNED integer() const
    {
        // SIGNED result = __if.__integer;

        // // check if negative number, calculate 2 complement
        // if ( fixed_point & MSB ) // __integer & (1<<INTEGER_BITS-1)
        // {
        //     result |= ~( (UNSIGNED(1) << INTEGER_BITS) - 1 );

        //     // if there is fraction, add one for correct display
        //     if ( __if.__fraction )
        //         result += 1;
        //     // result = ~result;
        // }

        SIGNED result = fixed_point >> FRACTION_BITS;

        if ( result < 0 && __if.__fraction )
            result += 1;

        return result;
    }

    explicit __forceinline__ __device__ operator float() const
    {   
        #ifdef DEBUG_PRINT
        printf("TO FLOAT: %f, %f, %d\n", static_cast<float>( integer() ), fraction_as_float(), fixed_point);
        #endif
        unsigned int _fraction_bits = 0x3f800000;
        
        if ( __FLOAT_BIT_OFFSET > 0 ) {
            // lshift
            _fraction_bits |= __if.__fraction << FLOAT_BIT_OFFSET;
        } else {
            // rshift
            _fraction_bits |= __if.__fraction >> FLOAT_BIT_OFFSET;
        }
        
        float fraction = *reinterpret_cast<float*>(&_fraction_bits) -1.0f; 
        
        return static_cast<float>( _calc_int() ) + fraction;
    }

    explicit __forceinline__ __device__ operator double() const
    {   
        #ifdef DEBUG_PRINT
        printf("TO DOUBLE: %f, %f, %d\n", static_cast<float>( integer() ), fraction_as_float(), fixed_point);
        #endif
        unsigned long long _fraction_bits = 0x3FF0000000000000ULL;
        
        if ( __DOUBLE_BIT_OFFSET > 0 ) {
            // lshift
            _fraction_bits |= static_cast<unsigned long long>( __if.__fraction ) << DOUBLE_BIT_OFFSET;
        } else {
            // rshift
            _fraction_bits |= static_cast<unsigned long long>( __if.__fraction ) >> DOUBLE_BIT_OFFSET;
        }
        
        double fraction = *reinterpret_cast<double*>(&_fraction_bits) - 1.0; 
        
        return static_cast<double>( _calc_int() ) + fraction;
    }

    /**
     * @brief converts into new f_float format
     * 
     * @tparam I 
     * @tparam F 
     * @tparam U 
     * @tparam S 
     * @return f_float<I, F, U, S> 
     */
    template <int I, int F, typename U, typename S>
    explicit __forceinline__ __device__ operator f_float<I, F, U, S>()
    {
        constexpr int F_DIFF = F - FRACTION_BITS;
        S result;
        if (F_DIFF >= 0) {
            result = fixed_point << F_DIFF;
        } else {
            result = fixed_point >> -F_DIFF;
        }

        return f_float<I, F, U, S>( result );
    }

    /**
     * @brief negative operator
     * 
     * @return the same float time -1 
     */
    __forceinline__ __device__ f_float operator-()
    {
        return f_float( -fixed_point );
    }

    /**
     * @brief returns most significant filled bit (except for sign, only absolute values are looked at)
     * 
     * @return between 0 and INTEGER_BITS (only 0 if __integer == 0)
     */
    __forceinline__ __device__ int integer_msb() const
    {
        // FIXME for now ALWAYS assume 64bit values!
        // use CUDA intrinsic functions
        UNSIGNED __int = abs( fixed_point ) >> FRACTION_BITS; 
        int tmp = __ffsll( __brevll( __int ) );
        return tmp ? (64+1) - tmp : 1; // 64 + 1 because __ffs counts from 1 and we need a sign bit
    }

    /**
     * @brief Cut/Round last `n` bits
     * 
     * @param last_n_bits, int, must be smaller than FRACTION_BITS, must be bigger than zero
     */
    __forceinline__ __device__ void cut_fraction_bits(int last_n_bits)
    {
        fixed_point &= (SIGNED(-1) << last_n_bits);
    }

    // __forceinline__ __device__ bool operator==(float f)
    // {

    // }
};

////////////////////////////////////////////////////////////////////
// SHIFTING
////////////////////////////////////////////////////////////////////
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator<<(const f_float<I,F,U,S> a, unsigned int b)
{
    return f_float<I,F,U,S>( a.fixed_point << b );
}

template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator>>(const f_float<I,F,U,S> a, unsigned int b)
{
    return f_float<I,F,U,S>( a.fixed_point >> b );
}

////////////////////////////////////////////////////////////////////
// ADDITION/subtractION
////////////////////////////////////////////////////////////////////

// FIXED POINT ADDITION/subtractION
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator+(const f_float<I,F,U,S> a, const f_float<I,F,U,S> b)
{
    // Additions and subtractions just work, interpret as integer
    S result = a.fixed_point + b.fixed_point;

    return *reinterpret_cast<f_float<I,F,U,S>*>( &result );
}

/**
 * @brief Adds to fixed point floats together with different precision levels
 * 
 * @tparam I1 
 * @tparam F1 
 * @tparam I2 
 * @tparam F2 
 * @tparam U 
 * @tparam S 
 * @param a 
 * @param b 
 * @return __forceinline__ __device__ struct 
 */
template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ __device__ struct f_float<I1,F1,U,S> add(const f_float<I1,F1,U,S> a, const f_float<I2,F2,U,S> b)
{
    // static_assert(F1 != F2);

    // Additions and subtractions just work, interpret as integer
    constexpr int F_DIFF = F1 - F2;
    S result;
    if (F_DIFF >= 0) {
        result = a.fixed_point + ( b.fixed_point << F_DIFF );
    } else {
        result = a.fixed_point + ( b.fixed_point >> -F_DIFF );
    }
    return *reinterpret_cast<f_float<I1,F1,U,S>*>( &result );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator-(const f_float<I,F,U,S> a, const f_float<I,F,U,S> b)
{
    // Additions and subtractions just work, interpret as integer
   S result = a.fixed_point - b.fixed_point;

    return *reinterpret_cast<f_float<I,F,U,S>*>( &result );
}

// INTEGER ADDITION/subtractION
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator+(const f_float<I,F,U,S> a, const S b)
{
    return f_float<I,F,U,S>( a.fixed_point + (b << F) );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator+(const S a, const f_float<I,F,U,S> b)
{
    return f_float<I,F,U,S>( b.fixed_point + (a << F) );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator-(const f_float<I,F,U,S> a, const S b)
{
    return f_float<I,F,U,S>( a.fixed_point - (b << F) );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator-(const S a, const f_float<I,F,U,S> b)
{
    return f_float<I,F,U,S>( (a << F) - b.fixed_point );
}

// FLOAT/DOUBLE ADDITION/subtractION
template <int I, int F, typename U, typename S, typename FLOAT_TYPE> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator+(const f_float<I,F,U,S> a, const FLOAT_TYPE b)
{
    return a + f_float<I,F,U,S>(b);
}


template <int I, int F, typename U, typename S, typename FLOAT_TYPE> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator+(const FLOAT_TYPE a, const f_float<I,F,U,S> b)
{
    return b + f_float<I,F,U,S>(a);
}


template <int I, int F, typename U, typename S, typename FLOAT_TYPE> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator-(const f_float<I,F,U,S> a, const FLOAT_TYPE b)
{
    return a - f_float<I,F,U,S>(b);
}


template <int I, int F, typename U, typename S, typename FLOAT_TYPE> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator-(const FLOAT_TYPE a, const f_float<I,F,U,S> b)
{
    return f_float<I,F,U,S>(a) - b;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator+=(f_float<I,F,U,S>& a, const f_float<I,F,U,S> b)
{
    a = a + b;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator+=(f_float<I,F,U,S>& a, const S b)
{
    a = a + b;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator+=(f_float<I,F,U,S>& a, const float b)
{
    a = a + b;
}


template <int I, int F, typename U, typename S, typename T> 
__forceinline__ __device__ void operator-=(f_float<I,F,U,S>& a, const T b)
{
    a = a - b;
}


////////////////////////////////////////////////////////////////////
// MULTIPLICATION
////////////////////////////////////////////////////////////////////

// FIXED POINT MULTIPLICATION
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator*(const f_float<I,F,U,S> a, const f_float<I,F,U,S> b)
{
    // See https://vanhunteradams.com/FixedPoint/FixedPoint.html#Multiplication
    S result;
    if ( sizeof(S) == 4 )
    {
        // 32 bit f_float
        signed long long a_l = static_cast<long long>(a.fixed_point);
        signed long long b_l = static_cast<long long>(b.fixed_point);

        // 64 bit multiplication, shift back to adjust decimal point
        result = static_cast<S>( (a_l * b_l) >> F );
    }
    else
    {
        // 64 bit f_float
        __int128_t a_l = static_cast<__int128_t>(a.fixed_point);
        __int128_t b_l = static_cast<__int128_t>(b.fixed_point);

        // 128 bit multiplication, shift back to adjust decimal point
        result = static_cast<S>( (a_l * b_l) >> F );
    }
    return f_float<I,F,U,S>( result );
}


template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ __device__ struct f_float<I1,F1,U,S> multiply(const f_float<I1,F1,U,S> a, const f_float<I2,F2,U,S> b)
{
    S result;
    if ( sizeof(S) == 4 )
    {
        // 32 bit f_float
        signed long long a_l = static_cast<long long>(a.fixed_point);
        signed long long b_l = static_cast<long long>(b.fixed_point);

        // 64 bit multiplication, shift back to adjust decimal point
        // after multiplication decimal point (precision) is F1+F2
        // we want to return decimal precision F1, so shift F2
        result = static_cast<S>( (a_l * b_l) >> F2 ); 
    }
    else
    {
        // 64 bit f_float
        __int128_t a_l = static_cast<__int128_t>(a.fixed_point);
        __int128_t b_l = static_cast<__int128_t>(b.fixed_point);

        // 128 bit multiplication, shift back to adjust decimal point
        result = static_cast<S>( (a_l * b_l) >> F2 );
    }
    return f_float<I1,F1,U,S>( result );
}


/**
 * @brief multiply to values and return in new precision (has to be same datatype)
 * 
 * @tparam I1 new integer precision
 * @tparam F1 new fraction precision
 * @tparam I2 
 * @tparam F2 
 * @tparam U 
 * @tparam S 
 * @param a 
 * @param b 
 * @return __forceinline__ __device__ struct 
 */
template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ __device__ struct f_float<I1,F1,U,S> multiply_to(const f_float<I2,F2,U,S> a, const f_float<I2,F2,U,S> b)
{
    // after multiplication the amount of precision bits would be F2+F2
    constexpr int F_DIFF    = F1 - 2*F2;
    constexpr int ABS_SHIFT = __abs(F_DIFF);
    S result;
    if ( sizeof(S) == 4 )
    {
        // 32 bit f_float
        signed long long a_l = static_cast<long long>(a.fixed_point);
        signed long long b_l = static_cast<long long>(b.fixed_point);

        // 64 bit multiplication, shift to adjust decimal point
        if (F_DIFF >= 0) {
            result = static_cast<S>( (a_l * b_l) << ABS_SHIFT );
        } else {
            result = static_cast<S>( (a_l * b_l) >> ABS_SHIFT );
        }       
    }
    else
    {
        // 64 bit f_float
        __int128_t a_l = static_cast<__int128_t>(a.fixed_point);
        __int128_t b_l = static_cast<__int128_t>(b.fixed_point);

        // 128 bit multiplication, shift to adjust decimal point
        if (F_DIFF >= 0) {
            result = static_cast<S>( (a_l * b_l) << ABS_SHIFT );
        } else {
            result = static_cast<S>( (a_l * b_l) >> ABS_SHIFT );
        } 
    }
    return f_float<I1,F1,U,S>( result );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator*=(f_float<I,F,U,S>& a, const f_float<I,F,U,S> b)
{
    a = a * b;
}


// INTEGER MULTIPLICATION
template <int I, int F, typename U, typename S> 
static __forceinline__ __device__ struct f_float<I,F,U,S> multiply(const S a, const f_float<I,F,U,S> b)
{
    /// See https://vanhunteradams.com/FixedPoint/FixedPoint.html#Multiplication
    S result;
    if ( sizeof(S) == 4 )
    {
        // 32 bit f_float
        signed long long a_l = static_cast<long long>(a) << F;
        signed long long b_l = static_cast<long long>(b.fixed_point);

        // 64 bit multiplication, shift back to adjust decimal point
        result = static_cast<S>( (a_l * b_l) >> F );
    }
    else
    {
        // 64 bit f_float
        __int128_t a_l = static_cast<__int128_t>(a) << F;
        __int128_t b_l = static_cast<__int128_t>(b.fixed_point);

        // 128 bit multiplication, shift back to adjust decimal point
        result = static_cast<S>( (a_l * b_l) >> F );
    }
    return f_float<I,F,U,S>( result );
}

template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator*(const f_float<I,F,U,S> a, const int b)
{
    return multiply( S(b), a );
}

template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator*(const f_float<I,F,U,S> a, const long long b)
{
    return multiply( S(b), a );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator*(const int a, const f_float<I,F,U,S> b)
{
    return multiply( S(a), b );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator*(const long long a, const f_float<I,F,U,S> b)
{
    return multiply( S(a), b );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator*=(f_float<I,F,U,S>& a, const S b)
{
    a = a * b;
}


// FLOAT MULTIPLICATION
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator*(const f_float<I,F,U,S> a, const float b)
{
    return a * f_float<I,F,U,S>(b);
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator*(const float a, const f_float<I,F,U,S> b)
{
    return b * f_float<I,F,U,S>(a);
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator*(const f_float<I,F,U,S> a, const double b)
{
    return a * f_float<I,F,U,S>(b);
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator*(const double a, const f_float<I,F,U,S> b)
{
    return b * f_float<I,F,U,S>(a);
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator*=(f_float<I,F,U,S>& a, const float b)
{
    a = a * b;
}



template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator*=(f_float<I,F,U,S>& a, const double b)
{
    a = a * b;
}


////////////////////////////////////////////////////////////////////
// DIVISON, DON'T USE WHENEVER POSSIBLE!
////////////////////////////////////////////////////////////////////

// FIXED POINT DIVISON
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator/(const f_float<I,F,U,S> a, const f_float<I,F,U,S> b)
{
    // See https://vanhunteradams.com/FixedPoint/FixedPoint.html#Multiplication
    S result;
    if ( sizeof(S) == 4 )
    {
        // 32 bit f_float
        signed long long a_l = static_cast<long long>(a.fixed_point);
        signed long long b_l = static_cast<long long>(b.fixed_point);

        // 64 bit division, shift back to adjust decimal point
        result = static_cast<S>( (a_l << F) / b_l );
    }
    else
    {
        // 64 bit f_float
        __int128_t a_l = static_cast<__int128_t>(a.fixed_point);
        __int128_t b_l = static_cast<__int128_t>(b.fixed_point);

        // 128 bit division, shift back to adjust decimal point
        result = static_cast<S>( (a_l << F) / b_l );
    }
    return f_float<I,F,U,S>( result );
}


template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ __device__ struct f_float<I1,F1,U,S> divide(const f_float<I1,F1,U,S> a, const f_float<I2,F2,U,S> b)
{
    constexpr int F_DIFF = F1 - F2;
    S result;
    if ( sizeof(S) == 4 )
    {
        // 32 bit f_float
        signed long long a_l = static_cast<long long>(a.fixed_point);
        signed long long b_l = static_cast<long long>(b.fixed_point);

        if (F_DIFF >= 0) {
            b_l <<= F_DIFF;
        } else {
            b_l >>= -F_DIFF;
        }

        // 64 bit multiplication, shift back to adjust decimal point
        result = static_cast<S>( (a_l << F1) / b_l );
    }
    else
    {
        // 64 bit f_float
        __int128_t a_l = static_cast<__int128_t>(a.fixed_point);
        __int128_t b_l = static_cast<__int128_t>(b.fixed_point);

        if (F_DIFF >= 0) {
            b_l <<= F_DIFF;
        } else {
            b_l >>= -F_DIFF;
        }

        // 128 bit multiplication, shift back to adjust decimal point
        result = static_cast<S>( (a_l << F1) / b_l );
    }
    return f_float<I1,F1,U,S>( result );
}


// INTEGER DIVISON
template <int I, int F, typename U, typename S> 
static __forceinline__ __device__ struct f_float<I,F,U,S> divide(const f_float<I,F,U,S> a, const S b)
{
    // See https://vanhunteradams.com/FixedPoint/FixedPoint.html#Multiplication
    S result;
    if ( sizeof(S) == 4 )
    {
        // 32 bit f_float
        signed long long a_l = static_cast<long long>(a.fixed_point);
        signed long long b_l = static_cast<long long>(b) << F;

        // 64 bit division, shift back to adjust decimal point
        result = static_cast<S>( (a_l << F) / b_l );
    }
    else
    {
        // 64 bit f_float
        __int128_t a_l = static_cast<__int128_t>(a.fixed_point);
        __int128_t b_l = static_cast<__int128_t>(b) << F;

        // 128 bit division, shift back to adjust decimal point
        result = static_cast<S>( (a_l << F) / b_l );
    }
    return f_float<I,F,U,S>( result );
}


template <int I, int F, typename U, typename S> 
static __forceinline__ __device__ struct f_float<I,F,U,S> divide(const S a, const f_float<I,F,U,S> b)
{
    // See https://vanhunteradams.com/FixedPoint/FixedPoint.html#Multiplication
    S result;
    if ( sizeof(S) == 4 )
    {
        // 32 bit f_float
        signed long long a_l = static_cast<long long>(a) << F;
        signed long long b_l = static_cast<long long>(b.fixed_point);

        // 64 bit division, shift back to adjust decimal point
        result = static_cast<S>( (a_l << F) / b_l );
    }
    else
    {
        // 64 bit f_float
        __int128_t a_l = static_cast<__int128_t>(a) << F;
        __int128_t b_l = static_cast<__int128_t>(b.fixed_point);

        // 128 bit division, shift back to adjust decimal point
        result = static_cast<S>( (a_l << F) / b_l );
    }
    return f_float<I,F,U,S>( result );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator/(const f_float<I,F,U,S> a, const int b)
{
    return divide( a, S(b) );
}

template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator/(const f_float<I,F,U,S> a, const long long b)
{
    return divide( a, S(b) );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator/(const int a, const f_float<I,F,U,S> b)
{
    return divide( S(a), b );
}

template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator/(const long long a, const f_float<I,F,U,S> b)
{
    return divide( S(a), b );
}


// FLOAT DIVISON
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator/(const f_float<I,F,U,S> a, const float b)
{
    return a / f_float<I,F,U,S>(b);
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator/(const float a, const f_float<I,F,U,S> b)
{
    return f_float<I,F,U,S>(a) / b;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator/(const f_float<I,F,U,S> a, const double b)
{
    return a / f_float<I,F,U,S>(b);
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> operator/(const double a, const f_float<I,F,U,S> b)
{
    return f_float<I,F,U,S>(a) / b;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator/=(f_float<I,F,U,S>& a, const float b)
{
    a = a / b;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator/=(f_float<I,F,U,S>& a, const double b)
{
    a = a / b;
}


////////////////////////////////////////////////////////////////////
// ADDITIONAL UTILITIES
////////////////////////////////////////////////////////////////////

template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> abs(const f_float<I,F,U,S> a)
{
    return f_float<I,F,U,S>( abs(a.fixed_point) );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> absf(const f_float<I,F,U,S> a)
{
    return abs(a);
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> fabsf(const f_float<I,F,U,S> a)
{
    return abs(a);
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ bool operator<(const f_float<I,F,U,S> a, const f_float<I,F,U,S> b)
{
    return a.fixed_point < b.fixed_point;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ bool operator>(const f_float<I,F,U,S> a, const f_float<I,F,U,S> b)
{
    return a.fixed_point > b.fixed_point;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ bool operator<=(const f_float<I,F,U,S> a, const f_float<I,F,U,S> b)
{
    return a.fixed_point <= b.fixed_point;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ bool operator>=(const f_float<I,F,U,S> a, const f_float<I,F,U,S> b)
{
    return a.fixed_point >= b.fixed_point;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ bool operator<(const f_float<I,F,U,S> a, const signed int b)
{
    return a.fixed_point < ( static_cast<S>( b ) << F );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ bool operator>(const f_float<I,F,U,S> a, const signed int b)
{
    return a.fixed_point > ( static_cast<S>( b ) << F );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ bool operator<=(const f_float<I,F,U,S> a, const signed int b)
{
    return a.fixed_point <= ( static_cast<S>( b ) << F );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ bool operator>=(const f_float<I,F,U,S> a, const signed int b)
{
    return a.fixed_point >= ( static_cast<S>( b ) << F );
}


/**
 * @brief custom function that preserves precision during operation calculating (a-b)*multiplier
 * 
 * @tparam I 
 * @tparam F 
 * @tparam U 
 * @tparam S 
 * @param a 
 * @param b 
 * @param multiplier 
 * @return __forceinline__ __device__ 
 */
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ f_float<I,F,U,S> subtract_and_multiply( f_float<I,F,U,S> a, f_float<I,F,U,S> b, long long multiplier)
{
    // for now only 64 bit operations
    static_assert(I+F == 64, "only 64bit supported");
    // TODO complete or delete
    return f_float<I,F,U,S>();
}


// TODO maybe change to double, let's see how well it performs
// Exponential Function, for our case the most important part to get as consistent as possible
// The good news is, we can use accurate `expf` for the fractional part and use a table 
// for the integer component to get highly accurate numbers. We know that basically all number will be between 0 and 14
// (as -ln(1e-6) == 13) (and it really shouldn't get much thinner than that)
__constant__ static constexpr f_float_init POSITIVE_EXPONENT_TABLE[] = 
{
    { 1,        0.0                     },  // exp(0)
    { 2,        0.7182818284590452354   },  // exp(1)
    { 7,        0.3890560989306502274   },  // exp(2)
    { 20,       0.085536923187667742    },  // exp(3)
    { 54,       0.598150033144239077    },  // exp(4)
    { 148,      0.41315910257660342     },  // exp(5)
    { 403,      0.4287934927351226      },  // exp(6)
    { 1096,     0.6331584284585993      },  // exp(7)
    { 2980,     0.9579870417282748      },  // exp(8)
    { 8103,     0.0839275753840076      },  // exp(9)
    { 22026,    0.465794806716517       },  // exp(10)
    { 59874,    0.141715197818456       },  // exp(11)
    { 162754,   0.79141900392081        },  // exp(12)
    { 442413,   0.39200892050332        },  // exp(13)
    { 1202604,  0.2841647767777         }   // exp(14)
};

// TODO maybe change to double, let's see how well it performs
__constant__ static constexpr float NEGATIVE_EXPONENT_TABLE[] = 
{
    1.0,                       // exp(-0)
    0.3678794411714423216,     // exp(-1)
    0.1353352832366126919,     // exp(-2)
    0.04978706836786394298,    // exp(-3)
    0.018315638888734180293,   // exp(-4)
    0.0067379469990854670966,  // exp(-5)
    0.002478752176666358423,   // exp(-6)
    0.000911881965554516208,   // exp(-7)
    0.00033546262790251183882, // exp(-8)
    0.0001234098040866795495,  // exp(-9)
    4.5399929762484851536e-05, // exp(-10)
    1.6701700790245659312e-05, // exp(-11)
    6.1442123533282097585e-06, // exp(-12)
    2.2603294069810543258e-06, // exp(-13)
    8.3152871910356788407e-07  // exp(-14)
};

template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> exp(const f_float<I,F,U,S> a)
{
    f_float<I,F,U,S> _integer_exp;
    const int table_index = abs(a.integer());
    // check if negative number
    if (a.__if.__integer & (1<<(I-1)))
    {
        // negative
        _integer_exp = f_float<I,F,U,S>( NEGATIVE_EXPONENT_TABLE[ table_index ] );
    } else {
        // positive
        _integer_exp = f_float<I,F,U,S>( POSITIVE_EXPONENT_TABLE[ table_index ] );
    }
    // maybe change precision based on used datatype
    const float _float_exp = expf( a.fraction_as_float() );

    return _integer_exp * _float_exp;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> expf(const f_float<I,F,U,S> a)
{
    return exp(a);
}


template <int INTEGER_BITS, int FRACTION_BITS, typename UNSIGNED, typename SIGNED> 
struct f_float3 {
    f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED> x;
    f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED> y;
    f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED> z;

    // Constructors
    __forceinline__ __device__ f_float3() { /* empty */ }

    __forceinline__ __device__ f_float3(
        f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED> _x,
        f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED> _y,
        f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED> _z
    ): x(_x), y(_y), z(_z) { }

    __forceinline__ __device__ f_float3(const float _x, const float _y, const float _z)
    {
        x = f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED>( _x );
        y = f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED>( _y );
        z = f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED>( _z );
    }

    __forceinline__ __device__ f_float3(float3 const& f)
    {
        x = f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED>( f.x );
        y = f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED>( f.y );
        z = f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED>( f.z );
    }

    __forceinline__ __device__ f_float3(double3 const& d)
    {
        x = f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED>( d.x );
        y = f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED>( d.y );
        z = f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED>( d.z );
    }

    explicit __forceinline__ __device__ operator float3() const
    {
        return float3 {
            static_cast<float>( x ),
            static_cast<float>( y ),
            static_cast<float>( z ),
        };
    }

    explicit __forceinline__ __device__ operator double3() const
    {
        return double3 {
            static_cast<double>( x ),
            static_cast<double>( y ),
            static_cast<double>( z ),
        };
    }

    /**
     * @brief returns element with smallest value
     * 
     * @return f_float with smallest value
     */
    __forceinline__ __device__ f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED> min() const
    {
        return x < y ? ( x < z ? x : z ) : ( y < z ? y : z);
    }

    /**
     * @brief returns element with biggest value
     * 
     * @return f_float with biggest value
     */
    __forceinline__ __device__ f_float<INTEGER_BITS, FRACTION_BITS, UNSIGNED, SIGNED> max() const
    {
        return x > y ? ( x > z ? x : z ) : ( y > z ? y : z);
    }

    __forceinline__ __device__ void cut_fraction_bits(int last_n_bits)
    {
        x.cut_fraction_bits(last_n_bits);
        y.cut_fraction_bits(last_n_bits);
        y.cut_fraction_bits(last_n_bits);
    }
};

////////////////////////////////////////////////////////////////////
// SHIFTING (faster for integer multiplications!)
////////////////////////////////////////////////////////////////////
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I,F,U,S> operator<<(const f_float3<I,F,U,S>& a, unsigned int b)
{
    return f_float3<I,F,U,S>( 
        f_float<I,F,U,S>( a.x.fixed_point << b ),
        f_float<I,F,U,S>( a.y.fixed_point << b ),
        f_float<I,F,U,S>( a.z.fixed_point << b )
    );
}

template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I,F,U,S> operator>>(const f_float3<I,F,U,S>& a, unsigned int b)
{
    return f_float3<I,F,U,S>( 
        f_float<I,F,U,S>( a.x.fixed_point >> b ),
        f_float<I,F,U,S>( a.y.fixed_point >> b ),
        f_float<I,F,U,S>( a.z.fixed_point >> b )
    );
}


////////////////////////////////////////////////////////////////////
// ADDITION/subtractION
////////////////////////////////////////////////////////////////////

// FIXED POINT ADDITION/subtractION
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I,F,U,S> operator+(const f_float3<I,F,U,S>& a, const f_float3<I,F,U,S>& b)
{
    return f_float3<I,F,U,S>(
        a.x + b.x,
        a.y + b.y,
        a.z + b.z
    );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I,F,U,S> operator-(const f_float3<I,F,U,S>& a, const f_float3<I,F,U,S>& b)
{
    return f_float3<I,F,U,S>(
        a.x - b.x,
        a.y - b.y,
        a.z - b.z
    );
}

// INTEGER/FLOAT ADDITION/subtractION
template <int I, int F, typename U, typename S, typename T> 
__forceinline__ __device__ struct f_float3<I,F,U,S> operator+(const f_float3<I,F,U,S>& a, const T b)
{
    return f_float3<I,F,U,S>(
        a.x + b,
        a.y + b,
        a.z + b
    );
}


template <int I, int F, typename U, typename S, typename T>
__forceinline__ __device__ struct f_float3<I,F,U,S> operator+(const T a, const f_float3<I,F,U,S>& b)
{
    return f_float3<I,F,U,S>(
        a + b.x,
        a + b.y,
        a + b.z
    );
}


template <int I, int F, typename U, typename S, typename T>
__forceinline__ __device__ struct f_float3<I,F,U,S> operator-(f_float3<I,F,U,S>& a, T b)
{
    return f_float3<I,F,U,S>(
        a.x - b,
        a.y - b,
        a.z - b
    );
}


template <int I, int F, typename U, typename S, typename T>
__forceinline__ __device__ struct f_float3<I,F,U,S> operator-(const T a, const f_float3<I,F,U,S>& b)
{
    return f_float3<I,F,U,S>(
        a - b.x,
        a - b.y,
        a - b.z
    );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator+=(f_float3<I,F,U,S>& a, const f_float3<I,F,U,S>& b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
}


template <int I, int F, typename U, typename S, typename T> 
__forceinline__ __device__ void operator+=(f_float3<I,F,U,S>& a, const T b)
{
    a.x += b;
    a.y += b;
    a.z += b;
}


template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I1,F1,U,S> add(const f_float3<I1,F1,U,S>& a, const f_float3<I2,F2,U,S>& b)
{
    return f_float3<I1,F1,U,S>(
        add( a.x, b.x ),
        add( a.y, b.y ),
        add( a.z, b.z )
    );
}

template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator-=(f_float3<I,F,U,S>& a, const f_float3<I,F,U,S>& b)
{
    a.x -= b.x;
    a.y -= b.y;
    a.z -= b.z;
}


template <int I, int F, typename U, typename S, typename T> 
__forceinline__ __device__ void operator-=(f_float3<I,F,U,S>& a, const T b)
{
    a.x -= b;
    a.y -= b;
    a.z -= b;
}


////////////////////////////////////////////////////////////////////
// MULTIPLICATION
////////////////////////////////////////////////////////////////////

// FIXED POINT MULTIPLICATION
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I,F,U,S> operator*(const f_float3<I,F,U,S>& a, const f_float3<I,F,U,S>& b)
{
    return f_float3<I,F,U,S>(
        a.x * b.x,
        a.y * b.y,
        a.z * b.z
    );
}

template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I1,F1,U,S> multiply(const f_float3<I1,F1,U,S>& a, const f_float3<I2,F2,U,S>& b)
{
    return f_float3<I1,F1,U,S>(
        multiply( a.x, b.x ),
        multiply( a.y, b.y ),
        multiply( a.z, b.z )
    );
}

template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I1,F1,U,S> multiply(const f_float3<I1,F1,U,S>& a, const f_float<I2,F2,U,S>& b)
{
    return f_float3<I1,F1,U,S>(
        multiply( a.x, b ),
        multiply( a.y, b ),
        multiply( a.z, b )
    );
}


template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I1,F1,U,S> multiply(const f_float<I1,F1,U,S>& a, const f_float3<I2,F2,U,S>& b)
{
    return f_float3<I1,F1,U,S>(
        multiply( a, b.x ),
        multiply( a, b.y ),
        multiply( a, b.z )
    );
}


template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I1,F1,U,S> multiply_to(f_float3<I2,F2,U,S> const& a, f_float3<I2,F2,U,S> const& b)
{
    return f_float3<I1,F1,U,S>(
        multiply_to<I1,F1>( a.x, b.x ),
        multiply_to<I1,F1>( a.y, b.y ),
        multiply_to<I1,F1>( a.z, b.z )
    );
}


// INTEGER/FLOAT MULTIPLICATION
template <int I, int F, typename U, typename S>
__forceinline__ __device__ struct f_float3<I,F,U,S> operator*(const f_float3<I,F,U,S>& a, const float b)
{
    return f_float3<I,F,U,S>(
        a.x * b,
        a.y * b,
        a.z * b
    );
}


template <int I, int F, typename U, typename S>
__forceinline__ __device__ struct f_float3<I,F,U,S> operator*(const float a, const f_float3<I,F,U,S>& b)
{
    return f_float3<I,F,U,S>(
        a * b.x,
        a * b.y,
        a * b.z
    );
}


template <int I, int F, typename U, typename S>
__forceinline__ __device__ struct f_float3<I,F,U,S> operator*(const f_float3<I,F,U,S>& a, const f_float<I,F,U,S> b)
{
    return f_float3<I,F,U,S>(
        a.x * b,
        a.y * b,
        a.z * b
    );
}


template <int I, int F, typename U, typename S>
__forceinline__ __device__ struct f_float3<I,F,U,S> operator*(const f_float<I,F,U,S> a, const f_float3<I,F,U,S>& b)
{
    return f_float3<I,F,U,S>(
        a * b.x,
        a * b.y,
        a * b.z
    );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator*=(f_float3<I,F,U,S>& a, const f_float3<I,F,U,S>& b)
{
    a.x *= b.x;
    a.y *= b.y;
    a.z *= b.z;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator*=(f_float3<I,F,U,S>& a, const float b)
{
    a.x *= b;
    a.y *= b;
    a.z *= b;
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator*=(f_float3<I,F,U,S>& a, const f_float<I,F,U,S> b)
{
    a.x *= b;
    a.y *= b;
    a.z *= b;
}


////////////////////////////////////////////////////////////////////
// DIVISON, DON'T USE WHENEVER POSSIBLE!
////////////////////////////////////////////////////////////////////

// FIXED POINT DIVISON
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I,F,U,S> operator/(const f_float3<I,F,U,S>& a, const f_float3<I,F,U,S>& b)
{
    return f_float3<I,F,U,S>(
        a.x / b.x,
        a.y / b.y,
        a.z / b.z
    );
}


// INTEGER/FLOAT DIVISON
template <int I, int F, typename U, typename S, typename T>
__forceinline__ __device__ struct f_float3<I,F,U,S> operator/(const f_float3<I,F,U,S>& a, const T b)
{
    return f_float3<I,F,U,S>(
        a.x / b,
        a.y / b,
        a.z / b
    );
}


template <int I, int F, typename U, typename S, typename T>
__forceinline__ __device__ struct f_float3<I,F,U,S> operator/(const T a, const f_float3<I,F,U,S>& b)
{
    return f_float3<I,F,U,S>(
        a / b.x,
        a / b.y,
        a / b.z
    );
}

template <int I, int F, typename U, typename S> 
__forceinline__ __device__ void operator/=(f_float3<I,F,U,S>& a, const f_float3<I,F,U,S>& b)
{
    a.x /= b.x;
    a.y /= b.y;
    a.z /= b.z;
}


template <int I, int F, typename U, typename S, typename T> 
__forceinline__ __device__ void operator/=(f_float3<I,F,U,S>& a, const T b)
{
    a.x /= b;
    a.y /= b;
    a.z /= b;
}


////////////////////////////////////////////////////////////////////
// ADDITIONAL UTILITIES
////////////////////////////////////////////////////////////////////

template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I,F,U,S> exp(const f_float3<I,F,U,S>& a)
{
    return f_float3<I,F,U,S>(
        exp(a.x),
        exp(a.y),
        exp(a.z)
    );
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float3<I,F,U,S> expf(const f_float3<I,F,U,S>& a)
{
    return exp(a);
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> dot(f_float3<I,F,U,S> const& a, f_float3<I,F,U,S> const& b)
{
    return (a.x * b.x) + (a.y * b.y) + (a.z * b.z);
}


template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ __device__ struct f_float<I1,F1,U,S> dot(f_float3<I1,F1,U,S> const& a, f_float3<I2,F2,U,S> const& b)
{
    return multiply(a.x, b.x) + multiply(a.y, b.y) + multiply(a.z, b.z);
}


template <int I, int F, typename U, typename S> 
__forceinline__ __device__ struct f_float<I,F,U,S> dot(f_float3<I,F,U,S> const& a, float3 const& b)
{
    f_float3<I,F,U,S> _b(b);
    return dot(a, _b);
}

/**
 * @brief custom function that preserves precision during operation
 * 
 * @tparam I 
 * @tparam F 
 * @tparam U 
 * @tparam S 
 * @param a 
 * @param b 
 * @param multiplier 
 * @return __forceinline__ __device__ 
 */
template <int I, int F, typename U, typename S> 
__forceinline__ __device__ f_float3<I,F,U,S> subtract_and_multiply( f_float3<I,F,U,S> a, f_float3<I,F,U,S> b, long long multiplier)
{
    return f_float3<I,F,U,S>(
        subtract_and_multiply(a.x, b.x, multiplier),
        subtract_and_multiply(a.y, b.y, multiplier),
        subtract_and_multiply(a.z, b.z, multiplier)
    );
}


/**
 * @brief dot function that changes the precision level of the final output.
 *  Useful if it's known that the dot product will return very big or very small 
 *  values
 * 
 * @tparam I1 New Integer Precision
 * @tparam F1 New Fraction Precision
 * @tparam I2 old Integer precision
 * @tparam F2 old Fraction precision
 * @tparam U datatype of unsigned integer
 * @tparam S datatype of signed integer
 * @param a 
 * @param b 
 * @return f_float in new specified precision
 */
template <int I1, int F1, int I2, int F2, typename U, typename S> 
__forceinline__ __device__ struct f_float<I1,F1,U,S> dot(f_float3<I2,F2,U,S> const& a, f_float3<I2,F2,U,S> const& b)
{
    return multiply_to<I1,F1>(a.x, b.x) + multiply_to<I1,F1>(a.y, b.y) + multiply_to<I1,F1>(a.z, b.z);
}