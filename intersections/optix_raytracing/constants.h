/**
 * @file constants.h
 * @author Daniel Kerezsy
 * @brief Constants to be used for the programs, e.g. minimal transmittance value before exit
 * @version 0.1
 * @date 2025-03-11
 * 
 * @copyright Copyright (c) 2025
 * 
 */
#pragma once

#ifndef STABLE_GRADIENT
    #define STABLE_GRADIENT true
#endif

constexpr float SQRT1_2f = 0.70710678118654752440f; /* 1/sqrt(2) */

constexpr float MINIMAL_TRANSMITTANCE_INFERENCE = 0.03;
constexpr float MINIMAL_TRANSMITTANCE_TRAINING = 0.001;
constexpr float LOG_MINIMAL_OPACITY = -4.6051701859880913680359829093687f; // log(0.01)

// to measure tau' we want scale/size to be used as the boundary, which is located at deviation of 1 sigma
// calculated using log(minimal_opacity) - log(density), assume density to be 1
// for 1 sigma we need gaussian(1) to be the tau' boundary = exp(-0.5 * x^2), thus log(exp(-0.5)) = -0.5
constexpr float LOG_TAU_PRIME_BOUNDARY = -0.5f; 

// after a trace buffer has been filled, what offset to add onto the last found distance.  
// this is given in a fixed point representation, and added onto the distance using the integer processor elements.  
// the mantissa of float32 is 23 bit long, so if distance_offset is 1, then 2^-23 = 1.1920928955078125e-07 is added onto the mantissa
// this approach is faster than float addition and doesn't suffer from precision loss (e.g. 4096.f + 0.0001f = 4096, here 4096.f + mantissa_offset = 4096.0005)
constexpr unsigned int DISTANCE_MANTISSA_OFFSET = 1;


// taken from CUDART_INF_F in "math_constants.h"
// These bits are represented as a float is inf 
constexpr unsigned int INFINITY_INT = 0x7F800000U;
// These bits are represented as a float is -inf 
constexpr unsigned int NEG_INFINITY_INT = 0xFF800000U;
