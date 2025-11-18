#ifndef BUFFER_SIZE
    #error Be sure to define BUFFER_SIZE before including this file!
#endif

#pragma once

// NOTE the same could probably be been done using constexpr while being more readable
/* MACROS FOR LESS BOILERPLATE CODE, THIS IS EXTREMLY UGLY BUT WORKS AND MAKES THE INSERTION LOOP EASIER */
#define GET_ID( i )                 GET_ID_(i)
#define GET_ID_( i )                optixGetPayload_ ## i()
#define SET_ID( i, v )              SET_ID_(i, v)
#define SET_ID_( i, v )             optixSetPayload_ ## i( (unsigned int) v)
// converts to/from float implicitly
// for distances the offset will be looked up in the boilerplate macros!!
#define __INDEX_T( i )              __INDEX_T_( BUFFER_SIZE, i )
#define __INDEX_T_( b_size, i )     __INDEX_T__( b_size, i )
#define __INDEX_T__( b_size, i )    BUFFER_SIZE_ ## b_size ## _ ## i

#define GET_T( i )                  GET_T_( __INDEX_T(i) )
#define GET_T_( i )                 GET_T__( i )
#define GET_T__( i )                __int_as_float( optixGetPayload_ ## i() )

#define SET_T( i, v )               SET_T_( __INDEX_T(i), v )
#define SET_T_( i, v )              SET_T__( i, v )
#define SET_T__( i, v )             optixSetPayload_ ## i( __float_as_int(v) )


/* Boilerplate Macros, for all possible (allowed) BUFFER_SIZES (1 <-> 16) translate to Distance Payload 
 * Created with python:
 *  for b_size in range(1, 17):
 *      for i in range(b_size):
 *          print( f"#define BUFFER_SIZE_{b_size}_{i}\t{b_size + i}" )
 */
#define BUFFER_SIZE_1_0	    1
#define BUFFER_SIZE_2_0	    2
#define BUFFER_SIZE_2_1	    3
#define BUFFER_SIZE_3_0	    3
#define BUFFER_SIZE_3_1	    4
#define BUFFER_SIZE_3_2	    5
#define BUFFER_SIZE_4_0	    4
#define BUFFER_SIZE_4_1	    5
#define BUFFER_SIZE_4_2	    6
#define BUFFER_SIZE_4_3	    7
#define BUFFER_SIZE_5_0	    5
#define BUFFER_SIZE_5_1	    6
#define BUFFER_SIZE_5_2	    7
#define BUFFER_SIZE_5_3	    8
#define BUFFER_SIZE_5_4	    9
#define BUFFER_SIZE_6_0	    6
#define BUFFER_SIZE_6_1	    7
#define BUFFER_SIZE_6_2	    8
#define BUFFER_SIZE_6_3	    9
#define BUFFER_SIZE_6_4	    10
#define BUFFER_SIZE_6_5	    11
#define BUFFER_SIZE_7_0	    7
#define BUFFER_SIZE_7_1	    8
#define BUFFER_SIZE_7_2	    9
#define BUFFER_SIZE_7_3	    10
#define BUFFER_SIZE_7_4	    11
#define BUFFER_SIZE_7_5	    12
#define BUFFER_SIZE_7_6	    13
#define BUFFER_SIZE_8_0	    8
#define BUFFER_SIZE_8_1	    9
#define BUFFER_SIZE_8_2	    10
#define BUFFER_SIZE_8_3	    11
#define BUFFER_SIZE_8_4	    12
#define BUFFER_SIZE_8_5	    13
#define BUFFER_SIZE_8_6	    14
#define BUFFER_SIZE_8_7	    15
#define BUFFER_SIZE_9_0	    9
#define BUFFER_SIZE_9_1	    10
#define BUFFER_SIZE_9_2	    11
#define BUFFER_SIZE_9_3	    12
#define BUFFER_SIZE_9_4	    13
#define BUFFER_SIZE_9_5	    14
#define BUFFER_SIZE_9_6	    15
#define BUFFER_SIZE_9_7	    16
#define BUFFER_SIZE_9_8	    17
#define BUFFER_SIZE_10_0	10
#define BUFFER_SIZE_10_1	11
#define BUFFER_SIZE_10_2	12
#define BUFFER_SIZE_10_3	13
#define BUFFER_SIZE_10_4	14
#define BUFFER_SIZE_10_5	15
#define BUFFER_SIZE_10_6	16
#define BUFFER_SIZE_10_7	17
#define BUFFER_SIZE_10_8	18
#define BUFFER_SIZE_10_9	19
#define BUFFER_SIZE_11_0	11
#define BUFFER_SIZE_11_1	12
#define BUFFER_SIZE_11_2	13
#define BUFFER_SIZE_11_3	14
#define BUFFER_SIZE_11_4	15
#define BUFFER_SIZE_11_5	16
#define BUFFER_SIZE_11_6	17
#define BUFFER_SIZE_11_7	18
#define BUFFER_SIZE_11_8	19
#define BUFFER_SIZE_11_9	20
#define BUFFER_SIZE_11_10	21
#define BUFFER_SIZE_12_0	12
#define BUFFER_SIZE_12_1	13
#define BUFFER_SIZE_12_2	14
#define BUFFER_SIZE_12_3	15
#define BUFFER_SIZE_12_4	16
#define BUFFER_SIZE_12_5	17
#define BUFFER_SIZE_12_6	18
#define BUFFER_SIZE_12_7	19
#define BUFFER_SIZE_12_8	20
#define BUFFER_SIZE_12_9	21
#define BUFFER_SIZE_12_10	22
#define BUFFER_SIZE_12_11	23
#define BUFFER_SIZE_13_0	13
#define BUFFER_SIZE_13_1	14
#define BUFFER_SIZE_13_2	15
#define BUFFER_SIZE_13_3	16
#define BUFFER_SIZE_13_4	17
#define BUFFER_SIZE_13_5	18
#define BUFFER_SIZE_13_6	19
#define BUFFER_SIZE_13_7	20
#define BUFFER_SIZE_13_8	21
#define BUFFER_SIZE_13_9	22
#define BUFFER_SIZE_13_10	23
#define BUFFER_SIZE_13_11	24
#define BUFFER_SIZE_13_12	25
#define BUFFER_SIZE_14_0	14
#define BUFFER_SIZE_14_1	15
#define BUFFER_SIZE_14_2	16
#define BUFFER_SIZE_14_3	17
#define BUFFER_SIZE_14_4	18
#define BUFFER_SIZE_14_5	19
#define BUFFER_SIZE_14_6	20
#define BUFFER_SIZE_14_7	21
#define BUFFER_SIZE_14_8	22
#define BUFFER_SIZE_14_9	23
#define BUFFER_SIZE_14_10	24
#define BUFFER_SIZE_14_11	25
#define BUFFER_SIZE_14_12	26
#define BUFFER_SIZE_14_13	27
#define BUFFER_SIZE_15_0	15
#define BUFFER_SIZE_15_1	16
#define BUFFER_SIZE_15_2	17
#define BUFFER_SIZE_15_3	18
#define BUFFER_SIZE_15_4	19
#define BUFFER_SIZE_15_5	20
#define BUFFER_SIZE_15_6	21
#define BUFFER_SIZE_15_7	22
#define BUFFER_SIZE_15_8	23
#define BUFFER_SIZE_15_9	24
#define BUFFER_SIZE_15_10	25
#define BUFFER_SIZE_15_11	26
#define BUFFER_SIZE_15_12	27
#define BUFFER_SIZE_15_13	28
#define BUFFER_SIZE_15_14	29
#define BUFFER_SIZE_16_0	16
#define BUFFER_SIZE_16_1	17
#define BUFFER_SIZE_16_2	18
#define BUFFER_SIZE_16_3	19
#define BUFFER_SIZE_16_4	20
#define BUFFER_SIZE_16_5	21
#define BUFFER_SIZE_16_6	22
#define BUFFER_SIZE_16_7	23
#define BUFFER_SIZE_16_8	24
#define BUFFER_SIZE_16_9	25
#define BUFFER_SIZE_16_10	26
#define BUFFER_SIZE_16_11	27
#define BUFFER_SIZE_16_12	28
#define BUFFER_SIZE_16_13	29
#define BUFFER_SIZE_16_14	30
#define BUFFER_SIZE_16_15	31

/* Used in the insertion loop to access last entry of BUFFER */
#ifdef BUFFER_SIZE
    #if BUFFER_SIZE == 1
        #define LAST_BUFFER_INDEX 0
    #endif
    #if BUFFER_SIZE == 2
        #define LAST_BUFFER_INDEX 1
    #endif
    #if BUFFER_SIZE == 3
        #define LAST_BUFFER_INDEX 2
    #endif
    #if BUFFER_SIZE == 4
        #define LAST_BUFFER_INDEX 3
    #endif
    #if BUFFER_SIZE == 5
        #define LAST_BUFFER_INDEX 4
    #endif
    #if BUFFER_SIZE == 6
        #define LAST_BUFFER_INDEX 5
    #endif
    #if BUFFER_SIZE == 7
        #define LAST_BUFFER_INDEX 6
    #endif
    #if BUFFER_SIZE == 8
        #define LAST_BUFFER_INDEX 7
    #endif
    #if BUFFER_SIZE == 9
        #define LAST_BUFFER_INDEX 8
    #endif
    #if BUFFER_SIZE == 10
        #define LAST_BUFFER_INDEX 9
    #endif
    #if BUFFER_SIZE == 11
        #define LAST_BUFFER_INDEX 10
    #endif
    #if BUFFER_SIZE == 12
        #define LAST_BUFFER_INDEX 11
    #endif
    #if BUFFER_SIZE == 13
        #define LAST_BUFFER_INDEX 12
    #endif
    #if BUFFER_SIZE == 14
        #define LAST_BUFFER_INDEX 13
    #endif
    #if BUFFER_SIZE == 15
        #define LAST_BUFFER_INDEX 14
    #endif
    #if BUFFER_SIZE == 16
        #define LAST_BUFFER_INDEX 15
    #endif
#endif