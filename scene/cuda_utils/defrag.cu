/* For different degrees of Spherical Harmonics */
struct __device_builtin__ float8_3
{
    float3 x0, x1, x2;
    float3 x3, x4, x5;
    float3 x6, x7;
};
struct __device_builtin__ float9_3
{
    float3 x0, x1, x2;
    float3 x3, x4, x5;
    float3 x6, x7, x8;
};

struct __device_builtin__ float15_3
{
    float3 x0,  x1,  x2,  x3;
    float3 x4,  x5,  x6,  x7;
    float3 x8,  x9,  x10, x11;
    float3 x12, x13, x14;
};
struct __device_builtin__ float16_3
{
    float3 x0,  x1,  x2,  x3;
    float3 x4,  x5,  x6,  x7;
    float3 x8,  x9,  x10, x11;
    float3 x12, x13, x14, x15;
};


struct __device_builtin__ float24_3
{
    float3 x0,  x1,  x2,  x3,  x4;
    float3 x5,  x6,  x7,  x8,  x9;
    float3 x10, x11, x12, x13, x14;
    float3 x15, x16, x17, x18, x19;
    float3 x20, x21, x22, x23;
};
struct __device_builtin__ float25_3
{
    float3 x0,  x1,  x2,  x3,  x4;
    float3 x5,  x6,  x7,  x8,  x9;
    float3 x10, x11, x12, x13, x14;
    float3 x15, x16, x17, x18, x19;
    float3 x20, x21, x22, x23, x24;
};

typedef signed char int8;

/**
 * @brief Function to be loaded as a RawKernel in cupy, defragments `data` based on empty spaces in `to_delete`.
 * This function should be started with just enough blocks/threads to handle all addresses from `new_size` onward
 * to the maximum data depth, i.e. as many threads as items to be deleted. Use 1 Dimensional Grids/Blocks!
 * 
 * @param data pointer to the data to be defragmented
 * @param data_size int32 defining the size of data BEFORE the defragmentation
 * @param to_delete pointer to the int32 contiguous array with all ids to be removed/defragemented
 * @param delete_size int32 defining the amount of data that is removed
 * @param deletion_mask used as a bool mask, but using bits instead of bools, if 1 then to delete
 * @param cum_mask used as a cumulative mask for indexing without using shared memory and atomic operations
 */
template<typename T>
static __forceinline__ __device__ void defragment(T* const __restrict__ data, int data_size,
                           int* const __restrict__ to_delete, int delete_size,
                           unsigned char* const __restrict__ deletion_mask,
                           unsigned int* const __restrict__ cum_mask)
{
    /*
    There are 3 possible arangements of to_delete:
    1. All to_delete indices are >= new_size. This means no fragmentation would occur and we don't copy anything
    2. All to_delete indices are < new_size. This means all threads are copying and no conflict would occur either.
    3. Some are bigger, some smaller than new_size. This is the problematic part, since it's the most often occuring
    distribution. to_delete HAS to be sorted. 
    */
    // new_size gives the size of `data` AFTER defragmentation. Will be used as offset
    int new_size               = data_size - delete_size;   
    int tid                    = blockDim.x * blockIdx.x + threadIdx.x;

    if (tid < delete_size)
    {
        /* Only threads that can access a to_delete element based on their tid are entering here */
        // checks in bit mask if accessed value is supposed to be deleted
        // bool is_deleted = (bool)( deletion_mask[ (new_size + tid) ] );
        bool is_deleted = (bool)( cum_mask[ tid ] - cum_mask[ tid - 1 ] ); // this assumes that not all elements will be deleted at once
        
        // don't copy value if to be deleted
        if ( !is_deleted )
        {             
            // use prefix sum to subtract indices, no atomic operations at all required, should be faster and can be reused(especially when lots of atomicAdds are required)
            // int replace_index = to_delete[ atomicAdd(write_to, 1) ];
            int replace_index = to_delete[ tid - cum_mask[tid] ];
            data[ replace_index ] = data[ new_size + tid ];
        }
    }
}

extern "C" __global__ void defragment_int8(int8* const __restrict__ data, int data_size,
                                        int* const __restrict__ to_delete, int delete_size,
                                        unsigned char* const __restrict__ deletion_mask,
                                        unsigned int* const __restrict__ cum_mask) 
{ 
    defragment<int8>(data, data_size, to_delete, delete_size, deletion_mask, cum_mask); 
}

extern "C" __global__ void defragment_float(float* const __restrict__ data, int data_size,
                                        int* const __restrict__ to_delete, int delete_size,
                                        unsigned char* const __restrict__ deletion_mask,
                                        unsigned int* const __restrict__ cum_mask) 
{ 
    defragment<float>(data, data_size, to_delete, delete_size, deletion_mask, cum_mask); 
}

extern "C" __global__ void defragment_float3(float3* const __restrict__ data, int data_size,
                                        int* const __restrict__ to_delete, int delete_size,
                                        unsigned char* const __restrict__ deletion_mask,
                                        unsigned int* const __restrict__ cum_mask) 
{ 
    defragment<float3>(data, data_size, to_delete, delete_size, deletion_mask, cum_mask); 
}

extern "C" __global__ void defragment_float4(float4* const __restrict__ data, int data_size,
                                        int* const __restrict__ to_delete, int delete_size,
                                        unsigned char* const __restrict__ deletion_mask,
                                        unsigned int* const __restrict__ cum_mask) 
{ 
    defragment<float4>(data, data_size, to_delete, delete_size, deletion_mask, cum_mask); 
}

/* For different degrees of Spherical Harmonics */
// degree 2
extern "C" __global__ void defragment_float8(float8_3* const __restrict__ data, int data_size,
                                        int* const __restrict__ to_delete, int delete_size,
                                        unsigned char* const __restrict__ deletion_mask,
                                        unsigned int* const __restrict__ cum_mask) 
{ 
    defragment<float8_3>(data, data_size, to_delete, delete_size, deletion_mask, cum_mask); 
}

extern "C" __global__ void defragment_float9(float9_3* const __restrict__ data, int data_size,
                                        int* const __restrict__ to_delete, int delete_size,
                                        unsigned char* const __restrict__ deletion_mask,
                                        unsigned int* const __restrict__ cum_mask) 
{ 
    defragment<float9_3>(data, data_size, to_delete, delete_size, deletion_mask, cum_mask); 
}

// degree 3
extern "C" __global__ void defragment_float15(float15_3* const __restrict__ data, int data_size,
                                        int* const __restrict__ to_delete, int delete_size,
                                        unsigned char* const __restrict__ deletion_mask,
                                        unsigned int* const __restrict__ cum_mask) 
{ 
    defragment<float15_3>(data, data_size, to_delete, delete_size, deletion_mask, cum_mask); 
}

extern "C" __global__ void defragment_float16(float16_3* const __restrict__ data, int data_size,
                                        int* const __restrict__ to_delete, int delete_size,
                                        unsigned char* const __restrict__ deletion_mask,
                                        unsigned int* const __restrict__ cum_mask) 
{ 
    defragment<float16_3>(data, data_size, to_delete, delete_size, deletion_mask, cum_mask); 
}

// degree 4
extern "C" __global__ void defragment_float24(float24_3* const __restrict__ data, int data_size,
                                        int* const __restrict__ to_delete, int delete_size,
                                        unsigned char* const __restrict__ deletion_mask,
                                        unsigned int* const __restrict__ cum_mask) 
{ 
    defragment<float24_3>(data, data_size, to_delete, delete_size, deletion_mask, cum_mask); 
}
extern "C" __global__ void defragment_float25(float25_3* const __restrict__ data, int data_size,
                                        int* const __restrict__ to_delete, int delete_size,
                                        unsigned char* const __restrict__ deletion_mask,
                                        unsigned int* const __restrict__ cum_mask) 
{ 
    defragment<float25_3>(data, data_size, to_delete, delete_size, deletion_mask, cum_mask); 
}