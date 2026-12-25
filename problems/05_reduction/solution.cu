#include <cuda_runtime.h>

template<typename T>
__host__ __device__ constexpr T ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

__device__ __forceinline__ float warp_reduce(float value) {
    #pragma unroll
    for (int s = 1; s <= 16; s = s << 1) {
        value += __shfl_xor_sync(0xFFFFFFFF, value, s);
    }
    return value;
}

__device__ float block_reduce(float value) {
    __shared__ float work_space[32];
    value = warp_reduce(value);
    int tid = threadIdx.x;
    int lane_id = tid % 32; 
    int warp_id = tid / 32;
    if (lane_id == 0) {
        work_space[warp_id] = value;
    }
    __syncthreads();
    if (warp_id == 0) {
        bool inbound = lane_id < ceil_div(static_cast<int>(blockDim.x), 32);
        value = inbound ? work_space[lane_id] : 0.0f;
        value = warp_reduce(value);
    }
    return value;
}

__global__ void k1(const float* __restrict__ input,
                             int N, 
                             float* __restrict__ work_space) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    
    float sum = 0.0f;
    for (int i = idx; i < N / 4; i += stride) {
        float4 tmp = reinterpret_cast<const float4 *>(input)[i];
        sum += tmp.x;
        sum += tmp.y;
        sum += tmp.z;
        sum += tmp.w;
    }
    int reminder = N % 4;
    if (reminder != 0 and idx == 0) {
        for (int i = N - reminder; i < N; i++)
            sum += input[i];
    }
    sum = block_reduce(sum);
    if (tid == 0) {
        work_space[bid] = sum;
    }
}

__global__ void k2(const float* __restrict__ work_space, int num_block, float * __restrict__ output) {

    float sum = 0.0f;
    
    for (int i = threadIdx.x; i < num_block / 4; i += blockDim.x) {
        float4 tmp = reinterpret_cast<const float4 *>(work_space)[i];
        sum += tmp.x;
        sum += tmp.y;
        sum += tmp.z;
        sum += tmp.w;
    }
    
    int reminder = num_block % 4;
    if (reminder != 0 and threadIdx.x == 0) {
        #pragma unroll
        for (int i = num_block - reminder; i < num_block; i++)
            sum += work_space[i];
    }
    
    sum = block_reduce(sum);
    if (threadIdx.x == 0)
        *output = sum;
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    constexpr int num_thread = 256;
    int num_block = min(1024, ceil_div(N, num_thread));
    float * work_space;
    cudaMalloc(&work_space, sizeof(float) * num_block);
    k1<<<num_block, num_thread>>>(input, N, work_space);
    k2<<<1, 256>>>(work_space, num_block, output);
    cudaFree(work_space);
    cudaDeviceSynchronize();
}
