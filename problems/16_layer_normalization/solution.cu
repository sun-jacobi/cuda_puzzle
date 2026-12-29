#include <cuda_runtime.h>

template<typename T, typename F>
__host__ __device__ F ceil_div(T a, F b) {
    return (static_cast<F>(a) + b - 1) / b;
}


__device__ __forceinline__ float warp_reduce(float value) {
    #pragma unroll
    for (int s = 1; s <= 16; s = s << 1)
        value += __shfl_xor_sync(0xFFFFFFFF, value, s);
    return value;
}

__device__ __forceinline__ float block_reduce(float value) {
    value = warp_reduce(value);
    __shared__ float sum[32];
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    if (lane_id == 0)
        sum[warp_id] = value;

    __syncthreads();

    if (warp_id == 0) {
        bool inbound = lane_id < blockDim.x / 32;
        value = inbound ? sum[lane_id] : 0.0f;
        value = warp_reduce(value);
    }

    return value;
}


template<int BS>
__global__ void layernorm(const float* __restrict__ input,
                          const float* __restrict__ weight,
                          const float* __restrict__ bias,
                          float* __restrict__ output, 
                          int N, int C, float eps) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = gridDim.x;
    const float inv_C = 1.0f / static_cast<float>(C);

    __shared__ float shared_mu;
    __shared__ float shared_d;

    constexpr int K = 16;
    
    for (int i = bid; i < N; i += stride) { 
        float tmp_mu = 0.0f;
        float accum[16];

        #pragma unroll
        for (int k = 0; k < K; k++) {
            int j = k * BS + tid;
            bool inbound = j < C;
            accum[k] = inbound ? input[i * C + j] : 0.0f;
        }

        #pragma unroll
        for (int k = 0; k < K; k++) {
            int j = k * BS + tid;
            bool inbound = j < C;
            float x = inbound ? accum[k] : 0.0f;
            tmp_mu += x;
        }

        tmp_mu = block_reduce(tmp_mu);
            
        if (tid == 0) {
            shared_mu = tmp_mu * inv_C; 
        }
        __syncthreads();
        
        const float mu = shared_mu;
        float tmp_sigma = 0.0f;

        #pragma unroll
        for (int k = 0; k < K; k++) {
            int j = k * BS + tid;
            bool inbound = j < C;
            float x = inbound ? accum[k] - mu : 0.0f;
            tmp_sigma += x * x;
        }
        tmp_sigma = block_reduce(tmp_sigma);
        if (tid == 0) {
            shared_d = rsqrtf(tmp_sigma * inv_C + eps);
        }
        __syncthreads();
        
        const float d = shared_d;

        #pragma unroll
        for (int k = 0; k < K; k++) {
            int j = k * BS + tid;
            if (j < C) {
                float x = accum[k];
                output[i * C + j] = weight[j] * (x - mu) * d + bias[j];
            }
        }
    }
}

// input, weight, bias, output are device pointers
extern "C" void solve(const float* input, const float* weight, const float* bias, float* output,
                      int N, int C, float eps) {
   constexpr int num_thread = 256;
   const int num_block = min(1056, N);

   layernorm<num_thread><<<num_block, num_thread>>>(input, weight, bias, output, N, C, eps);
   cudaDeviceSynchronize();
}

