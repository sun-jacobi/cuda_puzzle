#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>

template<typename T>
__device__ __host__ T ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

struct E {
    float m = -INFINITY;
    float d = 0;
};

__device__  __forceinline__ E combine(E a, E b) {
    if (a.m == -INFINITY) return b;
    if (b.m == -INFINITY) return a;

    float m = max(a.m, b.m);
    float d = a.d * __expf(a.m - m) + b.d * __expf(b.m - m);
    
    return {m, d};
}



__global__ void k1(const float* __restrict__ input, 
                         float* __restrict__ partial_m,
                         float* __restrict__ partial_d,
                        int N) {
    
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    E e;
    for (int i = idx; i < N; i += stride) {
        e = combine(e, {input[i], 1});
    }

    for (int s = 1; s <= 16; s = s << 1) {
        float tmp_d = __shfl_xor_sync(0xFFFFFFFF, e.d, s);
        float tmp_m = __shfl_xor_sync(0xFFFFFFFF, e.m, s);
        e = combine(e, {tmp_m, tmp_d});
    }

    __shared__ float local_d[32];
    __shared__  float local_m[32];
    int lane_id = tid % 32;
    int warp_id = tid / 32;
    if (lane_id == 0) {
        local_d[warp_id] = e.d;
        local_m[warp_id] = e.m;
    }
    __syncthreads();

    if (warp_id == 0) {
        bool inbound = (lane_id < (blockDim.x / 32));
        float d = inbound ? local_d[lane_id] : 0.0f;
        float m = inbound ? local_m[lane_id] : -INFINITY;
        E e = {m, d};
        for (int s = 1; s <= 16; s = s << 1) {
            float tmp_d = __shfl_xor_sync(0xFFFFFFFF, e.d, s);
            float tmp_m = __shfl_xor_sync(0xFFFFFFFF, e.m, s);
            e = combine(e, {tmp_m, tmp_d});
        }
        if (lane_id == 0) {
            partial_d[bid] = e.d;
            partial_m[bid] = e.m;
        } 
    }
}

__global__ void k2(const float* __restrict__ partial_m, 
                  const float * __restrict__ partial_d,
                  float * __restrict__ m_ptr,
                  float * __restrict__ d_ptr,
                  int n) {
    
    int tid = threadIdx.x;
    E e;
    for (int i = tid; i < n; i += blockDim.x) {
        float tmp_m = partial_m[i];
        float tmp_d = partial_d[i];
        e = combine(e, {tmp_m, tmp_d});
    }
    for (int s = 1; s <= 16; s = s = s << 1) {
        float tmp_m = __shfl_xor_sync(0xFFFFFFFF, e.m, s);
        float tmp_d = __shfl_xor_sync(0xFFFFFFFF, e.d, s);
        e = combine(e, {tmp_m, tmp_d});
    }
    __syncthreads();
    
    __shared__ float local_m[32];
    __shared__ float local_d[32];

    int lane_id = tid % 32;
    int warp_id = tid / 32;
    if (lane_id == 0) {
        local_m[warp_id] = e.m;
        local_d[warp_id] = e.d;
    }
    __syncthreads();

    if (warp_id == 0) {
        bool inbound = lane_id < (blockDim.x / 32);
        float m = inbound ? local_m[lane_id] : -INFINITY;
        float d = inbound ? local_d[lane_id] : 0.0f;

        E e = {m, d};
        
        for (int s = 1; s <= 16; s = s << 1) {
            float tmp_m = __shfl_xor_sync(0xFFFFFFFF, e.m, s);
            float tmp_d = __shfl_xor_sync(0xFFFFFFFF, e.d, s);
            e = combine(e, {tmp_m, tmp_d});
        }

        if (lane_id == 0) {
            *m_ptr = e.m; 
            *d_ptr = e.d;
        }
    }
}

__global__ void k3(const float* __restrict__ input, 
                    float *m_ptr,
                    float *d_ptr,
                    float* __restrict__ output, int N) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    float d = *d_ptr;
    float m = *m_ptr;
    auto F = [&](float a) {
            return __expf(a - m) / d;
        };
    for (int i = idx; i < N / 4; i += stride) {
        auto * y = reinterpret_cast<float4 *>(output);
        auto  x = reinterpret_cast<const float4 *>(input)[i];
        y[i] = make_float4(
            F(x.x), F(x.y), F(x.z), F(x.w)
        );
    }
    int reminder = N % 4;
    if (reminder and idx == 0) {
        for (int i = N - reminder; i < N; i++)
            output[i] = F(input[i]);
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int num_thread = 256;
    int num_block = min(1024, ceil_div(N, num_thread));
    float *partial_d, *partial_m, *m, *d;
    cudaMalloc(&partial_d, sizeof(float) * num_block);
    cudaMalloc(&partial_m, sizeof(float) * num_block);
    cudaMalloc(&d, sizeof(float));
    cudaMalloc(&m, sizeof(float));
    k1<<<num_block, num_thread>>>(input, partial_m, partial_d, N);
    k2<<<1, num_thread>>>(partial_m, partial_d, m, d, num_block);
    k3<<<ceil_div(num_block, 4), num_thread>>>(input, m, d, output, N);
    cudaFree(partial_d);
    cudaFree(partial_m);
    cudaFree(d);
    cudaFree(m);
    cudaDeviceSynchronize();
}

