#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>

#include <cooperative_groups.h>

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

__device__ __forceinline__ E warp_combine(E e) {
    for (int s = 1; s <= 16; s = s << 1) {
        float m = __shfl_xor_sync(0xFFFFFFFF, e.m, s);
        float d = __shfl_xor_sync(0xFFFFFFFF, e.d, s);
        e = combine(e, {m, d});
    }
    return e;
}

namespace cg = cooperative_groups;

__global__ void persistent_softmax(const float * __restrict__ input, 
                                    float * __restrict__ output,
                                    int N,
                                    float * __restrict__ work_space) {
    cg::grid_group cg = cg::this_grid();
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    
    E e;
    for (int i = idx; i < N / 4; i += stride) {
        auto f4 = reinterpret_cast<const float4 *>(input)[i];
        float m4 = fmaxf(fmaxf(f4.x, f4.y), fmaxf(f4.z, f4.w));
        e = combine(e, {f4.x, 1});
        e = combine(e, {f4.y, 1});
        e = combine(e, {f4.z, 1});
        e = combine(e, {f4.w, 1});
    }
    
    if (int reminder = N % 4; reminder and idx == 0) {
       for (int i = N - reminder; i < N; i++)
            e = combine(e, {input[i], 1});
    }

    e = warp_combine(e);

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
        E e = {
            inbound ? local_m[lane_id] : -INFINITY,
            inbound ? local_d[lane_id] : 0,
        };

        e = warp_combine(e);

        if (lane_id == 0) {
            work_space[bid] = e.m;
            work_space[bid + gridDim.x] = e.d;
        }
    }
    cg.sync();

    
    if (bid == 0) {
        E e;
        for (int i = tid; i < gridDim.x; i += blockDim.x) {
            e = combine(e, {work_space[i], work_space[i + gridDim.x]});
        }
        e = warp_combine(e);
        if (lane_id == 0) {
            local_m[warp_id] = e.m;
            local_d[warp_id] = e.d;
        }
        __syncthreads();

        if (warp_id == 0) {
            bool inbound = lane_id < ceil_div(static_cast<int>(blockDim.x), 32);
            E e = {
                inbound ? local_m[lane_id] : -INFINITY,
                inbound ? local_d[lane_id] : 0,
            };
            e = warp_combine(e);
            if (lane_id == 0) {
                work_space[gridDim.x * 2] = e.m;
                work_space[gridDim.x * 2 + 1] = e.d;
            }
        }
    }

    cg.sync();

    float m = work_space[gridDim.x * 2];
    float d = work_space[gridDim.x * 2 + 1];

    float inv_d = 1.0f / d;
    const auto F = [&](float x) {
        return __expf(x - m) * inv_d;
    };

    for (int i = idx; i < N / 4; i += stride) {
        auto * y = reinterpret_cast<float4 *>(output);
        auto x = reinterpret_cast<const float4 *>(input)[i];
        y[i] = make_float4(
            F(x.x), F(x.y), F(x.z), F(x.w)
        );
    }

    if ( int reminder = N % 4; reminder and idx == 0) {
        for (int i = N - reminder; i < N; ++i) {
            output[i] = F(input[i]);
        }
    }
}


// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int num_thread = 256;


    int num_block_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&num_block_per_sm, persistent_softmax, num_thread, 0);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int num_max_block = prop.multiProcessorCount * num_block_per_sm;

    dim3 gridDim(num_max_block);
    dim3 blockDim(num_thread);

    float * work_space;
    cudaMalloc(&work_space, sizeof(float) * (num_max_block * 2 + 2));
    void* args[] = { (void*)&input, (void*)&output, (void*)&N, (void*)&work_space };
    cudaLaunchCooperativeKernel((void *)persistent_softmax, gridDim, blockDim, args);
    cudaFree(work_space);
}

