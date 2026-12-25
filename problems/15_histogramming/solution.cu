#include <cuda_runtime.h>


template<typename T, typename F>
__host__ __device__ F ceil_div(T a, F b) {
    return (static_cast<F>(a) + b - 1) / b;
}

__global__ void hist(const int* __restrict__ input, 
                           int* __restrict__ histogram,
                           int N, int num_bins) {
    extern __shared__ int bins[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < num_bins; i += blockDim.x) {
        bins[i] = 0;
    }
    __syncthreads();
    for (int i = idx; i < N / 8; i += stride) {
        int4 v4 = reinterpret_cast<const int4 *>(input)[i * 2];
        int4 w4 = reinterpret_cast<const int4 *>(input)[i * 2 + 1];
        atomicAdd(&bins[v4.x], 1);
        atomicAdd(&bins[v4.y], 1);
        atomicAdd(&bins[v4.z], 1);
        atomicAdd(&bins[v4.w], 1);
        atomicAdd(&bins[w4.x], 1);
        atomicAdd(&bins[w4.y], 1);
        atomicAdd(&bins[w4.z], 1);
        atomicAdd(&bins[w4.w], 1);
        
    }
    int reminder = N % 8;
    if (reminder != 0 and idx == 0) {
        #pragma unroll
        for (int i = N - reminder; i < N; i++) {
            int v = input[i];
            atomicAdd(&bins[v], 1);
        }
    }
    __syncthreads();
    for (int i = tid; i < num_bins; i += blockDim.x) {
        atomicAdd(&histogram[i], bins[i]);
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    int num_thread = 1024;
    int num_block = min(528, ceil_div(N, num_thread));
    int smem_size = sizeof(int) * num_bins;
    cudaMemset(histogram, 0, num_bins * sizeof(int));
    hist<<<num_block, num_thread, smem_size>>>(input, histogram, N, num_bins);
    cudaDeviceSynchronize();
}
