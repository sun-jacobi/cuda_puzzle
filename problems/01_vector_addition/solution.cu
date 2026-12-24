#include <cuda_runtime.h>

__global__ void vector_add(const float* __restrict__ A, 
                           const float* __restrict__ B,
                           float* __restrict__ C, int N) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = blockDim.x * bid + tid;
    int stride = gridDim.x * blockDim.x;
    
    for (int i = idx; i < N / 4; i += stride) {
        const auto a = reinterpret_cast<const float4 *>(A)[i];
        const auto b = reinterpret_cast<const float4 *>(B)[i];
        reinterpret_cast<float4 *>(C)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }

    int reminder = N % 4;
    if (reminder != 0 and idx == 0) {
        for (int i = N - reminder; i < N; i++)
            C[i] = A[i] + B[i];
    }

}


extern "C" void solve(const float* A, const float* B, float* C, int N) {
    auto block_size = 256;
    auto num_blocks = (N + block_size - 1) / block_size;
    vector_add<<<num_blocks, block_size>>>(A, B, C, N);
}
