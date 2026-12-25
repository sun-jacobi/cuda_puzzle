#include <cuda_runtime.h>

template<typename T>
__device__ __host__ constexpr T ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

template<int BM, int BN, int TM, int TN>
__global__ void transpose(const float* __restrict__ input,
                          float * __restrict__ output,
                          int m, int n) {
    int tid = threadIdx.x;
    int num_tile_m = ceil_div(m, BM);
    int num_tile_n = ceil_div(n, BN);
    __shared__ float shared[BM][BN + 1];
    
    int tile_id = blockIdx.x;
    int tile_m = tile_id / num_tile_n;
    int tile_n = tile_id % num_tile_n;

    static_assert(TN == BN and "Only allow same TN and BN");
    
    // (BM, BN)
    auto *input_tile = &input[tile_m * BM * n + tile_n * BN];
    
    int r = tid / TN;
    int c = tid % TN;

    #pragma unroll
    for (int i = 0; i < ceil_div(BM, TM); i++) {
        int tr = r + i * TM;
        bool inbound = (tile_m * BM + tr < m) and (tile_n * BN + c < n);
        if (inbound) {
            shared[tr][c] = input_tile[tr * n + c];
        }
    }
    __syncthreads();

    r = tid / TM; // (0, TN)
    c = tid % TM; // (0, TM)

    auto * output_tile = &output[tile_n * BN * m + tile_m * BM];
    #pragma unroll
    for (int i = 0; i < ceil_div(BM, TM); i++) {
        int tc = c + i * TM;
        bool inbound = (tile_m * BM + tc < m) and (tile_n * BN + r < n);
        if (inbound) {
            output_tile[r * m + tc] = shared[tc][r];
        }
    }
}

extern "C" void solve(const float* input, float* output, int rows, int cols) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int TM = 8; 
    constexpr int TN = 32; 
    constexpr int num_thread = TM * TN;
    int num_tile_m = ceil_div(rows, BM);
    int num_tile_n = ceil_div(cols, BN);
    int num_block = num_tile_m * num_tile_n;
    auto kernel = transpose<BM, BN, TM, TN>;
    kernel<<<num_block, num_thread>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
