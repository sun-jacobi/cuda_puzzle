#include <cuda_runtime.h>
#include <utility>
#include <cstdint>
#include <cassert>

template<typename T, typename F>
__host__ __device__ constexpr F ceil_div(T a, F b) {
    return (static_cast<F>(a) + b - 1) / b;
}

template<int S>
__device__ __forceinline__ void cp_async(void* smem_ptr, const void* gmem_ptr, bool inbound) {
    static_assert(S == 4 or S == 8 or S == 16);
    int src_size = inbound ? S : 0;
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if constexpr (S == 16) {
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], %2, %3;\n"
            :: "r"(smem_addr), "l"(gmem_ptr), "n"(S), "r"(src_size)
        );
    } else {
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], %2, %3;\n"
            :: "r"(smem_addr), "l"(gmem_ptr), "n"(S), "r"(src_size)
        );
    }
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

template<int BM, int BN, int BK, int TM, int TN, int kStages = 2, int kCopyBytes = 4>
__global__ void gemm(const float* __restrict__ A,
                     const float* __restrict__ B,
                     float* __restrict__ C,
                     int M, int N, int K, int num_tiles) {

    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;
    int bid = blockIdx.x;

    const int num_tile_n = ceil_div(N, BN);
    const int num_tile_m = ceil_div(M, BM);
    const int num_tile_k = ceil_div(K, BK);

    static_assert(BM % TM == 0);
    static_assert(BN % TN == 0);

    constexpr int SM = BM / TM;
    constexpr int SN = BN / TN;

    alignas(16) __shared__ float tile_a[kStages][BM][BK];
    alignas(16) __shared__ float tile_b[kStages][BK][BN];

    const int stride = blockDim.x * blockDim.y;
    const int tid = threadIdx.x + blockDim.x * threadIdx.y;

    constexpr int kCopyElements = kCopyBytes / 4;
    constexpr int BKV = BK / kCopyElements;
    constexpr int BNV = BN / kCopyElements;

    for (int tile_id = bid; tile_id < num_tiles; tile_id += gridDim.x) {
        float accum[SM][SN] = {0.0f};
        float reg_a[SM] = {0.0f};
        float reg_b[SN] = {0.0f};
        const int tm = tile_id / num_tile_n;
        const int tn = tile_id % num_tile_n;
        int issue_stage = 0;
        const auto issue_tile = [&](int tk) {
            if (tk < num_tile_k) {
                for (int i = tid; i < BM * BKV; i += stride) {
                    int row = i / BKV;
                    int col = (i % BKV) * kCopyElements;
                    int gr = tm * BM + row;
                    int gc = tk * BK + col;
                    cp_async<kCopyBytes>(&tile_a[issue_stage][row][col],
                                         &A[gr * K + gc], (gr < M and gc < K));
                }
                for (int i = tid; i < BK * BNV; i += stride) {
                    int row = i / BNV;
                    int col = (i % BNV) * kCopyElements;
                    int gr = tk * BK + row;
                    int gc = tn * BN + col;
                    cp_async<kCopyBytes>(&tile_b[issue_stage][row][col], 
                                         &B[gr * N + gc], (gr < K and gc < N));
                }
            }
            cp_async_commit();
            issue_stage += 1;
            if (issue_stage == kStages) issue_stage = 0;
        };

        int compute_stage = 0;
        const auto compute_tile = [&]() {
            const auto &tile_a_stage = tile_a[compute_stage];
            const auto &tile_b_stage = tile_b[compute_stage];

            #pragma unroll
            for (int k = 0; k < BK; k++) {
                #pragma unroll
                for (int i = 0; i < SM; i++) {
                    reg_a[i] = tile_a_stage[tid_y * SM + i][k];
                }

                #pragma unroll
                for (int j = 0; j < SN / 4; j++) {
                    auto tmp = *reinterpret_cast<const float4*>(&tile_b_stage[k][j * TN * 4 + tid_x * 4]);
                    reg_b[j * 4 + 0] = tmp.x;
                    reg_b[j * 4 + 1] = tmp.y;
                    reg_b[j * 4 + 2] = tmp.z;
                    reg_b[j * 4 + 3] = tmp.w;
                }

                if constexpr (SN % 4 != 0) {
                    #pragma unroll
                    for (int j = SN - SN % 4; j < SN; j++) {
                        reg_b[j] = tile_b_stage[k][j * TN + tid_x];
                    }
                }
                    
                #pragma unroll
                for (int i = 0; i < SM; i++) {
                    #pragma unroll
                    for (int j = 0; j < SN; j++)
                        accum[i][j] += reg_a[i] * reg_b[j];
                }
            }

            compute_stage += 1;
            if (compute_stage == kStages) compute_stage = 0;
        };

        #pragma unroll
        for (int tk = 0; tk < kStages - 1; tk++) {
            issue_tile(tk);
        }

        for (int tk = 0; tk < num_tile_k; tk++) {
            issue_tile(tk + kStages - 1); // load next tile
            cp_async_wait<kStages - 1>(); // tk is done
            __syncthreads();
            compute_tile();
            __syncthreads();
        }
        
        if constexpr (kCopyBytes == 16) {
            auto* Cv = reinterpret_cast<float4*>(C);
            #pragma unroll
            for (int i = 0; i < SM; i++) {
                const int gr = tm * BM + tid_y * SM + i;
                #pragma unroll
                for (int j = 0; j < SN / 4; j++) {
                    const int gc = tn * (BN / 4) + j * TN + tid_x;
                    if (gr < M and gc < N / 4)
                        Cv[gr * (N / 4) + gc] = make_float4(accum[i][j * 4 + 0], 
                                                            accum[i][j * 4 + 1],
                                                            accum[i][j * 4 + 2],
                                                            accum[i][j * 4 + 3]);
                }

                if constexpr (SN % 4 != 0) {
                    #pragma unroll
                    for (int j = SN - SN % 4; j < SN; j++) {
                        const int gc = tn * BN + j * TN + tid_x;
                        if (gr < M and gc < N)
                            C[gr * N + gc] = accum[i][j];
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < SM; i++) {
                const int gr = tm * BM + tid_y * SM + i;
                #pragma unroll
                for (int j = 0; j < SN; j++) {
                    const int gc = tn * BN + (j / 4) * TN * 4 + tid_x * 4 + (j % 4);
                    if (gr < M and gc < N) C[gr * N + gc] = accum[i][j];
                }
            }
        }
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    std::swap(N, K);
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int BN = 128;
    constexpr int BM = 128;
    constexpr int BK = 16;

    dim3 blockDim(TN, TM);
    const int num_block_x = ceil_div(N, BN);
    const int num_block_y = ceil_div(M, BM);
    const int num_tiles = num_block_x * num_block_y;

    const int max_sms = []() {
        int sm_count = 0;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
        return sm_count;
    }();

    const int num_block = min(max_sms * 8, num_tiles);
    dim3 gridDim(num_block);
    const bool use_cg = (reinterpret_cast<uintptr_t>(A) % 16 == 0) 
                    and (reinterpret_cast<uintptr_t>(B) % 16 == 0)
                    and (reinterpret_cast<uintptr_t>(C) % 16 == 0)
                    and (K % 4 == 0) and (N % 4 == 0);

    auto kernel = [&]() {
        if (use_cg)
            return gemm<BM, BN, BK, TM, TN, 3, 16>;
        else
            return gemm<BM, BN, BK, TM, TN, 2, 4>;
    }();
    kernel<<<gridDim, blockDim>>>(A, B, C, M, N, K, num_tiles);
    cudaDeviceSynchronize();
}
