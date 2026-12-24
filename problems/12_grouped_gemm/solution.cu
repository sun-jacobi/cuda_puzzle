#include <cuda_runtime.h>

// A, B, C, group_offsets are device pointers
// A:             [M_total, K]
// B:             [num_groups, K, N]
// C:             [M_total, N]
// group_offsets: [num_groups + 1]
extern "C" void solve(const float* A, const float* B, float* C, const int* group_offsets,
                      int num_groups, int K, int N) {
    // TODO: Implement Grouped GEMM
}
