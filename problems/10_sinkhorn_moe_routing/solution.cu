#include <cuda_runtime.h>

// logits, output are device pointers
// logits: [T, E] (row-major)
// output: [T, E] (row-major)
extern "C" void solve(const float* logits, float* output, int T, int E, int n_iters) {
    // TODO: Implement Sinkhorn-Knopp MoE routing
    // 1. K_ij = exp(logits[i, j] - row_max[i])
    // 2. Initialize c[j] = 1.0f for j in [0, E)
    // 3. Repeat n_iters times:
    //      r[i] = 1.0f / sum_j(K_ij * c[j])
    //      c[j] = (T / E) / sum_i(K_ij * r[i])
    // 4. output[i, j] = r[i] * K_ij * c[j]
}
