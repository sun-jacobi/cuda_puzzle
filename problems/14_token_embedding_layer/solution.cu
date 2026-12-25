#include <cuda_runtime.h>

// All pointer arguments are device pointers
// token_ids:           [B, T]       (int32)
// position_ids:        [T]          (int32)
// token_embeddings:    [V, D]       (float32)
// position_embeddings: [P, D]       (float32)
// gamma:               [D]          (float32)
// beta:                [D]          (float32)
// output:              [B, T, D]    (float32)
extern "C" void solve(const int* token_ids,
                      const int* position_ids,
                      const float* token_embeddings,
                      const float* position_embeddings,
                      const float* gamma,
                      const float* beta,
                      float* output,
                      int B, int T, int V, int P, int D, float eps) {
    // TODO: Implement Token Embedding + Position Embedding + LayerNorm
}
