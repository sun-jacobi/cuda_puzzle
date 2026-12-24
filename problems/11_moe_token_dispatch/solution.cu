#include <cuda_runtime.h>

// All pointer arguments are device pointers
// tokens:            [num_tokens, hidden_dim]
// selected_experts:  [num_tokens, top_k]
// dispatched_tokens: [num_tokens * top_k, hidden_dim]
// expert_offsets:    [num_experts + 1]
// token_map:         [num_tokens * top_k]
extern "C" void solve(const float* tokens, const int* selected_experts,
                      float* dispatched_tokens, int* expert_offsets, int* token_map,
                      int num_tokens, int hidden_dim, int num_experts, int top_k) {
    // TODO: Implement MoE Token Dispatch
}
