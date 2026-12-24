# 11. MoE Token Dispatch

**Difficulty:** Medium  
**Reference:** [LeetGPU - MoE Token Dispatch](https://leetgpu.com/challenges)

## Problem Description

Implement **MoE Token Dispatch (Permutation)**: gather input tokens into **expert-contiguous** order based on Top-K router assignments so that downstream Grouped GEMM can process each expert's assigned batch contiguously.

Given:
- `tokens` of shape `[num_tokens, hidden_dim]`
- `selected_experts` of shape `[num_tokens, top_k]` where each entry is an expert ID in `[0, num_experts)`

Compute:
1. `expert_offsets` of shape `[num_experts + 1]`: exclusive prefix sum of the number of `(token, k)` pairs routed to each expert, with `expert_offsets[0] = 0` and `expert_offsets[num_experts] = num_tokens * top_k`.
2. `token_map` of shape `[num_tokens * top_k]`: for each dispatched slot $s \in [\text{expert\_offsets}[e], \text{expert\_offsets}[e+1])$, `token_map[s] = t * top_k + k` identifies the original `(t, k)` pair routed to expert $e$.
   - The order of tokens **within the same expert** is arbitrary (so atomic scatter is allowed!).
3. `dispatched_tokens` of shape `[num_tokens * top_k, hidden_dim]`:
   $$\text{dispatched\_tokens}[s, :] = \text{tokens}[\text{token\_map}[s] / \text{top\_k}, :]$$

## Function Signature

```cuda
// All pointer arguments are device pointers
// tokens:            [num_tokens, hidden_dim]
// selected_experts:  [num_tokens, top_k]
// dispatched_tokens: [num_tokens * top_k, hidden_dim]
// expert_offsets:    [num_experts + 1]
// token_map:         [num_tokens * top_k]
extern "C" void solve(const float* tokens, const int* selected_experts,
                      float* dispatched_tokens, int* expert_offsets, int* token_map,
                      int num_tokens, int hidden_dim, int num_experts, int top_k);
```

## Constraints

- `1 <= num_tokens <= 32,768`
- `1 <= hidden_dim <= 8,192`
- `1 <= top_k <= num_experts <= 256`
- Some experts may receive `0` tokens (`expert_offsets[e] == expert_offsets[e + 1]`).

## Optimization Ideas

- Histogram counts in shared memory per block -> prefix sum for `expert_offsets`
- Assign one warp / block per dispatched slot with vectorized `float4` copies of `hidden_dim`
- Avoid atomic contention on `expert_offsets` by separating counting, prefix sum, index scatter, and coalesced token copy
