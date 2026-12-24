# 13. Fused MoE SwiGLU Layer

**Difficulty:** Hard  
**Reference:** [LeetGPU - Fused MoE SwiGLU Layer](https://leetgpu.com/challenges)

## Problem Description

Implement the end-to-end expert computation of a **Mixture-of-Experts SwiGLU Feed-Forward Layer** (as used in Mixtral, DeepSeek-V3, and Qwen-MoE).

Given:
- `hidden_states`: `[num_tokens, hidden_dim]`
- `routing_weights`: `[num_tokens, top_k]`
- `selected_experts`: `[num_tokens, top_k]` (expert IDs in `[0, num_experts)`)
- Per-expert SwiGLU projection weights (row-major):
  - `w_gate`: `[num_experts, hidden_dim, inter_dim]`
  - `w_up`:   `[num_experts, hidden_dim, inter_dim]`
  - `w_down`: `[num_experts, inter_dim, hidden_dim]`

Compute `output` of shape `[num_tokens, hidden_dim]` where for each token $t \in [0, \text{num\_tokens})$:

$$\text{output}[t] = \sum_{k=0}^{\text{top\_k}-1} w_{t,k} \cdot \left(\left(\text{SiLU}\!\left(x_t W_{\text{gate}}^{(e_{t,k})}\right) \odot \left(x_t W_{\text{up}}^{(e_{t,k})}\right)\right) W_{\text{down}}^{(e_{t,k})}\right)$$

where $\text{SiLU}(z) = \frac{z}{1 + e^{-z}}$, $e_{t,k} = \text{selected\_experts}[t, k]$, and $w_{t,k} = \text{routing\_weights}[t, k]$.

## Function Signature

```cuda
// All pointer arguments are device pointers
// hidden_states:    [num_tokens, hidden_dim]
// routing_weights:  [num_tokens, top_k]
// selected_experts: [num_tokens, top_k]
// w_gate:           [num_experts, hidden_dim, inter_dim]
// w_up:             [num_experts, hidden_dim, inter_dim]
// w_down:           [num_experts, inter_dim, hidden_dim]
// output:           [num_tokens, hidden_dim]
extern "C" void solve(const float* hidden_states,
                      const float* routing_weights,
                      const int* selected_experts,
                      const float* w_gate,
                      const float* w_up,
                      const float* w_down,
                      float* output,
                      int num_tokens, int hidden_dim, int inter_dim,
                      int num_experts, int top_k);
```

## Constraints

- `1 <= num_tokens <= 8,192`
- `1 <= hidden_dim, inter_dim <= 4,096`
- `1 <= top_k <= num_experts <= 64`
- `output` is **not** guaranteed to be zero-initialized before `solve()` is called.

## Optimization Ideas

- Combine **Token Dispatch** -> **Grouped GEMM (gate + up fused with SiLU*up)** -> **Grouped GEMM (down)** -> **Weighted Combine / Unpermute**
- Fuse `SiLU(x @ W_gate) * (x @ W_up)` in the epilogue of the first Grouped GEMM to avoid writing intermediate `gate` and `up` tensors to global memory
- Reuse workspace buffers or minimize intermediate allocations
