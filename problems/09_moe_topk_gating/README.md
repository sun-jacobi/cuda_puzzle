# 09. MoE Top-K Gating

**Difficulty:** Medium  
**Reference:** [LeetGPU - MoE Top-K Gating](https://leetgpu.com/challenges)

## Problem Description

Implement the **Top-K Gating** router for a Mixture-of-Experts (MoE) layer (as used in Mixtral, DeepSeek, Qwen-MoE, etc.).

Given router `logits` of shape `[num_tokens, num_experts]`, for each token $t \in [0, \text{num\_tokens})$:

1. Select the `top_k` experts with the highest logit values in row $t$, ordered from **largest to smallest** logit (tie-break by smaller expert index).
2. Store the selected expert indices in `selected_experts[t, 0..top_k-1]`.
3. Compute the numerically stable **Softmax** over those `top_k` selected logits and store the normalized weights in `routing_weights[t, 0..top_k-1]`:

$$m = \max_{0 \le j < K} l_{i_j}, \qquad w_j = \frac{e^{l_{i_j} - m}}{\sum_{r=0}^{K-1} e^{l_{i_r} - m}}$$

## Function Signature

```cuda
// logits, routing_weights, selected_experts are device pointers
// logits:           [num_tokens, num_experts]
// routing_weights:  [num_tokens, top_k]
// selected_experts: [num_tokens, top_k]
extern "C" void solve(const float* logits, float* routing_weights, int* selected_experts,
                      int num_tokens, int num_experts, int top_k);
```

## Example

```
Input:
  logits (2 x 4) = [[1.0, 3.0, 2.0, 0.5],
                    [0.0, -1.0, 2.0, 2.5]]
  top_k = 2

Output:
  selected_experts = [[1, 2],
                      [3, 2]]
  routing_weights  = [[0.731059, 0.268941],
                      [0.622459, 0.377541]]
```

## Constraints

- `1 <= num_tokens <= 131,072`
- `1 <= top_k <= num_experts <= 256`
- All pointers are device pointers.

## Optimization Ideas

- One warp (or sub-warp) per token for `num_experts <= 256` using `__shfl_xor_sync` / `__shfl_down_sync`
- Register-based top-K insertion for small `top_k` (`K = 2, 4, 8`)
- Vectorized `float4` loads of `logits`
