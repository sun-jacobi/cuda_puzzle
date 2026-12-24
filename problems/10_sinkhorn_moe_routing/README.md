# 10. Sinkhorn MoE Routing

**Difficulty:** Medium  
**Reference:** [LeetGPU - Sinkhorn MoE Routing](https://leetgpu.com/challenges)

## Problem Description

Implement **Sinkhorn-Knopp balanced routing** for a Mixture-of-Experts (MoE) layer (used in Megatron-LM's load-balanced MoE router).

Given a router score matrix `logits` of shape `[num_tokens, num_experts]`, compute the Sinkhorn-normalized routing matrix `routing_weights` of shape `[num_tokens, num_experts]` as follows:

1. **Numerically stable exponentiation** (row-wise max subtraction):
   $$m_t = \max_{0 \le e < E} \text{logits}[t, e], \qquad P^{(0)}[t, e] = e^{\text{logits}[t, e] - m_t}$$

2. **Alternating row and column normalization** for `num_iters` iterations:
   - Row normalization:
     $$P[t, e] \leftarrow \frac{P[t, e]}{\sum_{j=0}^{E-1} P[t, j] + \epsilon}$$
   - Column normalization:
     $$P[t, e] \leftarrow \frac{P[t, e]}{\sum_{i=0}^{T-1} P[i, e] + \epsilon}$$

3. Store the resulting matrix $P$ in `routing_weights`.

## Function Signature

```cuda
// logits, routing_weights are device pointers
// logits:          [num_tokens, num_experts]
// routing_weights: [num_tokens, num_experts]
extern "C" void solve(const float* logits, float* routing_weights,
                      int num_tokens, int num_experts, int num_iters, float eps);
```

## Constraints

- `1 <= num_tokens <= 32,768`
- `1 <= num_experts <= 128`
- `1 <= num_iters <= 20`
- `eps > 0` (typically `1e-6f`)

## Optimization Ideas

- Keep the matrix in shared memory or L2 when `num_tokens * num_experts` is small
- Fuse row-normalization into a single warp/block reduction per row
- Use block-level column reductions (or cooperative groups) to minimize global memory round-trips across iterations
