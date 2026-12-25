# 10. Sinkhorn MoE Routing

**Difficulty:** Medium  
**Reference:** [LeetGPU - Sinkhorn MoE Routing](https://leetgpu.com/challenges/sinkhorn-moe-routing)

## Problem Description

Implement **Sinkhorn-Knopp balanced routing** for a Mixture-of-Experts (MoE) layer, the load-balancing router used by Megatron-LM's `sinkhorn` router type and BASE layers.

Given router `logits` of shape `(T, E)` for `T` tokens and `E` experts, compute a balanced assignment matrix `output` of shape `(T, E)` in which every token (row) distributes a total mass of `1` and every expert (column) receives a total mass of `T / E`. Run **exactly** `n_iters` alternating row/column scaling iterations. All values are 32-bit floating-point numbers.

### Algorithm

Let $K_{ij} = \exp(\text{logits}[i, j])$ (shifting a row of `logits` by a per-row constant such as $-\max_j \text{logits}[i, j]$ does not change the result; a per-column shift **does** change the result).

Initialize $c_j = 1$ for every expert $j \in [0, E)$.

Repeat **exactly** `n_iters` times, always updating $r$ first and then $c$:

1. Row scaling (each token's mass $\to 1$):
   $$r_i = \frac{1}{\sum_{j=0}^{E-1} K_{ij} \, c_j}, \quad 0 \le i < T$$
2. Column scaling (each expert's load $\to T / E$):
   $$c_j = \frac{T / E}{\sum_{i=0}^{T-1} K_{ij} \, r_i}, \quad 0 \le j < E$$

After the last iteration, using the final $r$ and $c$ (**do not** recompute $r$ after the last $c$ update):

$$\text{output}[i, j] = r_i \cdot K_{ij} \cdot c_j$$

so every column of `output` sums to $T / E$.

## Function Signature

```cuda
// logits, output are device pointers
// logits: [T, E] (row-major)
// output: [T, E] (row-major)
extern "C" void solve(const float* logits, float* output, int T, int E, int n_iters);
```

## Implementation Requirements

- Use only native CUDA features (no external libraries).
- The `solve` function signature must remain unchanged.
- The final result must be stored in `output`; it is **not** zero-initialized, so every element must be written.
- Always run **exactly** `n_iters` iterations (do not stop early on convergence).

## Constraints

- `1 <= T <= 1,048,576`
- `1 <= E <= 256`
- `1 <= n_iters <= 50`
- All tensors are `float32` and row-major.
- Values of `logits` are in `[-10, 10]`.
- Performance is measured with `T = 524,288, E = 128, n_iters = 20`.

## Optimization Ideas

- Notice you never need to store $r_i$ in global memory! Within each iteration, $r_i = 1 / \sum_j K_{ij} c_j$ can be computed on the fly per row $i$ and immediately accumulated into the column sums $\sum_i K_{ij} r_i$!
- Since $E \le 256$, $c[0..E-1]$ fits entirely in shared memory / registers.
- Precompute and cache $K_{ij} = \exp(\text{logits}[i, j] - m_i)$ in `output` (or recompute vs cache trade-off) to avoid repeating `expf` 20 times.
- Use cooperative grid sync (`cg::this_grid().sync()`) or persistent blocks to keep `c` hot across iterations.
