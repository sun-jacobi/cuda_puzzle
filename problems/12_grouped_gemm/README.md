# 12. Grouped GEMM

**Difficulty:** Medium  
**Reference:** [LeetGPU - Grouped GEMM](https://leetgpu.com/challenges)

## Problem Description

Implement **Grouped General Matrix Multiplication (Grouped GEMM)**, the core compute primitive for executing Mixture-of-Experts (MoE) layers efficiently on GPUs.

Given:
- `A` of shape `[M_total, K]`, containing `num_groups` contiguous row groups packed along the row dimension.
- `group_offsets` of shape `[num_groups + 1]`, where group $g \in [0, \text{num\_groups})$ occupies rows `[group_offsets[g], group_offsets[g + 1])` (with `group_offsets[0] == 0` and `group_offsets[num_groups] == M_total`). A group may be empty (`M_g == 0`).
- `B` of shape `[num_groups, K, N]`, containing one `K x N` weight matrix $B_g$ per group in row-major order.

Compute `C` of shape `[M_total, N]` such that for every group $g$:

$$C_g = A_g \times B_g \quad \text{where } A_g \in \mathbb{R}^{M_g \times K},\ B_g \in \mathbb{R}^{K \times N},\ C_g \in \mathbb{R}^{M_g \times N}$$

## Function Signature

```cuda
// A, B, C, group_offsets are device pointers
// A:             [M_total, K]
// B:             [num_groups, K, N]
// C:             [M_total, N]
// group_offsets: [num_groups + 1]
extern "C" void solve(const float* A, const float* B, float* C, const int* group_offsets,
                      int num_groups, int K, int N);
```

## Constraints

- `1 <= num_groups <= 256`
- `0 <= M_g <= 4096` (some groups may have `M_g == 0`)
- `1 <= K, N <= 8192`
- All pointers are device pointers.

## Optimization Ideas

- Single-launch persistent tile scheduler across all groups (avoid launching `num_groups` separate kernels!)
- Binary search or precomputed tile-to-group mapping
- Shared-memory + 2D register tiling (`BM x BN x BK`) with `float4` vectorized loads
- Double buffering / `cp.async`
