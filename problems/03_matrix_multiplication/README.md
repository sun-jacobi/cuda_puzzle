# 03. Matrix Multiplication

**Difficulty:** Easy  
**Reference:** [LeetGPU - Matrix Multiplication](https://leetgpu.com/challenges/matrix-multiplication)

## Problem Description

Implement a CUDA program that multiplies two matrices of 32-bit floating-point numbers stored in row-major order:

- Matrix $A$ has dimensions $M \times N$
- Matrix $B$ has dimensions $N \times K$
- Output matrix $C = A \times B$ has dimensions $M \times K$

$$C[r, c] = \sum_{i=0}^{N-1} A[r, i] \cdot B[i, c]$$

## Function Signature

```cuda
// A, B, C are device pointers
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K);
```

## Example

```
Input:
  A (2 x 2) = [[1.0, 2.0], [3.0, 4.0]]
  B (2 x 2) = [[5.0, 6.0], [7.0, 8.0]]
Output:
  C (2 x 2) = [[19.0, 22.0], [43.0, 50.0]]
```

## Constraints

- `1 <= M, N, K <= 8192`
- `A`, `B`, and `C` are row-major 32-bit float arrays on the GPU.

## Optimization Ideas

- Shared-memory tiling (`TILE_SIZE x TILE_SIZE`)
- 2D register blocking (each thread computes a `TM x TN` sub-tile)
- Vectorized loads (`float4`) and double buffering / `cp.async`
- Avoid shared-memory bank conflicts
