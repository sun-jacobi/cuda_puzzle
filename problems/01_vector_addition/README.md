# 01. Vector Addition

**Difficulty:** Easy  
**Reference:** [LeetGPU - Vector Addition](https://leetgpu.com/challenges/vector-addition)

## Problem Description

Implement a CUDA program that performs element-wise addition of two 32-bit floating-point vectors `A` and `B` of length `N`, storing the result in vector `C`:

$$C[i] = A[i] + B[i], \quad 0 \le i < N$$

## Function Signature

```cuda
// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N);
```

## Examples

**Example 1:**
```
Input:  A = [1.0, 2.0, 3.0, 4.0], B = [5.0, 6.0, 7.0, 8.0], N = 4
Output: C = [6.0, 8.0, 10.0, 12.0]
```

**Example 2:**
```
Input:  A = [1.5, 1.5, 1.5], B = [2.3, 2.3, 2.3], N = 3
Output: C = [3.8, 3.8, 3.8]
```

## Constraints

- `1 <= N <= 100,000,000`
- `A`, `B`, and `C` are 32-bit float arrays already allocated on the GPU.
- Do not modify `A` or `B`.

## Optimization Ideas

- Vectorized memory access (`float4` / 128-bit loads and stores)
- Grid-stride loop & tuning block size
- Compare achieved bandwidth against your GPU's peak HBM bandwidth (`--flush-l2`)
