# 05. Reduction

**Difficulty:** Medium  
**Reference:** [LeetGPU - Reduction](https://leetgpu.com/challenges/reduction)

## Problem Description

Implement a CUDA program that computes the sum of all elements in a 1D array of 32-bit floating-point numbers and stores the scalar result at `output[0]`:

$$\text{output}[0] = \sum_{i=0}^{N-1} \text{input}[i]$$

## Function Signature

```cuda
// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N);
```

## Example

```
Input:  input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], N = 8
Output: output = [36.0]
```

## Constraints

- `1 <= N <= 100,000,000`
- `input` has `N` elements; `output` is a device pointer with space for at least 1 float.
- Note: `output[0]` is **not** guaranteed to be zero-initialized before `solve()` is called! (If you use `atomicAdd`, make sure to zero `output` first.)

## Optimization Ideas

- Warp-level reduction using `__shfl_down_sync`
- Vectorized loads (`float4`) with grid-stride loop
- Two-stage reduction or `atomicAdd` once per block
