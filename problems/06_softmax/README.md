# 06. Softmax

**Difficulty:** Medium  
**Reference:** [LeetGPU - Softmax](https://leetgpu.com/challenges/softmax)

## Problem Description

Implement a CUDA program that computes the **numerically stable Softmax** function on a 1D array of 32-bit floating-point numbers of length `N`:

$$m = \max_{0 \le j < N} x_j, \qquad \text{output}[i] = \frac{e^{x_i - m}}{\sum_{j=0}^{N-1} e^{x_j - m}}$$

## Function Signature

```cuda
// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N);
```

## Example

```
Input:  input = [1.0, 2.0, 3.0], N = 3
Output: output = [0.090031, 0.244728, 0.665241]
```

## Constraints

- `1 <= N <= 50,000,000`
- Input values may be large (e.g. `[-1000, 1000]`), so subtracting the maximum value before `expf()` is required to avoid overflow / NaN.

## Optimization Ideas

- Online Softmax (fuse max and sum-of-exp into a single pass over `input`!)
- Warp shuffle reductions + vectorized `float4` loads/stores
- Avoid unnecessary global memory round-trips
