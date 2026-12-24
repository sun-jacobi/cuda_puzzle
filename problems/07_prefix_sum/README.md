# 07. Prefix Sum (Inclusive Scan)

**Difficulty:** Medium  
**Reference:** [LeetGPU - Prefix Sum](https://leetgpu.com/challenges/prefix-sum)

## Problem Description

Implement a CUDA program that computes the **inclusive prefix sum** (cumulative sum) of a 1D array of 32-bit floating-point numbers:

$$\text{output}[i] = \sum_{j=0}^{i} \text{input}[j], \quad 0 \le i < N$$

## Function Signature

```cuda
// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N);
```

## Example

```
Input:  input = [1.0, 2.0, 3.0, 4.0], N = 4
Output: output = [1.0, 3.0, 6.0, 10.0]
```

## Constraints

- `1 <= N <= 50,000,000`
- `input` and `output` are non-overlapping device pointers.

## Optimization Ideas

- Block-level Blelloch / Kogge-Stone scan in shared memory (or warp-level `__shfl_up_sync`)
- Hierarchical multi-block scan (scan blocks -> scan block sums -> add offsets)
- Single-pass Decoupled Look-back (Merrill & Garland) for peak memory bandwidth
