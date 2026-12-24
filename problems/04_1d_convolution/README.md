# 04. 1D Convolution

**Difficulty:** Easy  
**Reference:** [LeetGPU - 1D Convolution](https://leetgpu.com/challenges/1d-convolution)

## Problem Description

Implement a CUDA program that performs a **valid** 1D convolution (cross-correlation) of a 1D input array with a 1D kernel.

Given an `input` array of length `input_size` and a `kernel` array of length `kernel_size`, compute `output` of length `output_size = input_size - kernel_size + 1`:

$$\text{output}[i] = \sum_{j=0}^{\text{kernel\_size}-1} \text{input}[i + j] \cdot \text{kernel}[j]$$

for $0 \le i < \text{output\_size}$.

## Function Signature

```cuda
// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_size, int kernel_size);
```

## Example

```
Input:  input = [1.0, 2.0, 3.0, 4.0, 5.0], kernel = [1.0, 0.0, -1.0]
        input_size = 5, kernel_size = 3
Output: output = [-2.0, -2.0, -2.0]
```

## Constraints

- `1 <= input_size <= 10,000,000`
- `1 <= kernel_size <= 2047`
- `kernel_size <= input_size`

## Optimization Ideas

- Constant memory (`__constant__`) for small/medium kernels
- Shared-memory tiling with halo elements
- Loop unrolling for small kernel sizes
