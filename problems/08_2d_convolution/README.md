# 08. 2D Convolution

**Difficulty:** Medium  
**Reference:** [LeetGPU - 2D Convolution](https://leetgpu.com/challenges/2d-convolution)

## Problem Description

Implement a CUDA program that performs a **valid** 2D convolution (cross-correlation) of a 2D input matrix with a 2D kernel, both stored in row-major order.

Given `input` of shape `(input_rows, input_cols)` and `kernel` of shape `(kernel_rows, kernel_cols)`, compute `output` of shape `(output_rows, output_cols)` where:

- `output_rows = input_rows - kernel_rows + 1`
- `output_cols = input_cols - kernel_cols + 1`

$$\text{output}[r, c] = \sum_{m=0}^{\text{kernel\_rows}-1} \sum_{n=0}^{\text{kernel\_cols}-1} \text{input}[r + m, c + n] \cdot \text{kernel}[m, n]$$

## Function Signature

```cuda
// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_rows, int input_cols,
                      int kernel_rows, int kernel_cols);
```

## Example

```
Input (3 x 3):
  [[1, 2, 3],
   [4, 5, 6],
   [7, 8, 9]]
Kernel (2 x 2):
  [[1, 0],
   [0, 1]]
Output (2 x 2):
  [[6, 8],
   [12, 14]]
```

## Constraints

- `1 <= input_rows, input_cols <= 4096`
- `1 <= kernel_rows, kernel_cols <= 31`
- `kernel_rows <= input_rows`, `kernel_cols <= input_cols`

## Optimization Ideas

- Shared-memory 2D tiling with halo region
- Constant memory (`__constant__`) for the kernel weights
- Register tiling (multiple output pixels per thread)
