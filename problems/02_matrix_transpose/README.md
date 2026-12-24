# 02. Matrix Transpose

**Difficulty:** Easy  
**Reference:** [LeetGPU - Matrix Transpose](https://leetgpu.com/challenges/matrix-transpose)

## Problem Description

Write a CUDA program that transposes a 2D matrix of 32-bit floating-point numbers stored in row-major order.

Given an input matrix of dimensions `rows x cols`, produce an output matrix of dimensions `cols x rows` such that:

$$\text{output}[c \cdot \text{rows} + r] = \text{input}[r \cdot \text{cols} + c]$$

for all $0 \le r < \text{rows}$ and $0 \le c < \text{cols}$.

## Function Signature

```cuda
// input, output are device pointers
extern "C" void solve(const float* input, float* output, int rows, int cols);
```

## Example

```
Input (2 x 3):
  [[1.0, 2.0, 3.0],
   [4.0, 5.0, 6.0]]

Output (3 x 2):
  [[1.0, 4.0],
   [2.0, 5.0],
   [3.0, 6.0]]
```

## Constraints

- `1 <= rows, cols <= 8192`
- `input` and `output` are non-overlapping device pointers.

## Optimization Ideas

- Shared-memory tiling (`TILE_DIM x TILE_DIM`) for coalesced global reads AND writes
- Padding shared memory (`tile[TILE_DIM][TILE_DIM + 1]`) to eliminate bank conflicts
- Multiple elements per thread (`BLOCK_ROWS = 8`, `TILE_DIM = 32`)
