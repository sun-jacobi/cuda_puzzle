# 16. Layer Normalization

**Difficulty:** Medium  
**Reference:** [LeetGPU - Layer Normalization](https://leetgpu.com/challenges/layer-normalization)

## Problem Description

Implement the forward pass of **Layer Normalization** for a 2D input tensor of shape `[N, C]`, where `N` is the batch size and `C` is the number of features. Normalize each sample independently across its `C` features, then apply learnable scale (`weight`) and shift (`bias`) parameters.

For each sample $n \in [0, N)$:

$$\mu_n = \frac{1}{C} \sum_{c=0}^{C-1} x_{n,c}, \qquad \sigma^2_n = \frac{1}{C} \sum_{c=0}^{C-1} (x_{n,c} - \mu_n)^2$$

$$\text{output}[n, c] = \text{weight}[c] \cdot \frac{x_{n,c} - \mu_n}{\sqrt{\sigma^2_n + \epsilon}} + \text{bias}[c]$$

- Statistics are reduced along the feature axis (`C`), never across rows.
- `weight` and `bias` are per-feature (`[C]`), shared by every row.
- Variance is computed **without** Bessel's correction (divide by `C`, not `C - 1`).

## Function Signature

```cuda
// All pointer arguments are device pointers
// input:  [N, C]  (float32, row-major)
// weight: [C]     (float32)
// bias:   [C]     (float32)
// output: [N, C]  (float32, row-major)
extern "C" void solve(const float* input,
                      const float* weight,
                      const float* bias,
                      float* output,
                      int N, int C, float eps);
```

## Constraints

- `1 <= N <= 65,536`
- `1 <= C <= 4,096`
- `eps = 1e-5`
- Input values are in `[-100.0, 100.0]`
- Weight values are in `[0.1, 10.0]`
- Bias values are in `[-10.0, 10.0]`
- External libraries are not permitted; the `solve` signature must remain unchanged
- Performance is measured with **`N = 65,536, C = 512`**

## Optimization Ideas

- **Bandwidth bound** (`N=65536, C=512` ≈ 268 MB read+write): goal is to read `input` from GMEM **once** and approach HBM3e peak (~4+ TB/s on GH200).
- **1 Warp per Row** for small/medium `C` (e.g. `C = 512`): each thread holds `512 / 32 = 16` floats (`4 × float4`) in registers — zero shared memory, zero `__syncthreads()`, pure `__shfl_xor_sync` warp reduction!
- **Multi-warp / Block per Row** for large `C` (up to `4096`): vectorize with `float4` (`LDG.128` / `STG.128`) and keep the row in registers or SMEM.
- Use **Welford** or shifted two-pass (`x - mean`) in registers for numerical stability across `[-100, 100]`.
