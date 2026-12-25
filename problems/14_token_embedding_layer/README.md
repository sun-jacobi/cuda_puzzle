# 14. Token Embedding Layer

**Difficulty:** Medium  
**Reference:** [LeetGPU - Token Embedding Layer](https://leetgpu.com/challenges/token-embedding-layer)

## Problem Description

Implement the input embedding layer used at the start of Transformer models such as BERT. For each token in a batch, gather a row from `token_embeddings` using `token_ids`, gather a row from `position_embeddings` using `position_ids`, sum the two vectors, and apply **Layer Normalization** with learnable scale (`gamma`) and shift (`beta`) parameters along the embedding dimension `D`.

Formally, for batch index $b \in [0, B)$ and time step $t \in [0, T)$:

$$x_{b,t} = E_{\text{tok}}[\text{token\_ids}[b, t]] + E_{\text{pos}}[\text{position\_ids}[t]] \in \mathbb{R}^{D}$$

$$\mu_{b,t} = \frac{1}{D} \sum_{d=0}^{D-1} x_{b,t,d}, \qquad \sigma^2_{b,t} = \frac{1}{D} \sum_{d=0}^{D-1} (x_{b,t,d} - \mu_{b,t})^2$$

$$\text{output}[b, t, d] = \gamma_d \cdot \frac{x_{b,t,d} - \mu_{b,t}}{\sqrt{\sigma^2_{b,t} + \epsilon}} + \beta_d$$

Note: variance is computed **without** Bessel's correction (divide by `D`, not `D - 1`).

## Function Signature

```cuda
// All pointer arguments are device pointers
// token_ids:           [B, T]       (int32)
// position_ids:        [T]          (int32)
// token_embeddings:    [V, D]       (float32)
// position_embeddings: [P, D]       (float32)
// gamma:               [D]          (float32)
// beta:                [D]          (float32)
// output:              [B, T, D]    (float32)
extern "C" void solve(const int* token_ids,
                      const int* position_ids,
                      const float* token_embeddings,
                      const float* position_embeddings,
                      const float* gamma,
                      const float* beta,
                      float* output,
                      int B, int T, int V, int P, int D, float eps);
```

## Example 1

```
Input:  B = 1, T = 2, V = 3, P = 2, D = 4, eps = 1e-5
        token_ids           = [[2, 0]]
        position_ids        = [0, 1]
        token_embeddings    = [[ 1.0,  2.0,  3.0,  4.0],
                               [ 0.0,  1.0,  0.0, -1.0],
                               [ 2.0,  0.0, -2.0,  0.0]]
        position_embeddings = [[ 0.0,  0.0,  0.0,  0.0],
                               [ 1.0,  0.0, -1.0,  0.0]]
        gamma = [1.0, 1.0, 1.0, 1.0]
        beta  = [0.0, 0.0, 0.0, 0.0]

Output: output = [[[ 1.4142,  0.0000, -1.4142,  0.0000],
                   [-0.5773, -0.5773, -0.5773,  1.7320]]]
```

## Constraints

- `1 <= B <= 64`
- `1 <= T <= 1,024`
- `1 <= V <= 50,000`
- `1 <= P <= 4,096`
- `1 <= D <= 1,024`
- `0 <= token_ids < V`, `0 <= position_ids < P`
- `eps = 1e-5`
- Performance is measured with `B = 32, T = 512, V = 30,000, P = 2,048, D = 768`.

## Optimization Ideas

- Since `D <= 1024`, assign **1 block (or 1 warp / multi-warp)** per `(b, t)` token and keep the summed embedding vector `x[0..D-1]` entirely in **registers** (no global memory round-trip for LayerNorm!)
- Use vectorized `float4` loads/stores when `D % 4 == 0` (e.g. `D = 768 = 192 * 4`: 192 threads × 1 `float4` per thread, or 1 warp × 6 `float4` per thread!)
- Single-pass Welford's algorithm or `E[x^2] - E[x]^2` with warp shuffle (`__shfl_xor_sync`) reductions
- Notice `position_embeddings[position_ids[t]]`, `gamma`, and `beta` are shared across all `B` batches for the same time step `t` — processing multiple batches for the same `t` or relying on L2 cache maximizes reuse!
