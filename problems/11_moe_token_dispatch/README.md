# 11. MoE Token Dispatch

**Difficulty:** Medium  
**Reference:** [LeetGPU - MoE Token Dispatch](https://leetgpu.com/challenges/moe-token-dispatch)

## Problem Description

In Mixture-of-Experts (MoE) neural networks, a router assigns each input token to one of `E` expert networks. Before those experts can execute in parallel, tokens must be dispatched: reorganized from their original sequence order into contiguous per-expert buffers.

Given `T` tokens `x` of feature dimension `D` and their expert assignments `expert_idx` of length `T`, fill each expert's slice of `dispatched_x` (shape `[E, capacity, D]`) with the tokens routed to that expert, **preserving the original token order** (ascending token index) within each expert's group, and write the number of tokens routed to each expert into `token_counts` (shape `[E]`).

For each expert `e` in `[0, E)`:
- `token_counts[e]` = number of tokens `t` with `expert_idx[t] == e`.
- `dispatched_x[e, :token_counts[e], :]` contains exactly the tokens assigned to expert `e`, in ascending order of their original token index `t`.
- Entries at positions `token_counts[e]` and beyond may be left untouched / zero.

## Function Signature

```cuda
// All pointer arguments are device pointers
// x:            [T, D]            (float32)
// expert_idx:   [T]               (int32, values in [0, E - 1])
// dispatched_x: [E, capacity, D]  (float32)
// token_counts: [E]               (int32)
extern "C" void solve(const float* x, const int* expert_idx,
                      float* dispatched_x, int* token_counts,
                      int T, int D, int E, int capacity);
```

## Example

```
Input:  T = 4, D = 3, E = 2, capacity = 4
        x          = [[x0], [x1], [x2], [x3]]
        expert_idx = [0, 1, 0, 1]

Output: token_counts = [2, 2]
        dispatched_x[0, 0..1, :] = [x0, x2]  (original order preserved!)
        dispatched_x[1, 0..1, :] = [x1, x3]
```

## Constraints

- `1 <= T <= 65,536`
- `1 <= D <= 2,048`
- `2 <= E <= 64`
- `capacity = T` (always sufficient for any routing assignment)
- All values in `expert_idx` are in `[0, E - 1]`
- `x` and `dispatched_x` are `float32`; `expert_idx` and `token_counts` are `int32`
- Performance is measured with `T = 16,384, D = 512, E = 8`

## Optimization Ideas

- **Two-phase stable dispatch**:
  1. Compute per-token slot index `slot[t]` (number of earlier tokens `t' < t` assigned to the same expert `expert_idx[t]`) via block-level histogram + prefix sum over `E <= 64` experts (fast in shared memory!).
  2. Coalesced vectorized `float4` copy of row `x[t, :]` to `dispatched_x[e, slot[t], :]` (e.g. 1 warp or block per token).
- Do **not** zero out the entire `dispatched_x` buffer (`[E, T, D]` is `E`× larger than `x`!) — only write the `T` active rows!
