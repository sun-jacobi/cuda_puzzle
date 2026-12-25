# 15. Histogramming

**Difficulty:** Medium  
**Reference:** [LeetGPU - Histogramming](https://leetgpu.com/challenges/histogramming)

## Problem Description

Write a GPU program that computes the histogram of an array of 32-bit integers. The histogram counts the number of occurrences of each integer value in the range `[0, num_bins)`.

Given an input array `input` of length `N` and the number of bins `num_bins`, store the counts in `histogram` of length `num_bins`, where `histogram[b]` is the number of indices `i` (`0 <= i < N`) such that `input[i] == b`.

## Function Signature

```cuda
// input, histogram are device pointers
// input:     [N]         (int32, values in [0, num_bins))
// histogram: [num_bins]  (int32)
extern "C" void solve(const int* input, int* histogram, int N, int num_bins);
```

## Examples

**Example 1:**
```
Input:  input = [0, 1, 2, 1, 0], N = 5, num_bins = 3
Output: histogram = [2, 2, 1]
```

**Example 2:**
```
Input:  input = [3, 3, 3, 3], N = 4, num_bins = 5
Output: histogram = [0, 0, 0, 4, 0]
```

## Constraints

- `1 <= N <= 100,000,000`
- `0 <= input[i] < num_bins`
- `1 <= num_bins <= 1024`
- Do not assume `histogram` is pre-zeroed (zero it inside `solve()` before accumulating).
- Performance is measured with `N = 50,000,000, num_bins = 256`.

## Optimization Ideas

- **Privatized shared-memory histograms**: each block accumulates into `__shared__ int s_hist[num_bins]` and merges into global `histogram` once at the end.
- **Multi-copy privatization** (e.g. `R = 4` or `8` copies of `s_hist` in shared memory for `num_bins <= 256`) to drastically reduce shared-memory atomic bank conflicts, especially on skewed inputs.
- **Vectorized `int4` loads** + grid-stride loop to saturate GH200 HBM3e bandwidth (`50M × 4B = 200 MB` -> theoretical lower bound ~0.041 ms, engineering limit ~0.05 ms!).
