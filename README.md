# cutu

A local CUDA kernel practice and benchmarking environment.

Each problem lives in its own folder containing `README.md` (problem specification), `solution.cu` (where you implement `extern "C" void solve(...)`), and `test.cu` (correctness tests + pure GPU kernel benchmarks via CUPTI).

## Directory Structure

```text
.
├── cutu                     # CLI for building, testing, benchmarking, NCU profiling, and scaffolding
├── common/
│   └── harness.h            # Shared test & benchmark harness (CUDA_CHECK, accuracy checks, L2 flush, CUPTI timing)
└── problems/
    ├── 01_vector_addition/
    │   ├── README.md        # Problem description, signature, examples, and optimization ideas
    │   ├── solution.cu      # Your implementation (extern "C" void solve(...))
    │   └── test.cu          # Correctness tests + benchmarks
    ├── 02_matrix_transpose/
    ├── 03_matrix_multiplication/
    ├── 04_1d_convolution/
    ├── 05_reduction/
    ├── 06_softmax/
    ├── 07_prefix_sum/
    ├── 08_2d_convolution/
    ├── 09_moe_topk_gating/
    ├── 10_sinkhorn_moe_routing/
    ├── 11_moe_token_dispatch/
    ├── 12_grouped_gemm/
    ├── 13_fused_moe_swiglu/
    ├── 14_token_embedding_layer/
    ├── 15_histogramming/
    └── 16_layer_normalization/
```

## Quick Start

```bash
# List all problems
./cutu list

# Run correctness tests only (supports folder name, numeric prefix, or keyword)
./cutu test 01
./cutu test softmax

# Run correctness tests + benchmarks (default: warmup=10, iters=50)
./cutu run 01
./cutu bench 01 --iters 100 --warmup 20

# Filter benchmark cases by substring
./cutu bench 03 --case 4096

# Flush L2 cache before each iteration (measure cold-cache bandwidth)
./cutu bench 01 --flush-l2

# Skip correctness checks and run benchmarks directly
./cutu bench 01 --no-check

# Pass extra nvcc flags (e.g., --use_fast_math or --ptxas-options=-v)
./cutu run 01 --nvcc-flag=--use_fast_math

# Profile with Nsight Compute (outputs to .ncu/)
./cutu ncu 03 --case 4096

# Scaffold a new custom problem template
./cutu new 17_rms_norm

# Clean build artifacts (.build/)
./cutu clean
```

## Environment Variables

- `CUTU_ARCH`: Override the target CUDA architecture (e.g. `CUTU_ARCH=sm_90`). Defaults to auto-detection via `nvidia-smi`.
- `CUTU_NCU`: Custom path to the `ncu` (Nsight Compute) binary.
- `CUTU_NO_CUPTI`: Fall back to `cudaEventRecord` timing instead of CUPTI (set automatically during `ncu` runs).
- `CUDA_VISIBLE_DEVICES`: Select which GPU device to use.
