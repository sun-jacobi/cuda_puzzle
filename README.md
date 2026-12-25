# Local LeetGPU Environment

本地 CUDA 刷题与 Benchmark 环境，风格与 [LeetGPU](https://leetgpu.com/challenges) 一致：
每个题目一个独立文件夹，包含 `README.md`（题目说明）、`solution.cu`（你只需要实现 `extern "C" void solve(...)`）和 `test.cu`（正确性测试 + CUDA Event 性能测试）。

## 目录结构

```text
.
├── leetgpu                  # 一键编译 / 测试 / benchmark / 新建题目的 CLI 工具
├── common/
│   └── harness.h            # 公共测试框架（CUDA_CHECK、精度校验、L2 flush、计时统计）
└── problems/
    ├── 01_vector_addition/
    │   ├── README.md        # 题目描述、函数签名、样例与优化思路
    │   ├── solution.cu      # 你的实现（只需写 extern "C" void solve(...)）
    │   └── test.cu          # 正确性测试 + benchmark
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
    └── 15_histogramming/
```

## 快速开始

```bash
# 查看所有题目
./leetgpu list

# 只跑正确性测试（支持文件夹名、编号前缀或关键词模糊匹配）
./leetgpu test 01
./leetgpu test softmax

# 跑正确性测试 + Benchmark（默认 warmup=10, iters=50）
./leetgpu run 01
./leetgpu bench 01 --iters 100 --warmup 20

# 每次迭代前清空 L2 Cache（测冷缓存带宽更真实）
./leetgpu bench 01 --flush-l2

# 跳过正确性检查直接测性能
./leetgpu bench 01 --no-check

# 传递额外 nvcc 编译参数（例如 --use_fast_math 或 -lineinfo）
./leetgpu run 01 --nvcc-flag --use_fast_math

# 快速新建一道自定义题目模板
./leetgpu new 09_rms_norm

# 清理编译产物 (.build/)
./leetgpu clean
```

## 环境变量

- `LEETGPU_ARCH`: 手动指定编译架构（例如 `LEETGPU_ARCH=sm_90`），默认自动通过 `nvidia-smi` 检测当前 GPU 架构。
- `CUDA_VISIBLE_DEVICES`: 指定使用的 GPU 编号。
