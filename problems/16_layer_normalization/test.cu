#include "harness.h"

extern "C" void solve(const float* input,
                      const float* weight,
                      const float* bias,
                      float* output,
                      int N, int C, float eps);

static void ref_layernorm(const std::vector<float>& input,
                          const std::vector<float>& weight,
                          const std::vector<float>& bias,
                          std::vector<float>& out,
                          int N, int C, float eps) {
    for (int n = 0; n < N; ++n) {
        const float* x = &input[static_cast<size_t>(n) * C];
        float* y = &out[static_cast<size_t>(n) * C];

        double sum = 0.0;
        for (int c = 0; c < C; ++c) sum += static_cast<double>(x[c]);
        double mean = sum / static_cast<double>(C);

        double var_sum = 0.0;
        for (int c = 0; c < C; ++c) {
            double diff = static_cast<double>(x[c]) - mean;
            var_sum += diff * diff;
        }
        double inv_std = 1.0 / std::sqrt(var_sum / static_cast<double>(C) + static_cast<double>(eps));

        for (int c = 0; c < C; ++c) {
            y[c] = static_cast<float>(static_cast<double>(weight[c]) * (static_cast<double>(x[c]) - mean) * inv_std +
                                      static_cast<double>(bias[c]));
        }
    }
}

static bool run_example() {
    int N = 2, C = 4;
    float eps = 1e-5f;
    std::vector<float> h_in = {
        1.0f, 2.0f, 3.0f, 4.0f,
        2.0f, 2.0f, 2.0f, 2.0f,
    };
    std::vector<float> h_weight = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> h_bias   = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> h_out(N * C, 0.0f), h_ref(N * C, 0.0f);

    ref_layernorm(h_in, h_weight, h_bias, h_ref, N, C, eps);

    float *d_in = nullptr, *d_weight = nullptr, *d_bias = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * h_in.size()));
    CUDA_CHECK(cudaMalloc(&d_weight, sizeof(float) * C));
    CUDA_CHECK(cudaMalloc(&d_bias, sizeof(float) * C));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * h_out.size()));

    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * h_in.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, h_weight.data(), sizeof(float) * C, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), sizeof(float) * C, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0x7f, sizeof(float) * h_out.size()));

    solve(d_in, d_weight, d_bias, d_out, N, C, eps);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * h_out.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_weight));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test("Example (N=2, C=4)", h_out.data(), h_ref.data(), h_out.size(), 1e-4f, 1e-4f);
}

static bool run_case(const std::string& name, int N, int C, float lo, float hi, uint32_t seed) {
    float eps = 1e-5f;
    size_t total = static_cast<size_t>(N) * C;
    std::vector<float> h_in(total), h_weight(C), h_bias(C), h_out(total, 0.0f), h_ref(total, 0.0f);

    leetgpu::fill_random(h_in, lo, hi, seed);
    leetgpu::fill_random(h_weight, 0.1f, 10.0f, seed + 1);
    leetgpu::fill_random(h_bias, -10.0f, 10.0f, seed + 2);

    ref_layernorm(h_in, h_weight, h_bias, h_ref, N, C, eps);

    float *d_in = nullptr, *d_weight = nullptr, *d_bias = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * total));
    CUDA_CHECK(cudaMalloc(&d_weight, sizeof(float) * C));
    CUDA_CHECK(cudaMalloc(&d_bias, sizeof(float) * C));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * total));

    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * total, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, h_weight.data(), sizeof(float) * C, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), sizeof(float) * C, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0x7f, sizeof(float) * total));

    solve(d_in, d_weight, d_bias, d_out, N, C, eps);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * total, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_weight));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test(name, h_out.data(), h_ref.data(), total, 1e-3f, 1e-4f);
}

static void run_bench_case(const std::string& name, int N, int C, const leetgpu::RunConfig& cfg) {
    float eps = 1e-5f;
    size_t total = static_cast<size_t>(N) * C;
    std::vector<float> h_in(total), h_weight(C), h_bias(C);
    leetgpu::fill_random(h_in, -100.0f, 100.0f, 42);
    leetgpu::fill_random(h_weight, 0.1f, 10.0f, 43);
    leetgpu::fill_random(h_bias, -10.0f, 10.0f, 44);

    float *d_in = nullptr, *d_weight = nullptr, *d_bias = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * total));
    CUDA_CHECK(cudaMalloc(&d_weight, sizeof(float) * C));
    CUDA_CHECK(cudaMalloc(&d_bias, sizeof(float) * C));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * total));

    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * total, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, h_weight.data(), sizeof(float) * C, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), sizeof(float) * C, cudaMemcpyHostToDevice));

    // Minimum traffic: read input (N*C) + write output (N*C) + read weight & bias (2*C)
    double bytes = (2.0 * static_cast<double>(total) + 2.0 * static_cast<double>(C)) * sizeof(float);
    leetgpu::run_benchmark(
        name,
        [&]() { solve(d_in, d_weight, d_bias, d_out, N, C, eps); },
        cfg, bytes, 0.0);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_weight));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool ok = true;
    if (cfg.run_test) {
        std::printf("\n=== Correctness Tests (Layer Normalization) ===\n");
        ok &= run_example();
        ok &= run_case("N=1, C=1", 1, 1, -100.0f, 100.0f, 1);
        ok &= run_case("N=3, C=3 (unaligned)", 3, 3, -100.0f, 100.0f, 2);
        ok &= run_case("N=16, C=257 (large offset)", 16, 257, 95.0f, 100.0f, 3);
        ok &= run_case("N=64, C=512", 64, 512, -100.0f, 100.0f, 4);
        ok &= run_case("N=64, C=1027 (non-pow2)", 64, 1027, -100.0f, 100.0f, 5);
        ok &= run_case("N=128, C=4096", 128, 4096, -100.0f, 100.0f, 6);
        std::printf("\n%s\n\n", ok ? "All tests PASSED!" : "Some tests FAILED!");
        if (!ok) return 1;
    }

    if (cfg.run_bench) {
        std::printf("\n=== Benchmarks (Layer Normalization) ===\n");
        run_bench_case("N=65536, C=512 (LeetGPU)", 65536, 512,  cfg);
        run_bench_case("N=16384, C=1024",          16384, 1024, cfg);
        run_bench_case("N=8192,  C=4096",          8192,  4096, cfg);
        run_bench_case("N=16384, C=4096",          16384, 4096, cfg);
        std::printf("\n");
    }
    return 0;
}
