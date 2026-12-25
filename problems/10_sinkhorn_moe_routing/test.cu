#include "harness.h"

extern "C" void solve(const float* logits, float* output, int T, int E, int n_iters);

static void ref_sinkhorn(const std::vector<float>& logits, std::vector<float>& out,
                         int T, int E, int n_iters) {
    std::vector<double> K(static_cast<size_t>(T) * E);
    for (int i = 0; i < T; ++i) {
        double row_max = -1e300;
        for (int j = 0; j < E; ++j) {
            row_max = std::max(row_max, static_cast<double>(logits[static_cast<size_t>(i) * E + j]));
        }
        for (int j = 0; j < E; ++j) {
            K[static_cast<size_t>(i) * E + j] =
                std::exp(static_cast<double>(logits[static_cast<size_t>(i) * E + j]) - row_max);
        }
    }

    std::vector<double> r(T, 1.0);
    std::vector<double> c(E, 1.0);
    double target_col = static_cast<double>(T) / static_cast<double>(E);

    for (int it = 0; it < n_iters; ++it) {
        // 1) r_i = 1 / sum_j (K_ij * c_j)
        for (int i = 0; i < T; ++i) {
            double s = 0.0;
            const double* Ki = &K[static_cast<size_t>(i) * E];
            for (int j = 0; j < E; ++j) {
                s += Ki[j] * c[j];
            }
            r[i] = 1.0 / s;
        }
        // 2) c_j = (T / E) / sum_i (K_ij * r_i)
        std::vector<double> col_sum(E, 0.0);
        for (int i = 0; i < T; ++i) {
            double ri = r[i];
            const double* Ki = &K[static_cast<size_t>(i) * E];
            for (int j = 0; j < E; ++j) {
                col_sum[j] += Ki[j] * ri;
            }
        }
        for (int j = 0; j < E; ++j) {
            c[j] = target_col / col_sum[j];
        }
    }

    // output[i, j] = r_i * K_ij * c_j
    for (int i = 0; i < T; ++i) {
        double ri = r[i];
        const double* Ki = &K[static_cast<size_t>(i) * E];
        for (int j = 0; j < E; ++j) {
            out[static_cast<size_t>(i) * E + j] = static_cast<float>(ri * Ki[j] * c[j]);
        }
    }
}

static bool run_case(const std::string& name, int T, int E, int n_iters, uint32_t seed) {
    size_t n = static_cast<size_t>(T) * E;
    std::vector<float> h_logits(n), h_out(n, 0.0f), h_ref(n, 0.0f);
    leetgpu::fill_random(h_logits, -10.0f, 10.0f, seed);
    ref_sinkhorn(h_logits, h_ref, T, E, n_iters);

    float *d_logits = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * n));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
    // Poison output buffer (not zero-initialized)
    std::vector<float> poison(n, 999.0f);
    CUDA_CHECK(cudaMemcpy(d_out, poison.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

    solve(d_logits, d_out, T, E, n_iters);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test(name, h_out.data(), h_ref.data(), n, 1e-3f, 1e-4f);
}

static void run_bench_case(const std::string& name, int T, int E, int n_iters,
                           const leetgpu::RunConfig& cfg) {
    size_t n = static_cast<size_t>(T) * E;
    std::vector<float> h_logits(n);
    leetgpu::fill_random(h_logits, -10.0f, 10.0f, 42);

    float *d_logits = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * n));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

    // Minimum traffic per iteration if reading K + final write: ~2 * T * E * 4B
    double bytes = 2.0 * sizeof(float) * static_cast<double>(n);
    leetgpu::run_benchmark(
        name, [&]() { solve(d_logits, d_out, T, E, n_iters); }, cfg, bytes, 0.0);

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (Sinkhorn MoE Routing) ===\n");
        all_ok &= run_case("T=4, E=2, iters=1", 4, 2, 1, 1);
        all_ok &= run_case("T=1, E=1, iters=5", 1, 1, 5, 2);
        all_ok &= run_case("T=64, E=8, iters=5", 64, 8, 5, 3);
        all_ok &= run_case("T=257, E=33, iters=10", 257, 33, 10, 4);
        all_ok &= run_case("T=2048, E=128, iters=20", 2048, 128, 20, 5);
        all_ok &= run_case("T=512, E=256, iters=15", 512, 256, 15, 6);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (Sinkhorn MoE Routing) ===\n");
        run_bench_case("T=65536, E=64, iters=20", 65536, 64, 20, cfg);
        run_bench_case("T=524288, E=128, iters=20 (LeetGPU)", 524288, 128, 20, cfg);
    }
    return EXIT_SUCCESS;
}
