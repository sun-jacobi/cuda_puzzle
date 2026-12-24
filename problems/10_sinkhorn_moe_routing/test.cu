#include "harness.h"

extern "C" void solve(const float* logits, float* routing_weights,
                      int num_tokens, int num_experts, int num_iters, float eps);

static void ref_sinkhorn(const std::vector<float>& logits, std::vector<float>& out,
                         int T, int E, int num_iters, float eps) {
    std::vector<double> P(static_cast<size_t>(T) * E);
    for (int t = 0; t < T; ++t) {
        double max_v = -1e300;
        for (int e = 0; e < E; ++e) {
            max_v = std::max(max_v, static_cast<double>(logits[t * E + e]));
        }
        for (int e = 0; e < E; ++e) {
            P[t * E + e] = std::exp(static_cast<double>(logits[t * E + e]) - max_v);
        }
    }

    for (int it = 0; it < num_iters; ++it) {
        // Row normalization
        for (int t = 0; t < T; ++t) {
            double rsum = 0.0;
            for (int e = 0; e < E; ++e) rsum += P[t * E + e];
            double inv = 1.0 / (rsum + static_cast<double>(eps));
            for (int e = 0; e < E; ++e) P[t * E + e] *= inv;
        }
        // Column normalization
        for (int e = 0; e < E; ++e) {
            double csum = 0.0;
            for (int t = 0; t < T; ++t) csum += P[t * E + e];
            double inv = 1.0 / (csum + static_cast<double>(eps));
            for (int t = 0; t < T; ++t) P[t * E + e] *= inv;
        }
    }

    for (size_t i = 0; i < P.size(); ++i) {
        out[i] = static_cast<float>(P[i]);
    }
}

static bool run_case(const std::string& name, int T, int E, int iters, float eps, uint32_t seed) {
    size_t n = static_cast<size_t>(T) * E;
    std::vector<float> h_logits(n), h_out(n, 0.0f), h_ref(n, 0.0f);
    leetgpu::fill_random(h_logits, -3.0f, 3.0f, seed);
    ref_sinkhorn(h_logits, h_ref, T, E, iters, eps);

    float *d_logits = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * n));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

    solve(d_logits, d_out, T, E, iters, eps);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test(name, h_out.data(), h_ref.data(), n, 1e-3f, 1e-4f);
}

static void run_bench_case(const std::string& name, int T, int E, int iters,
                           const leetgpu::RunConfig& cfg) {
    size_t n = static_cast<size_t>(T) * E;
    std::vector<float> h_logits(n);
    leetgpu::fill_random(h_logits, -3.0f, 3.0f, 42);

    float *d_logits = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * n));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

    double bytes = 2.0 * sizeof(float) * static_cast<double>(n);
    leetgpu::run_benchmark(
        name, [&]() { solve(d_logits, d_out, T, E, iters, 1e-6f); }, cfg, bytes, 0.0);

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (Sinkhorn MoE Routing) ===\n");
        all_ok &= run_case("T=8, E=4, iters=3", 8, 4, 3, 1e-6f, 1);
        all_ok &= run_case("T=64, E=8, iters=5", 64, 8, 5, 1e-6f, 2);
        all_ok &= run_case("T=257, E=16, iters=5", 257, 16, 5, 1e-6f, 3);
        all_ok &= run_case("T=1024, E=64, iters=8", 1024, 64, 8, 1e-6f, 4);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (Sinkhorn MoE Routing) ===\n");
        run_bench_case("T=4096, E=8, iters=5", 4096, 8, 5, cfg);
        run_bench_case("T=4096, E=64, iters=5", 4096, 64, 5, cfg);
        run_bench_case("T=16384, E=64, iters=5", 16384, 64, 5, cfg);
    }
    return EXIT_SUCCESS;
}
