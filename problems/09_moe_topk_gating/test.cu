#include "harness.h"

extern "C" void solve(const float* logits, float* routing_weights, int* selected_experts,
                      int num_tokens, int num_experts, int top_k);

static void ref_topk_gating(const std::vector<float>& logits,
                            std::vector<float>& weights,
                            std::vector<int>& indices,
                            int T, int E, int K) {
    std::vector<int> perm(E);
    for (int t = 0; t < T; ++t) {
        std::iota(perm.begin(), perm.end(), 0);
        const float* row = &logits[static_cast<size_t>(t) * E];
        std::partial_sort(perm.begin(), perm.begin() + K, perm.end(), [&](int a, int b) {
            if (row[a] != row[b]) return row[a] > row[b];
            return a < b;
        });

        double max_v = static_cast<double>(row[perm[0]]);
        double sum = 0.0;
        std::vector<double> exps(K);
        for (int k = 0; k < K; ++k) {
            indices[static_cast<size_t>(t) * K + k] = perm[k];
            exps[k] = std::exp(static_cast<double>(row[perm[k]]) - max_v);
            sum += exps[k];
        }
        for (int k = 0; k < K; ++k) {
            weights[static_cast<size_t>(t) * K + k] = static_cast<float>(exps[k] / sum);
        }
    }
}

static bool run_case(const std::string& name, int T, int E, int K, uint32_t seed) {
    std::vector<float> h_logits(static_cast<size_t>(T) * E);
    std::vector<float> h_weights(static_cast<size_t>(T) * K, 0.0f);
    std::vector<float> h_ref_weights(static_cast<size_t>(T) * K, 0.0f);
    std::vector<int> h_indices(static_cast<size_t>(T) * K, -1);
    std::vector<int> h_ref_indices(static_cast<size_t>(T) * K, -1);

    leetgpu::fill_random(h_logits, -10.0f, 10.0f, seed);
    ref_topk_gating(h_logits, h_ref_weights, h_ref_indices, T, E, K);

    float *d_logits = nullptr, *d_weights = nullptr;
    int* d_indices = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, sizeof(float) * h_logits.size()));
    CUDA_CHECK(cudaMalloc(&d_weights, sizeof(float) * h_weights.size()));
    CUDA_CHECK(cudaMalloc(&d_indices, sizeof(int) * h_indices.size()));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), sizeof(float) * h_logits.size(), cudaMemcpyHostToDevice));

    solve(d_logits, d_weights, d_indices, T, E, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_weights.data(), d_weights, sizeof(float) * h_weights.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_indices.data(), d_indices, sizeof(int) * h_indices.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_weights));
    CUDA_CHECK(cudaFree(d_indices));

    bool ok_idx = leetgpu::report_test_int(name + " [indices]", h_indices.data(), h_ref_indices.data(), h_indices.size());
    bool ok_w = leetgpu::report_test(name + " [weights]", h_weights.data(), h_ref_weights.data(), h_weights.size(), 1e-4f, 1e-5f);
    return ok_idx && ok_w;
}

static void run_bench_case(const std::string& name, int T, int E, int K,
                           const leetgpu::RunConfig& cfg) {
    std::vector<float> h_logits(static_cast<size_t>(T) * E);
    leetgpu::fill_random(h_logits, -5.0f, 5.0f, 42);

    float *d_logits = nullptr, *d_weights = nullptr;
    int* d_indices = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, sizeof(float) * h_logits.size()));
    CUDA_CHECK(cudaMalloc(&d_weights, sizeof(float) * static_cast<size_t>(T) * K));
    CUDA_CHECK(cudaMalloc(&d_indices, sizeof(int) * static_cast<size_t>(T) * K));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), sizeof(float) * h_logits.size(), cudaMemcpyHostToDevice));

    double bytes = sizeof(float) * static_cast<double>(T) * E +
                   (sizeof(float) + sizeof(int)) * static_cast<double>(T) * K;
    leetgpu::run_benchmark(
        name, [&]() { solve(d_logits, d_weights, d_indices, T, E, K); }, cfg, bytes, 0.0);

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_weights));
    CUDA_CHECK(cudaFree(d_indices));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (MoE Top-K Gating) ===\n");
        all_ok &= run_case("T=4, E=4, K=2", 4, 4, 2, 1);
        all_ok &= run_case("T=128, E=8, K=2 (Mixtral)", 128, 8, 2, 2);
        all_ok &= run_case("T=513, E=64, K=6", 513, 64, 6, 3);
        all_ok &= run_case("T=2048, E=128, K=8", 2048, 128, 8, 4);
        all_ok &= run_case("T=1024, E=256, K=8 (DeepSeek)", 1024, 256, 8, 5);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (MoE Top-K Gating) ===\n");
        run_bench_case("T=16384, E=8, K=2", 16384, 8, 2, cfg);
        run_bench_case("T=16384, E=64, K=6", 16384, 64, 6, cfg);
        run_bench_case("T=16384, E=256, K=8", 16384, 256, 8, cfg);
    }
    return EXIT_SUCCESS;
}
