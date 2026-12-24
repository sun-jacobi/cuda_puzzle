#include "harness.h"

extern "C" void solve(const float* tokens, const int* selected_experts,
                      float* dispatched_tokens, int* expert_offsets, int* token_map,
                      int num_tokens, int hidden_dim, int num_experts, int top_k);

static void gen_experts(std::vector<int>& experts, int T, int E, int K, uint32_t seed) {
    std::mt19937 gen(seed);
    std::vector<int> pool(E);
    std::iota(pool.begin(), pool.end(), 0);
    for (int t = 0; t < T; ++t) {
        std::shuffle(pool.begin(), pool.end(), gen);
        for (int k = 0; k < K; ++k) {
            experts[t * K + k] = pool[k];
        }
    }
}

static bool run_case(const std::string& name, int T, int D, int E, int K, uint32_t seed) {
    int total = T * K;
    std::vector<float> h_tokens(static_cast<size_t>(T) * D);
    std::vector<int> h_experts(total);
    leetgpu::fill_random(h_tokens, -5.0f, 5.0f, seed);
    gen_experts(h_experts, T, E, K, seed + 17);

    // Reference expert offsets
    std::vector<int> ref_offsets(E + 1, 0);
    for (int i = 0; i < total; ++i) {
        ref_offsets[h_experts[i] + 1]++;
    }
    for (int e = 0; e < E; ++e) {
        ref_offsets[e + 1] += ref_offsets[e];
    }

    float *d_tokens = nullptr, *d_dispatched = nullptr;
    int *d_experts = nullptr, *d_offsets = nullptr, *d_map = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tokens, sizeof(float) * h_tokens.size()));
    CUDA_CHECK(cudaMalloc(&d_experts, sizeof(int) * total));
    CUDA_CHECK(cudaMalloc(&d_dispatched, sizeof(float) * static_cast<size_t>(total) * D));
    CUDA_CHECK(cudaMalloc(&d_offsets, sizeof(int) * (E + 1)));
    CUDA_CHECK(cudaMalloc(&d_map, sizeof(int) * total));

    CUDA_CHECK(cudaMemcpy(d_tokens, h_tokens.data(), sizeof(float) * h_tokens.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_experts, h_experts.data(), sizeof(int) * total, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_dispatched, 0, sizeof(float) * static_cast<size_t>(total) * D));
    CUDA_CHECK(cudaMemset(d_offsets, -1, sizeof(int) * (E + 1)));
    CUDA_CHECK(cudaMemset(d_map, -1, sizeof(int) * total));

    solve(d_tokens, d_experts, d_dispatched, d_offsets, d_map, T, D, E, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    std::vector<float> h_dispatched(static_cast<size_t>(total) * D);
    std::vector<int> h_offsets(E + 1), h_map(total);
    CUDA_CHECK(cudaMemcpy(h_dispatched.data(), d_dispatched, sizeof(float) * h_dispatched.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_offsets.data(), d_offsets, sizeof(int) * (E + 1), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_map.data(), d_map, sizeof(int) * total, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_tokens));
    CUDA_CHECK(cudaFree(d_experts));
    CUDA_CHECK(cudaFree(d_dispatched));
    CUDA_CHECK(cudaFree(d_offsets));
    CUDA_CHECK(cudaFree(d_map));

    // 1. Check expert_offsets
    if (!leetgpu::report_test_int(name + " [offsets]", h_offsets.data(), ref_offsets.data(), E + 1)) {
        return false;
    }

    // 2. Check token_map is a valid permutation grouped by expert
    std::vector<uint8_t> seen(total, 0);
    for (int e = 0; e < E; ++e) {
        for (int s = h_offsets[e]; s < h_offsets[e + 1]; ++s) {
            int pair_idx = h_map[s];
            if (pair_idx < 0 || pair_idx >= total) {
                printf("  [FAIL] %-36s (invalid token_map[%d]=%d)\n", name.c_str(), s, pair_idx);
                return false;
            }
            if (seen[pair_idx]) {
                printf("  [FAIL] %-36s (duplicate pair_idx=%d in token_map)\n", name.c_str(), pair_idx);
                return false;
            }
            if (h_experts[pair_idx] != e) {
                printf("  [FAIL] %-36s (slot %d in expert %d holds pair %d of expert %d)\n",
                       name.c_str(), s, e, pair_idx, h_experts[pair_idx]);
                return false;
            }
            seen[pair_idx] = 1;
        }
    }

    // 3. Check dispatched_tokens payload matches tokens[token_map[s] / K]
    std::vector<float> h_ref_dispatched(static_cast<size_t>(total) * D);
    for (int s = 0; s < total; ++s) {
        int tok = h_map[s] / K;
        std::memcpy(&h_ref_dispatched[static_cast<size_t>(s) * D],
                    &h_tokens[static_cast<size_t>(tok) * D],
                    sizeof(float) * D);
    }
    return leetgpu::report_test(name + " [payload]", h_dispatched.data(), h_ref_dispatched.data(),
                                h_dispatched.size(), 1e-6f, 1e-6f);
}

static void run_bench_case(const std::string& name, int T, int D, int E, int K,
                           const leetgpu::RunConfig& cfg) {
    int total = T * K;
    std::vector<float> h_tokens(static_cast<size_t>(T) * D);
    std::vector<int> h_experts(total);
    leetgpu::fill_random(h_tokens, -1.0f, 1.0f, 42);
    gen_experts(h_experts, T, E, K, 43);

    float *d_tokens = nullptr, *d_dispatched = nullptr;
    int *d_experts = nullptr, *d_offsets = nullptr, *d_map = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tokens, sizeof(float) * h_tokens.size()));
    CUDA_CHECK(cudaMalloc(&d_experts, sizeof(int) * total));
    CUDA_CHECK(cudaMalloc(&d_dispatched, sizeof(float) * static_cast<size_t>(total) * D));
    CUDA_CHECK(cudaMalloc(&d_offsets, sizeof(int) * (E + 1)));
    CUDA_CHECK(cudaMalloc(&d_map, sizeof(int) * total));
    CUDA_CHECK(cudaMemcpy(d_tokens, h_tokens.data(), sizeof(float) * h_tokens.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_experts, h_experts.data(), sizeof(int) * total, cudaMemcpyHostToDevice));

    double bytes = sizeof(float) * static_cast<double>(T) * D +
                   sizeof(float) * static_cast<double>(total) * D;
    leetgpu::run_benchmark(
        name,
        [&]() { solve(d_tokens, d_experts, d_dispatched, d_offsets, d_map, T, D, E, K); },
        cfg, bytes, 0.0);

    CUDA_CHECK(cudaFree(d_tokens));
    CUDA_CHECK(cudaFree(d_experts));
    CUDA_CHECK(cudaFree(d_dispatched));
    CUDA_CHECK(cudaFree(d_offsets));
    CUDA_CHECK(cudaFree(d_map));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (MoE Token Dispatch) ===\n");
        all_ok &= run_case("T=8, D=16, E=4, K=2", 8, 16, 4, 2, 1);
        all_ok &= run_case("T=3, D=32, E=8, K=2 (empty experts)", 3, 32, 8, 2, 2);
        all_ok &= run_case("T=257, D=128, E=8, K=2", 257, 128, 8, 2, 3);
        all_ok &= run_case("T=1024, D=512, E=64, K=6", 1024, 512, 64, 6, 4);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (MoE Token Dispatch) ===\n");
        run_bench_case("T=4096, D=4096, E=8, K=2", 4096, 4096, 8, 2, cfg);
        run_bench_case("T=4096, D=2048, E=64, K=6", 4096, 2048, 64, 6, cfg);
    }
    return EXIT_SUCCESS;
}
