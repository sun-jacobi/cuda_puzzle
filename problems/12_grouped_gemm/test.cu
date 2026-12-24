#include "harness.h"

extern "C" void solve(const float* A, const float* B, float* C, const int* group_offsets,
                      int num_groups, int K, int N);

static void ref_grouped_gemm(const std::vector<float>& A, const std::vector<float>& B,
                             std::vector<float>& C, const std::vector<int>& offsets,
                             int G, int K, int N) {
    for (int g = 0; g < G; ++g) {
        int m_start = offsets[g];
        int m_end = offsets[g + 1];
        const float* Bg = &B[static_cast<size_t>(g) * K * N];
        for (int r = m_start; r < m_end; ++r) {
            for (int c = 0; c < N; ++c) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(A[static_cast<size_t>(r) * K + k]) *
                           static_cast<double>(Bg[static_cast<size_t>(k) * N + c]);
                }
                C[static_cast<size_t>(r) * N + c] = static_cast<float>(acc);
            }
        }
    }
}

static bool run_case(const std::string& name, const std::vector<int>& group_sizes,
                     int K, int N, uint32_t seed) {
    int G = static_cast<int>(group_sizes.size());
    std::vector<int> offsets(G + 1, 0);
    for (int g = 0; g < G; ++g) offsets[g + 1] = offsets[g] + group_sizes[g];
    int M_total = offsets[G];

    std::vector<float> h_A(static_cast<size_t>(M_total) * K);
    std::vector<float> h_B(static_cast<size_t>(G) * K * N);
    std::vector<float> h_C(static_cast<size_t>(M_total) * N, 0.0f);
    std::vector<float> h_ref(static_cast<size_t>(M_total) * N, 0.0f);

    leetgpu::fill_random(h_A, -1.0f, 1.0f, seed);
    leetgpu::fill_random(h_B, -1.0f, 1.0f, seed + 100);
    ref_grouped_gemm(h_A, h_B, h_ref, offsets, G, K, N);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    int* d_offsets = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, sizeof(float) * std::max<size_t>(1, h_A.size())));
    CUDA_CHECK(cudaMalloc(&d_B, sizeof(float) * h_B.size()));
    CUDA_CHECK(cudaMalloc(&d_C, sizeof(float) * std::max<size_t>(1, h_C.size())));
    CUDA_CHECK(cudaMalloc(&d_offsets, sizeof(int) * (G + 1)));

    if (!h_A.empty()) {
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), sizeof(float) * h_A.size(), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), sizeof(float) * h_B.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offsets, offsets.data(), sizeof(int) * (G + 1), cudaMemcpyHostToDevice));

    solve(d_A, d_B, d_C, d_offsets, G, K, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    if (!h_C.empty()) {
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, sizeof(float) * h_C.size(), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_offsets));

    return leetgpu::report_test(name, h_C.data(), h_ref.data(), h_C.size(), 1e-3f, 1e-3f);
}

static void run_bench_case(const std::string& name, int G, int M_total, int K, int N,
                           const leetgpu::RunConfig& cfg) {
    // Non-uniform group sizes summing to M_total
    std::mt19937 gen(42);
    std::uniform_int_distribution<int> dist(0, G - 1);
    std::vector<int> counts(G, 0);
    for (int i = 0; i < M_total; ++i) counts[dist(gen)]++;
    std::vector<int> offsets(G + 1, 0);
    for (int g = 0; g < G; ++g) offsets[g + 1] = offsets[g] + counts[g];

    std::vector<float> h_A(static_cast<size_t>(M_total) * K);
    std::vector<float> h_B(static_cast<size_t>(G) * K * N);
    leetgpu::fill_random(h_A, -1.0f, 1.0f, 1);
    leetgpu::fill_random(h_B, -1.0f, 1.0f, 2);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    int* d_offsets = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, sizeof(float) * h_A.size()));
    CUDA_CHECK(cudaMalloc(&d_B, sizeof(float) * h_B.size()));
    CUDA_CHECK(cudaMalloc(&d_C, sizeof(float) * static_cast<size_t>(M_total) * N));
    CUDA_CHECK(cudaMalloc(&d_offsets, sizeof(int) * (G + 1)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), sizeof(float) * h_A.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), sizeof(float) * h_B.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offsets, offsets.data(), sizeof(int) * (G + 1), cudaMemcpyHostToDevice));

    double flops = 2.0 * static_cast<double>(M_total) * K * N;
    leetgpu::run_benchmark(
        name, [&]() { solve(d_A, d_B, d_C, d_offsets, G, K, N); }, cfg, 0.0, flops);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_offsets));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (Grouped GEMM) ===\n");
        all_ok &= run_case("G=2, M=[4,6], K=8, N=5", {4, 6}, 8, 5, 1);
        all_ok &= run_case("G=4, M=[0,17,0,33], K=64, N=48", {0, 17, 0, 33}, 64, 48, 2);
        all_ok &= run_case("G=8, uneven, K=128, N=128", {13, 64, 1, 95, 32, 0, 47, 81}, 128, 128, 3);
        all_ok &= run_case("G=8, M=64 each, K=193, N=127", {64, 64, 64, 64, 64, 64, 64, 64}, 193, 127, 4);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (Grouped GEMM) ===\n");
        run_bench_case("G=8, M_tot=4096, K=2048, N=2048", 8, 4096, 2048, 2048, cfg);
        run_bench_case("G=64, M_tot=8192, K=1024, N=1024", 64, 8192, 1024, 1024, cfg);
    }
    return EXIT_SUCCESS;
}
