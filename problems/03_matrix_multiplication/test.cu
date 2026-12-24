#include "harness.h"

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K);

static void ref_matmul(const std::vector<float>& A, const std::vector<float>& B,
                       std::vector<float>& C, int M, int N, int K) {
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < K; ++c) {
            double acc = 0.0;
            for (int i = 0; i < N; ++i) {
                acc += static_cast<double>(A[r * N + i]) * static_cast<double>(B[i * K + c]);
            }
            C[r * K + c] = static_cast<float>(acc);
        }
    }
}

static bool run_case(const std::string& name, int M, int N, int K, uint32_t seed) {
    std::vector<float> h_A(static_cast<size_t>(M) * N);
    std::vector<float> h_B(static_cast<size_t>(N) * K);
    std::vector<float> h_C(static_cast<size_t>(M) * K, 0.0f);
    std::vector<float> h_ref(static_cast<size_t>(M) * K, 0.0f);

    leetgpu::fill_random(h_A, -1.0f, 1.0f, seed);
    leetgpu::fill_random(h_B, -1.0f, 1.0f, seed + 100);
    ref_matmul(h_A, h_B, h_ref, M, N, K);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, sizeof(float) * h_A.size()));
    CUDA_CHECK(cudaMalloc(&d_B, sizeof(float) * h_B.size()));
    CUDA_CHECK(cudaMalloc(&d_C, sizeof(float) * h_C.size()));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), sizeof(float) * h_A.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), sizeof(float) * h_B.size(), cudaMemcpyHostToDevice));

    solve(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, sizeof(float) * h_C.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return leetgpu::report_test(name, h_C.data(), h_ref.data(), h_C.size(), 1e-3f, 1e-3f);
}

static void run_bench_case(const std::string& name, int M, int N, int K,
                           const leetgpu::RunConfig& cfg) {
    std::vector<float> h_A(static_cast<size_t>(M) * N);
    std::vector<float> h_B(static_cast<size_t>(N) * K);
    leetgpu::fill_random(h_A, -1.0f, 1.0f, 1);
    leetgpu::fill_random(h_B, -1.0f, 1.0f, 2);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, sizeof(float) * h_A.size()));
    CUDA_CHECK(cudaMalloc(&d_B, sizeof(float) * h_B.size()));
    CUDA_CHECK(cudaMalloc(&d_C, sizeof(float) * static_cast<size_t>(M) * K));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), sizeof(float) * h_A.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), sizeof(float) * h_B.size(), cudaMemcpyHostToDevice));

    double flops = 2.0 * static_cast<double>(M) * N * K;
    leetgpu::run_benchmark(name, [&]() { solve(d_A, d_B, d_C, M, N, K); }, cfg, 0.0, flops);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (Matrix Multiplication) ===\n");
        all_ok &= run_case("1 x 1 x 1", 1, 1, 1, 1);
        all_ok &= run_case("2 x 3 x 4", 2, 3, 4, 2);
        all_ok &= run_case("33 x 65 x 17", 33, 65, 17, 3);
        all_ok &= run_case("128 x 128 x 128", 128, 128, 128, 4);
        all_ok &= run_case("257 x 193 x 311", 257, 193, 311, 5);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (Matrix Multiplication) ===\n");
        run_bench_case("1024 x 1024 x 1024", 1024, 1024, 1024, cfg);
        run_bench_case("2048 x 2048 x 2048", 2048, 2048, 2048, cfg);
        run_bench_case("4096 x 4096 x 4096", 4096, 4096, 4096, cfg);
    }
    return EXIT_SUCCESS;
}
