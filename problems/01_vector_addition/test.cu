#include "harness.h"

extern "C" void solve(const float* A, const float* B, float* C, int N);

static bool run_case(const std::string& name, int N, uint32_t seed) {
    std::vector<float> h_A(N), h_B(N), h_C(N, 0.0f), h_ref(N);
    leetgpu::fill_random(h_A, -100.0f, 100.0f, seed);
    leetgpu::fill_random(h_B, -100.0f, 100.0f, seed + 1000);
    for (int i = 0; i < N; ++i) {
        h_ref[i] = h_A[i] + h_B[i];
    }

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&d_B, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&d_C, sizeof(float) * N));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), sizeof(float) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), sizeof(float) * N, cudaMemcpyHostToDevice));

    solve(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, sizeof(float) * N, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return leetgpu::report_test(name, h_C.data(), h_ref.data(), N, 1e-5f, 1e-5f);
}

static void run_bench_case(const std::string& name, int N, const leetgpu::RunConfig& cfg) {
    std::vector<float> h_A(N), h_B(N);
    leetgpu::fill_random(h_A, -1.0f, 1.0f, 1);
    leetgpu::fill_random(h_B, -1.0f, 1.0f, 2);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&d_B, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&d_C, sizeof(float) * N));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), sizeof(float) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), sizeof(float) * N, cudaMemcpyHostToDevice));

    double bytes = 3.0 * sizeof(float) * static_cast<double>(N);
    double flops = static_cast<double>(N);
    leetgpu::run_benchmark(name, [&]() { solve(d_A, d_B, d_C, N); }, cfg, bytes, flops);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (Vector Addition) ===\n");
        all_ok &= run_case("N = 1", 1, 1);
        all_ok &= run_case("N = 7", 7, 2);
        all_ok &= run_case("N = 256", 256, 3);
        all_ok &= run_case("N = 1023", 1023, 4);
        all_ok &= run_case("N = 100000", 100000, 5);
        all_ok &= run_case("N = 1000003", 1000003, 6);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (Vector Addition) ===\n");
        run_bench_case("N = 1M", 1 << 20, cfg);
        run_bench_case("N = 16M", 1 << 24, cfg);
        run_bench_case("N = 64M", 1 << 26, cfg);
    }
    return EXIT_SUCCESS;
}
