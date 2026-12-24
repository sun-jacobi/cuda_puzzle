#include "harness.h"

extern "C" void solve(const float* input, float* output, int N);

static bool run_case(const std::string& name, int N, uint32_t seed) {
    std::vector<float> h_in(N);
    leetgpu::fill_random(h_in, -1.0f, 1.0f, seed);
    double sum = 0.0;
    for (float x : h_in) sum += static_cast<double>(x);
    float h_ref = static_cast<float>(sum);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * N, cudaMemcpyHostToDevice));
    // Intentionally poison d_out to ensure solve() does not assume zero-init
    float poison = 99999.0f;
    CUDA_CHECK(cudaMemcpy(d_out, &poison, sizeof(float), cudaMemcpyHostToDevice));

    solve(d_in, d_out, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    float h_out = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_out, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test(name, &h_out, &h_ref, 1, 1e-3f, 1e-2f);
}

static void run_bench_case(const std::string& name, int N, const leetgpu::RunConfig& cfg) {
    std::vector<float> h_in(N);
    leetgpu::fill_random(h_in, -1.0f, 1.0f, 42);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * N, cudaMemcpyHostToDevice));

    double bytes = sizeof(float) * static_cast<double>(N);
    double flops = static_cast<double>(N);
    leetgpu::run_benchmark(name, [&]() { solve(d_in, d_out, N); }, cfg, bytes, flops);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (Reduction) ===\n");
        all_ok &= run_case("N = 1", 1, 1);
        all_ok &= run_case("N = 31", 31, 2);
        all_ok &= run_case("N = 256", 256, 3);
        all_ok &= run_case("N = 1000", 1000, 4);
        all_ok &= run_case("N = 100000", 100000, 5);
        all_ok &= run_case("N = 1000003", 1000003, 6);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (Reduction) ===\n");
        run_bench_case("N = 1M", 1 << 20, cfg);
        run_bench_case("N = 16M", 1 << 24, cfg);
        run_bench_case("N = 64M", 1 << 26, cfg);
    }
    return EXIT_SUCCESS;
}
