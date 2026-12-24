#include "harness.h"

extern "C" void solve(const float* input, float* output, int rows, int cols);

static bool run_case(const std::string& name, int rows, int cols, uint32_t seed) {
    size_t n = static_cast<size_t>(rows) * cols;
    std::vector<float> h_in(n), h_out(n, 0.0f), h_ref(n);
    leetgpu::fill_random(h_in, -10.0f, 10.0f, seed);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            h_ref[static_cast<size_t>(c) * rows + r] = h_in[static_cast<size_t>(r) * cols + c];
        }
    }

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * n));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

    solve(d_in, d_out, rows, cols);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test(name, h_out.data(), h_ref.data(), n, 1e-6f, 1e-6f);
}

static void run_bench_case(const std::string& name, int rows, int cols,
                           const leetgpu::RunConfig& cfg) {
    size_t n = static_cast<size_t>(rows) * cols;
    std::vector<float> h_in(n);
    leetgpu::fill_random(h_in, -1.0f, 1.0f, 42);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * n));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

    double bytes = 2.0 * sizeof(float) * static_cast<double>(n);
    leetgpu::run_benchmark(name, [&]() { solve(d_in, d_out, rows, cols); }, cfg, bytes, 0.0);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (Matrix Transpose) ===\n");
        all_ok &= run_case("1 x 1", 1, 1, 1);
        all_ok &= run_case("2 x 3", 2, 3, 2);
        all_ok &= run_case("31 x 65", 31, 65, 3);
        all_ok &= run_case("128 x 256", 128, 256, 4);
        all_ok &= run_case("1024 x 1024", 1024, 1024, 5);
        all_ok &= run_case("1027 x 2051", 1027, 2051, 6);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (Matrix Transpose) ===\n");
        run_bench_case("2048 x 2048", 2048, 2048, cfg);
        run_bench_case("4096 x 4096", 4096, 4096, cfg);
        run_bench_case("8192 x 8192", 8192, 8192, cfg);
    }
    return EXIT_SUCCESS;
}
