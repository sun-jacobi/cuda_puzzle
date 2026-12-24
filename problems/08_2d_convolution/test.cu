#include "harness.h"

extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_rows, int input_cols,
                      int kernel_rows, int kernel_cols);

static bool run_case(const std::string& name, int H, int W, int KH, int KW, uint32_t seed) {
    int OH = H - KH + 1;
    int OW = W - KW + 1;
    std::vector<float> h_in(static_cast<size_t>(H) * W);
    std::vector<float> h_ker(static_cast<size_t>(KH) * KW);
    std::vector<float> h_out(static_cast<size_t>(OH) * OW, 0.0f);
    std::vector<float> h_ref(static_cast<size_t>(OH) * OW, 0.0f);

    leetgpu::fill_random(h_in, -2.0f, 2.0f, seed);
    leetgpu::fill_random(h_ker, -1.0f, 1.0f, seed + 55);

    for (int r = 0; r < OH; ++r) {
        for (int c = 0; c < OW; ++c) {
            double acc = 0.0;
            for (int m = 0; m < KH; ++m) {
                for (int n = 0; n < KW; ++n) {
                    acc += static_cast<double>(h_in[(r + m) * W + (c + n)]) *
                           static_cast<double>(h_ker[m * KW + n]);
                }
            }
            h_ref[r * OW + c] = static_cast<float>(acc);
        }
    }

    float *d_in = nullptr, *d_ker = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * h_in.size()));
    CUDA_CHECK(cudaMalloc(&d_ker, sizeof(float) * h_ker.size()));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * h_out.size()));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * h_in.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ker, h_ker.data(), sizeof(float) * h_ker.size(), cudaMemcpyHostToDevice));

    solve(d_in, d_ker, d_out, H, W, KH, KW);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * h_out.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_ker));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test(name, h_out.data(), h_ref.data(), h_out.size(), 1e-3f, 1e-3f);
}

static void run_bench_case(const std::string& name, int H, int W, int KH, int KW,
                           const leetgpu::RunConfig& cfg) {
    int OH = H - KH + 1;
    int OW = W - KW + 1;
    std::vector<float> h_in(static_cast<size_t>(H) * W);
    std::vector<float> h_ker(static_cast<size_t>(KH) * KW);
    leetgpu::fill_random(h_in, -1.0f, 1.0f, 1);
    leetgpu::fill_random(h_ker, -1.0f, 1.0f, 2);

    float *d_in = nullptr, *d_ker = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * h_in.size()));
    CUDA_CHECK(cudaMalloc(&d_ker, sizeof(float) * h_ker.size()));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * static_cast<size_t>(OH) * OW));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * h_in.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ker, h_ker.data(), sizeof(float) * h_ker.size(), cudaMemcpyHostToDevice));

    double flops = 2.0 * static_cast<double>(OH) * OW * KH * KW;
    double bytes = sizeof(float) * static_cast<double>(H * W + KH * KW + OH * OW);
    leetgpu::run_benchmark(
        name, [&]() { solve(d_in, d_ker, d_out, H, W, KH, KW); }, cfg, bytes, flops);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_ker));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (2D Convolution) ===\n");
        all_ok &= run_case("3x3 * 2x2", 3, 3, 2, 2, 1);
        all_ok &= run_case("17x23 * 3x5", 17, 23, 3, 5, 2);
        all_ok &= run_case("128x128 * 3x3", 128, 128, 3, 3, 3);
        all_ok &= run_case("257x193 * 7x7", 257, 193, 7, 7, 4);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (2D Convolution) ===\n");
        run_bench_case("2048x2048 * 3x3", 2048, 2048, 3, 3, cfg);
        run_bench_case("2048x2048 * 7x7", 2048, 2048, 7, 7, cfg);
        run_bench_case("2048x2048 * 15x15", 2048, 2048, 15, 15, cfg);
    }
    return EXIT_SUCCESS;
}
