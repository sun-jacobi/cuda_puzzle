#include "harness.h"

extern "C" void solve(const float* input, float* output, int N);

static void ref_softmax(const std::vector<float>& in, std::vector<float>& out) {
    double max_val = -1e300;
    for (float x : in) {
        if (static_cast<double>(x) > max_val) max_val = static_cast<double>(x);
    }
    double sum = 0.0;
    std::vector<double> exps(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        exps[i] = std::exp(static_cast<double>(in[i]) - max_val);
        sum += exps[i];
    }
    for (size_t i = 0; i < in.size(); ++i) {
        out[i] = static_cast<float>(exps[i] / sum);
    }
}

static bool run_case(const std::string& name, int N, float lo, float hi, uint32_t seed) {
    std::vector<float> h_in(N), h_out(N, 0.0f), h_ref(N, 0.0f);
    leetgpu::fill_random(h_in, lo, hi, seed);
    ref_softmax(h_in, h_ref);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * N));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * N, cudaMemcpyHostToDevice));

    solve(d_in, d_out, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * N, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test(name, h_out.data(), h_ref.data(), N, 1e-4f, 1e-5f);
}

static void run_bench_case(const std::string& name, int N, const leetgpu::RunConfig& cfg) {
    std::vector<float> h_in(N);
    leetgpu::fill_random(h_in, -10.0f, 10.0f, 42);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * N));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * N));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * N, cudaMemcpyHostToDevice));

    // Ideal minimum traffic: read input (once or twice) + write output
    double bytes = 2.0 * sizeof(float) * static_cast<double>(N);
    leetgpu::run_benchmark(name, [&]() { solve(d_in, d_out, N); }, cfg, bytes, 0.0);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (Softmax) ===\n");
        all_ok &= run_case("N = 1", 1, -5.0f, 5.0f, 1);
        all_ok &= run_case("N = 3", 3, 1.0f, 3.0f, 2);
        all_ok &= run_case("N = 257 (large values)", 257, 500.0f, 600.0f, 3);
        all_ok &= run_case("N = 257 (negative values)", 257, -600.0f, -500.0f, 4);
        all_ok &= run_case("N = 65537", 65537, -10.0f, 10.0f, 5);
        all_ok &= run_case("N = 1000003", 1000003, -10.0f, 10.0f, 6);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (Softmax) ===\n");
        run_bench_case("N = 1M", 1 << 20, cfg);
        run_bench_case("N = 16M", 1 << 24, cfg);
        run_bench_case("N = 32M", 1 << 25, cfg);
    }
    return EXIT_SUCCESS;
}
