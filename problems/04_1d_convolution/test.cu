#include "harness.h"

extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_size, int kernel_size);

static bool run_case(const std::string& name, int input_size, int kernel_size, uint32_t seed) {
    int output_size = input_size - kernel_size + 1;
    std::vector<float> h_in(input_size), h_ker(kernel_size);
    std::vector<float> h_out(output_size, 0.0f), h_ref(output_size, 0.0f);
    leetgpu::fill_random(h_in, -2.0f, 2.0f, seed);
    leetgpu::fill_random(h_ker, -1.0f, 1.0f, seed + 77);

    for (int i = 0; i < output_size; ++i) {
        double acc = 0.0;
        for (int j = 0; j < kernel_size; ++j) {
            acc += static_cast<double>(h_in[i + j]) * static_cast<double>(h_ker[j]);
        }
        h_ref[i] = static_cast<float>(acc);
    }

    float *d_in = nullptr, *d_ker = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * input_size));
    CUDA_CHECK(cudaMalloc(&d_ker, sizeof(float) * kernel_size));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * output_size));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * input_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ker, h_ker.data(), sizeof(float) * kernel_size, cudaMemcpyHostToDevice));

    solve(d_in, d_ker, d_out, input_size, kernel_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * output_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_ker));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test(name, h_out.data(), h_ref.data(), output_size, 1e-3f, 1e-3f);
}

static void run_bench_case(const std::string& name, int input_size, int kernel_size,
                           const leetgpu::RunConfig& cfg) {
    int output_size = input_size - kernel_size + 1;
    std::vector<float> h_in(input_size), h_ker(kernel_size);
    leetgpu::fill_random(h_in, -1.0f, 1.0f, 1);
    leetgpu::fill_random(h_ker, -1.0f, 1.0f, 2);

    float *d_in = nullptr, *d_ker = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(float) * input_size));
    CUDA_CHECK(cudaMalloc(&d_ker, sizeof(float) * kernel_size));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * output_size));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(float) * input_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ker, h_ker.data(), sizeof(float) * kernel_size, cudaMemcpyHostToDevice));

    double bytes = sizeof(float) * static_cast<double>(input_size + kernel_size + output_size);
    double flops = 2.0 * static_cast<double>(output_size) * kernel_size;
    leetgpu::run_benchmark(
        name, [&]() { solve(d_in, d_ker, d_out, input_size, kernel_size); }, cfg, bytes, flops);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_ker));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (1D Convolution) ===\n");
        all_ok &= run_case("N=5, K=3", 5, 3, 1);
        all_ok &= run_case("N=16, K=1", 16, 1, 2);
        all_ok &= run_case("N=31, K=31", 31, 31, 3);
        all_ok &= run_case("N=1024, K=15", 1024, 15, 4);
        all_ok &= run_case("N=100000, K=63", 100000, 63, 5);
        all_ok &= run_case("N=100000, K=511", 100000, 511, 6);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (1D Convolution) ===\n");
        run_bench_case("N=4M, K=15", 4 << 20, 15, cfg);
        run_bench_case("N=4M, K=127", 4 << 20, 127, cfg);
        run_bench_case("N=4M, K=1023", 4 << 20, 1023, cfg);
    }
    return EXIT_SUCCESS;
}
