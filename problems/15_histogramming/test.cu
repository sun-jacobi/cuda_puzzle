#include "harness.h"

extern "C" void solve(const int* input, int* histogram, int N, int num_bins);

static bool run_explicit_case(const std::string& name, const std::vector<int>& h_in, int num_bins) {
    int N = static_cast<int>(h_in.size());
    std::vector<int> h_ref(num_bins, 0), h_out(num_bins, 0);
    for (int x : h_in) h_ref[x]++;

    int *d_in = nullptr, *d_hist = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_hist, sizeof(int) * num_bins));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(int) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hist, 0x7f, sizeof(int) * num_bins));

    solve(d_in, d_hist, N, num_bins);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_hist, sizeof(int) * num_bins, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_hist));

    return leetgpu::report_test_int(name, h_out.data(), h_ref.data(), num_bins);
}

static bool run_random_case(const std::string& name, int N, int num_bins, uint32_t seed,
                            bool all_same = false) {
    std::vector<int> h_in(N);
    if (all_same) {
        std::fill(h_in.begin(), h_in.end(), num_bins / 2);
    } else {
        std::mt19937 gen(seed);
        std::uniform_int_distribution<int> dist(0, num_bins - 1);
        for (int& x : h_in) x = dist(gen);
    }
    return run_explicit_case(name, h_in, num_bins);
}

static void run_bench_case(const std::string& name, int N, int num_bins,
                           const leetgpu::RunConfig& cfg) {
    std::vector<int> h_in(N);
    std::mt19937 gen(42);
    std::uniform_int_distribution<int> dist(0, num_bins - 1);
    for (int& x : h_in) x = dist(gen);

    int *d_in = nullptr, *d_hist = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_hist, sizeof(int) * num_bins));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sizeof(int) * N, cudaMemcpyHostToDevice));

    double bytes = sizeof(int) * static_cast<double>(N);
    leetgpu::run_benchmark(
        name, [&]() { solve(d_in, d_hist, N, num_bins); }, cfg, bytes, 0.0);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_hist));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (Histogramming) ===\n");
        all_ok &= run_explicit_case("Example 1 (N=5, bins=3)", {0, 1, 2, 1, 0}, 3);
        all_ok &= run_explicit_case("Example 2 (N=4, bins=5)", {3, 3, 3, 3}, 5);
        all_ok &= run_random_case("N=1, bins=1", 1, 1, 1);
        all_ok &= run_random_case("N=100003, bins=256 (all same)", 100003, 256, 2, true);
        all_ok &= run_random_case("N=1000003, bins=256", 1000003, 256, 3);
        all_ok &= run_random_case("N=1000003, bins=1024", 1000003, 1024, 4);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (Histogramming) ===\n");
        run_bench_case("N=10M, bins=256", 10000000, 256, cfg);
        run_bench_case("N=50M, bins=256 (LeetGPU)", 50000000, 256, cfg);
        run_bench_case("N=50M, bins=1024", 50000000, 1024, cfg);
    }
    return EXIT_SUCCESS;
}
