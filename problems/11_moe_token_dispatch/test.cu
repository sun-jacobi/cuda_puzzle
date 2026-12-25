#include "harness.h"

extern "C" void solve(const float* x, const int* expert_idx,
                      float* dispatched_x, int* token_counts,
                      int T, int D, int E, int capacity);

static bool run_case(const std::string& name, int T, int D, int E, uint32_t seed,
                     bool skew = false) {
    int capacity = T;
    std::vector<float> h_x(static_cast<size_t>(T) * D);
    std::vector<int> h_eidx(T);
    leetgpu::fill_random(h_x, -5.0f, 5.0f, seed);

    std::mt19937 gen(seed + 17);
    if (skew) {
        // Route all tokens to only 2 experts to test empty experts & uneven loads
        std::uniform_int_distribution<int> dist(0, 1);
        for (int t = 0; t < T; ++t) h_eidx[t] = dist(gen) ? (E - 1) : 0;
    } else {
        std::uniform_int_distribution<int> dist(0, E - 1);
        for (int t = 0; t < T; ++t) h_eidx[t] = dist(gen);
    }

    // CPU reference (preserves ascending token index order within each expert)
    std::vector<int> ref_counts(E, 0);
    std::vector<std::vector<int>> ref_tokens(E);
    for (int t = 0; t < T; ++t) {
        int e = h_eidx[t];
        ref_counts[e]++;
        ref_tokens[e].push_back(t);
    }

    size_t disp_elems = static_cast<size_t>(E) * capacity * D;
    float *d_x = nullptr, *d_disp = nullptr;
    int *d_eidx = nullptr, *d_counts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, sizeof(float) * h_x.size()));
    CUDA_CHECK(cudaMalloc(&d_eidx, sizeof(int) * T));
    CUDA_CHECK(cudaMalloc(&d_disp, sizeof(float) * disp_elems));
    CUDA_CHECK(cudaMalloc(&d_counts, sizeof(int) * E));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), sizeof(float) * h_x.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eidx, h_eidx.data(), sizeof(int) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_disp, 0, sizeof(float) * disp_elems));
    // Poison token_counts to verify solve() writes all entries
    CUDA_CHECK(cudaMemset(d_counts, -1, sizeof(int) * E));

    solve(d_x, d_eidx, d_disp, d_counts, T, D, E, capacity);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    std::vector<int> h_counts(E);
    CUDA_CHECK(cudaMemcpy(h_counts.data(), d_counts, sizeof(int) * E, cudaMemcpyDeviceToHost));

    bool ok_counts = leetgpu::report_test_int(name + " [counts]", h_counts.data(), ref_counts.data(), E);
    if (!ok_counts) {
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_eidx));
        CUDA_CHECK(cudaFree(d_disp));
        CUDA_CHECK(cudaFree(d_counts));
        return false;
    }

    // Copy only the active slices [e, :token_counts[e], :] and verify exact order
    std::vector<float> h_got(static_cast<size_t>(T) * D);
    std::vector<float> h_ref(static_cast<size_t>(T) * D);
    size_t cursor = 0;
    for (int e = 0; e < E; ++e) {
        int cnt = ref_counts[e];
        if (cnt == 0) continue;
        size_t slice_elems = static_cast<size_t>(cnt) * D;
        const float* d_slice = d_disp + static_cast<size_t>(e) * capacity * D;
        CUDA_CHECK(cudaMemcpy(&h_got[cursor], d_slice, sizeof(float) * slice_elems, cudaMemcpyDeviceToHost));
        for (int s = 0; s < cnt; ++s) {
            int orig_t = ref_tokens[e][s];
            std::memcpy(&h_ref[cursor + static_cast<size_t>(s) * D],
                        &h_x[static_cast<size_t>(orig_t) * D],
                        sizeof(float) * D);
        }
        cursor += slice_elems;
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_eidx));
    CUDA_CHECK(cudaFree(d_disp));
    CUDA_CHECK(cudaFree(d_counts));

    return leetgpu::report_test(name + " [dispatched]", h_got.data(), h_ref.data(),
                                h_got.size(), 1e-6f, 1e-6f);
}

static void run_bench_case(const std::string& name, int T, int D, int E,
                           const leetgpu::RunConfig& cfg) {
    int capacity = T;
    std::vector<float> h_x(static_cast<size_t>(T) * D);
    std::vector<int> h_eidx(T);
    leetgpu::fill_random(h_x, -1.0f, 1.0f, 42);
    std::mt19937 gen(43);
    std::uniform_int_distribution<int> dist(0, E - 1);
    for (int t = 0; t < T; ++t) h_eidx[t] = dist(gen);

    size_t disp_elems = static_cast<size_t>(E) * capacity * D;
    float *d_x = nullptr, *d_disp = nullptr;
    int *d_eidx = nullptr, *d_counts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, sizeof(float) * h_x.size()));
    CUDA_CHECK(cudaMalloc(&d_eidx, sizeof(int) * T));
    CUDA_CHECK(cudaMalloc(&d_disp, sizeof(float) * disp_elems));
    CUDA_CHECK(cudaMalloc(&d_counts, sizeof(int) * E));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), sizeof(float) * h_x.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eidx, h_eidx.data(), sizeof(int) * T, cudaMemcpyHostToDevice));

    // Active payload moved: read x [T, D] + write T rows to dispatched_x
    double bytes = 2.0 * sizeof(float) * static_cast<double>(T) * D;
    leetgpu::run_benchmark(
        name,
        [&]() { solve(d_x, d_eidx, d_disp, d_counts, T, D, E, capacity); },
        cfg, bytes, 0.0);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_eidx));
    CUDA_CHECK(cudaFree(d_disp));
    CUDA_CHECK(cudaFree(d_counts));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (MoE Token Dispatch) ===\n");
        all_ok &= run_case("T=4, D=3, E=2", 4, 3, 2, 1);
        all_ok &= run_case("T=1, D=7, E=4", 1, 7, 4, 2);
        all_ok &= run_case("T=37, D=33, E=8 (empty experts)", 37, 33, 8, 3, true);
        all_ok &= run_case("T=257, D=128, E=8", 257, 128, 8, 4);
        all_ok &= run_case("T=1024, D=512, E=16", 1024, 512, 16, 5);
        all_ok &= run_case("T=2048, D=256, E=64", 2048, 256, 64, 6);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (MoE Token Dispatch) ===\n");
        run_bench_case("T=4096, D=512, E=8", 4096, 512, 8, cfg);
        run_bench_case("T=16384, D=512, E=8 (LeetGPU)", 16384, 512, 8, cfg);
    }
    return EXIT_SUCCESS;
}
