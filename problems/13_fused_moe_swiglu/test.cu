#include "harness.h"

extern "C" void solve(const float* hidden_states,
                      const float* routing_weights,
                      const int* selected_experts,
                      const float* w_gate,
                      const float* w_up,
                      const float* w_down,
                      float* output,
                      int num_tokens, int hidden_dim, int inter_dim,
                      int num_experts, int top_k);

static void gen_routing(std::vector<int>& experts, std::vector<float>& weights,
                        int T, int E, int K, uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(0.1f, 2.0f);
    std::vector<int> pool(E);
    std::iota(pool.begin(), pool.end(), 0);
    for (int t = 0; t < T; ++t) {
        std::shuffle(pool.begin(), pool.end(), gen);
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            experts[t * K + k] = pool[k];
            weights[t * K + k] = dist(gen);
            sum += weights[t * K + k];
        }
        for (int k = 0; k < K; ++k) {
            weights[t * K + k] /= sum;
        }
    }
}

static void ref_moe_swiglu(const std::vector<float>& x,
                           const std::vector<float>& weights,
                           const std::vector<int>& experts,
                           const std::vector<float>& w_gate,
                           const std::vector<float>& w_up,
                           const std::vector<float>& w_down,
                           std::vector<float>& out,
                           int T, int D, int I, int /*E*/, int K) {
    std::fill(out.begin(), out.end(), 0.0f);
    std::vector<double> act(I);
    for (int t = 0; t < T; ++t) {
        std::vector<double> tok_out(D, 0.0);
        const float* xt = &x[static_cast<size_t>(t) * D];
        for (int k = 0; k < K; ++k) {
            int e = experts[t * K + k];
            double rw = static_cast<double>(weights[t * K + k]);
            const float* wg = &w_gate[static_cast<size_t>(e) * D * I];
            const float* wu = &w_up[static_cast<size_t>(e) * D * I];
            const float* wd = &w_down[static_cast<size_t>(e) * I * D];

            for (int j = 0; j < I; ++j) {
                double g = 0.0, u = 0.0;
                for (int d = 0; d < D; ++d) {
                    double xv = static_cast<double>(xt[d]);
                    g += xv * static_cast<double>(wg[d * I + j]);
                    u += xv * static_cast<double>(wu[d * I + j]);
                }
                double silu_g = g / (1.0 + std::exp(-g));
                act[j] = silu_g * u;
            }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int j = 0; j < I; ++j) {
                    acc += act[j] * static_cast<double>(wd[j * D + d]);
                }
                tok_out[d] += rw * acc;
            }
        }
        for (int d = 0; d < D; ++d) {
            out[static_cast<size_t>(t) * D + d] = static_cast<float>(tok_out[d]);
        }
    }
}

static bool run_case(const std::string& name, int T, int D, int I, int E, int K, uint32_t seed) {
    std::vector<float> h_x(static_cast<size_t>(T) * D);
    std::vector<float> h_rw(static_cast<size_t>(T) * K);
    std::vector<int> h_exp(static_cast<size_t>(T) * K);
    std::vector<float> h_wg(static_cast<size_t>(E) * D * I);
    std::vector<float> h_wu(static_cast<size_t>(E) * D * I);
    std::vector<float> h_wd(static_cast<size_t>(E) * I * D);
    std::vector<float> h_out(static_cast<size_t>(T) * D, 0.0f);
    std::vector<float> h_ref(static_cast<size_t>(T) * D, 0.0f);

    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    leetgpu::fill_random(h_x, -1.0f, 1.0f, seed);
    gen_routing(h_exp, h_rw, T, E, K, seed + 1);
    leetgpu::fill_random(h_wg, -scale, scale, seed + 2);
    leetgpu::fill_random(h_wu, -scale, scale, seed + 3);
    leetgpu::fill_random(h_wd, -scale, scale, seed + 4);

    ref_moe_swiglu(h_x, h_rw, h_exp, h_wg, h_wu, h_wd, h_ref, T, D, I, E, K);

    float *d_x = nullptr, *d_rw = nullptr, *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr, *d_out = nullptr;
    int* d_exp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, sizeof(float) * h_x.size()));
    CUDA_CHECK(cudaMalloc(&d_rw, sizeof(float) * h_rw.size()));
    CUDA_CHECK(cudaMalloc(&d_exp, sizeof(int) * h_exp.size()));
    CUDA_CHECK(cudaMalloc(&d_wg, sizeof(float) * h_wg.size()));
    CUDA_CHECK(cudaMalloc(&d_wu, sizeof(float) * h_wu.size()));
    CUDA_CHECK(cudaMalloc(&d_wd, sizeof(float) * h_wd.size()));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * h_out.size()));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), sizeof(float) * h_x.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), sizeof(float) * h_rw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_exp, h_exp.data(), sizeof(int) * h_exp.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), sizeof(float) * h_wg.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), sizeof(float) * h_wu.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), sizeof(float) * h_wd.size(), cudaMemcpyHostToDevice));
    // Poison output buffer to ensure solve() initializes/overwrites it
    std::vector<float> poison(h_out.size(), 123.0f);
    CUDA_CHECK(cudaMemcpy(d_out, poison.data(), sizeof(float) * h_out.size(), cudaMemcpyHostToDevice));

    solve(d_x, d_rw, d_exp, d_wg, d_wu, d_wd, d_out, T, D, I, E, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * h_out.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_rw));
    CUDA_CHECK(cudaFree(d_exp));
    CUDA_CHECK(cudaFree(d_wg));
    CUDA_CHECK(cudaFree(d_wu));
    CUDA_CHECK(cudaFree(d_wd));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test(name, h_out.data(), h_ref.data(), h_out.size(), 1e-3f, 1e-3f);
}

static void run_bench_case(const std::string& name, int T, int D, int I, int E, int K,
                           const leetgpu::RunConfig& cfg) {
    std::vector<float> h_x(static_cast<size_t>(T) * D);
    std::vector<float> h_rw(static_cast<size_t>(T) * K);
    std::vector<int> h_exp(static_cast<size_t>(T) * K);
    std::vector<float> h_wg(static_cast<size_t>(E) * D * I);
    std::vector<float> h_wu(static_cast<size_t>(E) * D * I);
    std::vector<float> h_wd(static_cast<size_t>(E) * I * D);

    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    leetgpu::fill_random(h_x, -1.0f, 1.0f, 1);
    gen_routing(h_exp, h_rw, T, E, K, 2);
    leetgpu::fill_random(h_wg, -scale, scale, 3);
    leetgpu::fill_random(h_wu, -scale, scale, 4);
    leetgpu::fill_random(h_wd, -scale, scale, 5);

    float *d_x = nullptr, *d_rw = nullptr, *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr, *d_out = nullptr;
    int* d_exp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, sizeof(float) * h_x.size()));
    CUDA_CHECK(cudaMalloc(&d_rw, sizeof(float) * h_rw.size()));
    CUDA_CHECK(cudaMalloc(&d_exp, sizeof(int) * h_exp.size()));
    CUDA_CHECK(cudaMalloc(&d_wg, sizeof(float) * h_wg.size()));
    CUDA_CHECK(cudaMalloc(&d_wu, sizeof(float) * h_wu.size()));
    CUDA_CHECK(cudaMalloc(&d_wd, sizeof(float) * h_wd.size()));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * static_cast<size_t>(T) * D));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), sizeof(float) * h_x.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), sizeof(float) * h_rw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_exp, h_exp.data(), sizeof(int) * h_exp.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), sizeof(float) * h_wg.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), sizeof(float) * h_wu.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), sizeof(float) * h_wd.size(), cudaMemcpyHostToDevice));

    // 3 GEMMs per active (token, expert): gate, up, down -> 6 * T * K * D * I FLOPs
    double flops = 6.0 * static_cast<double>(T) * K * D * I;
    leetgpu::run_benchmark(
        name,
        [&]() { solve(d_x, d_rw, d_exp, d_wg, d_wu, d_wd, d_out, T, D, I, E, K); },
        cfg, 0.0, flops);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_rw));
    CUDA_CHECK(cudaFree(d_exp));
    CUDA_CHECK(cudaFree(d_wg));
    CUDA_CHECK(cudaFree(d_wu));
    CUDA_CHECK(cudaFree(d_wd));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (Fused MoE SwiGLU Layer) ===\n");
        all_ok &= run_case("T=4, D=16, I=32, E=4, K=2", 4, 16, 32, 4, 2, 1);
        all_ok &= run_case("T=17, D=64, I=128, E=8, K=2", 17, 64, 128, 8, 2, 2);
        all_ok &= run_case("T=64, D=128, I=256, E=8, K=2", 64, 128, 256, 8, 2, 3);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (Fused MoE SwiGLU Layer) ===\n");
        run_bench_case("T=1024, D=1024, I=2048, E=8, K=2", 1024, 1024, 2048, 8, 2, cfg);
        run_bench_case("T=2048, D=2048, I=4096, E=8, K=2", 2048, 2048, 4096, 8, 2, cfg);
    }
    return EXIT_SUCCESS;
}
