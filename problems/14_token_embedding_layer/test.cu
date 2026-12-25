#include "harness.h"

extern "C" void solve(const int* token_ids,
                      const int* position_ids,
                      const float* token_embeddings,
                      const float* position_embeddings,
                      const float* gamma,
                      const float* beta,
                      float* output,
                      int B, int T, int V, int P, int D, float eps);

static void ref_token_embedding(const std::vector<int>& token_ids,
                                const std::vector<int>& position_ids,
                                const std::vector<float>& tok_emb,
                                const std::vector<float>& pos_emb,
                                const std::vector<float>& gamma,
                                const std::vector<float>& beta,
                                std::vector<float>& out,
                                int B, int T, int D, float eps) {
    std::vector<double> x(D);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            int tid = token_ids[static_cast<size_t>(b) * T + t];
            int pid = position_ids[t];
            const float* te = &tok_emb[static_cast<size_t>(tid) * D];
            const float* pe = &pos_emb[static_cast<size_t>(pid) * D];

            double sum = 0.0;
            for (int d = 0; d < D; ++d) {
                x[d] = static_cast<double>(te[d]) + static_cast<double>(pe[d]);
                sum += x[d];
            }
            double mean = sum / static_cast<double>(D);

            double var_sum = 0.0;
            for (int d = 0; d < D; ++d) {
                double diff = x[d] - mean;
                var_sum += diff * diff;
            }
            double inv_std = 1.0 / std::sqrt(var_sum / static_cast<double>(D) + static_cast<double>(eps));

            float* o = &out[(static_cast<size_t>(b) * T + t) * D];
            for (int d = 0; d < D; ++d) {
                o[d] = static_cast<float>(static_cast<double>(gamma[d]) * (x[d] - mean) * inv_std +
                                          static_cast<double>(beta[d]));
            }
        }
    }
}

static bool run_example1() {
    int B = 1, T = 2, V = 3, P = 2, D = 4;
    float eps = 1e-5f;
    std::vector<int> h_tok_ids = {2, 0};
    std::vector<int> h_pos_ids = {0, 1};
    std::vector<float> h_tok_emb = {
         1.0f,  2.0f,  3.0f,  4.0f,
         0.0f,  1.0f,  0.0f, -1.0f,
         2.0f,  0.0f, -2.0f,  0.0f,
    };
    std::vector<float> h_pos_emb = {
         0.0f,  0.0f,  0.0f,  0.0f,
         1.0f,  0.0f, -1.0f,  0.0f,
    };
    std::vector<float> h_gamma = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> h_beta  = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> h_out(B * T * D, 0.0f), h_ref(B * T * D, 0.0f);

    ref_token_embedding(h_tok_ids, h_pos_ids, h_tok_emb, h_pos_emb, h_gamma, h_beta, h_ref, B, T, D, eps);

    int *d_tok_ids = nullptr, *d_pos_ids = nullptr;
    float *d_tok_emb = nullptr, *d_pos_emb = nullptr, *d_gamma = nullptr, *d_beta = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok_ids, sizeof(int) * h_tok_ids.size()));
    CUDA_CHECK(cudaMalloc(&d_pos_ids, sizeof(int) * h_pos_ids.size()));
    CUDA_CHECK(cudaMalloc(&d_tok_emb, sizeof(float) * h_tok_emb.size()));
    CUDA_CHECK(cudaMalloc(&d_pos_emb, sizeof(float) * h_pos_emb.size()));
    CUDA_CHECK(cudaMalloc(&d_gamma, sizeof(float) * D));
    CUDA_CHECK(cudaMalloc(&d_beta, sizeof(float) * D));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * h_out.size()));

    CUDA_CHECK(cudaMemcpy(d_tok_ids, h_tok_ids.data(), sizeof(int) * h_tok_ids.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_ids, h_pos_ids.data(), sizeof(int) * h_pos_ids.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok_emb, h_tok_emb.data(), sizeof(float) * h_tok_emb.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_emb, h_pos_emb.data(), sizeof(float) * h_pos_emb.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), sizeof(float) * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), sizeof(float) * D, cudaMemcpyHostToDevice));

    solve(d_tok_ids, d_pos_ids, d_tok_emb, d_pos_emb, d_gamma, d_beta, d_out, B, T, V, P, D, eps);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * h_out.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_tok_ids));
    CUDA_CHECK(cudaFree(d_pos_ids));
    CUDA_CHECK(cudaFree(d_tok_emb));
    CUDA_CHECK(cudaFree(d_pos_emb));
    CUDA_CHECK(cudaFree(d_gamma));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test("Example 1 (B=1,T=2,V=3,P=2,D=4)", h_out.data(), h_ref.data(), h_out.size(), 1e-4f, 1e-4f);
}

static bool run_case(const std::string& name, int B, int T, int V, int P, int D, uint32_t seed) {
    float eps = 1e-5f;
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> tok_dist(0, V - 1);
    std::uniform_int_distribution<int> pos_dist(0, P - 1);

    std::vector<int> h_tok_ids(static_cast<size_t>(B) * T);
    std::vector<int> h_pos_ids(T);
    for (int& x : h_tok_ids) x = tok_dist(gen);
    for (int& x : h_pos_ids) x = pos_dist(gen);

    std::vector<float> h_tok_emb(static_cast<size_t>(V) * D);
    std::vector<float> h_pos_emb(static_cast<size_t>(P) * D);
    std::vector<float> h_gamma(D), h_beta(D);
    std::vector<float> h_out(static_cast<size_t>(B) * T * D, 0.0f);
    std::vector<float> h_ref(static_cast<size_t>(B) * T * D, 0.0f);

    leetgpu::fill_random(h_tok_emb, -2.0f, 2.0f, seed + 1);
    leetgpu::fill_random(h_pos_emb, -1.0f, 1.0f, seed + 2);
    leetgpu::fill_random(h_gamma, 0.5f, 1.5f, seed + 3);
    leetgpu::fill_random(h_beta, -0.5f, 0.5f, seed + 4);

    ref_token_embedding(h_tok_ids, h_pos_ids, h_tok_emb, h_pos_emb, h_gamma, h_beta, h_ref, B, T, D, eps);

    int *d_tok_ids = nullptr, *d_pos_ids = nullptr;
    float *d_tok_emb = nullptr, *d_pos_emb = nullptr, *d_gamma = nullptr, *d_beta = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok_ids, sizeof(int) * h_tok_ids.size()));
    CUDA_CHECK(cudaMalloc(&d_pos_ids, sizeof(int) * h_pos_ids.size()));
    CUDA_CHECK(cudaMalloc(&d_tok_emb, sizeof(float) * h_tok_emb.size()));
    CUDA_CHECK(cudaMalloc(&d_pos_emb, sizeof(float) * h_pos_emb.size()));
    CUDA_CHECK(cudaMalloc(&d_gamma, sizeof(float) * D));
    CUDA_CHECK(cudaMalloc(&d_beta, sizeof(float) * D));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * h_out.size()));

    CUDA_CHECK(cudaMemcpy(d_tok_ids, h_tok_ids.data(), sizeof(int) * h_tok_ids.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_ids, h_pos_ids.data(), sizeof(int) * h_pos_ids.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok_emb, h_tok_emb.data(), sizeof(float) * h_tok_emb.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_emb, h_pos_emb.data(), sizeof(float) * h_pos_emb.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), sizeof(float) * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), sizeof(float) * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0x7f, sizeof(float) * h_out.size()));

    solve(d_tok_ids, d_pos_ids, d_tok_emb, d_pos_emb, d_gamma, d_beta, d_out, B, T, V, P, D, eps);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sizeof(float) * h_out.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_tok_ids));
    CUDA_CHECK(cudaFree(d_pos_ids));
    CUDA_CHECK(cudaFree(d_tok_emb));
    CUDA_CHECK(cudaFree(d_pos_emb));
    CUDA_CHECK(cudaFree(d_gamma));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_out));

    return leetgpu::report_test(name, h_out.data(), h_ref.data(), h_out.size(), 1e-4f, 1e-4f);
}

static void run_bench_case(const std::string& name, int B, int T, int V, int P, int D,
                           const leetgpu::RunConfig& cfg) {
    float eps = 1e-5f;
    std::mt19937 gen(42);
    std::uniform_int_distribution<int> tok_dist(0, V - 1);
    std::uniform_int_distribution<int> pos_dist(0, P - 1);

    std::vector<int> h_tok_ids(static_cast<size_t>(B) * T);
    std::vector<int> h_pos_ids(T);
    for (int& x : h_tok_ids) x = tok_dist(gen);
    for (int& x : h_pos_ids) x = pos_dist(gen);

    std::vector<float> h_tok_emb(static_cast<size_t>(V) * D);
    std::vector<float> h_pos_emb(static_cast<size_t>(P) * D);
    std::vector<float> h_gamma(D), h_beta(D);
    leetgpu::fill_random(h_tok_emb, -1.0f, 1.0f, 1);
    leetgpu::fill_random(h_pos_emb, -1.0f, 1.0f, 2);
    leetgpu::fill_random(h_gamma, 0.5f, 1.5f, 3);
    leetgpu::fill_random(h_beta, -0.5f, 0.5f, 4);

    int *d_tok_ids = nullptr, *d_pos_ids = nullptr;
    float *d_tok_emb = nullptr, *d_pos_emb = nullptr, *d_gamma = nullptr, *d_beta = nullptr, *d_out = nullptr;
    size_t out_n = static_cast<size_t>(B) * T * D;
    CUDA_CHECK(cudaMalloc(&d_tok_ids, sizeof(int) * h_tok_ids.size()));
    CUDA_CHECK(cudaMalloc(&d_pos_ids, sizeof(int) * h_pos_ids.size()));
    CUDA_CHECK(cudaMalloc(&d_tok_emb, sizeof(float) * h_tok_emb.size()));
    CUDA_CHECK(cudaMalloc(&d_pos_emb, sizeof(float) * h_pos_emb.size()));
    CUDA_CHECK(cudaMalloc(&d_gamma, sizeof(float) * D));
    CUDA_CHECK(cudaMalloc(&d_beta, sizeof(float) * D));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * out_n));

    CUDA_CHECK(cudaMemcpy(d_tok_ids, h_tok_ids.data(), sizeof(int) * h_tok_ids.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_ids, h_pos_ids.data(), sizeof(int) * h_pos_ids.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok_emb, h_tok_emb.data(), sizeof(float) * h_tok_emb.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_emb, h_pos_emb.data(), sizeof(float) * h_pos_emb.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), sizeof(float) * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), sizeof(float) * D, cudaMemcpyHostToDevice));

    // Minimum traffic: read token_emb rows (B*T*D) + read pos_emb rows (T*D) + write output (B*T*D)
    double bytes = sizeof(float) * (2.0 * static_cast<double>(out_n) + static_cast<double>(T) * D);
    leetgpu::run_benchmark(
        name,
        [&]() { solve(d_tok_ids, d_pos_ids, d_tok_emb, d_pos_emb, d_gamma, d_beta, d_out, B, T, V, P, D, eps); },
        cfg, bytes, 0.0);

    CUDA_CHECK(cudaFree(d_tok_ids));
    CUDA_CHECK(cudaFree(d_pos_ids));
    CUDA_CHECK(cudaFree(d_tok_emb));
    CUDA_CHECK(cudaFree(d_pos_emb));
    CUDA_CHECK(cudaFree(d_gamma));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_out));
}

int main(int argc, char** argv) {
    auto cfg = leetgpu::parse_args(argc, argv);
    leetgpu::print_device_info();

    bool all_ok = true;
    if (cfg.run_test) {
        printf("\n=== Correctness Tests (Token Embedding Layer) ===\n");
        all_ok &= run_example1();
        all_ok &= run_case("B=1, T=1, V=1, P=1, D=1", 1, 1, 1, 1, 1, 1);
        all_ok &= run_case("B=2, T=7, V=50, P=16, D=37", 2, 7, 50, 16, 37, 2);
        all_ok &= run_case("B=4, T=64, V=1000, P=128, D=256", 4, 64, 1000, 128, 256, 3);
        all_ok &= run_case("B=8, T=128, V=5000, P=512, D=768", 8, 128, 5000, 512, 768, 4);
        all_ok &= run_case("B=4, T=64, V=2000, P=256, D=1024", 4, 64, 2000, 256, 1024, 5);
        if (!all_ok) {
            printf("\nSome tests FAILED!\n");
            return EXIT_FAILURE;
        }
        printf("\nAll tests PASSED!\n");
    }

    if (cfg.run_bench) {
        printf("\n=== Benchmarks (Token Embedding Layer) ===\n");
        run_bench_case("B=16, T=256, V=30000, P=2048, D=768", 16, 256, 30000, 2048, 768, cfg);
        run_bench_case("B=32, T=512, V=30000, P=2048, D=768 (LeetGPU)", 32, 512, 30000, 2048, 768, cfg);
    }
    return EXIT_SUCCESS;
}
