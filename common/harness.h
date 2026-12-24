#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err__));                               \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

namespace leetgpu {

struct RunConfig {
    bool run_test = true;
    bool run_bench = false;
    bool flush_l2 = false;
    int warmup = 10;
    int iters = 50;
};

inline RunConfig parse_args(int argc, char** argv) {
    RunConfig cfg;
    bool mode_set = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--test") {
            if (!mode_set) {
                cfg.run_test = false;
                cfg.run_bench = false;
                mode_set = true;
            }
            cfg.run_test = true;
        } else if (arg == "--bench") {
            if (!mode_set) {
                cfg.run_test = false;
                cfg.run_bench = false;
                mode_set = true;
            }
            cfg.run_bench = true;
        } else if (arg == "--all") {
            cfg.run_test = true;
            cfg.run_bench = true;
            mode_set = true;
        } else if (arg == "--flush-l2") {
            cfg.flush_l2 = true;
        } else if (arg == "--warmup" && i + 1 < argc) {
            cfg.warmup = std::atoi(argv[++i]);
        } else if (arg == "--iters" && i + 1 < argc) {
            cfg.iters = std::atoi(argv[++i]);
        }
    }
    return cfg;
}

inline void print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU: %s (SM %d.%d, %.1f GB)\n", prop.name, prop.major, prop.minor,
           static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
}

inline void fill_random(std::vector<float>& vec, float lo = -1.0f,
                        float hi = 1.0f, uint32_t seed = 42) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& x : vec) {
        x = dist(gen);
    }
}

struct CheckResult {
    bool passed = true;
    size_t num_mismatches = 0;
    float max_abs_err = 0.0f;
    float max_rel_err = 0.0f;
};

inline CheckResult compare_arrays(const float* got, const float* ref, size_t n,
                                  float rtol = 1e-4f, float atol = 1e-4f,
                                  int max_print = 5) {
    CheckResult res;
    int printed = 0;
    for (size_t i = 0; i < n; ++i) {
        float g = got[i];
        float r = ref[i];
        bool bad = std::isnan(g) || std::isinf(g);
        float abs_err = std::fabs(g - r);
        float rel_err = abs_err / (std::fabs(r) + 1e-8f);
        if (!bad) {
            if (abs_err > res.max_abs_err) res.max_abs_err = abs_err;
            if (rel_err > res.max_rel_err) res.max_rel_err = rel_err;
            if (abs_err > atol + rtol * std::fabs(r)) {
                bad = true;
            }
        }
        if (bad) {
            res.passed = false;
            res.num_mismatches++;
            if (printed < max_print) {
                printf("    mismatch at idx %zu: got=%.6f, ref=%.6f (abs=%.2e, rel=%.2e)\n",
                       i, g, r, abs_err, rel_err);
                printed++;
            }
        }
    }
    return res;
}

inline bool report_test(const std::string& name, const float* got,
                        const float* ref, size_t n, float rtol = 1e-4f,
                        float atol = 1e-4f) {
    CheckResult r = compare_arrays(got, ref, n, rtol, atol);
    if (r.passed) {
        printf("  [PASS] %-36s (max_abs=%.2e, max_rel=%.2e)\n", name.c_str(),
               r.max_abs_err, r.max_rel_err);
    } else {
        printf("  [FAIL] %-36s (%zu/%zu mismatches, max_abs=%.2e, max_rel=%.2e)\n",
               name.c_str(), r.num_mismatches, n, r.max_abs_err, r.max_rel_err);
    }
    return r.passed;
}

class L2Flusher {
   public:
    L2Flusher(bool enabled) : enabled_(enabled) {
        if (enabled_) {
            int dev = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            int l2_bytes = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));
            size_ = std::max<size_t>(static_cast<size_t>(l2_bytes) * 2, 64ULL * 1024 * 1024);
            CUDA_CHECK(cudaMalloc(&buf_, size_));
        }
    }
    ~L2Flusher() {
        if (buf_) cudaFree(buf_);
    }
    void flush() {
        if (enabled_ && buf_) {
            CUDA_CHECK(cudaMemset(buf_, 0, size_));
        }
    }

   private:
    bool enabled_ = false;
    size_t size_ = 0;
    void* buf_ = nullptr;
};

inline void run_benchmark(const std::string& name,
                          const std::function<void()>& fn,
                          const RunConfig& cfg, double bytes_moved = 0.0,
                          double flops = 0.0) {
    L2Flusher flusher(cfg.flush_l2);

    for (int i = 0; i < cfg.warmup; ++i) {
        flusher.flush();
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<float> times_ms(cfg.iters);
    for (int i = 0; i < cfg.iters; ++i) {
        flusher.flush();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(start));
        fn();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventElapsedTime(&times_ms[i], start, stop));
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::sort(times_ms.begin(), times_ms.end());
    double min_ms = times_ms.front();
    double median_ms = times_ms[times_ms.size() / 2];
    double p95_ms = times_ms[static_cast<size_t>(0.95 * (times_ms.size() - 1))];
    double mean_ms = std::accumulate(times_ms.begin(), times_ms.end(), 0.0) /
                     static_cast<double>(times_ms.size());

    double sec = median_ms * 1e-3;
    printf("  %-34s | min: %7.3f ms | med: %7.3f ms | mean: %7.3f ms | p95: %7.3f ms",
           name.c_str(), min_ms, median_ms, mean_ms, p95_ms);
    if (bytes_moved > 0.0) {
        double gbps = (bytes_moved / sec) / 1e9;
        printf(" | %7.1f GB/s", gbps);
    }
    if (flops > 0.0) {
        double gflops = (flops / sec) / 1e9;
        if (gflops >= 1000.0) {
            printf(" | %6.2f TFLOPS", gflops / 1e3);
        } else {
            printf(" | %6.1f GFLOPS", gflops);
        }
    }
    printf("\n");
}

}  // namespace leetgpu
