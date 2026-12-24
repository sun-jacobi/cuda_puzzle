#include <cuda_runtime.h>

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    // TODO: Implement parallel sum reduction into output[0]
    // Hint: remember output[0] may not be initialized to 0!
}
