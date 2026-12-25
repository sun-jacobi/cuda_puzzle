#include <cuda_runtime.h>
#include <cooperative_groups.h>

template<typename T, typename F>
__device__ __host__ constexpr F ceil_div(T a, F b) {
    return (static_cast<F>(a) + b - 1) / b;
}

__device__ float warp_scan(float value) {
    int lane_id = threadIdx.x % 32;
    #pragma unroll
    for (int s = 1; s <= 16; s = s << 1) {
        float tmp = __shfl_up_sync(0xFFFFFFFF, value, s);
        if (lane_id >= s)
            value += tmp;
    }
    return value;
}

__device__ float warp_scan_exclusive(float value) {
    int lane_id = threadIdx.x % 32;
    value = warp_scan(value);
    value = __shfl_up_sync(0xFFFFFFFF, value, 1);
    return (lane_id == 0) ? 0.0f : value;
}

__device__ float block_scan(float value) {
    value = warp_scan(value);
    __shared__ float work_space[32];
    int lane_id = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;
    int num_warp = ceil_div(blockDim.x, 32);
    if (lane_id == 31) {
        work_space[warp_id] = value;
    }
    __syncthreads();

    if (warp_id == 0) {
        bool inbound = lane_id < num_warp;
        float sum = inbound ? work_space[lane_id] : 0.0F;
        sum = warp_scan_exclusive(sum);
        work_space[lane_id] = sum;
    }
    __syncthreads();
    float offset = work_space[warp_id];
    return value + offset;
}


namespace cg = cooperative_groups;

__global__ void scan(const float * __restrict__ input,
                      float * __restrict__ output, 
                      int N, 
                      float * __restrict__ work_space) {
    auto grid = cg::this_grid();
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float grid_offset = 0.0f;
    int VN = N / 4;

    __shared__ float block_offset;
    const auto * v_input = reinterpret_cast<const float4 *>(input);
    auto * v_output = reinterpret_cast<float4 *>(output);

    for (int base = 0; base < VN; base += stride) {
        int i = base + idx;
        float4 value = (i < VN) ? v_input[base + idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        value.y += value.x;
        value.z += value.y;
        value.w += value.z;
        
        float sum = block_scan(value.w);
        float excl = sum - value.w;

        if (tid == blockDim.x - 1) work_space[bid] = sum;
        grid.sync();

        if (bid == 0) {
            if (tid == 0) block_offset = 0.0f;
            __syncthreads();

            for (int sb = 0; sb < gridDim.x; sb += blockDim.x) {
                int sbi = sb + tid;
                float offset = (sbi < gridDim.x) ? work_space[sbi] : 0.0f;   
                offset = block_scan(offset);
                float cur_offset = block_offset;
                if (sbi < gridDim.x)
                    work_space[sbi] = offset + cur_offset;
                __syncthreads();
                if (tid == blockDim.x - 1)
                    block_offset = cur_offset + offset;
                __syncthreads();
            }
        }
        grid.sync();
        float block_offset = (bid != 0) ? work_space[bid - 1] : 0.0f;
        if (i < VN) {
            float total_offset = grid_offset + block_offset + excl;
            value.x += total_offset;
            value.y += total_offset;
            value.z += total_offset;
            value.w += total_offset;
            v_output[i] = value;
        }
        grid_offset += work_space[gridDim.x - 1];
        grid.sync();
    }

    if (bid == 0 && tid == 0) {
        float acc = grid_offset;
        for (int tail = VN << 2; tail < N; ++tail) {
            acc += input[tail];
            output[tail] = acc;
        }
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int num_thread = 256;
    int num_block_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&num_block_per_sm, scan, num_thread, 0);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int num_max_block = prop.multiProcessorCount * num_block_per_sm;
    
    dim3 gridDim(num_max_block);
    dim3 blockDim(num_thread);
    
    float * work_space;
    cudaMalloc(&work_space, sizeof(float) * (num_max_block));
    void * args[] = { (void*)&input, (void*)&output, (void*)&N, (void*)&work_space };
    cudaLaunchCooperativeKernel((void*) scan, gridDim, blockDim, args);
    cudaDeviceSynchronize();
    cudaFree(work_space);
}
