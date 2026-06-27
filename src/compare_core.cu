#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "param.h"

#define CUDA_CHECK(err) do { \
    cudaError_t err_ = (err); \
    if (err_ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

static double now_ms()
{
    using clock = std::chrono::steady_clock;
    static const auto start = clock::now();
    auto elapsed = clock::now() - start;
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

static uint32_t next_u32(uint32_t *state)
{
    *state = (*state * 1664525u) + 1013904223u;
    return *state;
}

static void fill_data(uint16_t *data, size_t count, uint32_t seed)
{
    uint32_t state = seed;
    for (size_t i = 0; i < count; i++) {
        data[i] = (uint16_t)(next_u32(&state) & 0x0FFFu);
    }
}

static int default_batch()
{
#if (scloudplus_l == 128)
    return 2048;
#elif (scloudplus_l == 192)
    return 1536;
#else
    return 1024;
#endif
}

static void cpu_mul_add_as_batch(const uint16_t *A,
                                 const uint16_t *S,
                                 const uint16_t *E,
                                 uint16_t *B,
                                 int batch)
{
    const size_t s_stride = (size_t)scloudplus_nbar * scloudplus_n;
    const size_t b_stride = (size_t)scloudplus_m * scloudplus_nbar;

    for (int item = 0; item < batch; item++) {
        const uint16_t *s_item = S + (size_t)item * s_stride;
        const uint16_t *e_item = E + (size_t)item * b_stride;
        uint16_t *b_item = B + (size_t)item * b_stride;

        for (int row = 0; row < scloudplus_m; row++) {
            for (int col = 0; col < scloudplus_nbar; col++) {
                uint32_t sum = e_item[row * scloudplus_nbar + col];
                for (int k = 0; k < scloudplus_n; k++) {
                    sum += (uint32_t)A[row * scloudplus_n + k] *
                           s_item[col * scloudplus_n + k];
                }
                b_item[row * scloudplus_nbar + col] = (uint16_t)(sum & 0x0FFFu);
            }
        }
    }
}

#define WARPS_PER_BLOCK 8

__global__ static void gpu_mul_add_as_batch_kernel(const uint16_t *A,
                                                   const uint16_t *S,
                                                   const uint16_t *E,
                                                   uint16_t *B,
                                                   int batch)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    const int item = blockIdx.y;
    const unsigned int mask = 0xFFFFFFFFu;

    if (item < batch && row < scloudplus_m) {
        const size_t s_stride = (size_t)scloudplus_nbar * scloudplus_n;
        const size_t b_stride = (size_t)scloudplus_m * scloudplus_nbar;
        const uint16_t *s_item = S + (size_t)item * s_stride;
        const uint16_t *e_item = E + (size_t)item * b_stride;
        uint16_t *b_item = B + (size_t)item * b_stride;
        uint32_t sum[scloudplus_nbar];

#pragma unroll
        for (int col = 0; col < scloudplus_nbar; col++) {
            sum[col] = 0;
        }

        for (int k = lane; k < scloudplus_n; k += 32) {
            const uint32_t a = A[row * scloudplus_n + k];
#pragma unroll
            for (int col = 0; col < scloudplus_nbar; col++) {
                sum[col] += a * s_item[col * scloudplus_n + k];
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
            for (int col = 0; col < scloudplus_nbar; col++) {
                sum[col] += __shfl_down_sync(mask, sum[col], offset);
            }
        }

        if (lane == 0) {
#pragma unroll
            for (int col = 0; col < scloudplus_nbar; col++) {
                uint32_t out = sum[col] + e_item[row * scloudplus_nbar + col];
                b_item[row * scloudplus_nbar + col] = (uint16_t)(out & 0x0FFFu);
            }
        }
    }
}

static void gpu_mul_add_as_batch(const uint16_t *h_A,
                                 const uint16_t *h_S,
                                 const uint16_t *h_E,
                                 uint16_t *h_B,
                                 int batch,
                                 float *kernel_ms)
{
    uint16_t *d_A = nullptr;
    uint16_t *d_S = nullptr;
    uint16_t *d_E = nullptr;
    uint16_t *d_B = nullptr;
    cudaEvent_t kernel_start;
    cudaEvent_t kernel_stop;
    const size_t a_size = (size_t)scloudplus_m * scloudplus_n * sizeof(uint16_t);
    const size_t s_size = (size_t)batch * scloudplus_nbar * scloudplus_n * sizeof(uint16_t);
    const size_t b_size = (size_t)batch * scloudplus_m * scloudplus_nbar * sizeof(uint16_t);

    CUDA_CHECK(cudaMalloc((void **)&d_A, a_size));
    CUDA_CHECK(cudaMalloc((void **)&d_S, s_size));
    CUDA_CHECK(cudaMalloc((void **)&d_E, b_size));
    CUDA_CHECK(cudaMalloc((void **)&d_B, b_size));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, a_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S, h_S, s_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_E, h_E, b_size, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventCreate(&kernel_start));
    CUDA_CHECK(cudaEventCreate(&kernel_stop));

    dim3 threads(32 * WARPS_PER_BLOCK);
    dim3 blocks((scloudplus_m + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, batch);
    CUDA_CHECK(cudaEventRecord(kernel_start));
    gpu_mul_add_as_batch_kernel<<<blocks, threads>>>(d_A, d_S, d_E, d_B, batch);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(kernel_stop));
    CUDA_CHECK(cudaEventSynchronize(kernel_stop));
    CUDA_CHECK(cudaEventElapsedTime(kernel_ms, kernel_start, kernel_stop));
    CUDA_CHECK(cudaMemcpy(h_B, d_B, b_size, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(kernel_start));
    CUDA_CHECK(cudaEventDestroy(kernel_stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_S));
    CUDA_CHECK(cudaFree(d_E));
    CUDA_CHECK(cudaFree(d_B));
}

static void verify_same(const uint16_t *cpu, const uint16_t *gpu, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        if (cpu[i] != gpu[i]) {
            std::fprintf(stderr, "Mismatch at %zu: CPU=%u GPU=%u\n", i, cpu[i], gpu[i]);
            std::exit(EXIT_FAILURE);
        }
    }
}

int main(int argc, char **argv)
{
    int batch = default_batch();
    if (argc > 1) {
        batch = std::atoi(argv[1]);
        if (batch <= 0) {
            std::fprintf(stderr, "Usage: %s [positive_batch]\n", argv[0]);
            return EXIT_FAILURE;
        }
    }

    const size_t a_count = (size_t)scloudplus_m * scloudplus_n;
    const size_t s_count = (size_t)batch * scloudplus_nbar * scloudplus_n;
    const size_t b_count = (size_t)batch * scloudplus_m * scloudplus_nbar;
    uint16_t *A = (uint16_t *)std::malloc(a_count * sizeof(uint16_t));
    uint16_t *S = (uint16_t *)std::malloc(s_count * sizeof(uint16_t));
    uint16_t *E = (uint16_t *)std::malloc(b_count * sizeof(uint16_t));
    uint16_t *B_cpu = (uint16_t *)std::malloc(b_count * sizeof(uint16_t));
    uint16_t *B_gpu = (uint16_t *)std::malloc(b_count * sizeof(uint16_t));

    if (!A || !S || !E || !B_cpu || !B_gpu) {
        std::fprintf(stderr, "Host allocation failed. Try a smaller batch.\n");
        return EXIT_FAILURE;
    }

    fill_data(A, a_count, 1u);
    fill_data(S, s_count, 2u);
    fill_data(E, b_count, 3u);

    std::printf("SCloud+ %d core batch benchmark: B = A*S + E\n", scloudplus_l);
    std::printf("m=%d n=%d nbar=%d batch=%d\n",
                scloudplus_m, scloudplus_n, scloudplus_nbar, batch);

    double cpu_start = now_ms();
    cpu_mul_add_as_batch(A, S, E, B_cpu, batch);
    double cpu_ms = now_ms() - cpu_start;

    CUDA_CHECK(cudaFree(0));
    float gpu_kernel_ms = 0.0f;
    double gpu_start = now_ms();
    gpu_mul_add_as_batch(A, S, E, B_gpu, batch, &gpu_kernel_ms);
    double gpu_ms = now_ms() - gpu_start;

    verify_same(B_cpu, B_gpu, b_count);
    std::printf("Correctness: PASSED\n");
    std::printf("CPU ordinary time:       %.3f ms\n", cpu_ms);
    std::printf("GPU total time:          %.3f ms\n", gpu_ms);
    std::printf("GPU core kernel time:    %.3f ms\n", gpu_kernel_ms);
    std::printf("Total speedup:           %.2fx\n", cpu_ms / gpu_ms);
    std::printf("Core kernel speedup:     %.2fx\n", cpu_ms / gpu_kernel_ms);

    std::free(A);
    std::free(S);
    std::free(E);
    std::free(B_cpu);
    std::free(B_gpu);
    return EXIT_SUCCESS;
}
