#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aes.h"
#include "matrix_cuda.h"
#include "param.h"

#define CUDA_CHECK(err) do { \
    cudaError_t err_ = (err); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static void *checked_host_alloc(size_t size, const char *name)
{
    void *ptr = malloc(size);
    if (ptr == NULL) {
        fprintf(stderr, "Host allocation failed for %s (%zu bytes)\n", name, size);
        exit(EXIT_FAILURE);
    }
    return ptr;
}

static void generate_matrix_a(const uint8_t *seedA, uint16_t *A)
{
    const int rows_per_batch = 8;
    uint32_t row_in[rows_per_batch * scloudplus_block_rowlen];
    uint16_t row_out[rows_per_batch * scloudplus_n];
    uint8_t aes_key_schedule[16 * 11];

    AES128_load_schedule(seedA, aes_key_schedule);
    for (int i = 0; i < scloudplus_m; i += rows_per_batch) {
        int batch_rows = rows_per_batch;
        if (i + batch_rows > scloudplus_m) {
            batch_rows = scloudplus_m - i;
        }

        memset(row_in, 0, sizeof(row_in));
        for (int q = 0; q < batch_rows; q++) {
            for (int p = 0; p < scloudplus_block_number; p++) {
                row_in[q * scloudplus_block_rowlen + scloudplus_block_size * p] =
                    (uint32_t)((i + q) * scloudplus_block_number + p);
            }
        }

        AES128_CTR_enc_sch((uint8_t *)row_in,
                           (size_t)batch_rows * scloudplus_n * sizeof(uint16_t),
                           aes_key_schedule,
                           (uint8_t *)row_out);
        memcpy(A + (size_t)i * scloudplus_n,
               row_out,
               (size_t)batch_rows * scloudplus_n * sizeof(uint16_t));
    }

    AES128_free_schedule(aes_key_schedule);
}

__global__ static void matrixMulKernelCS(const uint16_t *C, const uint16_t *S, uint16_t *out)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < scloudplus_mbar && col < scloudplus_nbar) {
        uint32_t sum = 0;
        for (int k = 0; k < scloudplus_n; ++k) {
            sum += (uint32_t)C[row * scloudplus_n + k] * S[col * scloudplus_n + k];
        }
        out[row * scloudplus_nbar + col] = (uint16_t)(sum & 0x0FFF);
    }
}

__global__ static void matrixMulAddKernelAS(const uint16_t *A,
                                            const uint16_t *S,
                                            const uint16_t *E,
                                            uint16_t *B)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < scloudplus_m && col < scloudplus_nbar) {
        uint32_t sum = E[row * scloudplus_nbar + col];
        for (int k = 0; k < scloudplus_n; ++k) {
            sum += (uint32_t)A[row * scloudplus_n + k] * S[col * scloudplus_n + k];
        }
        B[row * scloudplus_nbar + col] = (uint16_t)(sum & 0x0FFF);
    }
}

__global__ static void matrixMulAddKernelSA(const uint16_t *S,
                                            const uint16_t *A,
                                            const uint16_t *E,
                                            uint16_t *C)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < scloudplus_mbar && col < scloudplus_n) {
        uint32_t sum = E[row * scloudplus_n + col];
        for (int k = 0; k < scloudplus_m; ++k) {
            sum += (uint32_t)S[row * scloudplus_m + k] * A[k * scloudplus_n + col];
        }
        C[row * scloudplus_n + col] = (uint16_t)(sum & 0x0FFF);
    }
}

__global__ static void matrixMulAddKernelSB(const uint16_t *S,
                                            const uint16_t *B,
                                            const uint16_t *E,
                                            uint16_t *out)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < scloudplus_mbar && col < scloudplus_nbar) {
        uint32_t sum = E[row * scloudplus_nbar + col];
        for (int k = 0; k < scloudplus_m; ++k) {
            sum += (uint32_t)S[row * scloudplus_m + k] * B[k * scloudplus_nbar + col];
        }
        out[row * scloudplus_nbar + col] = (uint16_t)(sum & 0x0FFF);
    }
}

extern "C" void scloudplus_mul_cs_gpu(const uint16_t *h_C, const uint16_t *h_S, uint16_t *h_out)
{
    uint16_t *d_C = NULL;
    uint16_t *d_S = NULL;
    uint16_t *d_out = NULL;
    size_t c_size = (size_t)scloudplus_mbar * scloudplus_n * sizeof(uint16_t);
    size_t s_size = (size_t)scloudplus_nbar * scloudplus_n * sizeof(uint16_t);
    size_t out_size = (size_t)scloudplus_mbar * scloudplus_nbar * sizeof(uint16_t);

    CUDA_CHECK(cudaMalloc((void **)&d_C, c_size));
    CUDA_CHECK(cudaMalloc((void **)&d_S, s_size));
    CUDA_CHECK(cudaMalloc((void **)&d_out, out_size));
    CUDA_CHECK(cudaMemcpy(d_C, h_C, c_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S, h_S, s_size, cudaMemcpyHostToDevice));

    dim3 threads(16, 16);
    dim3 blocks((scloudplus_nbar + threads.x - 1) / threads.x,
                (scloudplus_mbar + threads.y - 1) / threads.y);
    matrixMulKernelCS<<<blocks, threads>>>(d_C, d_S, d_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, out_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_S));
    CUDA_CHECK(cudaFree(d_out));
}

extern "C" void scloudplus_mul_add_as_e_gpu(const uint8_t *seedA,
                                             const uint16_t *h_S,
                                             const uint16_t *h_E,
                                             uint16_t *h_B)
{
    static uint16_t *h_A = NULL;
    static uint16_t *d_A = NULL;
    static uint16_t *d_S = NULL;
    static uint16_t *d_E = NULL;
    static uint16_t *d_B = NULL;
    static int initialized = 0;
    size_t a_size = (size_t)scloudplus_m * scloudplus_n * sizeof(uint16_t);
    size_t s_size = (size_t)scloudplus_nbar * scloudplus_n * sizeof(uint16_t);
    size_t b_size = (size_t)scloudplus_m * scloudplus_nbar * sizeof(uint16_t);

    if (!initialized) {
        h_A = (uint16_t *)checked_host_alloc(a_size, "matrix A");
        CUDA_CHECK(cudaMalloc((void **)&d_A, a_size));
        CUDA_CHECK(cudaMalloc((void **)&d_S, s_size));
        CUDA_CHECK(cudaMalloc((void **)&d_E, b_size));
        CUDA_CHECK(cudaMalloc((void **)&d_B, b_size));
        initialized = 1;
    }

    generate_matrix_a(seedA, h_A);
    CUDA_CHECK(cudaMemcpy(d_A, h_A, a_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S, h_S, s_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_E, h_E, b_size, cudaMemcpyHostToDevice));

    dim3 threads(8, 32);
    dim3 blocks((scloudplus_nbar + threads.x - 1) / threads.x,
                (scloudplus_m + threads.y - 1) / threads.y);
    matrixMulAddKernelAS<<<blocks, threads>>>(d_A, d_S, d_E, d_B);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_B, d_B, b_size, cudaMemcpyDeviceToHost));
}

extern "C" void scloudplus_mul_add_sa_e_gpu(const uint8_t *seedA,
                                             const uint16_t *h_S,
                                             const uint16_t *h_E,
                                             uint16_t *h_C)
{
    static uint16_t *h_A = NULL;
    static uint16_t *d_A = NULL;
    static uint16_t *d_S = NULL;
    static uint16_t *d_E = NULL;
    static uint16_t *d_C = NULL;
    static int initialized = 0;
    size_t a_size = (size_t)scloudplus_m * scloudplus_n * sizeof(uint16_t);
    size_t s_size = (size_t)scloudplus_mbar * scloudplus_m * sizeof(uint16_t);
    size_t c_size = (size_t)scloudplus_mbar * scloudplus_n * sizeof(uint16_t);

    if (!initialized) {
        h_A = (uint16_t *)checked_host_alloc(a_size, "matrix A");
        CUDA_CHECK(cudaMalloc((void **)&d_A, a_size));
        CUDA_CHECK(cudaMalloc((void **)&d_S, s_size));
        CUDA_CHECK(cudaMalloc((void **)&d_E, c_size));
        CUDA_CHECK(cudaMalloc((void **)&d_C, c_size));
        initialized = 1;
    }

    generate_matrix_a(seedA, h_A);
    CUDA_CHECK(cudaMemcpy(d_A, h_A, a_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S, h_S, s_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_E, h_E, c_size, cudaMemcpyHostToDevice));

    dim3 threads(32, 8);
    dim3 blocks((scloudplus_n + threads.x - 1) / threads.x,
                (scloudplus_mbar + threads.y - 1) / threads.y);
    matrixMulAddKernelSA<<<blocks, threads>>>(d_S, d_A, d_E, d_C);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_C, d_C, c_size, cudaMemcpyDeviceToHost));
}

extern "C" void scloudplus_mul_add_sb_e_gpu(const uint16_t *h_S,
                                             const uint16_t *h_B,
                                             const uint16_t *h_E,
                                             uint16_t *h_out)
{
    uint16_t *d_S = NULL;
    uint16_t *d_B = NULL;
    uint16_t *d_E = NULL;
    uint16_t *d_out = NULL;
    size_t s_size = (size_t)scloudplus_mbar * scloudplus_m * sizeof(uint16_t);
    size_t b_size = (size_t)scloudplus_m * scloudplus_nbar * sizeof(uint16_t);
    size_t out_size = (size_t)scloudplus_mbar * scloudplus_nbar * sizeof(uint16_t);

    CUDA_CHECK(cudaMalloc((void **)&d_S, s_size));
    CUDA_CHECK(cudaMalloc((void **)&d_B, b_size));
    CUDA_CHECK(cudaMalloc((void **)&d_E, out_size));
    CUDA_CHECK(cudaMalloc((void **)&d_out, out_size));
    CUDA_CHECK(cudaMemcpy(d_S, h_S, s_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, b_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_E, h_E, out_size, cudaMemcpyHostToDevice));

    dim3 threads(16, 16);
    dim3 blocks((scloudplus_nbar + threads.x - 1) / threads.x,
                (scloudplus_mbar + threads.y - 1) / threads.y);
    matrixMulAddKernelSB<<<blocks, threads>>>(d_S, d_B, d_E, d_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, out_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_S));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_E));
    CUDA_CHECK(cudaFree(d_out));
}

extern "C" void scloudplus_pkeenc_pipeline_gpu(const uint8_t *seedA,
                                                const uint16_t *h_S1_for_C1,
                                                const uint16_t *h_E1,
                                                const uint16_t *h_S1_for_C2,
                                                const uint16_t *h_B,
                                                const uint16_t *h_E2,
                                                uint16_t *h_C1,
                                                uint16_t *h_C2)
{
    uint16_t *h_A = (uint16_t *)checked_host_alloc((size_t)scloudplus_m * scloudplus_n * sizeof(uint16_t),
                                                   "matrix A");
    uint16_t *d_A = NULL;
    uint16_t *d_S1_C1 = NULL;
    uint16_t *d_E1 = NULL;
    uint16_t *d_C1 = NULL;
    uint16_t *d_S1_C2 = NULL;
    uint16_t *d_B = NULL;
    uint16_t *d_E2 = NULL;
    uint16_t *d_C2 = NULL;
    size_t a_size = (size_t)scloudplus_m * scloudplus_n * sizeof(uint16_t);
    size_t s1_size = (size_t)scloudplus_mbar * scloudplus_m * sizeof(uint16_t);
    size_t c1_size = (size_t)scloudplus_mbar * scloudplus_n * sizeof(uint16_t);
    size_t b_size = (size_t)scloudplus_m * scloudplus_nbar * sizeof(uint16_t);
    size_t c2_size = (size_t)scloudplus_mbar * scloudplus_nbar * sizeof(uint16_t);

    generate_matrix_a(seedA, h_A);
    CUDA_CHECK(cudaMalloc((void **)&d_A, a_size));
    CUDA_CHECK(cudaMalloc((void **)&d_S1_C1, s1_size));
    CUDA_CHECK(cudaMalloc((void **)&d_E1, c1_size));
    CUDA_CHECK(cudaMalloc((void **)&d_C1, c1_size));
    CUDA_CHECK(cudaMalloc((void **)&d_S1_C2, s1_size));
    CUDA_CHECK(cudaMalloc((void **)&d_B, b_size));
    CUDA_CHECK(cudaMalloc((void **)&d_E2, c2_size));
    CUDA_CHECK(cudaMalloc((void **)&d_C2, c2_size));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, a_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S1_C1, h_S1_for_C1, s1_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_E1, h_E1, c1_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S1_C2, h_S1_for_C2, s1_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, b_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_E2, h_E2, c2_size, cudaMemcpyHostToDevice));

    dim3 threads(16, 16);
    dim3 blocks_c1((scloudplus_n + threads.x - 1) / threads.x,
                   (scloudplus_mbar + threads.y - 1) / threads.y);
    dim3 blocks_c2((scloudplus_nbar + threads.x - 1) / threads.x,
                   (scloudplus_mbar + threads.y - 1) / threads.y);

    matrixMulAddKernelSA<<<blocks_c1, threads>>>(d_S1_C1, d_A, d_E1, d_C1);
    CUDA_CHECK(cudaGetLastError());
    matrixMulAddKernelSB<<<blocks_c2, threads>>>(d_S1_C2, d_B, d_E2, d_C2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_C1, d_C1, c1_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_C2, d_C2, c2_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_S1_C1));
    CUDA_CHECK(cudaFree(d_E1));
    CUDA_CHECK(cudaFree(d_C1));
    CUDA_CHECK(cudaFree(d_S1_C2));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_E2));
    CUDA_CHECK(cudaFree(d_C2));
    free(h_A);
}
