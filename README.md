# SCloud+ CUDA Acceleration

This repository contains a CUDA-accelerated implementation and benchmark code for SCloud+, an LWE-based post-quantum key encapsulation mechanism (KEM) without ring/module structure.

The code is used for the course paper "面向后量子密钥封装的 SCloud+ 算法优化研究". The main goal is to accelerate the dominant matrix multiply-add operations in SCloud+ and compare the ordinary CPU implementation with the GPU implementation.

## 1. What Is Included

The project provides two kinds of experiments:

1. Full KEM correctness and timing tests:

```bash
./scloudplus128_aes_gpu
./scloudplus192_aes_gpu
./scloudplus256_aes_gpu
```

These programs test key generation, encapsulation and decapsulation for 128-bit, 192-bit and 256-bit security parameters.

2. Core CPU/GPU matrix benchmark:

```bash
./scloudplus128_compare
./scloudplus192_compare
./scloudplus256_compare
```

These programs benchmark the core operation:

```text
B = A * S + E
```

The benchmark reports CPU time, GPU total time, GPU core kernel time, total speedup and core kernel speedup.

## 2. Source File Overview

Important files are located in `src/`:

```text
src/
├── Makefile              Build script
├── param.h               SCloud+ parameter sets for 128/192/256
├── test.c                Full KEM correctness and timing test
├── compare_core.cu       CPU vs GPU core matrix benchmark
├── matrix_cuda.cu        CUDA matrix kernels and GPU wrappers
├── matrix_cuda.h         CUDA wrapper declarations
├── pke.c                 PKE flow with GPU calls for large matrix operations
├── kem.c                 KEM API
├── matrix.c              CPU matrix operations
├── sample.c              Sampling functions
├── encode.c              Encoding and compression
├── fips202.c             SHAKE/SHA3 implementation
├── aes_ni.c              AES-NI based routines
└── util.c                Utility functions
```

GPU-related changes are mainly in:

```text
src/matrix_cuda.cu
src/matrix_cuda.h
src/compare_core.cu
src/pke.c
src/Makefile
```

## 3. Environment Requirements

Recommended environment:

```text
Operating system: Ubuntu / WSL2 Ubuntu
GPU: NVIDIA GPU with CUDA support
CUDA Toolkit: 12.6 or compatible
Compiler: gcc, make, nvcc
```

The paper experiments were run with:

```text
GPU: NVIDIA GeForce RTX 4060 8GB
CUDA Toolkit: 12.6
nvcc: V12.6.85
NVIDIA-SMI: 580.95.05
Driver Version: 566.24
```

Before building, check:

```bash
nvidia-smi
nvcc --version
gcc --version
make --version
```

If multiple CUDA versions are installed, CUDA 12.6 can be selected by:

```bash
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH
```

## 4. Build Instructions

Enter the source directory:

```bash
cd src
```

If the project is on the Windows desktop and is used from WSL, the path may look like:

```bash
cd "/mnt/c/Users/PC/Desktop/scloudplus-main 加速后/src"
```

Clean old build files:

```bash
make clean
```

Build all programs:

```bash
make
```

This generates:

```text
scloudplus128_aes_gpu
scloudplus192_aes_gpu
scloudplus256_aes_gpu
scloudplus128_compare
scloudplus192_compare
scloudplus256_compare
```

You can also build only one group:

```bash
make scloudplus
make compare
```

## 5. GPU Architecture Option

The default `Makefile` uses:

```makefile
NVCCFLAGS ?= -O3 -arch=sm_89
```

`sm_89` is suitable for RTX 40 series GPUs such as RTX 4060. If another GPU is used, change the architecture when building:

```bash
make clean
make NVCCFLAGS="-O3 -arch=sm_86"
```

Common examples:

```text
RTX 40 series: sm_89
RTX 30 series: sm_86
RTX 20 series: sm_75
GTX 10 series: sm_61
```

If `invalid device function` appears at runtime, the CUDA architecture flag is probably not suitable for the current GPU.

## 6. Full KEM Correctness Test

Run:

```bash
./scloudplus128_aes_gpu
./scloudplus192_aes_gpu
./scloudplus256_aes_gpu
```

Expected correctness output:

```text
Tests PASSED. All session keys matched.
```

The programs also print timing results for:

```text
Key generation
KEM encapsulate
KEM decapsulate
KEM enc and decapsulate
```

These results verify that the GPU-assisted implementation keeps the KEM workflow correct.

## 7. Core CPU/GPU Benchmark

Run default benchmark cases:

```bash
./scloudplus128_compare
./scloudplus192_compare
./scloudplus256_compare
```

The default batch sizes are:

```text
128-bit parameter set: batch = 2048
192-bit parameter set: batch = 1536
256-bit parameter set: batch = 1024
```

Expected output format:

```text
SCloud+ 128 core batch benchmark: B = A*S + E
m=600 n=600 nbar=8 batch=2048
Correctness: PASSED
CPU ordinary time:       xxx ms
GPU total time:          xxx ms
GPU core kernel time:    xxx ms
Total speedup:           xx.xx x
Core kernel speedup:     xx.xx x
```

Meaning of the fields:

```text
CPU ordinary time: ordinary CPU implementation time
GPU total time: total GPU path time, including memory allocation and data copies
GPU core kernel time: CUDA kernel execution time only
Total speedup: CPU ordinary time / GPU total time
Core kernel speedup: CPU ordinary time / GPU core kernel time
```

`Correctness: PASSED` means the GPU result is identical to the CPU result.

## 8. Batch Scaling Experiments

The benchmark program accepts an optional positive batch size:

```bash
./scloudplus128_compare 1024
./scloudplus128_compare 2048
./scloudplus128_compare 4096

./scloudplus192_compare 1024
./scloudplus192_compare 1536
./scloudplus192_compare 3072

./scloudplus256_compare 1024
./scloudplus256_compare 2048
./scloudplus256_compare 3072
```

The paper reported that the core CUDA kernel speedup is above 20x in the tested parameter sets. For the 256-bit parameter set with larger batch sizes, total speedup can also exceed 20x.

Exact timing values may vary because of GPU model, driver version, WSL scheduling, GPU power state, background processes and memory allocation overhead.

## 9. Troubleshooting

### CUDA driver version is insufficient

If this appears:

```text
CUDA driver version is insufficient for CUDA runtime version
```

Use a CUDA toolkit version supported by the current driver, for example:

```bash
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH
make clean
make
```

### invalid device function

This usually means the GPU architecture flag is wrong. Rebuild with a suitable architecture, for example:

```bash
make clean
make NVCCFLAGS="-O3 -arch=sm_86"
```

### Host allocation failed

Use a smaller batch:

```bash
./scloudplus256_compare 1024
```

### nvidia-smi not available in WSL

Update WSL and ensure that the Windows NVIDIA driver supports CUDA in WSL:

```powershell
wsl --update
```

## 10. Reproduction Checklist

A successful reproduction should show:

```text
Tests PASSED. All session keys matched.
Correctness: PASSED
GPU total time < CPU ordinary time
Core kernel speedup > Total speedup
```

For the main benchmark:

```bash
cd src
make clean
make
./scloudplus128_aes_gpu
./scloudplus192_aes_gpu
./scloudplus256_aes_gpu
./scloudplus128_compare
./scloudplus192_compare
./scloudplus256_compare
```

