#ifndef _SCLOUDPLUS_MATRIX_CUDA_H_
#define _SCLOUDPLUS_MATRIX_CUDA_H_

#include <stdint.h>
#include "param.h"

#ifdef __cplusplus
extern "C" {
#endif


void scloudplus_mul_cs_gpu(const uint16_t *C, const uint16_t *S, uint16_t *out);

void scloudplus_mul_add_as_e_gpu(const uint8_t *seedA, const uint16_t *S, const uint16_t *E, uint16_t *B);

void scloudplus_mul_add_sa_e_gpu(const uint8_t *seedA, const uint16_t *S, const uint16_t *E, uint16_t *C);

void scloudplus_mul_add_sb_e_gpu(const uint16_t *S, const uint16_t *B, const uint16_t *E, uint16_t *out);

void scloudplus_pkeenc_pipeline_gpu(
    // C1 inputs
    const uint8_t *seedA,
    const uint16_t *S1_for_C1, 
    const uint16_t *E1,
    // C2 inputs
    const uint16_t *S1_for_C2,
    const uint16_t *B,
    const uint16_t *E2,
    // Outputs
    uint16_t *C1,
    uint16_t *C2
);



#ifdef __cplusplus
}
#endif

#endif
