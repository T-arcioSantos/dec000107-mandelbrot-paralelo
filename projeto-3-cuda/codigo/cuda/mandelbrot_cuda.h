#ifndef MANDELBROT_CUDA_H
#define MANDELBROT_CUDA_H

#include "mandelbrot.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum{
    CUDA_BASICO = 0,
    CUDA_DINAMICO = 1,
    CUDA_PODA = 2,
    CUDA_DINAMICO_PODA = 3
} ModoKernelCuda;

typedef struct {
    float tempo_h2d_ms;
    float tempo_kernel_ms;
    float tempo_d2h_ms;
    float tempo_total_ms;
    int fbc_medido;
    uint64_t blocos_fbc;
    unsigned long long ciclos_min;
    unsigned long long ciclos_max;
    double ciclos_media;
    double fbc;
} MandelbrotMetricasCuda;

int mandelbrot_gerar_cuda(
    const MandelbrotConfig *config,
    int32_t *h_matriz,
    int bloco_x,
    int bloco_y,
    ModoKernelCuda modo, 
    int medir_fbc,
    int fator_blocos_sm,
    MandelbrotMetricasCuda *metricas
);

void mandelbrot_cuda_imprimir_info_gpu(void);

#ifdef __cplusplus
}
#endif

#endif
