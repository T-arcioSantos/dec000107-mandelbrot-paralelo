#include "mandelbrot_cuda.h"
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(chamada)                                         \
    do{                                                             \
        cudaError_t erro = (chamada);                                 \
            if(erro != cudaSuccess){                                 \
            fprintf(stderr, "Erro Cuda em %s: %d -> %s (%d)\n",     \
                __FILE__, __LINE__, cudaGetErrorString(erro), erro);\
                exit(EXIT_FAILURE);                                 \
        }                                                           \
    }while(0)


typedef struct {
    double re_min;
    double re_max;
    double im_min;
    double im_max;
    int largura;
    int altura;
    int32_t max_iter;
} MandelbrotParametrosGPU;

__constant__ MandelbrotParametrosGPU c_parametros;

void mandelbrot_cuda_imprimir_info_gpu(void){
    int contagem = 0;
    CUDA_CHECK(cudaGetDeviceCount(&contagem));

    if(contagem == 0){
        fprintf(stderr, "Nenhum GPU CUDA encontrada\n");
        return;
    }
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));

    printf("GPU: %s\n", p.name);
    printf("Capacidade de computação: %d.%d(flag-arch=sm_%d%d)\n", p.major, p.minor, p.major, p.minor);
    printf("Multiprocessadores(SMs): %d\n", p.multiProcessorCount);
    printf("Memoria Global: %.2f GB\n", (double) p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("Memoria compartilhada/Bloco: %.2f KB | Memoria Constante: %.2f KB\n", p.sharedMemPerBlock / 1024.0, p.totalConstMem / 1024.0);
    printf("Max Threads/Bloco: %d | Max Threads/SM: %d | warp: %d\n", p.maxThreadsPerBlock, p.maxThreadsPerMultiProcessor, p.warpSize);
}
    
