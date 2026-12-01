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
    
__device__ static double coordenada_dev(double minimo, double maximo, int indice, int quantidade){
    if( quantidade == 1)
        return minimo;

    if( indice == quantidade - 1)
        return maximo;

    const double passo = (maximo - minimo) / (double)(quantidade - 1);
    return minimo + (double) indice * passo;

}

__device__ static int32_t escape_time_dev(double cr, double ci, int32_t max_iter){
    double zr = 0.0;
    double zi = 0.0;
    
    for(int32_t i = 0; i < max_iter; i++){
        const double novo_zr = fma(zr, zr, -(zi * zi)) + cr;
        const double novo_zi = fma(zr, zi, zi * zr) + ci;

        zr = novo_zr;
        zi = novo_zi;

        if((zr * zr + zi * zi) > 4.0)
            return i;

    }
    return max_iter;
}

__global__ static void kernel_mandelbrot_basico(int32_t *d_matriz){
    const int px = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int py = (int) (blockIdx.y * blockDim.y + threadIdx.y);

    if( px >= c_parametros.largura || py >= c_parametros.altura)
        return;
    
    const double cr = coordenada_dev(c_parametros.re_min, c_parametros.re_max, px, c_parametros.largura);
    const double ci = coordenada_dev(c_parametros.im_min, c_parametros.im_max, py, c_parametros.altura);

    d_matriz[(size_t)py * (size_t)c_parametros.largura + (size_t)px] = 
    escape_time_dev(cr, ci, c_parametros.max_iter);
}

int mandelbrot_gerar_cuda(
    const MandelbrotConfig *config,
    int32_t *h_matriz,
    int bloco_x,
    int bloco_y, 
    ModoKernelCuda modo,
    int medir_fbc,
    int fator_blocos_sm,
    MandelbrotMetricasCuda *metricas
){
    if (!config || !h_matriz || !metricas || bloco_x <= 0 || bloco_y <= 0 || bloco_x * bloco_y > 1024)
        return 0;
    
    (void)modo;
    (void)medir_fbc;
    (void)fator_blocos_sm;

    MandelbrotParametrosGPU h_parametros = {
        config->re_min,
        config->re_max,
        config->im_min,
        config->im_max,
        (int)config->largura,
        (int)config->altura,
        config->max_iter 
    };

    const size_t total_pixels = config->largura * config->altura;
    const size_t bytes_matriz = total_pixels * sizeof(int32_t);

    //1. alocacação da dmatriz na vram e criar 6 eventos
    int32_t *d_matriz = NULL;
    cudaEvent_t ev_h2d_ini, ev_h2d_fim, ev_kernel_ini, ev_kernel_fim, ev_d2h_ini, ev_d2h_fim;

    CUDA_CHECK(cudaMalloc((void**)&d_matriz, bytes_matriz));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_ini));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_fim));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_ini));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_fim));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_ini));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_fim));

    //2. h2d/ cOpiar h_prams para a memoria const c_paramentros
    CUDA_CHECK(cudaEventRecord(ev_h2d_ini, 0));
    CUDA_CHECK(cudaMemcpyToSymbol(c_parametros, &h_parametros, sizeof(MandelbrotParametrosGPU)));
    CUDA_CHECK(cudaEventRecord(ev_h2d_fim, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_h2d_fim));

    //3. Calcular a grade 2d com o teto e remeter o kenel
    dim3 dimBloco((unsigned int)bloco_x, (unsigned int)bloco_y);
    dim3 dimGrade((unsigned int)((config->largura + (size_t)bloco_x - 1) / (size_t)bloco_x), 
    (unsigned int)((config->altura + (size_t)bloco_y - 1) / (size_t)bloco_y));

    CUDA_CHECK(cudaEventRecord(ev_kernel_ini, 0));
    kernel_mandelbrot_basico<<<dimGrade, dimBloco>>>(d_matriz);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_kernel_fim, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_kernel_fim));

    //4. d2H ; D_matriz voltad para a hmatriz
    CUDA_CHECK(cudaEventRecord(ev_d2h_ini, 0));
    CUDA_CHECK(cudaMemcpy(h_matriz, d_matriz, bytes_matriz, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_d2h_fim, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_d2h_fim));
    
    CUDA_CHECK(cudaEventElapsedTime(&metricas->tempo_h2d_ms, ev_h2d_ini, ev_h2d_fim));
    CUDA_CHECK(cudaEventElapsedTime(&metricas->tempo_kernel_ms, ev_kernel_ini, ev_kernel_fim));
    CUDA_CHECK(cudaEventElapsedTime(&metricas->tempo_d2h_ms, ev_d2h_ini, ev_d2h_fim));
    
    metricas->tempo_total_ms = metricas->tempo_h2d_ms + metricas->tempo_kernel_ms + metricas->tempo_d2h_ms;
    metricas->fbc_medido = 0; 
    metricas->ciclos_min = 0;
    metricas->ciclos_max = 0;
    metricas->fbc = 0.0;

    CUDA_CHECK(cudaEventDestroy(ev_h2d_ini));
    CUDA_CHECK(cudaEventDestroy(ev_h2d_fim));
    CUDA_CHECK(cudaEventDestroy(ev_kernel_ini));
    CUDA_CHECK(cudaEventDestroy(ev_kernel_fim));
    CUDA_CHECK(cudaEventDestroy(ev_d2h_ini));
    CUDA_CHECK(cudaEventDestroy(ev_d2h_fim));

    CUDA_CHECK(cudaFree(d_matriz));

    return 1;
}

