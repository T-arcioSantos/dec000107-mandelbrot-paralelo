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

__device__ static int32_t escape_time_poda_dev(double cr, double ci, int32_t max_iter){
    const double ci2 = ci * ci;
    const double xr = cr - 0.25;
    const double q = xr * xr + ci2;
    if (q * (q + xr) <= 0.25 * ci2) {
        return max_iter;
    }

    const double xb = cr + 1.0;
    if (xb * xb + ci2 <= 0.0625) {
        return max_iter;
    }

    return escape_time_dev(cr, ci, max_iter);
}

__global__ static void kernel_mandelbrot_basico(
    int32_t *d_matriz,
    int usar_poda,
    unsigned long long *d_ciclos_blocos
){
    __shared__ unsigned long long ciclo_inicio;
    const int px = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int py = (int) (blockIdx.y * blockDim.y + threadIdx.y);
    const int thread_linear = (int)(threadIdx.y * blockDim.x + threadIdx.x);

    if (d_ciclos_blocos != NULL) {
        __syncthreads();
        if (thread_linear == 0) {
            ciclo_inicio = clock64();
        }
        __syncthreads();
    }

    if (px < c_parametros.largura && py < c_parametros.altura) {
        const double cr = coordenada_dev(c_parametros.re_min, c_parametros.re_max, px, c_parametros.largura);
        const double ci = coordenada_dev(c_parametros.im_min, c_parametros.im_max, py, c_parametros.altura);

        d_matriz[(size_t)py * (size_t)c_parametros.largura + (size_t)px] =
            usar_poda
                ? escape_time_poda_dev(cr, ci, c_parametros.max_iter)
                : escape_time_dev(cr, ci, c_parametros.max_iter);
    }

    if (d_ciclos_blocos != NULL) {
        __syncthreads();
        if (thread_linear == 0) {
            const unsigned long long ciclo_fim = clock64();
            const size_t indice_bloco = (size_t)blockIdx.y * (size_t)gridDim.x + (size_t)blockIdx.x;
            d_ciclos_blocos[indice_bloco] = ciclo_fim - ciclo_inicio;
        }
    }
}

__global__ static void kernel_mandelbrot_dinamico(
    int32_t *d_matriz,
    int tiles_x,
    int total_tiles,
    int usar_poda,
    int *d_proximo_tile,
    unsigned long long *d_ciclos_blocos
){
    __shared__ int tile_compartilhado;
    __shared__ unsigned long long ciclo_inicio;
    const int thread_linear = (int)(threadIdx.y * blockDim.x + threadIdx.x);

    if (d_ciclos_blocos != NULL) {
        __syncthreads();
        if (thread_linear == 0) {
            ciclo_inicio = clock64();
        }
        __syncthreads();
    }

    while (true) {
        if (thread_linear == 0) {
            tile_compartilhado = atomicAdd(d_proximo_tile, 1);
        }
        __syncthreads();

        const int tile_id = tile_compartilhado;
        if (tile_id >= total_tiles) {
            break;
        }

        const int tile_y = tile_id / tiles_x;
        const int tile_x = tile_id % tiles_x;
        const int px = tile_x * (int)blockDim.x + (int)threadIdx.x;
        const int py = tile_y * (int)blockDim.y + (int)threadIdx.y;

        if (px < c_parametros.largura && py < c_parametros.altura) {
            const double cr = coordenada_dev(c_parametros.re_min, c_parametros.re_max, px, c_parametros.largura);
            const double ci = coordenada_dev(c_parametros.im_min, c_parametros.im_max, py, c_parametros.altura);
            d_matriz[(size_t)py * (size_t)c_parametros.largura + (size_t)px] =
                usar_poda
                    ? escape_time_poda_dev(cr, ci, c_parametros.max_iter)
                    : escape_time_dev(cr, ci, c_parametros.max_iter);
        }

        __syncthreads();
    }

    if (d_ciclos_blocos != NULL) {
        __syncthreads();
        if (thread_linear == 0) {
            const unsigned long long ciclo_fim = clock64();
            d_ciclos_blocos[blockIdx.x] = ciclo_fim - ciclo_inicio;
        }
    }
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
    if (!config || !h_matriz || !metricas || config->largura == 0 || config->altura == 0 ||
        config->largura > INT_MAX || config->altura > INT_MAX || bloco_x <= 0 || bloco_y <= 0 ||
        (size_t)bloco_x * (size_t)bloco_y > 1024 || modo < CUDA_BASICO || modo > CUDA_DINAMICO_PODA)
        return 0;

    const int usar_dinamico = (modo == CUDA_DINAMICO || modo == CUDA_DINAMICO_PODA);
    const int usar_poda = (modo == CUDA_PODA || modo == CUDA_DINAMICO_PODA);
    if (usar_dinamico && fator_blocos_sm <= 0) {
        fator_blocos_sm = 4;
    }

    const size_t tiles_x_sz = ((config->largura - 1) / (size_t)bloco_x) + 1;
    const size_t tiles_y_sz = ((config->altura - 1) / (size_t)bloco_y) + 1;
    if (tiles_x_sz > INT_MAX || tiles_y_sz > INT_MAX ||
        tiles_x_sz > SIZE_MAX / tiles_y_sz || tiles_x_sz * tiles_y_sz > INT_MAX) {
        return 0;
    }
    const int tiles_x = (int)tiles_x_sz;
    const int tiles_y = (int)tiles_y_sz;
    const int total_tiles = (int)(tiles_x_sz * tiles_y_sz);

    dim3 dimBloco((unsigned int)bloco_x, (unsigned int)bloco_y);
    dim3 dimGrade;
    size_t num_blocos_medidos;
    int *d_proximo_tile = NULL;

    if (usar_dinamico) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        int blocos_persistentes = fator_blocos_sm * prop.multiProcessorCount;
        if (blocos_persistentes < 1) {
            blocos_persistentes = 1;
        }
        if (blocos_persistentes > total_tiles) {
            blocos_persistentes = total_tiles;
        }
        dimGrade = dim3((unsigned int)blocos_persistentes, 1, 1);
        num_blocos_medidos = (size_t)blocos_persistentes;
        CUDA_CHECK(cudaMalloc((void **)&d_proximo_tile, sizeof(*d_proximo_tile)));
    } else {
        dimGrade = dim3((unsigned int)tiles_x, (unsigned int)tiles_y, 1);
        num_blocos_medidos = (size_t)total_tiles;
    }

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

    int32_t *d_matriz = NULL;
    unsigned long long *d_ciclos_blocos = NULL;
    unsigned long long *h_ciclos_blocos = NULL;
    cudaEvent_t ev_h2d_ini, ev_h2d_fim, ev_kernel_ini, ev_kernel_fim, ev_d2h_ini, ev_d2h_fim;

    CUDA_CHECK(cudaMalloc((void**)&d_matriz, bytes_matriz));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_ini));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_fim));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_ini));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_fim));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_ini));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_fim));

    CUDA_CHECK(cudaEventRecord(ev_h2d_ini, 0));
    CUDA_CHECK(cudaMemcpyToSymbol(c_parametros, &h_parametros, sizeof(MandelbrotParametrosGPU)));
    CUDA_CHECK(cudaEventRecord(ev_h2d_fim, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_h2d_fim));

    CUDA_CHECK(cudaEventRecord(ev_kernel_ini, 0));
    if (usar_dinamico) {
        CUDA_CHECK(cudaMemsetAsync(d_proximo_tile, 0, sizeof(*d_proximo_tile), 0));
        kernel_mandelbrot_dinamico<<<dimGrade, dimBloco>>>(
            d_matriz, tiles_x, total_tiles, usar_poda, d_proximo_tile, NULL);
    } else {
        kernel_mandelbrot_basico<<<dimGrade, dimBloco>>>(d_matriz, usar_poda, NULL);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_kernel_fim, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_kernel_fim));

    CUDA_CHECK(cudaEventRecord(ev_d2h_ini, 0));
    CUDA_CHECK(cudaMemcpy(h_matriz, d_matriz, bytes_matriz, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_d2h_fim, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_d2h_fim));
    
    CUDA_CHECK(cudaEventElapsedTime(&metricas->tempo_h2d_ms, ev_h2d_ini, ev_h2d_fim));
    CUDA_CHECK(cudaEventElapsedTime(&metricas->tempo_kernel_ms, ev_kernel_ini, ev_kernel_fim));
    CUDA_CHECK(cudaEventElapsedTime(&metricas->tempo_d2h_ms, ev_d2h_ini, ev_d2h_fim));
    
    metricas->tempo_total_ms = metricas->tempo_h2d_ms + metricas->tempo_kernel_ms + metricas->tempo_d2h_ms;
    metricas->fbc_medido = 0; 
    metricas->blocos_fbc = 0;
    metricas->ciclos_min = 0;
    metricas->ciclos_max = 0;
    metricas->ciclos_media = 0.0;
    metricas->fbc = 0.0;

    CUDA_CHECK(cudaEventDestroy(ev_h2d_ini));
    CUDA_CHECK(cudaEventDestroy(ev_h2d_fim));
    CUDA_CHECK(cudaEventDestroy(ev_kernel_ini));
    CUDA_CHECK(cudaEventDestroy(ev_kernel_fim));
    CUDA_CHECK(cudaEventDestroy(ev_d2h_ini));
    CUDA_CHECK(cudaEventDestroy(ev_d2h_fim));

    if (medir_fbc) {
        if (num_blocos_medidos == 0 || num_blocos_medidos > SIZE_MAX / sizeof(*h_ciclos_blocos)) {
            fprintf(stderr, "Erro: quantidade de blocos invalida para medir o FBC.\n");
            CUDA_CHECK(cudaFree(d_matriz));
            if (d_proximo_tile != NULL) {
                CUDA_CHECK(cudaFree(d_proximo_tile));
            }
            return 0;
        }

        h_ciclos_blocos = (unsigned long long *)malloc(num_blocos_medidos * sizeof(*h_ciclos_blocos));
        if (h_ciclos_blocos == NULL) {
            fprintf(stderr, "Erro: falha ao alocar ciclos por bloco para medir o FBC.\n");
            CUDA_CHECK(cudaFree(d_matriz));
            if (d_proximo_tile != NULL) {
                CUDA_CHECK(cudaFree(d_proximo_tile));
            }
            return 0;
        }
        CUDA_CHECK(cudaMalloc((void **)&d_ciclos_blocos, num_blocos_medidos * sizeof(*d_ciclos_blocos)));

        if (usar_dinamico) {
            CUDA_CHECK(cudaMemsetAsync(d_proximo_tile, 0, sizeof(*d_proximo_tile), 0));
            kernel_mandelbrot_dinamico<<<dimGrade, dimBloco>>>(
                d_matriz, tiles_x, total_tiles, usar_poda, d_proximo_tile, d_ciclos_blocos);
        } else {
            kernel_mandelbrot_basico<<<dimGrade, dimBloco>>>(d_matriz, usar_poda, d_ciclos_blocos);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_ciclos_blocos, d_ciclos_blocos,
                              num_blocos_medidos * sizeof(*h_ciclos_blocos),
                              cudaMemcpyDeviceToHost));

        unsigned long long ciclos_min = ULLONG_MAX;
        unsigned long long ciclos_max = 0;
        double ciclos_soma = 0.0;
        for (size_t i = 0; i < num_blocos_medidos; ++i) {
            ciclos_soma += (double)h_ciclos_blocos[i];
            if (h_ciclos_blocos[i] < ciclos_min) {
                ciclos_min = h_ciclos_blocos[i];
            }
            if (h_ciclos_blocos[i] > ciclos_max) {
                ciclos_max = h_ciclos_blocos[i];
            }
        }

        if (ciclos_max > 0) {
            metricas->fbc_medido = 1;
            metricas->ciclos_min = ciclos_min;
            metricas->ciclos_max = ciclos_max;
            metricas->ciclos_media = ciclos_soma / (double)num_blocos_medidos;
            metricas->fbc = (double)(ciclos_max - ciclos_min) / (double)ciclos_max;
            metricas->blocos_fbc = (uint64_t)num_blocos_medidos;
        }
    }

    if (d_ciclos_blocos != NULL) {
        CUDA_CHECK(cudaFree(d_ciclos_blocos));
    }
    free(h_ciclos_blocos);
    CUDA_CHECK(cudaFree(d_matriz));
    if (d_proximo_tile != NULL) {
        CUDA_CHECK(cudaFree(d_proximo_tile));
    }

    return 1;
}

