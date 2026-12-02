#define _POSIX_C_SOURCE 200809L

#include "mandelbrot.h"
#include "mandelbrot_io.h"
#include "mandelbrot_cuda.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct OpcoesCuda {
    MandelbrotConfig config;
    int bloco_x;
    int bloco_y;
    ModoKernelCuda modo;
    int medir_fbc;
    int fator_sm;
    int reps;
    int warmup;
    int no_write;
    int info_gpu;
    int validar;
    const char *saida_bin;
    const char *saida_pgm;
} OpcoesCuda;

static void inicializar_opcoes_cuda(OpcoesCuda *op) {
    op->config.re_min = -2.0;
    op->config.re_max = 1.0;
    op->config.im_min = -1.5;
    op->config.im_max = 1.5;
    op->config.largura = 4096;
    op->config.altura = 4096;
    op->config.max_iter = 1000;
    op->bloco_x = 16;
    op->bloco_y = 16;
    op->modo = CUDA_BASICO;
    op->medir_fbc = 0;
    op->fator_sm = 4;
    op->reps = 1;
    op->warmup = 1;
    op->no_write = 0;
    op->info_gpu = 0;
    op->validar = 0;
    op->saida_bin = "saidas/matrizes/mandelbrot_cuda.bin";
    op->saida_pgm = "saidas/imagens/mandelbrot_cuda.pgm";
}

static void exibir_uso(const char *programa, FILE *saida) {
    fprintf(saida,
        "Uso: %s [opcoes]\n"
        "\n"
        "Sem opcoes, executa o caso oficial 4096x4096, MAX_ITER=1000, bloco 16x16.\n"
        "\n"
        "Opcoes:\n"
        "  --largura N        numero de colunas\n"
        "  --altura N         numero de linhas\n"
        "  --max-iter N       limite de iteracoes\n"
        "  --re-min X         limite real inferior\n"
        "  --re-max X         limite real superior\n"
        "  --im-min X         limite imaginario inferior\n"
        "  --im-max X         limite imaginario superior\n"
        "  --bloco-x N        dimensao X do bloco CUDA (padrao: 16)\n"
        "  --bloco-y N        dimensao Y do bloco CUDA (padrao: 16)\n"
        "  --modo NOME        basico | dinamico | poda | dinamico_poda\n"
        "  --medir-fbc        mede ciclos por bloco e calcula FBC=(Tmax-Tmin)/Tmax\n"
        "  --fator-sm N       blocos persistentes por SM no modo dinamico (padrao: 4)\n"
        "  --reps N           numero de repeticoes cronometradas (padrao: 1)\n"
        "  --warmup N         numero de execucoes de aquecimento (padrao: 1)\n"
        "  --no-write         nao grava arquivos .bin e .pgm\n"
        "  --validar          compara a matriz CUDA contra a referencia serial\n"
        "  --info-gpu         exibe propriedades da GPU CUDA e encerra\n"
        "  --saida-bin ARQ    caminho do arquivo .bin de saida\n"
        "  --saida-pgm ARQ    caminho do arquivo .pgm de saida\n"
        "  --ajuda            mostra esta mensagem\n",
        programa
    );
}

static double agora_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int comparar_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double mediana_double(double *valores, int n) {
    if (n <= 0) {
        return 0.0;
    }
    qsort(valores, (size_t)n, sizeof(double), comparar_double);
    if (n % 2 == 1) {
        return valores[n / 2];
    }
    return 0.5 * (valores[(n / 2) - 1] + valores[n / 2]);
}

static const char *nome_modo(ModoKernelCuda modo) {
    switch (modo) {
        case CUDA_BASICO:
            return "basico";
        case CUDA_DINAMICO:
            return "dinamico";
        case CUDA_PODA:
            return "poda";
        case CUDA_DINAMICO_PODA:
            return "dinamico_poda";
        default:
            return "desconhecido";
    }
}

static int ler_modo(const char *texto, ModoKernelCuda *modo) {
    if (strcmp(texto, "basico") == 0) {
        *modo = CUDA_BASICO;
        return 1;
    } else if (strcmp(texto, "dinamico") == 0) {
        *modo = CUDA_DINAMICO;
        return 1;
    } else if (strcmp(texto, "poda") == 0) {
        *modo = CUDA_PODA;
        return 1;
    } else if (strcmp(texto, "dinamico_poda") == 0) {
        *modo = CUDA_DINAMICO_PODA;
        return 1;
    }
    return 0;
}

static int ler_size_t_positivo(const char *texto, size_t *valor) {
    char *fim = NULL;
    errno = 0;

    if (texto == NULL || texto[0] == '\0' || texto[0] == '-') {
        return 0;
    }

    const uintmax_t lido = strtoumax(texto, &fim, 10);
    if (errno != 0 || fim == texto || *fim != '\0' || lido == 0 || lido > SIZE_MAX) {
        return 0;
    }
    *valor = (size_t)lido;
    return 1;
}

static int ler_int32_positivo(const char *texto, int32_t *valor) {
    char *fim = NULL;
    errno = 0;

    if (texto == NULL || texto[0] == '\0') {
        return 0;
    }

    const intmax_t lido = strtoimax(texto, &fim, 10);
    if (errno != 0 || fim == texto || *fim != '\0' || lido <= 0 || lido > INT32_MAX) {
        return 0;
    }
    *valor = (int32_t)lido;
    return 1;
}

static int ler_double_finito(const char *texto, double *valor) {
    char *fim = NULL;
    errno = 0;

    if (texto == NULL || texto[0] == '\0') {
        return 0;
    }

    const double lido = strtod(texto, &fim);
    if (errno != 0 || fim == texto || *fim != '\0' || !isfinite(lido)) {
        return 0;
    }
    *valor = lido;
    return 1;
}

static int ler_int_faixa(const char *texto, int minimo, int maximo, int *valor) {
    if (texto == NULL || texto[0] == '\0') {
        return 0;
    }
    char *fim = NULL;
    errno = 0;
    intmax_t lido = strtoimax(texto, &fim, 10);

    if (errno != 0 || fim == texto || *fim != '\0' || lido < minimo || lido > maximo) {
        return 0;
    }

    *valor = (int)lido;
    return 1;
}

static int obter_valor(int argc, char **argv, int *indice, const char **valor) {
    if (*indice + 1 >= argc) {
        fprintf(stderr, "Erro: faltou um valor depois de %s.\n", argv[*indice]);
        return 0;
    }
    ++(*indice);
    *valor = argv[*indice];
    return 1;
}

static int eh_opcao_com_valor(const char *opcao) {
    static const char * const opcoes[] = {
        "--largura", "--altura", "--max-iter",
        "--re-min", "--re-max", "--im-min", "--im-max",
        "--bloco-x", "--bloco-y", "--fator-sm",
        "--reps", "--warmup", "--modo",
        "--saida-bin", "--saida-pgm"
    };

    const size_t total = sizeof(opcoes) / sizeof(opcoes[0]);

    for (size_t i = 0; i < total; i++) {
        if (strcmp(opcao, opcoes[i]) == 0) {
            return 1;
        }
    }
    return 0;
}

static int analisar_argumentos(int argc, char **argv, OpcoesCuda *op) {
    for (int indice = 1; indice < argc; indice++) {
        const char *opcao = argv[indice];

        if (strcmp(opcao, "--ajuda") == 0) {
            exibir_uso(argv[0], stdout);
            return 0;
        }
        if (strcmp(opcao, "--info-gpu") == 0) {
            op->info_gpu = 1;
            continue;
        }
        if (strcmp(opcao, "--no-write") == 0) {
            op->no_write = 1;
            continue;
        }
        if (strcmp(opcao, "--medir-fbc") == 0) {
            op->medir_fbc = 1;
            continue;
        }
        if (strcmp(opcao, "--validar") == 0) {
            op->validar = 1;
            continue;
        }

        if (!eh_opcao_com_valor(opcao)) {
            fprintf(stderr, "Erro: opcao desconhecida '%s'\n", opcao);
            return -1;
        }

        const char *valor = NULL;
        if (!obter_valor(argc, argv, &indice, &valor)) {
            return -1;
        }

        int valido = 1;
        if (strcmp(opcao, "--largura") == 0) {
            valido = ler_size_t_positivo(valor, &op->config.largura);
        } else if (strcmp(opcao, "--altura") == 0) {
            valido = ler_size_t_positivo(valor, &op->config.altura);
        } else if (strcmp(opcao, "--max-iter") == 0) {
            valido = ler_int32_positivo(valor, &op->config.max_iter);
        } else if (strcmp(opcao, "--re-min") == 0) {
            valido = ler_double_finito(valor, &op->config.re_min);
        } else if (strcmp(opcao, "--re-max") == 0) {
            valido = ler_double_finito(valor, &op->config.re_max);
        } else if (strcmp(opcao, "--im-min") == 0) {
            valido = ler_double_finito(valor, &op->config.im_min);
        } else if (strcmp(opcao, "--im-max") == 0) {
            valido = ler_double_finito(valor, &op->config.im_max);
        } else if (strcmp(opcao, "--bloco-x") == 0) {
            valido = ler_int_faixa(valor, 1, 1024, &op->bloco_x);
        } else if (strcmp(opcao, "--bloco-y") == 0) {
            valido = ler_int_faixa(valor, 1, 1024, &op->bloco_y);
        } else if (strcmp(opcao, "--fator-sm") == 0) {
            valido = ler_int_faixa(valor, 1, 64, &op->fator_sm);
        } else if (strcmp(opcao, "--reps") == 0) {
            valido = ler_int_faixa(valor, 1, 1000, &op->reps);
        } else if (strcmp(opcao, "--warmup") == 0) {
            valido = ler_int_faixa(valor, 0, 100, &op->warmup);
        } else if (strcmp(opcao, "--modo") == 0) {
            valido = ler_modo(valor, &op->modo);
        } else if (strcmp(opcao, "--saida-bin") == 0) {
            if (valor[0] == '\0') {
                valido = 0;
            } else {
                op->saida_bin = valor;
            }
        } else {
            if (valor[0] == '\0') {
                valido = 0;
            } else {
                op->saida_pgm = valor;
            }
        }

        if (!valido) {
            fprintf(stderr, "Erro: valor invalido para %s: '%s'\n", opcao, valor);
            return -1;
        }
    }

    if (op->config.re_min > op->config.re_max || op->config.im_min > op->config.im_max) {
        fprintf(stderr, "Erro: limites invalidos (re-min nao pode superar re-max e im-min nao pode superar im-max)\n");
        return -1;
    }

    if (op->bloco_x * op->bloco_y > 1024) {
        fprintf(stderr, "Erro: bloco_x * bloco_y (%d) nao pode exceder 1024 threads\n",
                op->bloco_x * op->bloco_y);
        return -1;
    }
    return 1;
}

static int validar_contra_serial(const MandelbrotConfig *config, const int32_t *matriz_cuda) {
    if (config == NULL || matriz_cuda == NULL) {
        fprintf(stderr, "Erro: ponteiro nulo na validacao\n");
        return 0;
    }
    if (config->largura == 0 || config->altura == 0 ||
        config->largura > SIZE_MAX / config->altura) {
        fprintf(stderr, "Erro: dimensoes invalidas para validacao\n");
        return 0;
    }

    size_t total_pixels = config->largura * config->altura;
    if (total_pixels > SIZE_MAX / sizeof(int32_t)) {
        fprintf(stderr, "Erro: matriz grande demais para validacao\n");
        return 0;
    }

    int32_t *matriz_ref = (int32_t *)malloc(total_pixels * sizeof(int32_t));
    if (matriz_ref == NULL) {
        fprintf(stderr, "Erro: falha ao alocar memoria para validacao\n");
        return 0;
    }

    mandelbrot_gerar_serial(config, matriz_ref);
    size_t divergentes = 0;
    int64_t max_diff = 0;

    for (size_t i = 0; i < total_pixels; ++i) {
        int64_t diff = (int64_t)matriz_cuda[i] - (int64_t)matriz_ref[i];
        if (diff < 0) {
            diff = -diff;
        }
        if (diff > 0) {
            divergentes++;
            if (diff > max_diff) {
                max_diff = diff;
            }
        }
    }

    double pct = 100.0 * (double)divergentes / (double)total_pixels;
    int aprovado = (pct <= 0.01 && max_diff <= 1);
    printf("Validacao: total=%zu, divergentes=%zu (%.6f%%), max_diff=%" PRId64 " [%s]\n",
           total_pixels,
           divergentes,
           pct,
           max_diff,
           aprovado ? "APROVADO" : "REPROVADO");

    free(matriz_ref);
    return aprovado;
}

int main(int argc, char **argv) {
    int codigo_saida = EXIT_FAILURE;
    OpcoesCuda op;
    inicializar_opcoes_cuda(&op);

    int res = analisar_argumentos(argc, argv, &op);
    if (res == 0) {
        return EXIT_SUCCESS;
    }
    if (res < 0) {
        exibir_uso(argv[0], stderr);
        return EXIT_FAILURE;
    }
    if (op.info_gpu) {
        mandelbrot_cuda_imprimir_info_gpu();
        return EXIT_SUCCESS;
    }
    if (op.config.largura == 0 || op.config.altura == 0 || op.reps <= 0 || op.warmup < 0) {
        fprintf(stderr, "Erro: dimensoes e reps devem ser positivos, warmup nao negativo\n");
        return EXIT_FAILURE;
    }
    if (op.config.largura > SIZE_MAX / op.config.altura) {
        fprintf(stderr, "Erro: as dimensoes da matriz sao grandes demais.\n");
        return EXIT_FAILURE;
    }

    size_t total_pixels = op.config.largura * op.config.altura;
    if (total_pixels > SIZE_MAX / sizeof(int32_t)) {
        fprintf(stderr, "Erro: a matriz nao cabe na memoria enderecavel.\n");
        return EXIT_FAILURE;
    }

    size_t bytes_matriz = total_pixels * sizeof(int32_t);
    int32_t *h_matriz = NULL;
    double *h2d = NULL;
    double *kern = NULL;
    double *d2h = NULL;
    double *tot = NULL;

    h_matriz = (int32_t *)malloc(bytes_matriz);
    if (!h_matriz) {
        fprintf(stderr, "Erro: falha ao alocar h_matriz (%zu bytes).\n", bytes_matriz);
        goto cleanup;
    }

    for (int w = 0; w < op.warmup; ++w) {
        MandelbrotMetricasCuda metricas_descarte = {0};
        if (!mandelbrot_gerar_cuda(&op.config, h_matriz, op.bloco_x, op.bloco_y,
                                   op.modo, 0, op.fator_sm,
                                   &metricas_descarte)) {
            fprintf(stderr, "Erro: falha na execucao de warm-up %d.\n", w + 1);
            goto cleanup;
        }
    }

    size_t n_reps = (size_t)op.reps;
    h2d  = (double *)malloc(n_reps * sizeof(double));
    kern = (double *)malloc(n_reps * sizeof(double));
    d2h  = (double *)malloc(n_reps * sizeof(double));
    tot  = (double *)malloc(n_reps * sizeof(double));

    if (!h2d || !kern || !d2h || !tot) {
        fprintf(stderr, "Erro: falha ao alocar vetores de metricas.\n");
        goto cleanup;
    }

    for (int r = 0; r < op.reps; ++r) {
        MandelbrotMetricasCuda m = {0};
        if (!mandelbrot_gerar_cuda(&op.config, h_matriz, op.bloco_x, op.bloco_y,
                                   op.modo, op.medir_fbc, op.fator_sm, &m)) {
            fprintf(stderr, "Erro: falha na repeticao CUDA %d de %d.\n", r + 1, op.reps);
            goto cleanup;
        }
        h2d[r]  = m.tempo_h2d_ms;
        kern[r] = m.tempo_kernel_ms;
        d2h[r]  = m.tempo_d2h_ms;
        tot[r]  = m.tempo_total_ms;
        printf("tempo_amostra=%d h2d_ms=%.6f kernel_ms=%.6f d2h_ms=%.6f total_ms=%.6f\n",
               r + 1,
               m.tempo_h2d_ms,
               m.tempo_kernel_ms,
               m.tempo_d2h_ms,
               m.tempo_total_ms);
        if (op.medir_fbc) {
            if (!m.fbc_medido) {
                fprintf(stderr, "Erro: a medicao do FBC nao foi concluida na repeticao %d.\n", r + 1);
                goto cleanup;
            }
            printf("fbc_amostra=%d blocos=%" PRIu64 " ciclos_min=%" PRIu64 " ciclos_max=%" PRIu64 " ciclos_media=%.3f fbc=%.6f\n",
                   r + 1,
                   m.blocos_fbc,
                   (uint64_t)m.ciclos_min,
                   (uint64_t)m.ciclos_max,
                   m.ciclos_media,
                   m.fbc);
        }
    }

    double med_h2d_ms   = mediana_double(h2d, op.reps);
    double med_kern_ms  = mediana_double(kern, op.reps);
    double med_d2h_ms   = mediana_double(d2h, op.reps);
    double med_total_ms = mediana_double(tot, op.reps);

    printf("modo=%s grade=%zux%zu max_iter=%" PRId32 " bloco=%dx%d reps=%d warmup=%d\n",
           nome_modo(op.modo),
           op.config.largura, op.config.altura, op.config.max_iter,
           op.bloco_x, op.bloco_y, op.reps, op.warmup);
    printf("mediana_h2d_ms=%.3f mediana_kernel_ms=%.3f mediana_d2h_ms=%.3f "
           "mediana_total_ms=%.3f mediana_total_s=%.6f\n",
           med_h2d_ms, med_kern_ms, med_d2h_ms, med_total_ms, med_total_ms / 1000.0);

    codigo_saida = EXIT_SUCCESS;
    if (op.validar) {
        if (!validar_contra_serial(&op.config, h_matriz)) {
            fprintf(stderr, "Erro: validacao contra a implementacao serial falhou.\n");
            codigo_saida = EXIT_FAILURE;
        }
    }

    if (!op.no_write) {
        double t0 = agora_ms();
        int ok_bin = mandelbrot_salvar_binario(op.saida_bin, &op.config, h_matriz);
        int ok_pgm = mandelbrot_salvar_pgm(op.saida_pgm, &op.config, h_matriz);
        double t_escrita_ms = agora_ms() - t0;

        if (!ok_bin || !ok_pgm) {
            fprintf(stderr, "Erro: falha ao salvar arquivos de saida (%s, %s).\n",
                    op.saida_bin, op.saida_pgm);
            codigo_saida = EXIT_FAILURE;
        } else {
            printf("escrita_ms=%.3f bin=%s pgm=%s\n",
                   t_escrita_ms, op.saida_bin, op.saida_pgm);
        }
    }

cleanup:
    free(tot);
    free(d2h);
    free(kern);
    free(h2d);
    free(h_matriz);
    return codigo_saida;
}
