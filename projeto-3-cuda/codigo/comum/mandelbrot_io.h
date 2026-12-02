#ifndef MANDELBROT_IO_H
#define MANDELBROT_IO_H

#include "mandelbrot.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" { 
#endif

int mandelbrot_salvar_binario(const char *caminho, const MandelbrotConfig *config, const int32_t *matriz);

int mandelbrot_salvar_pgm(const char *caminho, const MandelbrotConfig *config, const int32_t *matriz);

#ifdef __cplusplus
}
#endif

#endif // MANDELBROT_IO_H