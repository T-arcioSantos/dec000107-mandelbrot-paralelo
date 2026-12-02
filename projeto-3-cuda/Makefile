CC ?= gcc
NVCC ?= nvcc
ARCH ?= sm_75

BUILD_DIR := compilacao
CPPFLAGS := -Icodigo/comum -Icodigo/cuda
CFLAGS := -std=c11 -O2 -Wall -Wextra -Wpedantic -ffp-contract=off
NVCCFLAGS_EXATO := -O3 --fmad=false -arch=$(ARCH) $(CPPFLAGS)
NVCCFLAGS_FMA := -O3 -arch=$(ARCH) $(CPPFLAGS)
LDLIBS := -lm

SERIAL_TARGET := $(BUILD_DIR)/mandelbrot_serial
CUDA_TARGET := $(BUILD_DIR)/mandelbrot_cuda
CUDA_FMA_TARGET := $(BUILD_DIR)/mandelbrot_cuda_fma

COMMON_HEADERS := codigo/comum/mandelbrot.h codigo/comum/mandelbrot_io.h
CUDA_HEADERS := $(COMMON_HEADERS) codigo/cuda/mandelbrot_cuda.h

CUDA_C_OBJS := $(BUILD_DIR)/mandelbrot.o \
	$(BUILD_DIR)/mandelbrot_io.o \
	$(BUILD_DIR)/mandelbrot_cuda_main.o

.PHONY: all serial cuda cuda-fma clean

all: serial cuda

$(BUILD_DIR):
	mkdir -p $@

serial: $(SERIAL_TARGET)

$(SERIAL_TARGET): codigo/comum/mandelbrot.c codigo/comum/mandelbrot_io.c \
		codigo/serial/mandelbrot_serial.c $(COMMON_HEADERS) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -fopenmp \
		codigo/comum/mandelbrot.c \
		codigo/comum/mandelbrot_io.c \
		codigo/serial/mandelbrot_serial.c \
		-o $@ $(LDLIBS) -fopenmp

$(BUILD_DIR)/mandelbrot.o: codigo/comum/mandelbrot.c codigo/comum/mandelbrot.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/mandelbrot_io.o: codigo/comum/mandelbrot_io.c $(COMMON_HEADERS) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/mandelbrot_cuda_main.o: codigo/cuda/mandelbrot_cuda_main.c $(CUDA_HEADERS) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/mandelbrot_cuda.o: codigo/cuda/mandelbrot_cuda.cu $(CUDA_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS_EXATO) -c $< -o $@

$(BUILD_DIR)/mandelbrot_cuda_fma.o: codigo/cuda/mandelbrot_cuda.cu $(CUDA_HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS_FMA) -c $< -o $@

cuda: $(CUDA_TARGET)

$(CUDA_TARGET): $(CUDA_C_OBJS) $(BUILD_DIR)/mandelbrot_cuda.o | $(BUILD_DIR)
	$(NVCC) -arch=$(ARCH) $(CUDA_C_OBJS) $(BUILD_DIR)/mandelbrot_cuda.o -o $@ $(LDLIBS)

cuda-fma: $(CUDA_FMA_TARGET)

$(CUDA_FMA_TARGET): $(CUDA_C_OBJS) $(BUILD_DIR)/mandelbrot_cuda_fma.o | $(BUILD_DIR)
	$(NVCC) -arch=$(ARCH) $(CUDA_C_OBJS) $(BUILD_DIR)/mandelbrot_cuda_fma.o -o $@ $(LDLIBS)

clean:
	rm -rf $(BUILD_DIR)
