CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-function -Isrc
LDFLAGS ?= -lm -ldl -lpthread

GPU_ARCH  ?= gfx1150
CLANG_GPU ?= clang
LLD_GPU   ?= $(shell command -v ld.lld >/dev/null 2>&1 && echo ld.lld || echo "zig ld.lld")
READELF   ?= llvm-readelf

.PHONY: all clean kernels verify-spills runtime

all: build/qwen4_kernels.hsaco verify-spills runtime

build:
	mkdir -p build

kernels: build/qwen4_kernels.hsaco

runtime: build/hsa_rt.o build/drm_rt.o

KERNEL_SRCS := $(wildcard kernels/*.cl)

build/qwen4_kernels.hsaco: $(KERNEL_SRCS) src/iq_tables.h | build
	$(CLANG_GPU) -x cl --target=amdgcn-amd-amdhsa -mcpu=$(GPU_ARCH) -nogpulib -O3 -Isrc -Ikernels -c kernels/qwen4_kernels.cl -o build/qwen4_kernels.o
	$(LLD_GPU) -shared build/qwen4_kernels.o -o build/qwen4_kernels.hsaco

verify-spills: build/qwen4_kernels.hsaco
	@spills=$$($(READELF) --notes build/qwen4_kernels.hsaco | awk '/\.name:/{n=$$2} /\.private_segment_fixed_size:/{if ($$2+0 != 0) { printf "%s prv=%s\n", n, $$2; bad++ }} END{exit (bad>0)}'); \
	if [ $$? -ne 0 ]; then echo "ERROR: register spills detected:"; echo "$$spills"; exit 1; else echo "OK: all kernels have private_segment_fixed_size == 0 (prv=0B)"; fi

build/hsa_rt.o: src/hsa_rt.c src/hsa_rt.h | build
	$(CC) $(CFLAGS) -c src/hsa_rt.c -o build/hsa_rt.o

build/drm_rt.o: src/drm_rt.c src/hsa_rt.h | build
	$(CC) $(CFLAGS) -c src/drm_rt.c -o build/drm_rt.o

clean:
	rm -rf build/*.o build/qwen4_kernels.hsaco
