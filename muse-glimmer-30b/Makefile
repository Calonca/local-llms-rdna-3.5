# Code, tables and kernel helpers shared by all models
COMMON  := ../common

CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra
CPPFLAGS += -Isrc -I$(COMMON)

GPU_ARCH  ?= gfx1150
CLANG_GPU ?= clang
LLD_GPU   ?= $(shell command -v ld.lld >/dev/null 2>&1 && echo ld.lld || echo "zig ld.lld")
READELF   ?= llvm-readelf

.PHONY: all clean kernels verify-spills test

all: build/muse_info kernels verify-spills build/test_kernels build/test_engine

build:
	mkdir -p build

INFO_SRCS := src/muse_info.c src/muse_gguf.c src/muse_tok.c $(COMMON)/bpe_tokenizer.c
INFO_HDRS := src/muse_gguf.h src/muse_tok.h $(addprefix $(COMMON)/,iq_tables.h bpe_tokenizer.h unicode.h unicode_tables.h)

build/muse_info: $(INFO_SRCS) $(INFO_HDRS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INFO_SRCS) -o $@

kernels: build/muse_kernels.hsaco

build/muse_kernels.hsaco: $(wildcard kernels/*.cl) $(addprefix $(COMMON)/,kernel_common.cl iq_decode.cl iq_tables.h) | build
	$(CLANG_GPU) -x cl --target=amdgcn-amd-amdhsa -mcpu=$(GPU_ARCH) -nogpulib -O3 -I$(COMMON) -Ikernels -c kernels/muse_kernels.cl -o build/muse_kernels.o
	$(LLD_GPU) -shared build/muse_kernels.o -o $@

# A kernel that needs scratch memory cannot run: the GPU start-up sets none up
verify-spills: build/muse_kernels.hsaco
	@spills=$$($(READELF) --notes build/muse_kernels.hsaco | awk '/\.name:/{n=$$2} /\.private_segment_fixed_size:/{if ($$2+0 != 0) { printf "%s prv=%s\n", n, $$2; bad++ }} END{exit (bad>0)}'); \
	if [ $$? -ne 0 ]; then echo "ERROR: register spills detected:"; echo "$$spills"; exit 1; else echo "OK: no kernel needs scratch memory"; fi

TEST_SRCS := src/test_kernels.c src/muse_gguf.c $(COMMON)/drm_rt.c $(COMMON)/hsa_rt.c

build/test_kernels: $(TEST_SRCS) src/test_common.h src/muse_gguf.h $(COMMON)/hsa_rt.h $(COMMON)/iq_tables.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(TEST_SRCS) -o $@ -lm -ldl -lpthread

ENGINE_SRCS := src/muse_load.c src/muse_forward.c src/muse_gguf.c $(COMMON)/drm_rt.c $(COMMON)/hsa_rt.c
ENGINE_HDRS := src/muse_engine.h src/muse_engine_int.h src/muse_gguf.h $(COMMON)/hsa_rt.h $(COMMON)/iq_tables.h

build/test_engine: src/test_engine.c src/test_common.h $(ENGINE_SRCS) $(ENGINE_HDRS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/test_engine.c $(ENGINE_SRCS) -o $@ -lm -ldl -lpthread

# Runs the kernels and the engine on the graphics card, without a model file
test: build/muse_kernels.hsaco verify-spills build/test_kernels build/test_engine
	build/test_kernels
	build/test_engine

clean:
	rm -rf build
