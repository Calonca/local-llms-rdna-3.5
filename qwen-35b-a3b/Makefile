# Tables, GPU start-up and server code shared by all models
COMMON  := ../common

CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-function -Isrc -I$(COMMON)
LDFLAGS ?= -lm -ldl -lpthread

GPU_ARCH  ?= gfx1150
CLANG_GPU ?= clang
LLD_GPU   ?= $(shell command -v ld.lld >/dev/null 2>&1 && echo ld.lld || echo "zig ld.lld")
READELF   ?= llvm-readelf

KERNEL_SRCS := $(wildcard kernels/*.cl kernels/*.inc)
ENGINE_OBJS := build/hsa_rt.o build/drm_rt.o build/bpe_tokenizer.o build/tokenizer.o build/ple_cache.o build/dflash2.o build/output_rows.o \
               build/qwen4_engine.o build/qwen4_engine_cpu.o build/qwen4_engine_load.o \
               build/qwen4_engine_state.o build/qwen4_engine_forward.o build/qwen4_engine_sample.o

.PHONY: all clean kernels verify-spills test-http test-cpu test-kernels

all: build/qwen4_kernels.hsaco verify-spills build/q4pack build/qwen4-server build/test_engine

build:
	mkdir -p build

kernels: build/qwen4_kernels.hsaco

build/qwen4_kernels.hsaco: $(KERNEL_SRCS) $(COMMON)/kernel_common.cl $(COMMON)/iq_decode.cl $(COMMON)/iq_tables.h | build
	$(CLANG_GPU) -x cl --target=amdgcn-amd-amdhsa -mcpu=$(GPU_ARCH) -nogpulib -O3 -Isrc -I$(COMMON) -Ikernels -c kernels/qwen4_kernels.cl -o build/qwen4_kernels.o
	$(LLD_GPU) -shared build/qwen4_kernels.o -o build/qwen4_kernels.hsaco

verify-spills: build/qwen4_kernels.hsaco
	@spills=$$($(READELF) --notes build/qwen4_kernels.hsaco | awk '/\.name:/{n=$$2} /\.private_segment_fixed_size:/{if ($$2+0 != 0) { printf "%s prv=%s\n", n, $$2; bad++ }} END{exit (bad>0)}'); \
	if [ $$? -ne 0 ]; then echo "ERROR: register spills detected:"; echo "$$spills"; exit 1; else echo "OK: all kernels have private_segment_fixed_size == 0 (prv=0B)"; fi

build/q4pack: src/q4pack.c src/q4f_format.h $(COMMON)/iq_tables.h | build
	$(CC) $(CFLAGS) src/q4pack.c -o build/q4pack -lm

$(filter build/qwen4_engine%,$(ENGINE_OBJS)): build/%.o: src/%.c src/qwen4_engine.h src/qwen4_engine_internal.h src/q4f_format.h src/dflash2.h src/output_rows.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/qwen4_server.o: src/qwen4_server.c src/qwen4_engine.h src/qwen4_vision.h src/q4f_format.h $(COMMON)/http.h $(COMMON)/json.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/qwen4_vision.o: src/qwen4_vision.c src/qwen4_vision.h src/q4f_format.h src/stb_image.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/test_engine.o: src/test_engine.c src/qwen4_engine.h src/q4f_format.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/bench_read.o: src/bench_read.c src/qwen4_engine.h src/qwen4_engine_internal.h src/q4f_format.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/bench_kernels.o: src/bench_kernels.c $(COMMON)/hsa_rt.h src/q4f_format.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/output_rows.o: src/output_rows.c src/output_rows.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -c $< -o $@

build/bpe_tokenizer.o: $(COMMON)/bpe_tokenizer.c $(COMMON)/bpe_tokenizer.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/tokenizer.o: src/tokenizer.c src/tokenizer.h $(COMMON)/bpe_tokenizer.h $(COMMON)/unicode.h $(COMMON)/unicode_tables.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/http.o build/json.o: build/%.o: $(COMMON)/%.c $(COMMON)/http.h $(COMMON)/json.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/%_rt.o: $(COMMON)/%_rt.c $(COMMON)/hsa_rt.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/qwen4-server: build/qwen4_server.o build/qwen4_vision.o build/http.o build/json.o $(ENGINE_OBJS) | build
	$(CC) $(CFLAGS) build/qwen4_server.o build/qwen4_vision.o build/http.o build/json.o $(ENGINE_OBJS) -o build/qwen4-server $(LDFLAGS)

build/test_engine: build/test_engine.o $(ENGINE_OBJS) | build
	$(CC) $(CFLAGS) build/test_engine.o $(ENGINE_OBJS) -o build/test_engine $(LDFLAGS)

# Reading speed, and the state after reading, to compare two builds
build/bench_read: build/bench_read.o $(ENGINE_OBJS) | build
	$(CC) $(CFLAGS) build/bench_read.o $(ENGINE_OBJS) -o build/bench_read $(LDFLAGS)

build/bench_kernels: build/bench_kernels.o build/hsa_rt.o build/drm_rt.o | build
	$(CC) $(CFLAGS) build/bench_kernels.o build/hsa_rt.o build/drm_rt.o -o build/bench_kernels $(LDFLAGS)

# Broken, oversized and refused requests, with a check of every memory access
test-http: $(COMMON)/test_http.c $(COMMON)/http.c $(COMMON)/json.c $(COMMON)/http.h $(COMMON)/json.h | build
	$(CLANG_GPU) -g -O1 -fsanitize=address -Wall -Wextra -I$(COMMON) $(filter %.c,$^) -o build/test_http -lpthread
	build/test_http

# The kernels for prompts, against an exact calculation. It needs the graphics card, but no model file.
test-kernels: src/test_kernels.c build/hsa_rt.o build/drm_rt.o build/qwen4_kernels.hsaco | build
	$(CC) $(CFLAGS) src/test_kernels.c build/hsa_rt.o build/drm_rt.o -o build/test_kernels $(LDFLAGS)
	build/test_kernels

# Sizes that the engine must refuse, and calculations on the CPU. It needs no graphics card and no model file.
test-cpu: src/test_cpu.c build/qwen4_vision.o $(ENGINE_OBJS) | build
	$(CC) $(CFLAGS) src/test_cpu.c build/qwen4_vision.o $(ENGINE_OBJS) -o build/test_cpu $(LDFLAGS)
	build/test_cpu

clean:
	rm -rf build/*.o build/q4pack build/qwen4-server build/test_engine build/test_http build/bench_kernels build/qwen4_kernels.hsaco
