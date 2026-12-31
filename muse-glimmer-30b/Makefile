# Code, tables and kernel helpers shared by all models
COMMON  := ../common

CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra
CPPFLAGS += -Isrc -I$(COMMON)

GPU_ARCH  ?= gfx1150
CLANG_GPU ?= clang
LLD_GPU   ?= $(shell command -v ld.lld >/dev/null 2>&1 && echo ld.lld || echo "zig ld.lld")
READELF   ?= llvm-readelf
CHECK_SPILLS = READELF="$(READELF)" sh $(COMMON)/check_spills.sh

.PHONY: all clean kernels verify-spills test test-cpu test-server

all: build/muse_info build/muse_run build/muse_server kernels verify-spills build/test_kernels build/test_engine

build:
	mkdir -p build

INFO_SRCS := src/muse_info.c src/muse_gguf.c src/muse_tok.c $(COMMON)/bpe_tokenizer.c
INFO_HDRS := src/muse_gguf.h src/muse_tok.h $(addprefix $(COMMON)/,iq_tables.h bpe_tokenizer.h unicode.h unicode_tables.h)

build/muse_info: $(INFO_SRCS) $(INFO_HDRS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INFO_SRCS) -o $@

kernels: build/muse_kernels.hsaco

build/muse_kernels.hsaco: $(wildcard kernels/*.cl) $(addprefix $(COMMON)/,kernel_common.cl iq_decode.cl iq_tables.h) $(COMMON)/check_spills.sh | build
	rm -f $@
	$(CLANG_GPU) -x cl --target=amdgcn-amd-amdhsa -mcpu=$(GPU_ARCH) -nogpulib -O3 -I$(COMMON) -Ikernels -c kernels/muse_kernels.cl -o build/muse_kernels.o
	$(LLD_GPU) -shared build/muse_kernels.o -o $@.new
	@$(CHECK_SPILLS) $@.new
	mv $@.new $@

# A kernel that needs scratch memory cannot run: the GPU start-up sets none up
verify-spills: build/muse_kernels.hsaco
	@$(CHECK_SPILLS) $<

TEST_SRCS := src/test_kernels.c src/muse_gguf.c $(COMMON)/drm_rt.c $(COMMON)/hsa_rt.c

build/test_kernels: $(TEST_SRCS) src/test_common.h src/test_drafter_kernels.h src/muse_gguf.h $(COMMON)/hsa_rt.h $(COMMON)/iq_tables.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(TEST_SRCS) -o $@ -lm -ldl -lpthread

ENGINE_SRCS := src/muse_load.c src/muse_forward.c src/muse_output.c src/muse_drafter.c src/muse_ahead.c src/muse_gguf.c $(COMMON)/drm_rt.c $(COMMON)/hsa_rt.c
ENGINE_HDRS := src/muse_engine.h src/muse_engine_int.h src/muse_drafter.h src/muse_gguf.h $(COMMON)/hsa_rt.h $(COMMON)/iq_tables.h

build/test_engine: src/test_engine.c src/test_drafter.h src/test_common.h $(ENGINE_SRCS) $(ENGINE_HDRS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/test_engine.c $(ENGINE_SRCS) -o $@ -lm -ldl -lpthread

CHAT_SRCS := src/muse_chat.c src/muse_tools.c src/muse_tok.c $(COMMON)/bpe_tokenizer.c $(COMMON)/json.c
CHAT_HDRS := src/muse_chat.h src/muse_tools.h $(INFO_HDRS) $(COMMON)/json.h

build/muse_run: src/muse_run.c $(CHAT_SRCS) $(CHAT_HDRS) $(ENGINE_SRCS) $(ENGINE_HDRS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/muse_run.c $(CHAT_SRCS) $(ENGINE_SRCS) -o $@ -lm -ldl -lpthread

build/muse_server: src/muse_server.c $(COMMON)/http.c $(COMMON)/http.h $(CHAT_SRCS) $(CHAT_HDRS) $(ENGINE_SRCS) $(ENGINE_HDRS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/muse_server.c $(COMMON)/http.c $(CHAT_SRCS) $(ENGINE_SRCS) -o $@ -lm -ldl -lpthread

# Measures reading and writing, and what the model expects, to compare two builds. See src/bench.c.
build/bench: src/bench.c src/muse_tok.c $(COMMON)/bpe_tokenizer.c $(INFO_HDRS) $(ENGINE_SRCS) $(ENGINE_HDRS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/bench.c src/muse_tok.c $(COMMON)/bpe_tokenizer.c $(ENGINE_SRCS) -o $@ -lm -ldl -lpthread

# Runs the kernels and the engine on the graphics card, without a model file
test: build/muse_kernels.hsaco verify-spills build/test_kernels build/test_engine
	build/test_kernels
	build/test_engine

# The same on the CPU, with clang, a check of every memory access and waves at different speeds. It needs
# no graphics card. See test_cpu/cpu_rt.c.
CPU_CC     := $(CLANG_GPU) -march=native -g1 -fsanitize=address
CPU_RT     := build/cpu/kernels.o build/cpu/calls.o build/cpu/cpu_rt.o
CPU_FLAGS  := -O2 -Wall -Wextra -fopenmp -Itest_cpu $(CPPFLAGS)
# clang's OpenMP library is not always where programs look for it
CPU_LIBS   := -lm -Wl,-rpath,$(dir $(shell $(CLANG_GPU) -print-file-name=libomp.so))
CPU_ENGINE := src/muse_load.c src/muse_forward.c src/muse_output.c src/muse_drafter.c src/muse_ahead.c src/muse_gguf.c

build/cpu/kernels.o: $(wildcard kernels/*.cl) $(addprefix $(COMMON)/,kernel_common.cl iq_decode.cl iq_tables.h) test_cpu/builtins.h test_cpu/kernels_to_cpu.py
	mkdir -p build/cpu
	$(CLANG_GPU) -E -x cl -cl-std=CL1.2 --target=x86_64-linux-gnu -cl-ext=+cl_khr_fp16 -include test_cpu/builtins.h -I$(COMMON) -Ikernels kernels/muse_kernels.cl -o build/cpu/kernels.i
	python3 test_cpu/kernels_to_cpu.py build/cpu/kernels.i build/cpu/kernels.cl build/cpu/calls.c
	$(CPU_CC) -O2 -w -x cl -cl-std=CL1.2 --target=x86_64-linux-gnu -cl-ext=+cl_khr_fp16 -mllvm -asan-stack=0 -c build/cpu/kernels.cl -o $@

build/cpu/calls.o: build/cpu/kernels.o test_cpu/cpu_rt.h
	$(CPU_CC) $(CPU_FLAGS) -mllvm -asan-stack=0 -c build/cpu/calls.c -o $@

# It changes stacks, which AddressSanitizer does not know, so it is built without
build/cpu/cpu_rt.o: test_cpu/cpu_rt.c test_cpu/cpu_rt.h $(COMMON)/hsa_rt.h | build/cpu/kernels.o
	$(CPU_CC) $(CPU_FLAGS) -fno-sanitize=address -c $< -o $@

build/cpu/test_kernels: src/test_kernels.c src/muse_gguf.c src/test_common.h src/test_drafter_kernels.h src/muse_gguf.h $(CPU_RT)
	$(CPU_CC) $(CPU_FLAGS) src/test_kernels.c src/muse_gguf.c $(CPU_RT) -o $@ $(CPU_LIBS)

build/cpu/test_engine: src/test_engine.c src/test_drafter.h src/test_common.h $(CPU_ENGINE) $(ENGINE_HDRS) $(CPU_RT)
	$(CPU_CC) $(CPU_FLAGS) src/test_engine.c $(CPU_ENGINE) $(CPU_RT) -o $@ $(CPU_LIBS)

test-cpu: build/cpu/test_kernels build/cpu/test_engine
	build/cpu/test_kernels
	build/cpu/test_engine --short

# The server with a stand-in for the engine, so without a graphics card or a model file, and with a check
# of every memory access
build/test_server: src/muse_server.c src/muse_chat.c src/muse_tools.c test_server/engine.c $(COMMON)/http.c $(COMMON)/json.c src/muse_chat.h src/muse_tools.h src/muse_engine.h src/muse_tok.h $(COMMON)/http.h $(COMMON)/json.h | build
	$(CLANG_GPU) $(CPPFLAGS) -g -O1 -fsanitize=address,undefined -Wall -Wextra $(filter %.c,$^) -o $@

test-server: build/test_server
	python3 test_server/test_server.py build/test_server

clean:
	rm -rf build
