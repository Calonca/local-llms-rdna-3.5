CC      ?= gcc
CFLAGS  ?= -O3 -march=native -Wall -Wextra
CPPFLAGS += -Isrc -I../common

.PHONY: all clean

all: build/muse_info

build:
	mkdir -p build

build/muse_info: src/muse_info.c src/muse_gguf.c src/muse_gguf.h ../common/iq_tables.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) src/muse_info.c src/muse_gguf.c -o $@

clean:
	rm -rf build
