CC      ?= gcc
CFLAGS  ?= -O3 -march=native -Wall -Wextra
CPPFLAGS += -Isrc -I../common

.PHONY: all clean

all: build/muse_info

build:
	mkdir -p build

INFO_SRCS := src/muse_info.c src/muse_gguf.c src/muse_tok.c ../common/bpe_tokenizer.c
INFO_HDRS := src/muse_gguf.h src/muse_tok.h $(addprefix ../common/,iq_tables.h bpe_tokenizer.h unicode.h unicode_tables.h)

build/muse_info: $(INFO_SRCS) $(INFO_HDRS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INFO_SRCS) -o $@

clean:
	rm -rf build
