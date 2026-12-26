#!/usr/bin/env python3
"""Write unicode_tables.h: which characters are letters (\\p{L}), numbers (\\p{N})
and marks that belong to the letter before them (\\p{M}).

Usage: python3 gen_unicode_tables.py > unicode_tables.h
"""
import sys
import unicodedata


def ranges(kind):
    out = []
    for cp in range(sys.maxunicode + 1):
        if unicodedata.category(chr(cp))[0] != kind:
            continue
        if out and out[-1][1] == cp - 1:
            out[-1][1] = cp
        else:
            out.append([cp, cp])
    return out


def table(name, kind):
    r = ranges(kind)
    print(f"static const cp_range {name}[{len(r)}] = {{")
    for i in range(0, len(r), 5):
        print("    " + " ".join(f"{{0x{a:04X},0x{b:04X}}}," for a, b in r[i:i + 5]))
    print("};\n")


print("/* Made by gen_unicode_tables.py from the Unicode Character Database, "
      f"version {unicodedata.unidata_version}. Do not edit. */")
print("#ifndef COMMON_UNICODE_TABLES_H\n#define COMMON_UNICODE_TABLES_H\n\n#include <stdint.h>\n")
print("typedef struct { uint32_t first, last; } cp_range;\n")
table("k_letters", "L")
table("k_numbers", "N")
table("k_marks", "M")
print("#endif /* COMMON_UNICODE_TABLES_H */")
