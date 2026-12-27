"""Turns the kernels into code that clang can compile for the CPU.

    kernels_to_cpu.py kernels.i kernels.cl calls.c

kernels.i is the output of the preprocessor, with test_cpu/builtins.h in front. Its line marks stay, so
messages name the lines of the real kernel files. calls.c gets a function per kernel that takes the
arguments out of the block of memory that the graphics card would get.
"""
import re
import sys

ASM = [
    (r'"s_waitcnt lgkmcnt\(0\)\\n\\ts_barrier"', 'cpu_barrier();'),
    # From here on the lanes of a wave see what the others wrote to local memory
    (r'"s_waitcnt lgkmcnt\(0\)"', '(void)cpu_ballot(1);'),
    (r'"v_mad_i32_i24', 'out = ((a << 8) >> 8) * ((b << 8) >> 8) + c;'),
    (r'"v_wmma_i32_16x16x16_iu8[^;]*neg_lo:\[1,0,0\]', 'out = wmma_i8(1, a, 0, b, (cpu_int8)(0), 0);'),
    (r'"v_wmma_i32_16x16x16_iu8[^;]*neg_lo:\[1,1,0\]', 'out = wmma_i8(1, a, 1, b, (cpu_int8)(0), 0);'),
]


def convert(text):
    for start, new in ASM:
        text = re.sub(r'__asm__\s*(__volatile__)?\s*\(\s*' + start + r'[^;]*;', new, text)
    left = re.findall(r'__asm__.*|__builtin_amdgcn\w*', text)
    if left:
        sys.exit('no CPU code for: ' + left[0])
    # The card reads vectors at any multiple of 4 bytes, and those of 16-bit floats at any multiple of 2
    vector = r'(typedef\s+%s\s+\w+\s+__attribute__\(\(ext_vector_type\(\d+\)\)\));'
    text = re.sub(vector % 'half', r'\1 __attribute__((aligned(2)));', text)
    text = re.sub(vector % r'(?!half)\w+', r'\1 __attribute__((aligned(4)));', text)
    return re.sub(r'\bstatic\s+inline\b', 'static __attribute__((always_inline)) inline', text)


def calls(text):
    code, table = ['#include <stdint.h>\n#include "cpu_rt.h"\n'], []
    text = re.sub(r'^#.*$', '', text, flags=re.M)
    for name, args in re.findall(r'__kernel\s+void\s+(\w+)\s*\(([^)]*)\)', text):
        at, types, values = 0, [], []
        for arg in args.split(','):
            kind = 'void *' if '*' in arg else arg.split()[0]
            if kind not in ('void *', 'float', 'uint32_t'):
                sys.exit(f'{name}: argument {arg.strip()!r} not known here')
            size = 8 if kind == 'void *' else 4
            at = (at + size - 1) // size * size
            types.append(kind)
            values.append(f'*({kind} const *)(a + {at})')
            at += size
        code.append(f'void {name}({", ".join(types)});\nstatic void call_{name}(const char *a) {{ {name}({", ".join(values)}); }}\n')
        table.append(f'    {{ "{name}", call_{name}, {at} }},\n')
    return ''.join(code) + 'const cpu_kernel cpu_kernels[] = {\n' + ''.join(table) + f'}};\nconst int cpu_n_kernels = {len(table)};\n'


source = open(sys.argv[1]).read()
open(sys.argv[2], 'w').write(convert(source))
open(sys.argv[3], 'w').write(calls(source))
