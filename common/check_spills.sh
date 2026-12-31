#!/bin/sh
# check_spills.sh <kernels.hsaco>: fails if a kernel needs scratch memory, for example because the compiler ran out of
# registers. The GPU start-up sets none up, so such a kernel gives wrong results or stops the card.
# It also fails if it cannot tell: GNU readelf does not show these notes.
notes=$(${READELF:-llvm-readelf} --notes "$1") || { echo "ERROR: ${READELF:-llvm-readelf} cannot read $1" >&2; exit 1; }
printf '%s\n' "$notes" | awk -v file="$1" '
    /\.name:/ { name = $2 }
    /\.private_segment_fixed_size:/ { n++; if ($2 + 0 != 0) { printf "ERROR: %s needs %s bytes of scratch memory (register spills)\n", name, $2; bad++ } }
    /\.uses_dynamic_stack: *true/ { printf "ERROR: %s needs a stack\n", name; bad++ }
    END {
        if (!n) { print "ERROR: no kernels found in the notes of " file ". The check needs llvm-readelf (make READELF=...)"; exit 1 }
        if (bad) exit 1
        print "OK: none of " n " kernels needs scratch memory"
    }' >&2
