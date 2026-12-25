#!/bin/sh
# Übersetzt den Rechenkern für Linux und (falls mingw vorhanden) Windows, je 64 und 32 Bit.
set -e
cd "$(dirname "$0")"
OUT=../alignator/native
mkdir -p "$OUT"
FLAGS="-O3 -std=c11 -Wall -Wextra -fvisibility=hidden -fno-math-errno -fno-trapping-math -shared"
cc $FLAGS -fPIC -o "$OUT/kern64.so" stack.c -lm
strip "$OUT/kern64.so"
if echo 'int main(void){return 0;}' | cc -m32 -x c - -o /dev/null 2>/dev/null; then
    cc -m32 -msse2 -mfpmath=sse $FLAGS -fPIC -o "$OUT/kern32.so" stack.c -lm
    strip "$OUT/kern32.so"
fi
for v in "64 x86_64" "32 i686"; do
    set -- $v
    if command -v "$2-w64-mingw32-gcc" >/dev/null; then
        # mstackrealign: 32-Bit-Aufrufer richten den Stapel nicht auf 16/32 Byte aus
        extra=""; [ "$1" = 32 ] && extra="-msse2 -mfpmath=sse -mstackrealign"
        "$2-w64-mingw32-gcc" $FLAGS $extra -static-libgcc -o "$OUT/kern$1.dll" stack.c
        "$2-w64-mingw32-strip" "$OUT/kern$1.dll"
    fi
done
