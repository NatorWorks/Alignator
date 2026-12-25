#!/bin/bash
# Übersetzt den neuesten LibRaw-Stand (LGPL) mit zlib und libjpeg-turbo samt C-Schnittstelle.
# Aufruf: libraw_bauen.sh <Arbeitsordner> [linux64 linux32 win64 win32]
# Für neue Kameras: LIBRAW_STAND auf einen neueren Commit setzen und neu bauen.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; WORK="$(mkdir -p "${1:?Arbeitsordner angeben}" && cd "$1" && pwd)"; shift
[ $# -gt 0 ] || set -- linux64 linux32 win64 win32
LIBRAW_STAND=2dba476; ZLIB_TAG=v1.3.1; JPEG_TAG=3.2.2
OUT="$HERE/../alignator/native"; mkdir -p "$OUT"
if [ ! -d "$WORK/LibRaw-$LIBRAW_STAND" ]; then
    git clone -q https://github.com/LibRaw/LibRaw.git "$WORK/LibRaw-$LIBRAW_STAND"
    git -C "$WORK/LibRaw-$LIBRAW_STAND" checkout -q $LIBRAW_STAND
fi
[ -d "$WORK/zlib" ] || git -c advice.detachedHead=false clone -q --depth 1 -b $ZLIB_TAG https://github.com/madler/zlib.git "$WORK/zlib"
[ -d "$WORK/jpeg" ] || git -c advice.detachedHead=false clone -q --depth 1 -b $JPEG_TAG https://github.com/libjpeg-turbo/libjpeg-turbo.git "$WORK/jpeg"
RAW="$WORK/LibRaw-$LIBRAW_STAND"
# Kameraliste für die Anzeige im Programm
python3 - "$RAW/src/tables/cameralist.cpp" "$HERE/../alignator/daten/kameras.txt" <<'PY'
import re
import sys
names = re.findall(r'^\s*"([^"]+)"', open(sys.argv[1], encoding="utf-8").read(), re.M)
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(sorted(set(names), key=str.lower)) + "\n")
PY
bauen() { # Name, C, C++, Optionen, Link-Optionen, Zieldatei, cmake-Optionen
    local o="$WORK/obj2-$1-$LIBRAW_STAND"; mkdir -p "$o"
    if [ ! -f "$WORK/jpeg-$1/libjpeg.a" ]; then
        cmake -S "$WORK/jpeg" -B "$WORK/jpeg-$1" -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=0 -DWITH_SIMD=0 \
            -DWITH_TURBOJPEG=0 -DWITH_TOOLS=0 -DWITH_TESTS=0 -DCMAKE_POSITION_INDEPENDENT_CODE=1 -DCMAKE_C_COMPILER="$2" \
            -DCMAKE_C_FLAGS="$4" $7 >/dev/null
        cmake --build "$WORK/jpeg-$1" --target jpeg-static -j "$(nproc)" >/dev/null
    fi
    local f n j="-I$WORK/jpeg/src -I$WORK/jpeg -I$WORK/jpeg-$1"
    for f in "$WORK"/zlib/{adler32,crc32,inflate,inffast,inftrees,zutil,uncompr,compress,deflate,trees}.c; do
        n="$o/z_$(basename "$f" .c).o"; [ -f "$n" ] || echo "$2 $4 -O2 -w -I$WORK/zlib -c $f -o $n"
    done > "$o/liste"
    for f in $(find "$RAW/src" -name '*.cpp' ! -name '*_ph.cpp'); do
        n="$o/$(echo "${f#$RAW/src/}" | tr / _ | sed 's/cpp$/o/')"
        [ -f "$n" ] || echo "$3 $4 -O3 -w -DUSE_ZLIB -DUSE_JPEG -DUSE_JPEG8 -DUSE_X3FTOOLS -DLIBRAW_NODLL -I$RAW -I$WORK/zlib $j -c $f -o $n"
    done >> "$o/liste"
    xargs -P "$(nproc)" -I{} sh -c '{}' < "$o/liste"
    $3 $4 -O2 -w -DLIBRAW_NODLL -I"$RAW" -shared "$HERE/libraw_shim.cpp" "$o"/*.o "$WORK/jpeg-$1/libjpeg.a" $5 -o "$OUT/$6"
}
LINUX="-static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL -lm -lpthread"
GLIBC="-fPIC -fvisibility=hidden -include $HERE/alte_glibc.h"
for ziel in "$@"; do
    case "$ziel" in
        linux64) bauen linux64 gcc g++ "$GLIBC" "$LINUX" libraw64.so ""; strip "$OUT/libraw64.so" ;;
        linux32) bauen linux32 gcc g++ "-m32 -msse2 -mfpmath=sse $GLIBC" "$LINUX" libraw32.so ""; strip "$OUT/libraw32.so" ;;
        win64) bauen win64 x86_64-w64-mingw32-gcc-posix x86_64-w64-mingw32-g++-posix "" "-static -lws2_32" libraw64.dll \
                "-DCMAKE_INSTALL_PREFIX=/unbenutzt -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=AMD64"; x86_64-w64-mingw32-strip "$OUT/libraw64.dll" ;;
        win32) bauen win32 i686-w64-mingw32-gcc-posix i686-w64-mingw32-g++-posix "-msse2 -mfpmath=sse -mstackrealign" \
                "-static -lws2_32" libraw32.dll "-DCMAKE_INSTALL_PREFIX=/unbenutzt -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=X86"
               i686-w64-mingw32-strip "$OUT/libraw32.dll" ;;
        *) echo "Unbekanntes Ziel: $ziel"; exit 1 ;;
    esac
done
