#!/usr/bin/env bash
# Linux, serial registered build on AVX2. Link a private test registry.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pot=test/examples/03.calculate_efs/pot.almtp
lib=${MLIP_LIB:-lib/lib_mlip_interface.a}
python3 -B src/cpu/generate.py "$pot" "$tmp"
"${CXX:-g++}" -std=c++17 -O3 -mavx2 -ffp-contract=off -I"$tmp" -Isrc -Iblas/cblas \
    test/cpu/cache.cpp "$tmp/batch.cpp" "$lib" ${MLIP_LIBS:--lgfortran -ldl} -o "$tmp/check"
unset MLIP_CPU_AVX MLIP_FLAT_CHAIN MLIP_FLAT_PREC
sed 's/^alpha_moments_count = 8$/alpha_moments_count = 8193/' "$pot" > "$tmp/large.mtp"
"$tmp/check" "$pot" "$tmp/large.mtp" 2>"$tmp/log" || { cat "$tmp/log"; exit 1; }
[[ $(grep -c 'moments=8193 status=large-graph' "$tmp/log") == 2 ]]
[[ $(grep -c '^MLIP_CPU_RETRY ' "$tmp/log") -ge 4 ]] || { cat "$tmp/log"; exit 1; }
awk '
    /^EXPECT/ { if (expected) exit 1; expected=$2; backend=$3; samples=$4 }
    /^MLIP_CPU_DISPATCH/ {
        if (!expected || $NF != "cache=" expected) exit 1
        if (!backend || !index($0, "selected=" backend " ")) exit 1
        if (expected=="miss" && !index($0, "samples=" samples " ")) exit 1
        if (samples==1 && !/cpp_ratio=-1.0000 rattle_ratio=-1.0000 selected=native/) exit 1
        if (expected=="hit" && !/samples=0/) exit 1
        expected=""
        count++
    }
    END { if (expected || count < 20) exit 1 }
' "$tmp/log" || { cat "$tmp/log"; exit 1; }
echo "CPU timing cache passed"
