#!/usr/bin/env bash
# Run from the repository root with a serial --cpu-models build including
# test/examples/03.calculate_efs/pot.almtp. Pass --rattle for the mixed build.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pot=test/examples/03.calculate_efs/pot.almtp
sed 's/{0, 0, 1, 5}/{0, 0, 2, 5}/' "$pot" > "$tmp/other.mtp"
sed 's/RBChebyshev$/RBChebyshev_repuls/' "$pot" > "$tmp/repuls.mtp"
lib=${MLIP_LIB:-lib/lib_mlip_interface.a}
"${CXX:-g++}" -std=c++17 -Isrc -Iblas/cblas test/cpu/dispatch.cpp "$lib" ${MLIP_LIBS:--lgfortran -ldl} -o "$tmp/check"
unset MLIP_CPU_AVX MLIP_FLAT_CHAIN MLIP_FLAT_PREC
# Exercise complete calibration on every reload. cache.sh covers reuse.
export MLIP_CPU_CACHE=0
for mode in auto cpp rattle native avx-off; do
    if [[ $mode == avx-off ]]; then export MLIP_CPU_AVX=0; fi
    log="$tmp/$mode.log"
    "$tmp/check" "$pot" "$tmp/other.mtp" "$tmp/repuls.mtp" "${mode/avx-off/auto}" 2>"$log" ||
        { cat "$log"; exit 1; }
    cat "$log"
    [[ $(head -n1 "$log") == ELIGIBLE_START ]]
    if [[ $mode == native || $mode == avx-off ]]; then
        ! grep -q 'MLIP_CPU_DISPATCH' "$log" || exit 1
        if [[ $mode == avx-off ]]; then grep -q 'status=avx2-unavailable' "$log"; fi
    elif [[ $mode == rattle && ${1-} != --rattle ]]; then
        grep -q 'status=backend-unavailable' "$log"
    else
        # Two density buckets, one unknown graph, then the original graph
        # again. Every decision is made exactly once per load and bucket.
        [[ $(grep -c 'status=unknown-graph' "$log") == 1 ]]
        [[ $(grep -c 'MLIP_CPU_DISPATCH' "$log") == 3 ]]
        if [[ $mode == auto ]]; then
            [[ $(grep -c 'samples=6' "$log") == 3 ]]
        else
            [[ $(grep -c "selected=$mode" "$log") == 3 ]]
        fi
    fi
done
unset MLIP_CPU_AVX
"${CXX:-g++}" -std=c++17 -Isrc -Iblas/cblas test/cpu/dispatch.cpp test/cpu/invalid.cpp \
    "$lib" ${MLIP_LIBS:--lgfortran -ldl} -o "$tmp/bad"
"$tmp/bad" "$pot" "$tmp/other.mtp" "$tmp/repuls.mtp" auto 2>"$tmp/bad.log"
[[ $(grep -c 'cpp_ratio=-1.0000 rattle_ratio=-1.0000 selected=native' "$tmp/bad.log") == 3 ]]
echo "numeric fallback passed"
