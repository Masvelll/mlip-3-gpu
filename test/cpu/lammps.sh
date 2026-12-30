#!/usr/bin/env bash
# Compare registered FP64 and ineligible workloads in PairMLIP against v1.1.0.
# Arguments are two LAMMPS executables and optionally a pair style alias.
set -euo pipefail
if (( $# < 2 || $# > 3 )); then echo "Usage: $0 RELEASE CANDIDATE [PAIR_STYLE]" >&2; exit 2; fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pot=test/examples/03.calculate_efs/pot.almtp
style=${3:-mlip}
launcher=(mpiexec -n 1)
if command -v mpiexec.hydra >/dev/null; then launcher=(mpiexec.hydra -bootstrap fork -n 1); fi
export MLIP_CPU_TRACE=1 MLIP_CPU_BACKEND=cpp
unset MLIP_FLAT_CHAIN MLIP_FLAT_PREC MLIP_CPU_AVX
for mode in cpp auto grade fp32; do
    options=
    export MLIP_CPU_BACKEND=cpp
    if [[ $mode == grade ]]; then
        options='extrapolation_control=true extrapolation_control:threshold_break=1e12 extrapolation_control:threshold_save=1e11 log=stdout'
    elif [[ $mode == fp32 ]]; then
        options='precision=fp32'
    elif [[ $mode == auto ]]; then
        export MLIP_CPU_BACKEND=auto
    fi
    sed "/^pair_style/s/$/ $options/" test/cpu/in.al > "$tmp/in"
    # Separate output names even when both executables have the same basename.
    for i in 1 2; do
        name="$tmp/$mode-$i"
        "${launcher[@]}" "${!i}" -var model "$pot" -var pair "$style" -var prefix "$name" \
            -log "$name.log" -screen none -in "$tmp/in" > "$name.out" 2>&1 ||
            { tail "$name.out"; exit 1; }
        if [[ $mode == cpp || $mode == auto ]]; then
            if (( i == 2 )); then
                grep -q 'MLIP_CPU_INIT .*status=eligible' "$name.out"
                if [[ $mode == cpp ]]; then
                    grep -q 'MLIP_CPU_DISPATCH .*selected=cpp ' "$name.out"
                else
                    grep -q 'MLIP_CPU_DISPATCH .*samples=6 ' "$name.out"
                fi
            fi
        elif grep -q MLIP_CPU_INIT "$name.out"; then
            cat "$name.out"; exit 1
        fi
        if [[ $mode == grade ]]; then
            grep -q 'fused EFS and active grade' "$name.out"
            grep 'grade:' "$name.out" > "$name.grades"
        elif [[ $mode == fp32 ]]; then
            grep -q 'MLIP inference precision: fp32' "$name.out"
        fi
        awk 'NF == 11 && $1 ~ /^[0-9]+$/ {print}' "$name.log" > "$name.thermo"
        test -s "$name.thermo"
    done
    files=(initial final thermo)
    if [[ $mode == grade ]]; then files+=(grades); fi
    for ext in "${files[@]}"; do cmp "$tmp/$mode-1.$ext" "$tmp/$mode-2.$ext"; done
    echo "$mode passed"
done
