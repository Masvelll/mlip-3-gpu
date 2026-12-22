#!/usr/bin/env bash
# Run from the repository root on an AVX2 machine, with optional model paths.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [[ $# == 0 ]]; then
    set -- test/examples/03.calculate_efs/pot.almtp test/examples/06.select_add/pot.almtp \
        test/self-test/learned.mtp
fi
for model in "$@"; do
    python3 -B src/cpu/generate.py "$model" "$tmp"
    "${CXX:-g++}" -std=c++17 -O3 -mavx2 -ffp-contract=off -I"$tmp" test/cpu/rows.cpp -o "$tmp/check"
    "$tmp/check"
    echo "Generated rows passed for $model"
done
