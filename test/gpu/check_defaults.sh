#!/bin/bash
# Check the default GPU training mode against the original sweeps.
#
# Fits the same model three times on one GPU of compute capability 8.0 or
# newer: with MLIP_GPU_TRAIN_FAST unset, set to "ordered" and set to "0".
# The unset run must report the ordered packed chain, the "0" run must not,
# and all three fitted files must be identical.
#
# usage: test/gpu/check_defaults.sh [iterations]
#   Run from the repository root. MLP, MODEL, DATA and LAUNCH override the
#   executable, the inputs and an MPI launcher prefix such as "mpiexec -n 8".
set -euo pipefail

mlp=${MLP:-bin/mlp}
model=${MODEL:-test/examples/01.train/06.almtp}
data=${DATA:-test/examples/01.train/train.cfg}
iterations=${1:-20}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

fit() {  # <name> <value of MLIP_GPU_TRAIN_FAST, or "unset">
    local name=$1 value=$2
    (
        if [[ $value == unset ]]; then unset MLIP_GPU_TRAIN_FAST; else export MLIP_GPU_TRAIN_FAST=$value; fi
        ${LAUNCH:-} "$mlp" train "$model" "$data" --gpu=true --iteration_limit="$iterations" \
            --save_to="$out/$name.almtp" > "$out/$name.log" 2>&1
    ) || { echo "FAIL: the $name fit exited with an error"; tail -5 "$out/$name.log"; exit 1; }
    if ! grep -q "^GPU training: loss and gradient of" "$out/$name.log"; then
        echo "FAIL: the $name fit did not run on a GPU"; exit 1
    fi
}

fit default unset
fit ordered ordered
fit original 0

if ! grep -q "^GPU training: .*packed chain (ordered)" "$out/default.log"; then
    echo "FAIL: the default fit did not use the ordered packed chain (needs compute capability 8.0 or newer)"; exit 1
fi
if grep -q "^GPU training: .*packed chain" "$out/original.log"; then
    echo "FAIL: MLIP_GPU_TRAIN_FAST=0 did not restore the original sweeps"; exit 1
fi
cmp "$out/default.almtp" "$out/ordered.almtp" || { echo "FAIL: default and ordered fits differ"; exit 1; }
cmp "$out/default.almtp" "$out/original.almtp" || { echo "FAIL: default and original fits differ"; exit 1; }
echo "PASS: default = ordered = original fitted file after $iterations iterations ($(md5sum < "$out/default.almtp" | cut -c1-8))"
