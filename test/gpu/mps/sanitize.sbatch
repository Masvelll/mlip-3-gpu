#!/bin/bash
#SBATCH --job-name=mlip-sanitize
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# Give sbatch one GPU, the partition, and a candidate binary path.
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
exe=$(realpath "${1:?candidate binary path}")
if [[ -n ${MLIP_ENV_SCRIPT:-} ]]; then source "$MLIP_ENV_SCRIPT"; fi
out="$PWD/results/sanitizer-$SLURM_JOB_ID"
mkdir -p "$out"
export PYTHONPATH="$PWD/test/gpu/mps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export I_MPI_FABRICS=shm I_MPI_PIN=0
export MLIP_GPU_CHUNKS=1 MLIP_GPU_LIST_REUSE=1
nvidia-smi --query-gpu=name,driver_version --format=csv
compute-sanitizer --version
sha256sum "$exe"
cases=(si20:fp32 si24:fp32 si26:fp32 tav28:fp32 si26:fp64 tav28:fp64)
if [[ ${CHECK_TABLES:-0} == 1 ]]; then
    # Include two levels where the full table and the moment workspace
    # may not fit together. Auto mode begins with a shared kernel.
    cases=(si18:fp32 si18:fp64 si24:fp64 si26:fp64 c990:fp32 c990:fp64)
fi
# Unset selects the original kernels here, as the expectations below assume.
export MLIP_GPU_INFER_FAST=${MLIP_GPU_INFER_FAST:-0}
for test in "${cases[@]}"; do
    model=${test%:*}
    precision=${test#*:}
    export MLIP_GPU_VARIANT=global16f
    if [[ $precision == fp64 ]]; then export MLIP_GPU_VARIANT=global8; fi
    if [[ $model == si20 ]]; then export MLIP_GPU_VARIANT=shared8tf; fi
    unset MLIP_GPU_TPB MLIP_GPU_TAB_CAP
    if [[ ${MLIP_GPU_INFER_FAST:-0} == 1 && $precision == fp32 && $model != si20 ]]; then
        export MLIP_GPU_VARIANT=globalf MLIP_GPU_TPB=384
        if [[ $model == tav28 ]]; then export MLIP_GPU_TPB=448; fi
    fi
    if [[ ${MLIP_GPU_INFER_FAST:-0} == 1 && ${SMALL_TAB:-0} == 1 ]]; then
        # Test reuse of moment storage, an undersized optional power
        # table in either precision and the largest requested block.
        export MLIP_GPU_TAB_CAP=1
        if [[ $model == si20 ]]; then export MLIP_GPU_VARIANT=shared8f; fi
        if [[ $model == si26 || $model == tav28 ]]; then
            export MLIP_GPU_TPB=1024
            if [[ $precision == fp64 ]]; then export MLIP_GPU_VARIANT=global; fi
        fi
    fi
    if [[ ${CHECK_TABLES:-0} == 1 ]]; then
        unset MLIP_GPU_VARIANT MLIP_GPU_TPB
        if [[ $precision == fp32 ]]; then export MLIP_GPU_VARIANT=sharedtf; fi
    fi
    mkdir "$out/$model-$precision"
    cd "$out/$model-$precision"
    # A single periodic unit and the initial force call keep instrumentation cheap.
    python3 - "$model" "$precision" <<'PY'
from campaign import lammps
import sys
from pathlib import Path
script, _ = lammps(sys.argv[1], sys.argv[2], 0, 0)
import os
steps = 2 if "1" in (os.getenv("MLIP_GPU_DEVICE_LIST"), os.getenv("CHECK_TABLES")) else 0
Path("in").write_text(script.replace("replicate 2 2 2\n", "").replace("run 35\n", f"run {steps}\n"))
PY
    for tool in ${TOOLS:-memcheck synccheck}; do
        echo "Checking $model $precision with $tool"
        if ! timeout 240 compute-sanitizer --tool "$tool" --error-exitcode 13 \
                "$exe" -in in -log none > "$tool.out" 2>&1; then
            tail -40 "$tool.out"
            exit 1
        fi
        if [[ ${CHECK_TABLES:-0} == 1 ]]; then
            grep -E 'chain stride (1|16)\b' "$tool.out"
            if grep -Ei 'fallback|using the CPU|^ERROR' "$tool.out"; then exit 1; fi
        else
            grep 'chain stride 16' "$tool.out"
        fi
        if [[ ${MLIP_GPU_DEVICE_LIST:-0} == 1 ]]; then
            grep 'mtpr_cuda: device neighbor list enabled' "$tool.out"
            if grep 'fallback' "$tool.out"; then exit 1; fi
        fi
        if [[ ${MLIP_GPU_INFER_FAST:-0} == 1 && ${CHECK_TABLES:-0} != 1 ]]; then
            grep 'warp backward and forward' "$tool.out"
        fi
        grep '^MD_COMPLETE' "$tool.out"
        grep 'ERROR SUMMARY: 0 errors' "$tool.out"
    done
done
echo SANITIZER_COMPLETE
