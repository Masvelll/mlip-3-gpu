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
source "$HOME/_Maslov/mlip3_gpu/env.sh"
out="$PWD/results/sanitizer-$SLURM_JOB_ID"
mkdir -p "$out"
export PYTHONPATH="$PWD/test/gpu/mps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export I_MPI_FABRICS=shm I_MPI_PIN=0
export MLIP_GPU_VARIANT=global16f MLIP_GPU_CHUNKS=1 MLIP_GPU_LIST_REUSE=1
nvidia-smi --query-gpu=name,driver_version --format=csv
compute-sanitizer --version
sha256sum "$exe"
for model in si26 tav28; do
    mkdir "$out/$model"
    cd "$out/$model"
    # A single periodic unit and the initial force call keep instrumentation cheap.
    python3 - "$model" <<'PY'
from campaign import lammps
import sys
from pathlib import Path
script, _ = lammps(sys.argv[1], "fp32", 0, 0)
Path("in").write_text(script.replace("replicate 2 2 2\n", "").replace("run 35\n", "run 0\n"))
PY
    for tool in memcheck synccheck; do
        echo "Checking $model with $tool"
        if ! timeout 240 compute-sanitizer --tool "$tool" --error-exitcode 13 \
                "$exe" -in in -log none > "$tool.out" 2>&1; then
            tail -40 "$tool.out"
            exit 1
        fi
        grep 'chain stride 16' "$tool.out"
        grep '^MD_COMPLETE' "$tool.out"
        grep 'ERROR SUMMARY: 0 errors' "$tool.out"
    done
done
echo SANITIZER_COMPLETE
