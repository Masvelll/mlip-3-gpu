#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:10:00
#SBATCH --output=%x-%j.out
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
B=$PWD/${1:?benchmark directory}/bin/mlp
shift
D=${MLIP_FIT_INPUTS:-$HOME/_Maslov/mlip3_gpu/data}
load_env() { if [[ ${SITE:-calc} == calc ]]; then source "$HOME/_Maslov/mlip3_gpu/env.sh"; fi; }
load_env
export I_MPI_FABRICS=shm I_MPI_PIN=0 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$PWD/fit/$SLURM_JOB_ID
mkdir -p "$out"
date -Is
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu --format=csv | tee "$out/gpu.csv"
cp test/gpu/tensor/{ensemble.sbatch,ensemble.py,fit.py} "$out"
export PYTHONPATH=$PWD/test/gpu/mps
cores=$(python3 -c 'import os, replicas
print(",".join(map(str, replicas.task_cores(os.environ))))')
taskset -cp "$cores" $$
cp test/gpu/mps/{telemetry,replicas}.py "$out"
python3 -u "$out/ensemble.py" --binary "$B" --inputs "$D" --out "$out" "$@"
date -Is
