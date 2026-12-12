#!/bin/bash
#SBATCH --job-name=mlip-mps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=%x-%j.out
# Supply the partition and a single GPU via sbatch.
set -eo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
load_mlip_env() {
    if [[ ${SITE:-calc} == custom ]]; then
        # Use the caller's CUDA, Intel MPI and library paths.
        return 0
    elif [[ ${SITE:-calc} == hse ]]; then
        module load cuda/12.9 intel/oneAPI_2022
        module load mpi/2021.7.1
    else
        source "$HOME/_Maslov/mlip3_gpu/env.sh"
    fi
}
load_mlip_env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export I_MPI_FABRICS=shm I_MPI_PIN=0
out="$PWD/results/${SLURM_JOB_ID:?}-${SLURM_RESTART_COUNT:-0}"
mkdir -p "$PWD/results"
mkdir "$out"
scratch=$(mktemp -d "/tmp/mtp-$SLURM_JOB_ID.XXXXXX")
export CUDA_MPS_PIPE_DIRECTORY="$scratch/pipe" CUDA_MPS_LOG_DIRECTORY="$scratch/log"
mkdir "$scratch/pipe" "$scratch/log"
finish() {
    rc=$?
    trap - EXIT
    if [[ -p "$scratch/pipe/control" ]]; then
        echo quit | timeout 10 nvidia-cuda-mps-control || true
    fi
    tar -C "$scratch" -czf "$out/logs.tar.gz" log runs || true
    if [[ "$scratch" == /tmp/mtp-"$SLURM_JOB_ID".* ]]; then
        rm -rf -- "$scratch"
    fi
    exit "$rc"
}
trap finish EXIT
mkdir "$scratch/runs"
date -Is
hostname
echo "CVD=${CUDA_VISIBLE_DEVICES:-unset} JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
taskset -cp $$
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu,compute_mode --format=csv | tee "$out/gpu.csv"
nvidia-smi topo -m > "$out/topo.txt"
lscpu > "$out/cpu.txt"
cp test/gpu/mps/{campaign.py,run.sbatch} "$out"
runner=campaign.py
if [[ ${1:-} == --cold-batch ]]; then
    shift
    cp test/gpu/mps/{replicas.py,cold.py} "$out"
    runner=cold.py
elif [[ ${1:-} == --parity ]]; then
    shift
    cp test/gpu/mps/parity.py "$out"
    runner=parity.py
fi
python3 -u "$out/$runner" --work "$scratch/runs" --out "$out" "$@"
date -Is
