#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:24:00
#SBATCH --output=%x-%j.out
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
B=$PWD/${1:?benchmark directory}/bin
D=${MLIP_FIT_INPUTS:-$HOME/_Maslov/mlip3_gpu/data}
load_env() { if [[ ${SITE:-calc} == calc ]]; then source "$HOME/_Maslov/mlip3_gpu/env.sh"; fi; }
load_env
export I_MPI_FABRICS=shm I_MPI_PIN=0 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset MLIP_GPU_TRAIN_TENSOR MLIP_GPU_TRAIN_REUSE
export MLIP_GPU_TRAIN_FAST=0     # the screen measures the original sweeps
out=$PWD/fit/$SLURM_JOB_ID
mkdir -p "$out"
cd "$out"
date -Is
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu --format=csv
sha256sum "$B"/{grad,slae,mlp} "$D"/{cn16.mtp,init.mtp,sub4.cfg,sub96.cfg}
for pot in cn16 init; do
    for prec in fp64 fp32; do
        params=()
        unset MLIP_GPU_TRAIN_SLAE_FP32
        if [[ $prec == fp32 ]]; then params=(fp32); export MLIP_GPU_TRAIN_SLAE_FP32=1; fi
        printf '\nGRAD %s %s\n' "$pot" "$prec"
        MLIP_GRAD_TEST_NOCPU=1 "$B"/grad "$D/$pot.mtp" "$D/sub96.cfg" 5 4242 "${params[@]}"
        for mode in ordinary tensor; do
            printf '\nSLAE %s %s %s\n' "$pot" "$prec" "$mode"
            unset MLIP_TENSOR_GRAM
            if [[ $mode == tensor ]]; then export MLIP_TENSOR_GRAM=1; fi
            MLIP_SLAE_TEST_NOCPU=1 MLIP_PROFILE_FIT=1 MLIP_SLAE_TEST_DUMP="${pot}-${prec}-$mode.bin" \
                "$B"/slae "$D/$pot.mtp" "$D/sub96.cfg" 4 "${params[@]}"
        done
        sha256sum "${pot}-${prec}"-*.bin
    done
done
date -Is
echo TRAIN_SCREEN_COMPLETE
