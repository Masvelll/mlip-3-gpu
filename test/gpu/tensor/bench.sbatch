#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# Supply the partition, GPU and any site-specific memory request.
# Arguments are the candidate, optional reference and optional matched CUDA tree.
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
B=$PWD/${1:?candidate tree}/bin
R=$PWD/${2:-$1}/bin
C=$PWD/${3:-$1}/bin
D=${MLIP_FIT_INPUTS:-$HOME/_Maslov/mlip3_gpu/data}
load_env() {
    if [[ ${SITE:-calc} == hse ]]; then
        module load cuda/12.9 intel/oneAPI_2022
        module load mpi/2021.7.1
    elif [[ ${SITE:-calc} == calc ]]; then
        source "$HOME/_Maslov/mlip3_gpu/env.sh"
    fi
}
load_env
export I_MPI_FABRICS=shm I_MPI_PIN=0 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$PWD/fit/$SLURM_JOB_ID
scripts=$PWD/test/gpu/tensor
mkdir -p "$out"
cd "$out"
date -Is
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu --format=csv
sha256sum "$R"/{slae,grad} "$B"/{slae,grad}
if [[ $# -ge 3 ]]; then sha256sum "$C"/{slae,grad}; fi
unset MLIP_GPU_TRAIN_WS MLIP_GPU_TRAIN_TPB MLIP_GPU_TRAIN_BPS MLIP_GPU_TRAIN_MS MLIP_GPU_TRAIN_SLAE
echo "Reference global workspace in assembly: ${BASE_GLOBAL:-0}"
if [[ ${QUARTZ:-0} == 1 ]]; then
    src=$HOME/paper_b9beadb_hse_20261114/inputs/run
    if [[ ${SITE:-calc} == calc ]]; then
        src=$HOME/_Maslov/mlip2paper_bench/paper_fp32_tables_b9beadb_20261113/inputs/run
    fi
    src=${MLIP_QUARTZ_INPUTS:-$src}
    level=${QUARTZ_LEVEL:-24}
    [[ $level =~ ^(18|20|22|24|26)$ ]] || exit 2
    D=$out
    POTS=quartz$level
    ln -s "$src/sio$level.mtp" "$POTS.mtp"
    python3 "$scripts/quartz.py" "$src/quartz_relaxed_2x.data" "$out"
    for set in ${SETS:-sub4 sub96}; do
        "$B/mlp" calculate_efs "$POTS.mtp" "$set.in.cfg" --output_filename="$set.cfg"
        # MPI builds append the rank even for a single writer.
        if [[ ! -e $set.cfg && -s $set.cfg.0 ]]; then mv "$set.cfg.0" "$set.cfg"; fi
        test -s "$set.cfg"
    done
fi
read -ra modes <<<"${MODES:-base default fast}"
for set in ${SETS:-sub4 sub96}; do
    sha256sum "$D/$set.cfg"
    for pot in ${POTS:-cn16 init}; do
        sha256sum "$D/$pot.mtp"
        for prec in ${PRECS:-fp64 fp32}; do
            params=()
            unset MLIP_GPU_TRAIN_SLAE_FP32
            if [[ $prec == fp32 ]]; then params=(fp32); export MLIP_GPU_TRAIN_SLAE_FP32=1; fi
            if [[ $prec == mixed ]]; then params=(fp32); fi
            unset MLIP_GRAD_TEST_NOCPU MLIP_SLAE_TEST_NOCPU
            rounds=1
            if [[ $set != sub4 ]]; then
                export MLIP_GRAD_TEST_NOCPU=1 MLIP_SLAE_TEST_NOCPU=1
                rounds=${ROUNDS:-3}
            fi
            for ((rep=1;rep<=rounds;rep++)); do
                for ((i=0;i<${#modes[@]};i++)); do
                    k=$((rep%2 ? i : ${#modes[@]}-1-i))
                    mode=${modes[k]}
                    exe=$B
                    unset MLIP_GPU_TRAIN_TENSOR
                    export MLIP_GPU_TRAIN_FAST=0     # original sweeps unless the mode asks otherwise
                    case $mode in
                      base) exe=$R;;
                      default) ;;
                      ordered) export MLIP_GPU_TRAIN_FAST=ordered;;
                      fast) export MLIP_GPU_TRAIN_FAST=1;;
                      control) test $# -ge 3; exe=$C; export MLIP_GPU_TRAIN_FAST=1 MLIP_GPU_TRAIN_TENSOR=1;;
                      sparse) export MLIP_GPU_TRAIN_FAST=1 MLIP_GPU_TRAIN_TENSOR=cuda;;
                      mma) export MLIP_GPU_TRAIN_FAST=1 MLIP_GPU_TRAIN_TENSOR=1;;
                      tensor) export MLIP_GPU_TRAIN_TENSOR=1;;
                      bfgs) export MLIP_GPU_TRAIN_FAST=1 MLIP_GPU_TRAIN_TENSOR=0;;
                      *) exit 2;;
                    esac
                    echo "GRADTEST $set $pot $prec $mode $rep"
                    "$exe/grad" "$D/$pot.mtp" "$D/$set.cfg" "${GREPS:-8}" 4242 "${params[@]}"
                    echo "JACTEST $set $pot $prec $mode $rep"
                    dump="$set-$pot-$prec-$mode-$rep.bin"
                    linear=()
                    if [[ ${BASE_GLOBAL:-0} == 1 && $mode == base ]]; then
                        linear=(MLIP_GPU_TRAIN_WS=global)
                    fi
                    env "${linear[@]}" MLIP_SLAE_TEST_DUMP="$dump" "$exe/slae" "$D/$pot.mtp" "$D/$set.cfg" "${JREPS:-3}" "${params[@]}"
                    sha256sum "$dump"
                    if ((rep>1)); then cmp "$dump" "$set-$pot-$prec-$mode-1.bin"; fi
                done
            done
        done
    done
done
date -Is
echo TRAIN_BENCH_COMPLETE
