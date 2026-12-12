#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
#SBATCH --time=00:25:00
#SBATCH --output=%x-%j.out
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
B=$PWD/${1:?candidate tree}/bin
D=${MLIP_FIT_INPUTS:-$HOME/_Maslov/mlip3_gpu/data}
fixture=$PWD/test/gpu/tensor/tiny.cfg
load_env() { if [[ ${SITE:-calc} == calc ]]; then source "$HOME/_Maslov/mlip3_gpu/env.sh"; fi; }
load_env
export I_MPI_FABRICS=shm I_MPI_PIN=0 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MLIP_GPU_TRAIN_FAST=${FAST_MODE:-1}
unset MLIP_GPU_TRAIN_TENSOR MLIP_GPU_TRAIN_SLAE_FP32 MLIP_GPU_TRAIN_SLAE_MIB
if [[ -n ${LINEAR_METHOD:-} ]]; then export MLIP_GPU_TRAIN_TENSOR=$LINEAR_METHOD; fi
out=$PWD/fit/$SLURM_JOB_ID
mkdir -p "$out"
cd "$out"
nvidia-smi --query-gpu=name,driver_version --format=csv
sha256sum "$fixture" "$B"/{regression,slae,grad} "$D"/{cn16,init}.mtp
if [[ ${SANITIZE:-0} == 0 ]]; then
    for pot in ${POTS:-cn16 init}; do
        for ranks in 1 2; do
            echo "Regression $pot ranks $ranks"
            f="$pot-$ranks.log"
            if ! timeout 480 mpiexec -bootstrap fork -n "$ranks" "$B/regression" "$D/$pot.mtp" "$D/sub4.cfg" >"$f" 2>&1; then
                tail -25 "$f"
                exit 1
            fi
            if [[ $MLIP_GPU_TRAIN_FAST == ordered ]]; then
                grep -m1 'packed chain (ordered)' "$f"
            else
                grep -Em1 '(Tensor Core|sparse CUDA) derivatives' "$f"
            fi
            grep 'GPU training regression tests PASS' "$f"
        done
    done
    for budget in 1024 8192; do
        MLIP_GPU_TRAIN_SLAE_MIB=$budget MLIP_SLAE_TEST_DUMP="matrix-$budget.bin" \
            "$B/slae" "$D/cn16.mtp" "$fixture" 2 >"fixed-$budget.log" 2>&1
        grep -Fx "GPU training: fixed linear batch budget $budget MiB" "fixed-$budget.log"
        grep 'PASS' "fixed-$budget.log"
    done
    cmp matrix-1024.bin matrix-8192.bin
    for bad in 0 -32 8193 123MiB; do
        if MLIP_GPU_TRAIN_SLAE_MIB=$bad "$B/slae" "$D/cn16.mtp" "$fixture" 1 >bad.log 2>&1; then
            echo "Unexpected success with invalid budget $bad" >&2
            exit 1
        fi
        grep 'MLIP_GPU_TRAIN_SLAE_MIB must be an integer from 1 to 8192' bad.log
    done
    for driver in grad slae; do
        if "$B/$driver" "$D/cn16.mtp" "$fixture" 0 >bad.log 2>&1; then exit 1; fi
        grep 'expected a positive repeat count' bad.log
    done
    for env in MLIP_GPU_TRAIN_TENSOR=0 MLIP_GPU_TRAIN_WS=global; do
        echo "Fallback $env"
        env "$env" "$B/slae" "$D/cn16.mtp" "$fixture" 2 >fallback.log 2>&1
        grep 'PASS' fallback.log
        if grep -E '(Tensor Core|sparse CUDA) derivatives' fallback.log; then exit 1; fi
    done
else
    compute-sanitizer --version
    for prec in ${PRECS:-fp64 fp32}; do
        params=()
        unset MLIP_GPU_TRAIN_SLAE_FP32
        if [[ $prec == fp32 ]]; then params=(fp32); export MLIP_GPU_TRAIN_SLAE_FP32=1; fi
        for test in ${DRIVERS:-slae grad}; do
            [[ $test == slae || $test == grad ]] || exit 2
            args=(1)
            if [[ $test == grad ]]; then args+=(4242); fi
            for tool in ${TOOLS:-memcheck synccheck}; do
                for pot in ${POTS:-cn16 init}; do
                    echo "Sanitizer $test $prec $tool $pot"
                    f="$test-$pot-$prec-$tool.log"
                    if ! timeout 300 compute-sanitizer --tool "$tool" --error-exitcode 13 \
                            "$B/$test" "$D/$pot.mtp" "$fixture" "${args[@]}" "${params[@]}" >"$f" 2>&1; then
                        tail -25 "$f"
                        exit 1
                    fi
                    grep 'packed chain' "$f"
                    if [[ $MLIP_GPU_TRAIN_FAST == ordered ]]; then
                        grep 'packed chain (ordered)' "$f"
                    elif [[ $test == slae ]]; then
                        grep -E '(Tensor Core|sparse CUDA) derivatives' "$f"
                    fi
                    grep 'PASS' "$f"
                    grep -E 'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards' "$f"
                done
            done
        done
    done
fi
echo TRAIN_CHECK_COMPLETE
