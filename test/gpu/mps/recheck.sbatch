#!/bin/bash
#SBATCH --job-name=mlip-recheck
#SBATCH --partition=AMD9554-common
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
load_mlip_env() {
    source "$HOME/_Maslov/mlip3_gpu/env.sh"
}
load_mlip_env
export I_MPI_FABRICS=shm I_MPI_PIN=0 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -u test/gpu/mps/recheck.py --out "diag/$SLURM_JOB_ID" "$@"
