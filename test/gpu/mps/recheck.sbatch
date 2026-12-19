#!/bin/bash
#SBATCH --job-name=mlip-recheck
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out
# Supply the CPU partition via sbatch (optional: MLIP_ENV_SCRIPT).
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
if [[ -n ${MLIP_ENV_SCRIPT:-} ]]; then
    source "$MLIP_ENV_SCRIPT"
fi
export I_MPI_FABRICS=shm I_MPI_PIN=0 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -u test/gpu/mps/recheck.py --out "diag/$SLURM_JOB_ID" "$@"
