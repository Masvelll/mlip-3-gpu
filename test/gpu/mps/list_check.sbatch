#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --output=%x-%j.out
# Supply the partition, one GPU, the candidate and a CPU reference binary.
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
candidate=${1:?candidate}
reference=${2:?reference}
if [[ ${SITE:-calc} == calc ]]; then source "$HOME/_Maslov/mlip3_gpu/env.sh"; fi
export I_MPI_FABRICS=shm I_MPI_PIN=0 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version --format=csv
sha256sum "$candidate" test/gpu/mps/list_check.py
echo "Reference $(sha256sum "$reference" | cut -d' ' -f1)"
python3 -u test/gpu/mps/list_check.py --candidate "$candidate" --reference "$reference" --out "results/list-$SLURM_JOB_ID"
