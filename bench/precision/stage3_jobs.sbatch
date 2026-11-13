#!/bin/bash
#SBATCH -p new
#SBATCH -J fp32-stage3
#SBATCH -N 1
#SBATCH --ntasks=32
#SBATCH --mem=32G
#SBATCH --time=08:00:00
set -eo pipefail
source /etc/profile.d/modules.sh
module load devtoolset/11 mpi/impi-5.0.3
export I_MPI_FABRICS=shm OMP_NUM_THREADS=1
P=/beegfs/home/pmaslov/mlip-3_fp32/bench/precision
cases=(al si tav28 cn tav24 tav28 cn cn)
ensembles=(nve nve nve nve relax relax relax npt)
i=${SLURM_ARRAY_TASK_ID:-0}
steps=50000
if [ "${ensembles[$i]}" = npt ]; then steps=5000; fi
/beegfs/home/pmaslov/miniconda3/bin/python "$P/stage3.py" --case "${cases[$i]}" --ensemble "${ensembles[$i]}" --steps "$steps" --ranks "$SLURM_NTASKS" "$@"
