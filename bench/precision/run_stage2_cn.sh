#!/bin/bash
#SBATCH -J fp32-stage2-cn-fitted
#SBATCH -p new
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 02:00:00
#SBATCH -o /beegfs/home/pmaslov/mlip-3_fp32/bench/precision/results2b/stage2cn_%j.log
# Stage 2 again for C/N level 24 with the fitted model (run_stage2.sh used a regression-test file, §13):
# energy scans and finite differences, one atom and all atoms along the forces, two configurations.
BIN=/beegfs/home/pmaslov/mlip-3_fp32/bin
OUT=/beegfs/home/pmaslov/mlip-3_fp32/bench/precision/results2b
G=/beegfs/home/pmaslov/mlip-3_gpu/bench
CN=/beegfs/home/pmaslov/diamond/mtp24CN/init_mymlp/fitted4_24_short.mtp
V=P64,P32,P32e,M1,M2
{
for m in atom all; do for c in 405 120 333; do
  echo "cn24fit_c${c}_$m $BIN/smoothness_test $CN $G/train_c24/train_short.cfg $c $m $V"
done; done
} | xargs -P 8 -L 1 bash -c 'tag=$0; /usr/bin/time -f "%e s" "$@" > '$OUT'/$tag.txt 2>&1; echo "done $tag"'
