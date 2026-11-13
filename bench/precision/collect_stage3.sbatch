#!/bin/bash
#SBATCH -p new
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=4G
#SBATCH -t 00:15:00
#SBATCH -J fp32-stage3-results
set -eo pipefail
P=/beegfs/home/pmaslov/mlip-3_fp32/bench/precision
for name in full production; do
 /beegfs/home/pmaslov/miniconda3/bin/python "$P/analyze_stage3.py" "$P/stage3/$name" > "$P/stage3/$name/analysis.txt"
done
cat "$P/stage3/cn-production-singlepoints.txt"
echo RESULTS_COLLECTED
