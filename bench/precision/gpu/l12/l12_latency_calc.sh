#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs_fp32/%x-%j.out
# Carbon L12 (999 / 990 atoms) with precision=fp32 on one GPU: stage profile with static atoms and a
# sweep of the existing kernel switches (l12_latency.py).
# Usage: sbatch -p <partition> -J mtpion-fp32-l12-<gpu> --export=ALL,GPU=<tag>[,PART=profile|sweep|both] l12_latency_calc.sh
W=~/_Maslov/mlip2paper_bench; source ~/_Maslov/mlip3_gpu/env.sh; K=$W/fp32_l12
tag=${GPU:?}; OUT=$K/$tag-$SLURM_JOB_ID
echo "##### $(hostname) $(nvidia-smi --query-gpu=name,uuid,utilization.gpu --format=csv,noheader)"
squeue -h -w $(hostname -s) -o "%i %u %b %C"
pre=$(timeout -s KILL 180 $W/bin/parity_fp32stop $W/tavcrw/run/tav08.mtp $W/tavcrw/data/test_ood_0K.cfg 2>&1 | tail -3)
case "$pre" in *"GPU PARITY PASS"*) echo "preflight: GPU ok";; *) echo "PREFLIGHT FAILED, not running: $pre"; nvidia-smi | head -20; exit 1;; esac
python3 $K/l12_latency.py --base $W/diamond_l12_rtx_20261113 --snap $K --stopexe $W/bin/lmp_serial_gpu_fp32stop \
    --exe $W/bin/lmp_serial_gpu_fp32b --out $OUT --part ${PART:-both}
echo "##### done $(date)"
