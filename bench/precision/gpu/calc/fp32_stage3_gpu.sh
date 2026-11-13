#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs_fp32/%x-%j.out
# Stage 3 of fp32_inference_plan.md on one GPU: MD and relaxations with gpu=true, FP64 against
# precision=fp32, from the starting states of the CPU study (fp32_stage3/start/<case>-<ensemble>).
# Usage: sbatch -p <partition> -J mtpion-fp32-md-<gpu>-<n> --export=ALL,GPU=<tag>,REV=<rev>,CASES="cn:nve tav28:relax ..." fp32_stage3_gpu.sh
#        (EXTRA_ARGS: more stage3_gpu.py options, e.g. "--steps 200 --dump-every 100" for a smoke test; GPU is also the output tag)
W=~/_Maslov/mlip2paper_bench; source ~/_Maslov/mlip3_gpu/env.sh
tag=${GPU:?}; REV=${REV:?}; S=$W/fp32_stage3; EXE=$W/bin/lmp_serial_gpu_$REV; PAR=$W/bin/parity_$REV
echo "##### $(hostname) $(nvidia-smi --query-gpu=name,uuid,utilization.gpu --format=csv,noheader)"; sha256sum $EXE
pre=$(timeout -s KILL 180 $PAR $W/tavcrw/run/tav08.mtp $W/tavcrw/data/test_ood_0K.cfg 2>&1 | tail -3)
case "$pre" in *"GPU PARITY PASS"*) echo "preflight: GPU ok";; *) echo "PREFLIGHT FAILED, not running: $pre"; nvidia-smi | head -20; exit 1;; esac
cd $S
for c in ${CASES:?}; do
  case=${c%%:*}; ens=${c##*:}; extra=$EXTRA_ARGS; [ $ens = npt ] && extra="--steps 5000 --dump-every 100 $EXTRA_ARGS"
  echo "##### $(date +%T) $case $ens"
  python3 stage3_gpu.py --case $case --ensemble $ens --start $S/start/$case-$ens --binary $EXE --out $S --tag $tag $extra || echo "FAILED $case $ens"
  grep -h -m2 "mtpr_cuda: block kernel" $S/$tag/$case-$ens/{32,32-fire}.out 2>/dev/null | cut -c1-220
done
echo "##### $(date +%T) analysis"
python3 analyze_stage3_gpu.py $S/$tag
echo "##### done $(date)"
