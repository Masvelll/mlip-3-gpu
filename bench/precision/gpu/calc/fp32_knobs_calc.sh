#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs_fp32/%x-%j.out
# FP32 block kernel with the existing tuning switches changed one at a time (LAMMPS timings, FP32 variants
# picked by MLIP_GPU_VARIANT=autof): which FP64-era settings are still right in FP32.
# Usage: sbatch -p <partition> -J mtpion-fp32-knobs-<gpu> --export=ALL,GPU=<tag>,REV=<rev>,CASES="...",KNOBS="label:VAR=val[,VAR=val] ..." fp32_knobs_calc.sh
W=~/_Maslov/mlip2paper_bench; source ~/_Maslov/mlip3_gpu/env.sh
tag=${GPU:?}; REV=${REV:?}; D=$W/logs_fp32/knobs_$tag; mkdir -p $D; T=$W/tavcrw
EXE=$W/bin/lmp_serial_gpu_$REV; PAR=$W/bin/parity_$REV
echo "##### $(hostname) $(nvidia-smi --query-gpu=name,uuid,utilization.gpu --format=csv,noheader)"
pre=$(timeout -s KILL 180 $PAR $T/run/tav08.mtp $T/data/test_ood_0K.cfg 2>&1 | tail -3)
case "$pre" in *"GPU PARITY PASS"*) echo "preflight: GPU ok";; *) echo "PREFLIGHT FAILED, not running: $pre"; nvidia-smi | head -20; exit 1;; esac
declare -A CASE=(
  [al16]="$W/run|-in in.bench -v lat fcc -v a0 4.05 -v mass 26.9815 -v n 32 -v pair pair_gpu_al.in"
  [tav16]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 10 -v pot tav16.mtp -v pair pair_gpu_tav.in"
  [sio22]="$W/run|-in in.bench_data -v data si_relaxed_2x.data -v n 6 -v pot sio22.mtp -v pair pair_gpu_siol.in"
  [sio24]="$W/run|-in in.bench_data -v data si_relaxed_2x.data -v n 6 -v pot sio24.mtp -v pair pair_gpu_siol.in"
  [sio26]="$W/run|-in in.bench_data -v data si_relaxed_2x.data -v n 6 -v pot sio26.mtp -v pair pair_gpu_siol.in"
  [tav24]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 6 -v pot tav24.mtp -v pair pair_gpu_tav.in"
  [tav28]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 5 -v pot tav28.mtp -v pair pair_gpu_tav.in" )
run() { # case label env
  local c=$1 l=$2 dir=${CASE[$1]%%|*} args=${CASE[$1]#*|} log=$D/${1}_$2
  ( cd $dir; export MLIP_GPU_VARIANT=autof; for e in $(echo "$3" | tr "," " "); do export $e; done
    timeout -s KILL 400 $EXE $args -v nsfile $log.ns -log $log -v warm 5 -v cal 5 -v target 6 -v minsteps 10 > $log.screen 2>&1 )
  local r=$(grep "^Loop time" $log 2>/dev/null | tail -1)
  [ $(grep -c "^Loop time" $log 2>/dev/null) -lt 3 ] && { echo "RESULT gpu=$tag case=$c knob=$l FAILED $(grep -m1 -i -E 'error|cuda' $log.screen | cut -c1-120)"; return; }
  local v=$(grep -h -o "block kernel [a-z0-9]* chosen\|block kernel [a-z0-9]* for calls too small" $log.screen | head -1 | awk '{print $3}')
  echo "RESULT gpu=$tag case=$c knob=$l $(echo $r | awk '{printf "atoms=%s us_atom_step=%.4f", $12, $4/$9/$12*1e6}') variant=${v:-?}"
}
for c in ${CASES:?}; do
  run $c base_r1 X=0
  for k in ${KNOBS:?}; do run $c ${k%%:*} ${k#*:}; done
  run $c base_r2 X=0
done
echo "##### done $(date)"
