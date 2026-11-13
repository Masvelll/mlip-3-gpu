#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs_fp32/%x-%j.out
# FP32 block kernel prototype (fp32-inference 9c57b13, bin/lmp_serial_gpu_fp32) against FP64 in the same binary
# and against the paper binary: parity / FP32 errors, then LAMMPS timings, FP64 auto vs FP32 autof.
# Usage: sbatch -p <partition> -J mtpion-fp32-ab-<gpu> --export=ALL,GPU=<tag>,CASES="..." fp32_ab_calc.sh
#        (BASEBIN=<binary in bin/>,BASEONLY=<label>: only that binary, e.g. lmp_serial_gpu_f5cc519 = main of 3 Nov)
W=~/_Maslov/mlip2paper_bench; source ~/_Maslov/mlip3_gpu/env.sh
tag=${GPU:?}; D=$W/logs_fp32/$tag; mkdir -p $D; T=$W/tavcrw
EXE=$W/bin/lmp_serial_gpu_fp32; BASE=$W/bin/${BASEBIN:-lmp_serial_gpu_683bbb6}; PAR=$W/bin/parity_fp32
echo "##### $(hostname) $(nvidia-smi --query-gpu=name,uuid,utilization.gpu --format=csv,noheader)"
squeue -h -w $(hostname -s) -o "%i %u %b %C" > $D/node_jobs_$SLURM_JOB_ID.txt
pre=$(timeout -s KILL 180 $PAR $T/run/tav08.mtp $T/data/test_ood_0K.cfg 2>&1 | tail -3)
case "$pre" in *"GPU PARITY PASS"*) echo "preflight: GPU ok";; *) echo "PREFLIGHT FAILED, not running: $pre"; nvidia-smi | head -20; exit 1;; esac
echo "##### FP64 parity (default tolerance)"
for l in 08 24 28; do for v in auto global8 shared; do
  r=$(MLIP_GPU_VARIANT=$v timeout -s KILL 300 $PAR $T/run/tav$l.mtp $T/data/test_ood_0K.cfg 2>&1 | tee $D/parity64_tav${l}_$v.log | grep "GPU PARITY"); echo "tav$l $v: $r"
done; done
echo "##### FP32 errors against the CPU FP64 path (eV, eV/A)"
for l in 08 16 24 28; do for v in sharedf global8f global16f; do
  timeout -s KILL 300 env MLIP_GPU_VARIANT=$v $PAR $T/run/tav$l.mtp $T/data/test_ood_0K.cfg 1 > $D/parity32_tav${l}_$v.log 2>&1
  echo "tav$l $v: $(grep -E 'max \|dE\||max \|dF|max \|dStress' $D/parity32_tav${l}_$v.log | tr -s ' ' | tr '\n' ';')"
done; done
declare -A CASE=(
  [k16]="$W/run|-in in.bench -v lat bcc -v a0 5.28 -v mass 39.0983 -v tinit 200.0 -v n 40 -v pair pair_gpu_k.in"
  [al16]="$W/run|-in in.bench -v lat fcc -v a0 4.05 -v mass 26.9815 -v n 32 -v pair pair_gpu_al.in"
  [sio22]="$W/run|-in in.bench_data -v data si_relaxed_2x.data -v n 6 -v pot sio22.mtp -v pair pair_gpu_siol.in"
  [sio24]="$W/run|-in in.bench_data -v data si_relaxed_2x.data -v n 6 -v pot sio24.mtp -v pair pair_gpu_siol.in"
  [sio26]="$W/run|-in in.bench_data -v data si_relaxed_2x.data -v n 6 -v pot sio26.mtp -v pair pair_gpu_siol.in"
  [tav08]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 10 -v pot tav08.mtp -v pair pair_gpu_tav.in"
  [tav16]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 10 -v pot tav16.mtp -v pair pair_gpu_tav.in"
  [tav24]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 6 -v pot tav24.mtp -v pair pair_gpu_tav.in"
  [tav28]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 5 -v pot tav28.mtp -v pair pair_gpu_tav.in" )
run() { # case label env [binary]
  local c=$1 l=$2 dir=${CASE[$1]%%|*} args=${CASE[$1]#*|} log=$D/${1}_$2
  ( cd $dir; for e in $(echo "$3" | tr "," " "); do export $e; done; timeout -s KILL 400 ${4:-$EXE} $args -v nsfile $log.ns -log $log -v warm 5 -v cal 5 -v target ${TARGET:-6} -v minsteps 10 > $log.screen 2>&1 )
  local r=$(grep "^Loop time" $log 2>/dev/null | tail -1)
  [ $(grep -c "^Loop time" $log 2>/dev/null) -lt 3 ] && { echo "RESULT gpu=$tag case=$c bin=$l FAILED $(grep -m1 -i -E 'error|cuda' $log.screen | cut -c1-120)"; return; }
  local v=$(grep -h -o "block kernel [a-z0-9]* chosen\|block kernel [a-z0-9]* for calls too small" $log.screen | head -1 | awk '{print $3}')
  echo "RESULT gpu=$tag case=$c bin=$l $(echo $r | awk '{printf "atoms=%s steps=%s us_atom_step=%.4f", $12, $9, $4/$9/$12*1e6}') variant=${v:-?}"
}
if [ -n "$BASEONLY" ]; then   # only another base binary, two runs per case, into the same log directory
  for c in $CASES; do run $c ${BASEONLY}_r1 "" $BASE; run $c ${BASEONLY}_r2 "" $BASE; done
  echo "##### done $(date)"; exit 0
fi
for c in $CASES; do
  run $c base_r1 "" $BASE; run $c fp64_r1 ""; run $c fp32_r1 MLIP_GPU_VARIANT=autof
  run $c fp32_r2 MLIP_GPU_VARIANT=autof; run $c fp64_r2 ""
  grep -h -m1 "mtpr_cuda: block kernel auto" $D/${c}_fp32_r1.screen | cut -c1-700
  grep -h -m1 "chosen; us/site" $D/${c}_fp64_r1.screen $D/${c}_fp32_r1.screen | cut -c1-400
done
echo "##### done $(date)"
