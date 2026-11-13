#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs_fp32/%x-%j.out
# pair_style mlip ... precision=fp32 end to end in LAMMPS (bin/lmp_serial_gpu_$REV, bin/parity_$REV):
# messages, rejected combinations, 10 MD steps CPU/GPU x fp64/fp32, the FP32 fallback kernel, and
# timings of the option against FP64 and against the FP32 variants picked by MLIP_GPU_VARIANT=autof.
# Usage: sbatch -p <partition> -J mtpion-fp32-option-<gpu> --export=ALL,GPU=<tag>,REV=<rev> fp32_option_calc.sh
W=~/_Maslov/mlip2paper_bench; source ~/_Maslov/mlip3_gpu/env.sh
tag=${GPU:?}; REV=${REV:?}; D=$W/logs_fp32/option_${tag}_$REV; mkdir -p $D; T=$W/tavcrw
EXE=$W/bin/lmp_serial_gpu_$REV; PAR=$W/bin/parity_$REV; K="timeout -s KILL"
echo "##### $(hostname) $(nvidia-smi --query-gpu=name,uuid,utilization.gpu --format=csv,noheader)"; sha256sum $EXE $PAR
pre=$($K 180 $PAR $T/run/tav08.mtp $T/data/test_ood_0K.cfg 2>&1 | tail -3)
case "$pre" in *"GPU PARITY PASS"*) echo "preflight: GPU ok";; *) echo "PREFLIGHT FAILED, not running: $pre"; nvidia-smi | head -20; exit 1;; esac

echo "##### 1. parity_test_gpu: FP64 default; fp32 against the FP64 CPU loop and against the CPU in FP32; FP32 thread-per-site kernel"
pp() { local l=$1; shift; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  env "${e[@]}" $K 600 $PAR "$@" > $D/$l.log 2>&1
  echo "$l: $(grep -E 'max \|dE\||max \|dF|GPU PARITY' $D/$l.log | tr -s ' ' | tr '\n' ';' | cut -c1-260)"; }
for l in 08 24 28; do
  pp f64_tav$l X=0 -- $T/run/tav$l.mtp $T/data/test_ood_0K.cfg
  pp f32_tav$l X=0 -- $T/run/tav$l.mtp $T/data/test_ood_0K.cfg 1 fp32
  pp f32cpu_tav$l X=0 -- $T/run/tav$l.mtp $T/data/test_ood_0K.cfg 1 fp32cpu
  pp f32_site_tav$l MLIP_GPU_KERNEL=site -- $T/run/tav$l.mtp $T/data/test_ood_0K.cfg 1 fp32
  pp f32cpu_site_tav$l MLIP_GPU_KERNEL=site -- $T/run/tav$l.mtp $T/data/test_ood_0K.cfg 1 fp32cpu
done

echo "##### 2. LAMMPS, 10 MD steps: CPU and GPU, fp64 and precision=fp32 (max relative thermo differences)"
mk() { sed "s/load_from=\([^ ]*\)/load_from=\1 $2/" $1 > $D/$3; }   # pair file with extra settings
mk $W/run/pair_gpu_al.in "precision=fp32" pair_gpu_al_fp32.in;     mk $W/run/pair_mlip3_al.in "precision=fp32" pair_cpu_al_fp32.in
mk $W/run/pair_gpu_siol.in "precision=fp32" pair_gpu_siol_fp32.in; mk $W/run/pair_mlip3_siol.in "precision=fp32" pair_cpu_siol_fp32.in
mk $W/run/pair_gpu_al.in "precision=fp64" pair_gpu_al_fp64.in
mk $W/run/pair_gpu_al.in "precision=fp32 fit=true" pair_bad_fit.in; mk $W/run/pair_gpu_al.in "precision=fp16" pair_bad_name.in
mk $W/run/pair_gpu_al.in "precision=fp32 select=true" pair_bad_select.in
AL="-in in.bench -v lat fcc -v a0 4.05 -v mass 26.9815 -v n 5 -v tinit 600 -v warm 10 -v thermo 1 -v check 1"
SI="-in in.bench_data -v data si_relaxed_2x.data -v n 2 -v pot sio26.mtp -v warm 10 -v thermo 1 -v check 1"
cd $W/run
r() { local l=$1; shift; local e=$1; shift; env $e $K 600 $EXE "$@" -log $D/$l > $D/$l.screen 2>&1; echo "  $l: exit $?  $(grep -h -m1 'MLIP inference precision\|ERROR\|precision' $D/$l.screen | cut -c1-110)"; }
r al_cpu64 X=0 $AL -v pair pair_mlip3_al.in;      r al_gpu64 X=0 $AL -v pair pair_gpu_al.in
r al_gpu64x X=0 $AL -v pair $D/pair_gpu_al_fp64.in
r al_cpu32 X=0 $AL -v pair $D/pair_cpu_al_fp32.in; r al_gpu32 X=0 $AL -v pair $D/pair_gpu_al_fp32.in
r al_gpu32site MLIP_GPU_KERNEL=site $AL -v pair $D/pair_gpu_al_fp32.in
r al_gpu32env MLIP_GPU_VARIANT=shared $AL -v pair $D/pair_gpu_al_fp32.in
r si_cpu64 X=0 $SI -v pair pair_mlip3_siol.in;    r si_gpu64 X=0 $SI -v pair pair_gpu_siol.in
r si_cpu32 X=0 $SI -v pair $D/pair_cpu_siol_fp32.in; r si_gpu32 X=0 $SI -v pair $D/pair_gpu_siol_fp32.in
c() { echo "  $1 vs $2: $(python3 -I $W/thermo_cmp.py $D/$1 $D/$2 2>&1)"; }
c al_cpu64 al_gpu64; c al_gpu64 al_gpu64x; c al_gpu64 al_gpu32; c al_cpu32 al_gpu32; c al_cpu32 al_gpu32site; c al_gpu32 al_gpu32env
c si_cpu64 si_gpu64; c si_gpu64 si_gpu32; c si_cpu32 si_gpu32
grep -h "mtpr_cuda: block kernel\|MLIP_GPU_VARIANT" $D/al_gpu32.screen $D/al_gpu32env.screen $D/si_gpu32.screen | cut -c1-200 | sort -u

echo "##### 3. rejected settings (LAMMPS must stop with the message)"
for b in bad_fit bad_name bad_select; do
  $K 120 $EXE $AL -v pair $D/pair_$b.in -log $D/$b > $D/$b.screen 2>&1; rc=$?
  echo "  $b: exit $rc  $(grep -h -m1 -i 'precision' $D/$b.screen | cut -c1-140)"
done

echo "##### 4. timing: fp64, precision=fp32 (twice), MLIP_GPU_VARIANT=autof"
mk $T/run/pair_gpu_tav.in "precision=fp32" pair_gpu_tav_fp32.in
declare -A CASE=(
  [al16]="$W/run|-in in.bench -v lat fcc -v a0 4.05 -v mass 26.9815 -v n 32|pair_gpu_al.in|pair_gpu_al_fp32.in"
  [sio24]="$W/run|-in in.bench_data -v data si_relaxed_2x.data -v n 6 -v pot sio24.mtp|pair_gpu_siol.in|pair_gpu_siol_fp32.in"
  [tav24]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 6 -v pot tav24.mtp|pair_gpu_tav.in|pair_gpu_tav_fp32.in"
  [tav28]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 5 -v pot tav28.mtp|pair_gpu_tav.in|pair_gpu_tav_fp32.in" )
run() { # case label env pairfile
  local c=$1 l=$2 log=$D/${1}_$2; IFS='|' read dir args p64 p32 <<< "${CASE[$1]}"
  ( cd $dir; env $3 $K 400 $EXE $args -v pair $4 -v nsfile $log.ns -log $log -v warm 5 -v cal 5 -v target 6 -v minsteps 10 > $log.screen 2>&1 )
  local rr=$(grep "^Loop time" $log 2>/dev/null | tail -1)
  [ $(grep -c "^Loop time" $log 2>/dev/null) -lt 3 ] && { echo "RESULT gpu=$tag case=$c bin=$l FAILED $(grep -m1 -i -E 'error|cuda' $log.screen | cut -c1-120)"; return; }
  local v=$(grep -h -o "block kernel [a-z0-9]* chosen\|block kernel [a-z0-9]* for calls too small" $log.screen | head -1 | awk '{print $3}')
  echo "RESULT gpu=$tag case=$c bin=$l $(echo $rr | awk '{printf "atoms=%s steps=%s us_atom_step=%.4f", $12, $9, $4/$9/$12*1e6}') variant=${v:-?}"
}
for c in al16 sio24 tav24 tav28; do
  IFS='|' read dir args p64 p32 <<< "${CASE[$c]}"
  run $c fp64 X=0 $p64; run $c opt32_r1 X=0 $D/$p32; run $c env32 MLIP_GPU_VARIANT=autof $p64; run $c opt32_r2 X=0 $D/$p32
done
echo "##### done $(date)"
