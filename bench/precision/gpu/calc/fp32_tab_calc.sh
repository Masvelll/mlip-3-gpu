#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs_fp32/%x-%j.out
# Stage-1 power tables of the FP32 block kernel (variants shared{,8,12,16}tf): parity, the carbon L12
# small-cell case (static check, stage profile, MD timing against the previous binary), and the LAMMPS
# cases of the FP32 study with precision fp32 in auto mode, new binary against the previous one.
# Usage: sbatch -p <partition> -J mtpion-fp32-tab-<gpu> --export=ALL,GPU=<tag>,REV=<new>,OLD=<previous>[,PARTS="1 2 3"][,L12PARTS=check,tab][,CASES="..."] fp32_tab_calc.sh
#        (the L12 profile needs bin/lmp_serial_gpu_<REV>stop, a build with prof/make_stop_cu.py)
W=~/_Maslov/mlip2paper_bench; source ~/_Maslov/mlip3_gpu/env.sh; T=$W/tavcrw
tag=${GPU:?}; REV=${REV:?}; OLD=${OLD:?}; D=$W/logs_fp32/tab_${tag}_$REV; mkdir -p $D
EXE=$W/bin/lmp_serial_gpu_$REV; PAR=$W/bin/parity_$REV; OLDEXE=$W/bin/lmp_serial_gpu_$OLD; K="timeout -s KILL"
PARTS=${PARTS:-"1 2 3"}; has() { [[ " $PARTS " == *" $1 "* ]]; }
echo "##### $(hostname) $(nvidia-smi --query-gpu=name,uuid,utilization.gpu --format=csv,noheader)"; sha256sum $EXE $OLDEXE
squeue -h -w $(hostname -s) -o "%i %u %b %C"
pre=$($K 180 $PAR $T/run/tav08.mtp $T/data/test_ood_0K.cfg 2>&1 | tail -3)
case "$pre" in *"GPU PARITY PASS"*) echo "preflight: GPU ok";; *) echo "PREFLIGHT FAILED, not running: $pre"; nvidia-smi | head -20; exit 1;; esac

if has 1; then echo "##### 1. parity_test_gpu: FP64 default; FP32 without tables, with tables, with tables too small, auto"
pp() { local l=$1; shift; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  env "${e[@]}" $K 600 $PAR "$@" > $D/$l.log 2>&1
  echo "$l: $(grep -E 'max \|dE\||max \|dF|LAMMPS path|GPU PARITY' $D/$l.log | tr -s ' ' | tr '\n' ';' | cut -c1-300)"; }
for l in 08 16 24; do
  pp f64_tav$l X=0 -- $T/run/tav$l.mtp $T/data/test_ood_0K.cfg
  pp f32_tav${l}_shared8f MLIP_GPU_VARIANT=shared8f -- $T/run/tav$l.mtp $T/data/test_ood_0K.cfg 1 fp32
  pp f32_tav${l}_shared8tf MLIP_GPU_VARIANT=shared8tf -- $T/run/tav$l.mtp $T/data/test_ood_0K.cfg 1 fp32
  pp f32_tav${l}_shared12tf_cap20 MLIP_GPU_VARIANT=shared12tf MLIP_GPU_TAB_CAP=20 -- $T/run/tav$l.mtp $T/data/test_ood_0K.cfg 1 fp32
  pp f32_tav${l}_auto X=0 -- $T/run/tav$l.mtp $T/data/test_ood_0K.cfg 1 fp32
done; fi

if has 2; then echo "##### 2. carbon L12, 999 / 990 atoms"
python3 $W/fp32_l12/l12_latency.py --base $W/diamond_l12_rtx_20261113 --snap $W/fp32_l12 --stopexe $W/bin/lmp_serial_gpu_${REV}stop \
    --exe $EXE --oldexe $OLDEXE --out $W/fp32_l12/tab-$tag-$SLURM_JOB_ID --part ${L12PARTS:-check,profile,tab} --variants shared8f,shared8tf,sharedtf
fi

if has 3; then echo "##### 3. LAMMPS cases, precision fp32 in auto mode: previous binary (old) against the new one"
declare -A CASE=(
  [k16]="$W/run|-in in.bench -v lat bcc -v a0 5.28 -v mass 39.0983 -v tinit 200.0 -v n 40 -v pair pair_gpu_k.in"
  [al16]="$W/run|-in in.bench -v lat fcc -v a0 4.05 -v mass 26.9815 -v n 32 -v pair pair_gpu_al.in"
  [s_al16]="$W/run|-in in.bench -v lat fcc -v a0 4.05 -v mass 26.9815 -v n 5 -v pair pair_gpu_al.in"
  [sio22]="$W/run|-in in.bench_data -v data si_relaxed_2x.data -v n 6 -v pot sio22.mtp -v pair pair_gpu_siol.in"
  [sio24]="$W/run|-in in.bench_data -v data si_relaxed_2x.data -v n 6 -v pot sio24.mtp -v pair pair_gpu_siol.in"
  [sio26]="$W/run|-in in.bench_data -v data si_relaxed_2x.data -v n 6 -v pot sio26.mtp -v pair pair_gpu_siol.in"
  [s_si26]="$W/run|-in in.bench_data -v data si_relaxed_2x.data -v n 2 -v pot sio26.mtp -v pair pair_gpu_siol.in"
  [tav08]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 10 -v pot tav08.mtp -v pair pair_gpu_tav.in"
  [tav16]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 10 -v pot tav16.mtp -v pair pair_gpu_tav.in"
  [tav24]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 6 -v pot tav24.mtp -v pair pair_gpu_tav.in"
  [tav28]="$T/run|-in in.bench_data -v data tavcrw_a3097.data -v n 5 -v pot tav28.mtp -v pair pair_gpu_tav.in" )
run() { # case label binary
  local c=$1 l=$2 dir=${CASE[$1]%%|*} args=${CASE[$1]#*|} log=$D/${1}_$2
  ( cd $dir; export MLIP_GPU_VARIANT=autof; $K 400 $3 $args -v nsfile $log.ns -log $log -v warm 5 -v cal 5 -v target 6 -v minsteps 10 > $log.screen 2>&1 )
  local r=$(grep "^Loop time" $log 2>/dev/null | tail -1)
  [ $(grep -c "^Loop time" $log 2>/dev/null) -lt 3 ] && { echo "RESULT gpu=$tag case=$c bin=$l FAILED $(grep -m1 -i -E 'error|cuda' $log.screen | cut -c1-120)"; return; }
  local v=$(grep -h -o "block kernel [a-z0-9]* chosen\|block kernel [a-z0-9]* for calls too small" $log.screen | head -1 | awk '{print $3}')
  echo "RESULT gpu=$tag case=$c bin=$l $(echo $r | awk '{printf "atoms=%s steps=%s us_atom_step=%.4f", $12, $9, $4/$9/$12*1e6}') variant=${v:-?}"
}
for c in ${CASES:-k16 al16 s_al16 tav08 tav16 sio22 sio24 tav24 sio26 s_si26 tav28}; do
  run $c old_r1 $OLDEXE; run $c new_r1 $EXE; run $c new_r2 $EXE; run $c old_r2 $OLDEXE
  grep -h -m1 "chosen; us/site" $D/${c}_new_r1.screen | cut -c1-420
done; fi
echo "##### done $(date)"
