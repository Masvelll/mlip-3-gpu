#!/bin/bash
#SBATCH -J fp32-stage2-smoothness
#SBATCH -p new
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -t 04:00:00
#SBATCH -o /beegfs/home/pmaslov/mlip-3_fp32/bench/precision/results2/stage2_%j.log
# Stage 2 of fp32_inference_plan.md: energy scans and finite differences (smoothness_test), one atom and
# all atoms along the forces; plus stage 1 again (precision_test) on the worst sets, for the P32e variant.
# One line per case: <tag> <binary> <args...>; the cases run 16 at a time.
BIN=/beegfs/home/pmaslov/mlip-3_fp32/bin
OUT=/beegfs/home/pmaslov/mlip-3_fp32/bench/precision/results2
T=/beegfs/home/pmaslov/mlip2paper_bench/tavcrw
G=/beegfs/home/pmaslov/mlip-3_gpu/bench
S=/beegfs/home/pmaslov/mlip2paper_bench/run
SIO=/beegfs/home/pmaslov/mlip-3_fp32/bench/precision/sio_parity.cfg
V=P64,P32,P32e,M1,M2
{
for m in atom all; do
  echo "cn24_c405_$m $BIN/smoothness_test $G/slae/out_cn24_REF.mtp $G/train_c24/train_short.cfg 405 $m $V"
  echo "cn24_c120_$m $BIN/smoothness_test $G/slae/out_cn24_REF.mtp $G/train_c24/train_short.cfg 120 $m $V"
  echo "cn16_c405_$m $BIN/smoothness_test $G/fitted16.mtp $G/train_c24/train_short.cfg 405 $m $V"
  for L in 16 24 28; do
    echo "tav${L}_ood2000K0_$m $BIN/smoothness_test $T/run/tav$L.mtp $T/data/test_ood_2000K.cfg 0 $m $V"
    echo "tav${L}_in807_$m $BIN/smoothness_test $T/run/tav$L.mtp $T/data/test_in.cfg 807 $m $V"
    echo "tav${L}_ood0K0_$m $BIN/smoothness_test $T/run/tav$L.mtp $T/data/test_ood_0K.cfg 0 $m $V"
  done
  for L in 24 26; do echo "sio${L}_c0_$m $BIN/smoothness_test $S/sio$L.mtp $SIO 0 $m $V"; done
done
for L in 18 20 22 24 26; do echo "s1_sio$L $BIN/precision_test $S/sio$L.mtp $SIO"; done
echo "s1_cn24 $BIN/precision_test $G/slae/out_cn24_REF.mtp $G/train_c24/train_short.cfg"
echo "s1_tav28_test_in $BIN/precision_test $T/run/tav28.mtp $T/data/test_in.cfg"
} | xargs -P 16 -L 1 bash -c 'tag=$0; /usr/bin/time -f "%e s" "$@" > '$OUT'/$tag.txt 2>&1; echo "done $tag"'
