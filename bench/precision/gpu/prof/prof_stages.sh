# Sourced by the cluster job scripts: stage times of the block kernel from MLIP_GPU_STOP runs of bench_gpu.
# Needs BENCH (bench_gpu built from mtpr_cuda_stop.cu), OUT (log directory) and CASES, lines
# "<name> <potential> <cfg> <reps> <variant> [<variant> ...]". Prints µs per atom of a CalcEFS call
# stopped at entry / after stage 0 / stage 1 / forward chain / site energy / backward chain, and complete.
prof_stages() {
  mkdir -p $OUT
  printf "%-8s %-10s %9s %9s %9s %9s %9s %9s %9s | %s\n" case variant entry stage0 stage1 chain_fw energy chain_bw full "regs, local, blocks/SM"
  echo "$CASES" | while read name pot cfg reps variants; do
    [ -z "$name" ] && continue
    for v in $variants; do
      line=$(printf "%-8s %-10s" $name $v)
      for s in 1 10 11 12 125 13 0; do
        r=$(MLIP_GPU_VARIANT=$v MLIP_GPU_STOP=$s timeout -s KILL 600 $BENCH $pot $cfg $reps 0 2>$OUT/${name}_${v}_s$s.err | grep -o '([0-9.]* us/atom)' | tr -d '()' | awk '{print $1}')
        line="$line $(printf '%9s' ${r:-FAIL})"
      done
      echo "$line | $(grep -o "block kernel forced: .*" $OUT/${name}_${v}_s0.err | sed 's/block kernel forced: [a-z0-9]* //; s/; workspace.*//')"
    done
  done
}
