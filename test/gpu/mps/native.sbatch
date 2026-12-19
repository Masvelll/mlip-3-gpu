#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --output=%x-%j.out
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
S=$PWD/${1:?candidate build}
if [[ -n ${MLIP_ENV_SCRIPT:-} ]]; then source "$MLIP_ENV_SCRIPT"; fi
export I_MPI_FABRICS=shm I_MPI_PIN=0 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$PWD/test/gpu/mps
export MLIP_GPU_LIST_REUSE=1
D=$PWD/diag/$SLURM_JOB_ID
mkdir -p "$D"
cd "$D"
nvidia-smi --query-gpu=name,driver_version --format=csv
sha256sum "$S"/lib/lib_mlip_interface.a "$S"/src/gpu/mtpr_{chain.h,cuda.cu}
cat >driver.cpp <<'EOF'
#include "src/common/comm.h"
#include <iostream>
#define main run_parity
#include "src/gpu/parity_test_gpu.cpp"
#undef main
int main(int argc, char **argv) {
  MPI_Init(&argc,&argv);
  mpi.InitComm(MPI_COMM_WORLD);
  int result=1;
  try { result=run_parity(argc,argv); }
  catch (MlipException& e) { std::cerr << e.What() << std::endl; }
  MPI_Finalize();
  return result;
}
EOF
read -ra extra_cpp <<<"$(sed -n 's/^CPPFLAGS *+= *//p' "$S/make/config.mk" | sed "s|-Iblas/cblas|-I$S/blas/cblas|g" | tr '\n' ' ')"
read -ra extra_cxx <<<"$(sed -n 's/^CXXFLAGS *+= *//p' "$S/make/config.mk" | tr '\n' ' ')"
read -ra syslibs <<<"$(sed -n 's/^INTERFACE_SYSLIB *= *//p' "$S/make/config.mk" | tail -1)"
cuda_lib=$(sed -n 's/^CUDA_LIBDIR *= *//p' "$S/make/config.mk" | tail -1)
compile_native_check() {
  mpicxx -O3 -std=c++11 -DMLIP_MPI "${extra_cpp[@]}" "${extra_cxx[@]}" -I"$S" \
      "$1" "$S/lib/lib_mlip_interface.a" "${syslibs[@]}" \
      -L"$cuda_lib" -lcudart -Wl,-rpath,"$cuda_lib" -ldl -o "$2"
}
compile_native_check driver.cpp parity
compile_native_check "$S/src/gpu/fallback_test_gpu.cpp" fallback
python3 - <<'PY'
from campaign import inputs
from pathlib import Path
import math
for c in ("si20","si22","si24","si26","quartz20","quartz22","quartz24","quartz26","tav28"):
    pot, data, _, _=inputs(c,True)
    Path(c+".mtp").symlink_to(pot)
    lines = data.read_text().splitlines()
    n=int(next(l.split()[0] for l in lines if l.endswith(' atoms')))
    box=[list(map(float,l.split()[:2])) for l in lines if l.endswith(("xhi","yhi","zhi"))]
    assert len(box)==3
    atoms=[l.split() for l in lines[lines.index('Atoms # atomic')+1:] if l.strip()][:n]
    assert len(atoms)==n
    atoms.sort(key=lambda row: int(row[0]))
    assert [int(row[0]) for row in atoms] == list(range(1,n+1))
    with open(c+".cfg","w") as out:
        for amp in (0.,.025):
            print("BEGIN_CFG\n Size\n", n, "\n Supercell", file=out)
            for i,(lo,hi) in enumerate(box):
                print(*[(hi-lo) if i==k else 0 for k in range(3)],file=out)
            print(" AtomData: id type cartes_x cartes_y cartes_z",file=out)
            for l in atoms:
                idx,kind=map(int,l[:2])
                v=[float(l[2+k])-box[k][0]+amp*math.sin(3*idx+k) for k in range(3)]
                print(idx, kind-1, *v, file=out)
            print("END_CFG\n",file=out)
PY
fails=0
for c in si20 si22 si24 si26 quartz20 quartz22 quartz24 quartz26 tav28; do
    for p in fp64 fp32; do
        params=(1e-8)
        if [[ $p == fp32 ]]; then params=(0.01 fp32); fi
        echo "Check $c $p"
        if ! ./parity "$c.mtp" "$c.cfg" "${params[@]}" > "$c-$p.log" 2>&1 || grep -qE 'using the CPU|ERROR|fallback' "$c-$p.log"; then
            echo "FAILED $c $p"
            fails=$((fails+1))
        fi
        tail -6 "$c-$p.log"
    done
done
./fallback si26.mtp >fallback.log 2>&1 || { tail -10 fallback.log; exit 1; }
tail -1 fallback.log
test $fails = 0
echo NATIVE_COMPLETE
