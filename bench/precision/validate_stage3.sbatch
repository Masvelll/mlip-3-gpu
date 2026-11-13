#!/bin/bash
#SBATCH -p new
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -J fp32-stage3-checks
set -eo pipefail
source /etc/profile.d/modules.sh
module load devtoolset/11 mpi/impi-5.0.3
export I_MPI_FABRICS=shm
P=/beegfs/home/pmaslov/mlip-3_fp32/bench/precision
D=$P/stage3/validation
mkdir -p "$D"
cp -r /beegfs/home/pmaslov/mlip-3_fp32/test/self-test "$D/selftest"
mkdir -p "$D/selftest/temp"
cd "$D/selftest"
"$P/stage3/build/bin/mlp" test > ../mlptest.log 2>&1
cd "$D"
cp "$P/stage3/pilot2/al-nve/initial.data" .
cp "$P/stage3/pilot2/al-nve/model.mtp" .
PY=/beegfs/home/pmaslov/miniconda3/bin/python
"$PY" - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,'/beegfs/home/pmaslov/mlip-3_fp32/bench/precision')
import stage3
text=stage3.common('read_data initial.data')+'run 0\n'
Path('default.in').write_text(text)
Path('gpu.in').write_text(text.replace('load_from=model.mtp','load_from=model.mtp gpu=true'))
Path('fit.in').write_text(text.replace('load_from=model.mtp','load_from=model.mtp fit=true calculate_efs=false'))
PY
L=$P/stage3/build/bin/lmp_stage3
for spec in 'typo default' 'p32e gpu' 'm2 fit'; do
 read mode name <<< "$spec"
 if env MLIP_FLAT_PREC="$mode" "$L" -in "$name.in" -log "$name.log" > "$name.out" 2>&1; then
  echo "ERROR: unexpectedly accepted $spec"; exit 1
 fi
 grep -q 'MLIP_FLAT_PREC' "$name.out"
 echo "PASS rejected $spec"
done
env -u MLIP_FLAT_PREC "$L" -in default.in -log unset.log > unset.out 2>&1
env MLIP_FLAT_PREC=64 "$L" -in default.in -log explicit64.log > explicit64.out 2>&1
"$PY" - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,'/beegfs/home/pmaslov/mlip-3_fp32/bench/precision')
from analyze_stage3 import thermo
assert thermo(Path('unset.log'))==thermo(Path('explicit64.log'))
print('PASS default equals explicit FP64')
PY
echo VALIDATION_OK
