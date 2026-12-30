# Extrapolation control in LAMMPS

Use an MTP that contains a saved active set. A fit from scratch defaults to
`--al_mode=cfg`. The stored weights determine which equations are graded when
you load a state. Check the weights printed during startup, especially for
older potentials and files with a `.mtp` suffix.

[CPU benchmarks](CPU_OPTIMIZATION.md) compare plain MD, graded MD and
standalone grading on Xeon E5-2695 v2, EPYC 7713 and EPYC 9554. They
include strong scaling through 24 ranks on all three and 64 on the 7713.

## Running MD

Build both the library and the matching LAMMPS pair style as in
[the installation guide](../../INSTALL.md). Use the same MPI implementation
for both. A non-MPI MLIP library cannot grade a frame split by MPI LAMMPS.

```text
pair_style mlip load_from=pot.almtp extrapolation_control=true gpu=true log=stdout
pair_coeff * *
```

Omit `gpu=true` to run on CPU. Use FP64 for grading. Start with one rank per
GPU and one BLAS thread per rank. Check for `MLIP: fused EFS and active grade`
and, for GPU runs, a device for each rank in the `MLMTPR_cuda` line. The first
message confirms the combined calculation. A CUDA warning or a rank marked
`:CPU` indicates a CPU fallback. Omit `log=stdout` after verification to avoid
printing a line for every force evaluation.

The default save and stop thresholds are 2 and 11. A sample is written when
its grade **exceeds** `threshold_save`. All ranks stop after writing samples
when the global grade exceeds `threshold_break`, provided the latter exceeds
the save threshold. Use the thresholds appropriate for your model. LAMMPS
reports an intentional stop as a nonzero exit with `Breaking threshold exceeded`
and the global grade. Repeated `run` commands on the same pair instance keep
earlier output. A run setup can evaluate the preceding endpoint again.
Use `append=true` to continue existing files across separate invocations.

### Interpreting MPI output

* The `grade` field is the frame maximum on every rank. With `log=stdout` only
  the partition root prints the grade. With `log=grades.log` each MPI rank
  writes `grades.log.<rank>`. A separate `local_grade` is useful for diagnosing
  which ranks own extrapolative sites.
* Energy or stress equations require a whole frame. A split frame is assembled
  once in `preselected.cfg`, without duplicate ghost atoms. An MPI executable
  running on one rank writes `preselected.cfg.0`.
* With neighborhood-only or force-only grading each qualifying rank writes a
  fragment to `preselected.cfg.<rank>`. Collect the qualifying rank files.
  `MV_grade` describes that fragment and `MV_grade_global` is the frame maximum
  for a distributed step. Rank zero need not own the highest-grade site.
  Compare the global grade across decompositions. Fragment counts and
  ownership can change. Use a fresh output directory for each independent run.
* `save_whole_frame=true` makes a neighborhood-only or force-only state save
  whole frames as well. Every rank then uses the frame maximum to decide, and
  a split frame is assembled once in `preselected.cfg` with the grade of each
  atom and `MV_grade` equal to the frame maximum. No rank files are written.
  Steps that do not save cost the same as without the option. The option is
  not available with learn-on-the-fly.
* `save_extrapolative_to=path` changes the sample basename. Set it to an empty
  value to keep grading and stopping without writing sample files.
  Grading runs on every force evaluation, independently of thermo frequency.

### What changes in the calculation

For a fixed nonmagnetic FP64 MTP with `RBChebyshev` or
`RBChebyshev_repuls`, the CPU and CUDA paths share the energy, force and
virial evaluation with the derivative of each site energy with respect to the
model parameters. This covers energy-only, neighborhood-only and mixed
energy plus neighborhood states. It uses the same inverse active matrix as
selection and never updates that matrix during fixed-state MD.

* For configuration grading, sum the owned site derivatives and the owned
  atom count across ranks, then apply the saved weight and size scaling.
  The CPU uses compensated summation. CUDA reduces partial sums on the
  device and transfers the resulting coefficient vector to the host.
  The single configuration row is projected on CPU. With a split frame
  each rank computes a different block of the inverse matrix columns.
  The existing MPI maximum reduction combines these partial results and
  any local site grades. Each dot product uses every model coefficient.
* For neighborhood grading, project each site row against the inverse and
  take its maximum absolute coefficient. CPU batches rows for BLAS and skips
  known-zero radial blocks for sufficiently sparse multispecies models.
  With MPI 3 or later and an inverse of at least 1 MiB, CPU ranks on a node
  can read the same snapshot. Look for `MLIP: node-shared inverse` at startup.
  This uses one extra inverse per node. The original matrices remain private
  for updates. Ranks check for identical contents at setup. A reset, reload
  or row swap invalidates the snapshot. No shared-memory synchronization is
  needed during a timestep. Set `MLIP_SHARED_INVERSE=0` to opt out or
  `MLIP_SHARED_INVERSE=1` to try it even for a small matrix. Both paths use
  the same arithmetic. Single-rank runs and configuration-only states skip it.
  CUDA keeps the inverse resident and computes tiled row maxima on device.
  Only site maxima are returned. The derivative workspace is bounded to
  32 MiB of rows per stream for ordinary model sizes. A full MLIP
  configuration is assembled only on a save.
* Force or stress equations and unsupported models use the general
  derivative calculation. Stress-only equations use nine strain directions
  per site. When all rows are global energy or stress equations, the general
  evaluator also partitions the projection by column. Force derivatives
  include reverse communication on ranks with zero owned atoms.
  Mutable learn-on-the-fly updates use CPU to keep the
  potential and active set consistent. The timings cover fixed-state
  extrapolation control, excluding reference calculations and retraining.
  Learn-on-the-fly reference programs must return coordinates in the same
  atom order and preserve the ghost atoms of a fragment. Periodic wrapping
  of whole frames is allowed.
* `MLIP_ACTIVE_DIRECT=0` selects the general grading path for debugging.
  Combine it with `gpu=false` for the CPU reference. To exercise the
  optimized CPU grade calculation separately from the MD force evaluation,
  use `MLIP_LAMMPS_DIRECT=0 MLIP_ACTIVE_DIRECT=1`. The default GNU build
  also supports [disabling runtime AVX dispatch](../../INSTALL.md).
  Set `MLIP_GPU_DEVICE_LIST=1` to request GPU-built neighbor lists under the usual
  standalone atomic pair restrictions. The fast arithmetic of
  `MLIP_GPU_INFER_FAST` is disabled during extrapolation control.

## Verification

Run the following commands from the repository root, substituting your
MPI binaries. Multi-node runs need a shared writable `TMPDIR`. Set `MPIEXEC`
to the launcher and its options if `mpiexec -n N` is unsuitable. Use one
directory per simultaneous test.
On a single node with Intel MPI 5, use
`export MPIEXEC="mpiexec.hydra -bootstrap fork"` if `mpiexec` expects
an MPD daemon. For a multi-node Slurm allocation use the Slurm bootstrap
instead of `fork`.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 test/active_grade/check.py /path/to/mlp /path/to/lmp --ranks 4
python3 test/active_grade/check.py /path/to/mlp_gpu /path/to/lmp_gpu --ranks 2 --gpu
MLIP_GPU_DEVICE_LIST=1 python3 test/active_grade/check.py /path/to/mlp_gpu /path/to/lmp_gpu --gpu
```

The check generates active states from the bundled training data. It compares
global grades, saved site grades, sample sizes, potential energy, pressure,
positions, forces and per-atom energies. It covers scaled and mixed rows,
a three-species repulsive model in a triclinic box, an isolated atom,
vacuum slabs with empty ranks, a completely empty root, successive runs,
log files, a whole-frame stop at the default thresholds and a collective
break caused by a site on a single rank. The GPU check fails on silent
CPU fallback. The ordinary `make test` suite
also checks the full derivative vector, single-site grading, reference
geometry and two successive active-set updates with a stand-in trainer.
The stress-only test allows summation roundoff up to 1e-13 times
`1 + abs(reference)` because strain directions combine bonds in a different
order from the full force-derivative calculation.

The [shared inverse test](shared_inverse.cpp) needs an MPI-3 CPU build
and four or more ranks on a single node with shared memory available.
This example uses the bundled BLAS and a fresh scratch directory.

```bash
work=$(mktemp -d)
mpicxx -O2 -std=c++11 -DMLIP_MPI -DMLIP_EMBEDDED_BLAS -Isrc -Iblas/cblas \
    test/active_grade/shared_inverse.cpp lib/lib_mlip_interface.a \
    -lgfortran -ldl -o "$work/shared_inverse"
cp test/self-test/MTP9fitted.mtp "$work/"
read -r -a launcher <<< "${MPIEXEC:-mpiexec}"
(cd "$work" && "${launcher[@]}" -n 7 ./shared_inverse)
```

It tests differently ordered MPI subgroups, conflicting rank settings,
different active sets on the same node, matrix updates and repeated teardown.

The [CUDA derivative test](device_rows.cpp) checks every coefficient of
each site's energy derivative against the general CPU calculation. It also
checks the summed derivative, site grades, forces, energies and virial for
an uneven batch split across streams. It assigns synthetic coefficients
in memory and leaves the input templates unchanged.

This example uses one GPU and an MPI CUDA build with AVX and MKL. Use the
same compilation and link flags as your library. Set `CUDA_HOME` and
`MKLROOT` to the corresponding installations.

```bash
work=$(mktemp -d)
mpicxx -O3 -std=c++11 -mavx -DMLIP_MPI -DMLIP_CUDA -DMLIP_INTEL_MKL \
    -Isrc -I"$MKLROOT/include" -I"$CUDA_HOME/include" \
    test/active_grade/device_rows.cpp lib/lib_mlip_interface.a \
    -L"$MKLROOT/lib/intel64" -Wl,-rpath,"$MKLROOT/lib/intel64" -lmkl_rt \
    -L"$CUDA_HOME/lib64" -L"$CUDA_HOME/lib" \
    -Wl,-rpath,"$CUDA_HOME/lib64:$CUDA_HOME/lib" -lcudart -ldl -o "$work/device_rows"
read -r -a launcher <<< "${MPIEXEC:-mpiexec}"
"${launcher[@]}" -n 1 "$work/device_rows" MTP_templates/{06,10,14,18,22,26}.almtp
```

### Checking an existing trajectory

Use identical coordinates. Even a small difference in the force summation
order can separate two independently integrated trajectories. Save a text
dump with `id type x y z`, 17 significant digits and increasing timesteps.
Use a matching atomic LAMMPS data file with masses and the same atom IDs
and types. Use the original boundary conditions. The replay script defaults
to periodic boundaries in metal units.

```bash
python3 test/active_grade/replay.py /path/to/lmp_gpu model.almtp atoms.data frames.dump \
  --gpu --ranks 2 --save 2 --stop 11 --csv grades.csv
```

For a free surface along z, add `--boundary p p f`. Use `--device-list`
to also check the device neighbor builder. The script runs the general
one-rank CPU evaluator as a reference and compares one and multiple ranks.
It verifies identical global logs within a run and checks both threshold
decisions across runs. Sampling and stopping are simulated from the logs
so that every frame is evaluated. A threshold disagreement or a scaled
difference above `--tolerance` fails the check. Floating-point reductions
can change the last digits, especially for an ill-conditioned inverse.
Inspect frames close to a threshold when changing the rank count.

### Timing

```bash
python3 test/active_grade/benchmark.py /path/to/lmp --old /path/to/old_lmp --ranks 2
python3 test/active_grade/benchmark.py /path/to/lmp_gpu --old /path/to/old_lmp_gpu --gpu
```

The default is the bundled Cu state with 2,048 atoms. For another system
pass `--model state.almtp --setup box.in`. The setup file contains LAMMPS
commands to create the box, atoms and masses after `units metal` and
`atom_style atomic`. Use absolute paths for any `read_data` command.
Check that the 0.25 fs step, small random perturbation and temperature are
appropriate before using a new system. The script uses a temporary directory
and suppresses output samples and stops for timing. See [measurements and
limitations](RESULTS.md) for all tested cases.

For comparisons across machines or MPI sizes, generate the starting state
once with `write_data start.data nocoeff` after creating velocities. Use
the same file for each run. LAMMPS can generate slightly different velocities
from the same seed across systems. With `--initial-data` the driver reads
the supplied periodic atomic data, including masses and velocities, without
displacing atoms or assigning velocities again.

```bash
python3 test/active_grade/benchmark.py /path/to/lmp --model state.almtp \
    --initial-data start.data --ranks 24 --steps 40
```

For [CPU scaling](CPU_OPTIMIZATION.md), compare the same system at each
rank count. The optional [grade probe](CPU_SCALING.md#timing-a-model)
measures `CfgSampling::Grade` on a fixed frame. The added cost in MD is
the difference between graded and plain loop times. The combined MD path
shares work between grades and forces.

```bash
python3 test/active_grade/benchmark.py /path/to/lmp --old /path/to/old_lmp \
    --grade-probe /path/to/probe --old-grade-probe /path/to/old_probe \
    --ranks 24 --steps 40
```

`--old` compares both plain and graded runs. The two probes must use
matching versions of the MLIP headers and libraries for their respective
LAMMPS builds. The driver reports the difference between their initial grades.
Use the replay check above for comparing entire trajectories.
