# MD with an extrapolation grade on every evaluation

For newer CPU results on AMD and Intel systems, see
[CPU optimization and strong scaling](CPU_OPTIMIZATION.md).
The CPU and CUDA comparison below covers the original combined evaluator.

The [complete table](RESULTS.csv) compares the original branch
`perf/mps-chain-layout` at `bb426a8` with `perf/active-grade` at `f533b91`.
The unit of work is a complete LAMMPS NVE timestep, including force evaluation,
grading, MPI communication, integration and neighbor-list maintenance.
All 84 comparisons ran faster with the combined calculation. The subsequent
ghost-atom and reference-geometry fixes at `5676adf` preserved the timed
graded MD and CUDA objects. A later change split the projection of global
rows across MPI ranks. See [CPU scaling](CPU_SCALING.md) for the updated
implementation, including standalone grade calls and 24-rank MD.

## Performance

| Hardware | MPI ranks | Cases | Geometric mean speedup | Range | Median grading overhead |
|---|---:|---:|---:|---:|---:|
| Xeon E5-2695 v2 | 1 | 21 | 2.32× | 2.09–2.48× | 21.2% |
| Xeon E5-2695 v2 | 2 | 21 | 2.32× | 2.10–2.48× | 21.5% |
| Tesla K40s | 1 | 21 | 8.56× | 4.61–11.99× | 25.2% |
| Tesla K40s | 2 | 21 | 8.12× | 3.44–11.59× | 25.3% |

Speedup is old graded time divided by new graded time on the same hardware
and rank count. Overhead compares the new graded time with the new time for
plain MD. Each case contributes equally to the geometric mean.
For energy-only states, the speedups across both rank counts averaged
2.37× on CPU and 7.61× on CUDA. For neighborhood states they averaged
2.25× and 9.41×, respectively. The older CUDA path calculated grades on
the CPU and evaluated forces separately.

### Examples on one rank

All times are milliseconds per step. The plain columns show the cost of
running without extrapolation control.

| System | Grade | Atoms | CPU old | CPU graded | CPU plain | GPU old | GPU graded | GPU plain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Potassium L16 | cfg | 3,456 | 133.42 | 53.92 | 45.72 | 108.69 | 17.17 | 11.86 |
| Copper | nbh | 13,500 | 330.59 | 143.89 | 118.76 | 290.32 | 40.82 | 32.83 |
| TaVCrW L16 | nbh | 1,024 | 120.61 | 51.70 | 29.39 | 106.10 | 9.41 | 5.20 |
| Quartz L24 | nbh | 576 | 554.43 | 265.83 | 179.43 | 453.73 | 48.85 | 44.23 |
| TaVCrW L24 | cfg | 128 | 79.16 | 34.98 | 30.99 | 67.15 | 14.58 | 11.79 |

Grading can still be expensive. TaVCrW L16 neighborhood grading added
94% to plain MD on two GPUs. Projecting one row per site against a dense
inverse costs more as the number of parameters grows. Small systems also
leave less work per GPU and expose communication costs. The two-GPU
128-atom alloy took 11.24 ms per graded step compared with 14.58 ms on
one GPU. Measure the actual model and system before deciding on a rank count.

## Numerical checks

For each case and rank count we also ran the general CPU evaluator
(`gpu=false`, `MLIP_ACTIVE_DIRECT=0`) and compared the first three frames with
the optimized calculation. The CSV error columns give the maximum of
`abs(a-b) / max(1, abs(a), abs(b))` across frames and components.

| Quantity | CPU maximum | CUDA maximum |
|---|---:|---:|
| Global grade | 1.19e-10 | 1.29e-10 |
| Potential energy and six pressure components | 0 at printed precision | 4.02e-12 |
| Positions, forces and per-atom energies | 0 at printed precision | 9.95e-14 |

* The largest one-rank versus two-rank grade difference on the initial
  frame was 1.10e-12 for the combined CPU calculation and 7.31e-12 for
  CUDA. The general CPU evaluator reached 1.08e-10 on C:N.
* Against the unmodified `bb426a8` executable, the one-rank CPU results
  agreed for all 63 graded frames at the old log's six significant digits.
  Thermodynamic and per-atom values matched at printed precision.
* In the 128-atom regression case the previous neighborhood log on rank
  zero gave 2.923249 and the largest grade was 3.010175 on another rank.
  All ranks now report the latter. With mixed rows, the old code assigned
  grades to the wrong sites and missed the maximum on the split frame.
  At a diagnostic threshold of 0.97 the corrected code saves the same
  frames with one and multiple ranks.
* The bundled Cu deposition example stopped on evaluation 10 at the
  configured threshold of 10. One and three ranks gave 12.18885978727093
  on CPU and 12.18885978727169 on GPU. At that step the CPU fragment
  grades were 10.316630, 12.188860 and 7.609332.
* Two 10,000-step GPU runs produced identical global grade logs on both
  ranks for all 10,001 evaluations per run. Replaying 51 frames spaced
  200 steps apart against a one-rank general CPU reference gave maximum
  scaled differences of 8.25e-13 for 432 K atoms and 1.44e-13 for 500 Cu
  atoms. These were numerical stress tests with stopping disabled.
  The Cu trajectory reached a grade above 145. This exercise provides
  no evidence of potential accuracy in those extrapolative environments.
* One CUDA rank and one CPU fallback rank agreed with the two-rank CPU
  control within 1.5e-14 on short K and Cu runs. A 16,000-atom alloy
  checked both modes with a single submission split across multiple
  derivative tiles, a tiled chain and the device-built list. The largest
  scaled grade difference was 2.21e-14.
* The MPI regression passed with four CPU ranks and with four GPUs across
  two nodes, including combined energy, force, stress and site equations,
  a triclinic three-species repulsive model, and a completely empty root.
  It also passed the two-rank CUDA device-list check.
* Serial with embedded BLAS, MPI CPU and MPI CUDA builds passed the
  79 self-tests and nine example tests. With the MLIP code and pair style
  instrumented, the MPI regression passed AddressSanitizer and UBSan
  with leak and vptr checks disabled. CUDA memcheck, initcheck, synccheck
  and racecheck reported zero errors or hazards on a short mixed-state
  run. A two-rank mock reference program and a stand-in trainer confirmed
  that both atoms in a two-atom fragment survived the external file exchange
  and training-set redistribution. No electronic structure solver was run.

## Timing protocol and inputs

* GNU 9 with AVX for MLIP, GNU 11 for the LAMMPS pair, Intel MPI 5.0.3,
  MKL 11.2.3 sequential, LAMMPS 29 Aug 2024 Update 2 and CUDA 11.8.
  CPU timings used one core per rank on an E5-2695 v2 node. GPU timings
  used one K40s per rank with E5-2630L v2 hosts and driver 470.256.02.
  Both ranks in a timing run were on the same node. The same LAMMPS
  build and settings were used for each pair of measurements.
  The archive also targets SM80 and includes compute_80 PTX. The reported
  GPU timings are specific to Kepler.
* FP64, periodic cells, 0.25 fs NVE, 1 Å neighbor skin with displacement
  checks every step, a random displacement up to 0.005 Å per component
  and initial velocities at 500 K (200 K for K). After 14 warmup steps
  each run used three consecutive `run N pre no post no` windows.
  The table reports the median loop time per step. Windows were 5–60
  steps according to model and size. Setup, sample-file I/O and logging
  are excluded. The baseline and plain-control order alternated.
  These short windows measure throughput and can be affected by load.
* `k16`, `cu` and `cn` used existing active states for bcc potassium,
  fcc copper and diamond carbon with 2% nitrogen. For the other benchmark
  potentials we built temporary states with `mlp select` using 16 perturbed
  structures for configuration grading or two for neighborhood grading.
  The models cover fcc Al, bcc Mo, quartz (`sio` levels 18, 22, 24 and 26)
  and TaVCrW (`tav` levels 16, 20 and 24). The temporary states exercise
  the actual model dimensions but may be underdetermined. Their absolute
  grades must not be used to set production thresholds.
* The CSV records each system, mode, replication factor, size, rank count,
  steps per window and the three median times. The Cu case is bundled.
  The other models and cells came from earlier local MD benchmarks.
  [The benchmark and replay scripts](README.md) accept user-supplied systems.
