# Faster CPU MD and active grading

On 24 MPI ranks the default CPU build sped up **configuration-graded MD**
by 1.77× on Xeon, 2.05× on EPYC 7713 and 2.07× on EPYC 9554.
Grading every step added a median 16.1%, 20.2% and 22.5%, respectively,
to the new plain MD time. These are measurements of fixed-state
extrapolation control on `perf/active-grade` at `55704df`.

The [version comparisons](CPU_OPTIMIZATION.csv) measure the improvement
over `f4352fe`, which already combined force and grade calculations and
distributed the projection of global rows. The [strong scaling
measurements](CPU_OPTIMIZATION_SCALING.csv) compare rank counts with
the same optimized version. All speedups are geometric means of
per-case ratios. A value of 2× means the operation takes half the time.

## At fixed rank count

| Processor and build | Ranks | Plain | MD cfg | Grade cfg | Cost cfg | MD nbh | Grade nbh | Cost nbh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Xeon E5-2695 v2 | 24 | 1.73× | 1.77× | 3.91× | 16.1% | 3.13× | 5.55× | 43.4% |
| EPYC 7713 | 24 | 2.03× | 2.05× | 4.60× | 20.2% | 4.50× | 7.29× | 45.6% |
| EPYC 9554 | 24 | 2.07× | 2.07× | 4.94× | 22.5% | 4.31× | 7.55× | 48.1% |
| Xeon E5-2695 v2 | 1 | 1.80× | 1.90× | 4.32× | 15.0% | 2.95× | 5.31× | 41.4% |
| EPYC 7713 | 1 | 2.18× | 2.26× | 5.14× | 19.1% | 4.54× | 7.48× | 42.7% |
| EPYC 9554 | 1 | 2.23× | 2.27× | 5.45× | 20.8% | 4.60× | 7.61× | 47.4% |
| Xeon, AVX dispatch off | 24 | 1.39× | 1.43× | 3.42× | 14.2% | 2.53× | 4.57× | 44.2% |
| Xeon, AVX + MKL | 24 | 1.63× | 1.65× | 3.82× | 17.1% | 1.51× | 2.75× | 43.6% |
| Xeon, AVX dispatch off | 1 | 1.44× | 1.52× | 3.71× | 13.1% | 2.33× | 4.19× | 44.5% |
| Xeon, AVX + MKL | 1 | 1.69× | 1.75× | 4.20× | 14.7% | 1.50× | 2.84× | 40.4% |

**Plain** covers MD without grading across all 21 cases. **MD** measures
the full step with grading enabled. **Grade** measures a standalone call.
The configuration columns use the 12 `cfg` cases and the neighborhood
columns use the nine `nbh` cases. Each cost is the median percentage
**over the new plain MD time** for the same cases and rank count.
The percentage can increase when plain MD gains more than graded MD.
All 210 matched comparisons improved for plain MD, graded MD and
standalone grading. The smallest speedups were 1.21×, 1.22× and 1.72×,
respectively.

[Two additional EPYC 9554 allocations](EPYC_9554_EXTRA.csv) repeated the
comparisons using one socket each. On four ranks the mean speedups for
configuration-graded MD, neighborhood-graded MD and standalone configuration
grading were 2.21×, 4.37× and 4.86×. On 12 ranks they were 2.08×, 4.49×
and 5.01×. Each allocation includes its own one-rank control.

Two examples at 24 ranks, in ms per MD step or standalone grade call.

| System | Processor | Old graded | Plain | Graded | Added | Standalone |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| K L16, cfg, 3,456 atoms | Xeon E5-2695 v2 | 2.731 | 1.320 | 1.523 | 0.203 | 0.963 |
| K L16, cfg, 3,456 atoms | EPYC 7713 | 1.444 | 0.603 | 0.723 | 0.120 | 0.478 |
| K L16, cfg, 3,456 atoms | EPYC 9554 | 1.085 | 0.460 | 0.565 | 0.106 | 0.368 |
| Cu, nbh, 13,500 atoms | Xeon E5-2695 v2 | 6.495 | 3.340 | 4.222 | 0.882 | 2.360 |
| Cu, nbh, 13,500 atoms | EPYC 7713 | 4.291 | 1.810 | 2.408 | 0.598 | 1.324 |
| Cu, nbh, 13,500 atoms | EPYC 9554 | 3.110 | 1.300 | 1.718 | 0.418 | 0.976 |

## Comparing processors

These are throughput ratios for the **same optimized executable** at
24 ranks. Each row divides the time on the second processor by the
time on the first, using the matched version measurements above.

| First vs second | Plain MD | MD cfg | Grade cfg | MD nbh | Grade nbh |
| --- | ---: | ---: | ---: | ---: | ---: |
| EPYC 7713 vs Xeon | 2.29× | 2.25× | 1.92× | 2.16× | 2.00× |
| EPYC 9554 vs Xeon | 3.01× | 2.93× | 2.69× | 2.82× | 2.75× |
| EPYC 9554 vs 7713 | 1.32× | 1.30× | 1.40× | 1.31× | 1.37× |

This comparison includes placement, clock speeds, memory and other
activity on the nodes. All 24 ranks fit on one socket of each EPYC.
The Xeon used both sockets. The independent scaling series gave similar
results for configuration-graded MD, with the 7713 and 9554 running
2.23× and 2.92× as fast as the Xeon.

## Changing the number of ranks

| Processor and build | Ranks | Plain cfg | MD cfg | Grade cfg | Plain nbh | MD nbh | Grade nbh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Xeon E5-2695 v2 | 1 → 24 | 18.25× | 17.82× | 17.93× | 20.42× | 20.10× | 20.31× |
| EPYC 7713 | 1 → 24 | 17.89× | 17.30× | 17.79× | 20.09× | 18.99× | 20.28× |
| EPYC 7713 | 1 → 64 | 29.36× | 27.37× | 27.99× | 35.51× | 30.21× | 34.19× |
| EPYC 9554 | 1 → 24 | 17.81× | 17.56× | 18.40× | 19.78× | 19.52× | 21.94× |
| Xeon, AVX + MKL | 1 → 24 | 18.28× | 17.84× | 17.90× | 20.39× | 19.41× | 20.05× |

The rank sweep used the same cell at each rank count. Large cells can
use more ranks efficiently. Small systems leave less work on each rank,
and communication and atom imbalance can dominate. The 72-atom quartz
L26 case peaked at 16 ranks on the Xeon and 9554. On the 7713, 20 cases
had the lowest graded time at 64 ranks. The 1,024-atom TaVCrW L20
neighborhood case was about 4% faster at 48. With only 24 cores, start
with one MPI rank per physical core and one BLAS thread per rank.
For a new model, check the timing near your expected production size.

## Sharing the inverse

Configuration grading computes a global row and divides the inverse
columns across ranks. A neighborhood belongs to one rank, and its row
needs every column. For a large inverse, making many ranks repeatedly
read private copies can exhaust cache capacity. CPU ranks on a node can
now share a read-only copy when a fixed active set has site equations.

This runs once at setup on the LAMMPS partition. MPI 3 or later and
a unified shared-memory window are required. The default cutoff is
1 MiB per inverse. The implementation keeps the original private
matrices, checks the snapshot byte for byte and falls back on disagreement
or insufficient shared memory. The extra memory is one inverse per
participating node. There is no new collective in the timestep. Set
`MLIP_SHARED_INVERSE=0` to disable it, or `MLIP_SHARED_INVERSE=1` to
also attempt it below the cutoff.

[Same-binary checks on EPYC 7713](CPU_INVERSE_SHARING.csv) compare
private copies with automatic sharing. Four of nine neighborhood cases
used a shared copy when multiple ranks ran. Five smaller cases served
as controls. The columns below average all nine.

| Ranks on sockets 0 + 1 | Plain MD | Graded MD | Standalone grade |
|---|---:|---:|---:|
| 24 + 0 | 1.00× | 1.01× | 1.00× |
| 64 + 0 | 1.01× | 1.61× | 1.45× |
| 16 + 8 | 1.00× | 1.02× | 1.00× |
| 43 + 21 | 1.00× | 1.26× | 1.18× |
| 64 + 32 | 1.05× | 1.73× | 1.61× |

At 64 ranks on one socket, the four large cases averaged 2.91× faster
graded MD. The TaVCrW L20 step went from 13.52 to 2.06 ms. The five
smaller cases averaged 1.00×. The split 24-rank runs varied more, with
two alloys slower even for the plain control. At 96 ranks we tested
only the nine neighborhood cases. This table measures the change in
version settings at fixed placement. Use the separate scaling results
to choose how many ranks to run. The two grade differences in the
sharing CSV use the smallest rank count of each placement as reference.

## Generality

The site evaluator was initially profiled on five cases. The
`site_profile_case` column marks them. The 16 other cases test how
well those changes transfer. Projection improvements also used
observations from the complete suite and generated matrix shapes,
so the full suite is not an independent holdout.

Results for those 16 cases at 24 ranks with the default build.

| Processor | Plain MD | Graded MD | Standalone grade |
| --- | ---: | ---: | ---: |
| Xeon E5-2695 v2 | 1.74× | 2.47× | 4.91× |
| EPYC 7713 | 2.06× | 3.25× | 6.10× |
| EPYC 9554 | 2.11× | 3.19× | 6.48× |

An additional check generated 24 potentials from levels 6 through 28
with one to four species, varying the radial sizes and repulsive basis.
All 24 were faster and matched the original energy, force and stress
outputs. The energy, force and stress calculation outside MD averaged
2.11× faster on EPYC 7713 and 1.76× on Xeon with GNU builds without
compile-time AVX. With explicit AVX on Xeon the mean was 1.60×.

## What changed

* The CPU evaluator packs independent centers into groups of up to eight
  atoms. A model-specific list of required radial and angular terms avoids
  evaluating unused combinations. The product chain works across centers,
  preserving each center's accumulation order. Neighbor storage is reused.
  The LAMMPS force loop writes directly from the batch and skips the virial
  when LAMMPS only needs forces. Atoms can have different species and
  different numbers of neighbors.
* The combined evaluator computes forces and grade derivatives in one
  site traversal. A standalone `CfgSampling::Grade` call can skip position
  derivatives for energy and neighborhood rows. Mixed states use the
  same gradient for both equations. Force and stress rows keep their
  general derivative routines.
* The bundled BLAS and pure C++ builds project blocks of rows against the
  same inverse columns, including incomplete last blocks. MKL and OpenBLAS
  still use their BLAS implementations. Configuration rows retain the
  existing MPI partition of output columns.
* These paths use FP64 for nonmagnetic MTPs with `RBChebyshev` or
  `RBChebyshev_repuls`. Other bases, derived potentials with custom
  site methods, mixed precision and training caches retain their
  applicable single-site routines. The fast paths preserve site order
  and do not depend on the material, cell, level or MPI size.
* The changes also fix single-function radial bases, initialization when
  there are more radial functions than basis entries, stale model data
  on reload, and a loss-only training call that could write through an
  absent gradient. Rebuild the library and C++ clients together because
  the interfaces and class layouts changed.

## What was measured

The [input descriptions](RESULTS.md#timing-protocol-and-inputs) cover 21
combinations of model, size and active set, from 72 to 13,500 atoms. There
are 12 configuration and nine neighborhood cases. K, Cu and C:N use
existing states. The other active sets were generated to exercise realistic
model sizes. Their absolute grades are unsuitable for choosing thresholds.

* The default builds used `./configure` with GNU 9, Intel MPI 5.0.3 and
  bundled BLAS. The same executables ran on all three processors. The
  Xeon controls used `MLIP_CPU_AVX=0` with the default binaries, or
  `--compiler=gnu --blas=mkl --avx` with MKL 11.2.3 on **both** versions.
  GNU 9 and newer on x86-64 select AVX kernels at runtime in the default
  build. The explicit AVX build always requires AVX. See the
  [installation guide](../../INSTALL.md).
* All measurements used LAMMPS 29 Aug 2024 Update 2 and single-threaded
  BLAS. CPU timings used one pinned MPI rank per physical core on one node.
  The Xeon has two 12-core sockets. The EPYCs have two 64-core sockets.
  Other jobs could use unallocated cores on the AMD nodes. The 7713
  and 9554 scaling series each used one socket. Allocation and placement
  can differ between timing series. Treat small differences as timing noise.
* One rank wrote a common initial configuration for the different MPI
  decompositions. MD used a periodic box, a 0.25 fs NVE step, a 1 Å
  neighbor skin, random displacements up to 0.005 Å per component and
  velocities at 500 K (200 K for K). Grading ran at every force evaluation.
  The timings exclude startup, sample writing, grading logs, stopping,
  reference calculations and retraining.
* Each CPU version comparison ran on the same node at fixed MPI size.
  The order of versions alternated across inputs. Two plain and two
  graded starts reversed order in the second pair. Each start used five
  warmup steps and three timed windows. The median of the six loop times
  per mode gives ms/step. The separate scaling sweep used ten warmup
  steps and a fixed window length across rank counts for a given input.
* The [standalone probe](grade_probe.cpp) measures `CfgSampling::Grade`
  on a fixed frame with neighborhoods ready. It includes parameter
  derivatives, projection and MPI communication. After two warmup calls
  each of five windows records the slowest rank. The median gives ms/call.
  The extra cost of grading in MD is graded minus plain time at equal
  ranks. Combined MD shares work, so adding a standalone call to plain
  MD would overestimate the cost.
* Each CSV records the number of steps or calls per window.
  `min_owned` and `max_owned` give the smallest and largest initial
  atom counts on a rank. `md_grade_diff` and `standalone_grade_diff`
  compare each mode with its one-rank result. `md_vs_standalone_diff`
  compares the initial MD grade with the one-rank probe.
  Differences use `abs(a-b) / max(1, abs(a), abs(b))`.

## Correctness checks

* All 210 comparisons at matched rank counts reproduced the previous
  global MD grades for the first three frames at logged precision. The
  17-digit dumps of positions, velocities, forces and per-atom energies
  matched across both versions with and without grading. Thermodynamic
  records matched between versions. Standalone grades agreed with the
  earlier version and the general parameter-derivative path.
* Across the 651 scaling records the largest scaled difference relative
  to one rank was 1.18e-10 for MD and 1.12e-10 for the standalone call.
  No decision changed at 2 or 11.
* At one and 24 ranks the default binaries gave identical logged grades
  on Xeon, EPYC 7713 and EPYC 9554 at the same rank count. When the two
  clusters generated velocities independently with the same LAMMPS seed,
  12 of 21 initial files differed in the last digits of 203 velocity
  components. The maximum absolute difference was 8.88e-16 Å/ps.
  At one rank, forces and per-atom energies still matched exactly over
  the first three frames. Replaying the 9554 starting files on Xeon
  reproduced all 42 sets of grades and 17-digit atom dumps byte for byte
  at matching rank counts, with and without grading.
* The 24-rank regression covered empty ranks, an empty root, mixed rows,
  force and stress equations, a triclinic cell, per-site grades, sample
  output, repeated initialization and collective stopping. It also passed
  across two nodes with 12 ranks each. Intel MPI and Open MPI passed
  [snapshot lifetime checks](shared_inverse.cpp) on one node with a
  seven-rank communicator and independent groups of three and four.
* A LAMMPS job ran K, quartz and TaVCrW in simultaneous partitions of
  six, eight and ten ranks, with different run lengths. All three
  matched the grades and 17-digit per-atom dumps of independent runs
  with sharing disabled, both on one node and across two nodes.
  Replaying 24 frames against the general one-rank CPU evaluator gave
  scaled differences below 7e-13.
* Two 10,000-step 24-rank runs on each of the three processors produced
  identical global logs across ranks at all 10,001 evaluations. Replaying
  501 K frames and 501 Cu frames per processor against a one-rank general
  CPU evaluator changed no decisions at 2 or 11. The maximum scaled
  difference was below 1e-12. These runs deliberately disabled stopping.
  Extrapolative frames test the numerical implementation only.
* A compressed 432-atom K cell crossed the default save and stop
  thresholds during a live run. One, two, eight and 24 ranks, including
  24 thin slabs, first saved at step 181, wrote exactly 84 complete
  frames and stopped at step 264 with grade 11.012125. One and two
  Tesla K40s gave the same decisions. In the Cu deposition example,
  rank zero saw 5.429258 while rank 11 saw 12.188860. All 24 ranks
  reported the latter and stopped at evaluation ten, like one rank.
* All 81 self-tests and nine examples passed on the default, AVX/MKL,
  OpenBLAS, pure C++, serial and CUDA builds. On both Xeon and EPYC 7713
  the projection tests compared 2,500 generated matrix shapes and offsets
  per build setting against the original BLAS routines. AddressSanitizer and
  UndefinedBehaviorSanitizer checks covered 42 generated models, short
  batches, parameter derivatives and training. CPU and CUDA reload tests
  compared a reused model with a freshly constructed one.

## CUDA verification

The CUDA build at `df619b7` keeps separate scalar loops for radial
values and derivatives in the block kernels. Combining them for CPU SIMD
had increased the GPU register count enough to slow some graded steps.
The final GPU version loads groups of independent operands for the
coefficient derivatives and sums them in the original neighbor order.
The startup log reports the resource usage of the selected kernel.

The [CUDA measurements](GPU_CHECK.csv) used one MPI rank per Tesla K40
with CUDA 11.8. Grading added a median **22.8% with one GPU and 21.4%
with two** across the 21 cases. The `paired_` columns come from a separate
test of graded MD on the same GPUs with both versions, reversing the
order on the second pass. Each pass used ten warmup steps and three
timed windows. The comparison uses the median of six times per build.
Against `f4352fe`, graded MD was 1.018× as fast with one GPU and
1.020× with two. Individual ratios ranged from 0.997× to 1.077×.
Small timing differences are sensitive to GPU clock speeds and load.
These are Kepler measurements. Other GPU architectures were not timed.

The GPU CSV reports scaled grade differences on the first three frames.
`rank_diff` compares with one GPU. `old_gpu_diff`, `cpu_default_diff` and
`cpu_mkl_diff` compare the integrated trajectory with the earlier GPU
version at equal ranks and the two one-rank CPU runs, respectively.
`paired_repeat_grade_diff` compares the separate timing passes with the
overhead run. The two `replay_` fields compare identical coordinates
against the earlier GPU version and the general CPU reference.

* The earlier and current GPU builds gave identical logged grades for
  all 21 cases on the same three saved frames at each GPU count. The
  largest scaled difference from the general one-rank CPU replay was
  1.42e-10. No decision changed at 2 or 11.
* Independent NVE runs can differ in the last digits. In five repeats
  of C:N per build on two GPUs, the first grade was always identical.
  Atomic force accumulation varied at roundoff scale. By step two,
  four coordinate components differed by at most 2.22e-16 Å and the
  grade varied by 9.10e-13 in both builds. Every pair of identical
  frames produced the same grade.
* The [CUDA derivative regression](device_rows.cpp) compared each site's
  full gradient, the global sum, a nonsymmetric projection, energies,
  forces and virial with the general CPU calculation. The largest scaled
  difference was 1.24e-10 over 42 generated models and six bundled
  templates. Both the shared and global tiled kernels passed additional
  checks. CUDA memcheck, initcheck, synccheck and racecheck found no
  errors on a mixed state with three chunks of sites.
* The MPI regression passed on two GPUs with both LAMMPS and device
  neighbor lists and on four GPUs across two nodes. A two-rank job with
  one device unavailable also agreed with CPU grading.

See [the MD guide](README.md) to check your own state, replay identical
frames or time both builds. A change in the reduction order can affect
the last digits. For grades near a threshold, replay the same coordinates
before comparing two independently integrated trajectories.
