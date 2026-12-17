# CPU scaling of active grading in LAMMPS

These are the earlier measurements for `f4352fe`. For the optimized
CPU kernels, see [Xeon and EPYC comparisons](CPU_OPTIMIZATION.md).

On one node with two 12-core Xeon E5-2695 v2 CPUs, going from 1 to 24
MPI ranks sped up **graded MD by 19.15×** across the 21 cases in the
[MD benchmark suite](RESULTS.md). The 12 cases using the default
configuration mode averaged 19.06× for the complete MD step.
The tested implementation was `f4352fe`.

![Strong scaling for standalone calls, incremental grading time and complete graded steps](CPU_SCALING.png)

## How much does grading cost?

The three measurements answer different questions.

* **Standalone** times `CfgSampling::Grade` on one distributed frame with
  neighborhoods already built. It includes the parameter derivatives,
  projection and MPI reductions. It excludes the separate calculation of
  forces, integration and neighbor-list setup.
* **Added cost** estimates how much longer an MD step takes when grading
  is enabled. Subtract the plain step time from the graded step time at
  the same rank count. The combined evaluator shares work between grades
  and forces, so this is usually much less than a standalone call.
  Subtracting two measurements makes this estimate more sensitive to noise.
* **Graded MD** measures the full step including one grade per evaluation.
  Use this column to estimate wall-clock time in a simulation.

Each speedup divides the time on one rank by the time on the indicated
number of ranks for the same case. The table gives geometric means with
equal weight per case. The last column is the median percentage increase
in step time over plain MD at that rank count.

| Ranks | Standalone | Added cost | Graded MD | Plain MD | Grading overhead |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.00× | 1.00× | 1.00× | 1.00× | 20.4% |
| 2 | 1.99× | 1.99× | 1.98× | 1.98× | 20.2% |
| 4 | 3.89× | 3.84× | 3.88× | 3.89× | 20.9% |
| 8 | 7.51× | 7.31× | 7.41× | 7.46× | 20.2% |
| 12 | 11.05× | 10.48× | 10.84× | 10.99× | 20.7% |
| 16 | 14.26× | 13.23× | 13.84× | 14.11× | 21.0% |
| 24 | 20.09× | 17.52× | 19.15× | 19.95× | 21.3% |

| State | Cases | Standalone at 24 | Added cost at 24 | Graded MD at 24 |
|---|---:|---:|---:|---:|
| Configuration (energy) | 12 | 19.63× | 17.61× | 19.06× |
| Neighborhood | 9 | 20.72× | 17.39× | 19.28× |

### Example timings

The pairs below are milliseconds on **1 → 24 ranks**. The [full
CSV](CPU_SCALING.csv) contains all 147 case and rank combinations.

| System | Grade | Atoms | Standalone call | Added per step | Graded step | Step speedup |
|---|---|---:|---:|---:|---:|---:|
| K L16 | cfg | 3,456 | 83.119 → 3.818 | 8.871 → 0.407 | 55.125 → 2.538 | 21.72× |
| Cu | nbh | 2,048 | 24.693 → 1.126 | 3.613 → 0.177 | 21.708 → 1.066 | 20.37× |
| Cu | nbh | 13,500 | 160.371 → 6.859 | 24.415 → 1.121 | 144.356 → 6.375 | 22.64× |
| TaVCrW L20 | nbh | 1,024 | 217.439 → 12.211 | 57.331 → 5.621 | 134.245 → 9.615 | 13.96× |
| TaVCrW L24 | cfg | 128 | 48.001 → 2.684 | 4.022 → 0.267 | 35.101 → 2.034 | 17.26× |
| Quartz L26 | cfg | 72 | 62.197 → 4.517 | 4.169 → 0.521 | 43.173 → 3.339 | 12.93× |

Twenty cases had the fastest graded MD at 24 ranks. Quartz L26 with 72 atoms
was fastest at 16 ranks (3.233 ms/step). Its distribution changed from 4–5
owned atoms per rank at 16 ranks to 1–5 at 24. For small or uneven systems
benchmark multiple decompositions. Even at high speedups the cost of
neighborhood grading varies widely. At 24 ranks it added 20% to the
2,048-atom Cu step and 141% to the TaVCrW L20 step.

## Effect of distributing the projection

In `218a62a` all ranks received the same global energy gradient and each
projected it through the entire inverse active matrix. Now each rank
evaluates a contiguous subset of the output columns. The existing MPI
maximum combines the partial grades. A site row still needs every column
because only one rank owns that site.

At **fixed 24 ranks**, the change sped up complete graded steps by 1.29×
across the 12 configuration cases, with most of the benefit in small
systems with large models. The quartz L26 step fell from 8.256 to 3.339 ms
and the 128-atom TaVCrW L24 step from 6.876 to 2.034 ms. The 3,456-atom K
case was effectively unchanged (2.541 to 2.538 ms). These comparisons use
the same physical node for both versions.

## Checks and timing protocol

* Each rank used one physical core with single-threaded MKL and OpenMP.
  A one-rank run used one core. Other runs split ranks evenly between
  sockets. Each case kept its node and size fixed across rank counts for
  each timing series. We used Intel MPI 5.0.3 shared memory, MKL 11.2.3,
  AVX, FP64 and LAMMPS 29 Aug 2024 Update 2. The tests measure one
  distributed frame, with sample writing, logging, stopping and training
  excluded from the timed regions.
* We prepared the initial coordinates, atom IDs, types and velocities
  once on one rank and read them back for each decomposition and mode.
  We used the cells, temperatures, 0.25 fs NVE step and 1 Å neighbor
  skin in the [original benchmark](RESULTS.md). K, Cu and C:N had
  existing active sets. The temporary active sets for the other models
  serve as performance fixtures. Their absolute grades have no physical
  interpretation for threshold selection.
* Each MD mode started twice from the same data with the order reversed
  in the second pair. After 10 warmup steps per start we timed three
  consecutive windows of 5–131 steps each. The median of six loop times
  gives the time per step. The standalone probe used two warmup calls
  and five windows of 3–85 calls. Each window uses the slowest rank's
  elapsed time. The median window gives the time per call.
* All ranks agreed on the global grade on the first three frames of every
  case. The maximum scaled difference between 1 and 24 ranks was 6.45e-12
  for graded MD and 5.27e-11 for the standalone call. Across all rank
  counts the corresponding maxima were 6.03e-11 and 1.11e-10. No decision
  changed at thresholds 2 or 11.
* All 18 MPI regression checks passed on 24 CPU ranks on one node
  and on two nodes with 12 ranks each. In the bundled Cu deposition
  example the final local grade was 5.429258 on rank 0 and 12.188860
  on rank 11. Every rank reported the latter as the global grade. Both
  1 and 24 ranks stopped at the tenth evaluation with a threshold of 10.
* The CUDA build passed the regression checks with two GPUs using
  device-built neighbor lists and with four GPUs across two nodes.
  The CPU, CUDA and serial builds passed 79 self-tests and nine examples each.
* Two additional 10,000-step CPU runs used 432 K and 500 Cu atoms.
  Each run had identical global grades on all 24 ranks for 10,001
  evaluations. We replayed every twentieth frame against a one-rank
  general CPU reference. Across 1,002 frames the maximum scaled
  difference from the original MD grade was below 1e-12. Neither the
  save nor stop decision changed in replay. Stopping was disabled to
  stress the code. The Cu grades exceeded 130, so this trajectory
  should not be used to assess potential accuracy.

The CSV uses `abs(a-b) / max(1, abs(a), abs(b))` for grade differences.
`md_grade_diff` and `standalone_grade_diff` compare to the same mode on
one rank. `grade_vs_general_diff` compares the initial MD grade to a
one-rank standalone call. `prior_grade_diff` compares MD with the
original `218a62a` sweep at equal ranks. `prior_graded_ms` and
`prior_standalone_ms` are the original sweep timings. `matched_prior_24_ms`
includes a repeat of seven 24-rank MD controls after the node used for
those cases changed. `min_owned` and `max_owned` describe the initial
atom distribution in the standalone measurement.

## Timing a model

Use an allocation with 24 physical CPU cores and an MPI launcher that
binds one rank per core. The following short test uses the bundled Cu
state and reports three MD windows per mode. For another system, use
`--model model.almtp --setup box.in` as described in the [guide](README.md).
The optional probe times five windows of `--steps` calls on the initial
frame. The driver launches MPI itself.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL
for n in 1 2 4 8 12 16 24; do
    python3 test/active_grade/benchmark.py bin/lmp_cpu \
        --grade-probe bin/grade_probe_cpu --ranks "$n" --steps 40
done
```

The local build includes `bin/grade_probe_cpu`. To rebuild the optional
[probe](grade_probe.cpp), use the same MPI compiler, headers, flags and
libraries as the CPU LAMMPS executable. Replace the LAMMPS `main` object
with `test/active_grade/grade_probe.cpp` and include the MLIP source root
(`-I.`), `-DMLIP_MPI` and the BLAS settings of the CPU library. The
LAMMPS library must include or register `PairMLIP`. For a direct run,
supply a CPU input with `extrapolation_control=true`, no sampling log and
a final `run 0`. Set `GRADE_ITERS` to the number of calls per window.
The `PROBE` output gives the atom count, global grade, smallest and
largest local atom counts and five times in ms/call.
