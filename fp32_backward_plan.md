# Experimental FP32 backward chain

Status: proposed experiment, not implemented or enabled by the FP32 merge.
Baseline: `fp32-inference` commit `7996e05`; measurements in
[`fp32_inference_plan.md`, section 20](fp32_inference_plan.md#20-where-the-fp32-kernels-time-goes-fp64-era-switches-in-fp32).

## Objective and scope

Reduce full MD-step time for high-level MTPs by evaluating the backward moment
chain with fewer duplicated term reads. Preserve the trained model, existing
FP64 behavior, GPU fallback, and current FP32 inference restrictions. Start as
an optional FP32 CUDA variant; retain the existing gather implementation.
Training and Tensor Core reformulation are separate projects.

The first deliverable is a bounded prototype and a measured keep/drop decision,
not an unconditional replacement. Budget roughly one focused implementation
day for the first comparison; scheduler waits and subsequent validation may
take longer. Stop if the simple variant loses and profiling gives no specific,
testable remedy. Implement on a new branch from the merged main baseline.

## Evidence and expected benefit

The current backward chain consumes about 45–75% of the FP32 kernel in the
profiled L24–L28 cases. Reordering targets and changing the existing split did
not give general improvements. These results weaken the case for those ways
of balancing work; they do not establish saturated memory bandwidth. Gather
latency, dependency stalls, instruction overhead and barriers remain possible
contributors. The stage-stop measurements use smaller cells and forced
variants; they are not interchangeable with whole-LAMMPS timings.

| Case | Kernel, us/atom | Backward, us/atom | Kernel speedup if backward time halves |
|---|---:|---:|---:|
| RTX 4500 Si-O L24 | 0.88 | 0.46 | 1.35x |
| RTX 4500 Si-O L26 | 2.66 | 2.00 | 1.60x |
| RTX 4500 Ta-V-Cr-W L28 | 6.64 | 4.09 | 1.45x |
| H200 Ta-V-Cr-W L28 | 2.49 | 1.61 | 1.48x |

These are Amdahl calculations, not forecasts or upper bounds for every possible
algorithm. Full-step improvements will also depend on host work. Profile the
actual carbon L12 999/990-atom workload separately before predicting gains;
the low-level metal timings do not establish its bottleneck.

## Candidate algorithm

Current code in `src/gpu/mtpr_cuda.cu` builds two gather entries for each forward
term and gives each destination derivative one writer. For a forward term
`mom[w] += c * mom[x] * mom[y]`, the proposed backward work is:

```text
g = sed[w] * c
atomicAdd(sed[x], g * mom[y])
atomicAdd(sed[y], g * mom[x])
```

1. Reuse the validated forward dependency schedule (`f_lvl`, `f_tgt`, `f_es`,
   `f_ent`) in descending level order. The first prototype assigns a thread
   to each forward target `w`, caches its completed `sed[w]`, and walks its
   terms. Each term is visited exactly once.
2. Synchronize the complete block after each level. Every factor must be at a
   strictly lower level than its target, so all contributions to `sed[w]` are
   complete before that target is processed. All threads participate in the
   barriers, including threads with no target in a level.
3. Initialize derivatives exactly as the existing code does, including direct
   energy contributions. Moments are read-only during this pass. Use the
   existing per-site shared/global scratch; no cross-site derivative sharing.
4. For `x == y`, both contributions are required. Initially retain both atomic
   operations to keep the implementation simple; combining them is a separate
   arithmetic-order change that requires its own comparison.
5. Preserve gather for FP64, unsupported schedules, and CPU fallback. Do not
   change forward arithmetic, force accumulation, radial evaluation, stage 3,
   or block-size tuning in the initial A/B experiment.

The prototype reads one packed 8-byte term instead of two, but performs two
atomic updates. This is not a claim of half the total memory traffic. Atomic
read-modify-write cost, contention, target metadata and cache behavior must be
measured. If a later version flattens terms across threads, it must also account
for storing or recovering `w`; an extra target-index array changes the traffic
calculation. Do not change the schedule representation without measuring it.

Add a provisional opt-in switch such as `MLIP_GPU_CHAIN_BACKWARD=scatter`, with
`gather` as the default. Report the selected mode. Reject unknown values;
requesting scatter with FP64 must produce a clear diagnostic or an explicitly
logged gather fallback. Retain the ordinary CPU fallback on GPU failure.

## Correctness gates

- Add small synthetic dependency graphs covering repeated targets, `x == y`,
  shared factors, skipped dependency levels, direct energy seeds, empty chains,
  and invalid schedules. Compare derivatives with a sequential FP64 reference
  and the existing FP32 gather. Exercise both shared and global scratch.
- On real models, compare energy, force components and all stress components
  against FP64 and FP32 gather at identical coordinates. Include hot/displaced
  frames, periodic crossings, and neighbor-list rebuilds. The energy forward
  path should remain unchanged; verify it rather than assuming it.
- Repeat identical evaluations at least ten times to measure atomic-order
  variability. Report maximum and RMS errors separately. Before selecting a
  candidate, freeze per-model tolerances from the established FP32 accuracy
  envelope; use a provisional rejection gate of greater than 2x the baseline
  RMS or maximum error, with explicit numerical floors for near-zero baselines.
  Do not relax limits after seeing the candidate results.
- Run Compute Sanitizer race/memory checks on a small case where supported.
  Validate one- and two-rank execution on separate GPUs after single-rank
  correctness; verify the printed rank-to-device map.
- Only if speed and static accuracy pass, repeat the existing short NVE and
  FIRE checks against gather/FP64, using multiple initial states. Assess drift
  over matched intervals and numerical error at saved frames, not agreement of
  long chaotic trajectories. Keep the documented CG/energy-line-search
  restriction; the new derivative reduction does not fix energy roughness.

## Performance experiment

Primary cases: Si-O L24/L26 and Ta-V-Cr-W L24/L28 on RTX 4500 Ada and H200.
Confirm a successful variant on A100. Include C/N L24, a metal L16 and the exact
carbon L12 999/990 cases as coverage and regression controls. K40 is a later
compatibility check if the variant is retained, not a first-round tuning target.

Use the existing section-20 profiling and whole-LAMMPS workloads. Record source
revision, binary/model hashes, GPU identity, CPU/MPI setup, kernel choice,
thread count, neighbor settings and allocation contention. Compare gather and
scatter in the same binary at fixed block size and kernel family first; then
measure normal production dispatch. Warm up outside timed segments and use
at least three paired repetitions with alternating order. Increase duration if
run-to-run variability obscures the expected gain. Report aggregate steps/time
and the spread, not the fastest run.

Measure whole MD-step time as the acceptance metric. Use stage measurements
and profiler counters diagnostically: instruction count, registers/spills,
occupancy, cache hit rates, memory traffic, memory/dependency stalls, barrier
stalls and atomic activity/contention. Profiling must be separate from timed
runs. Compare actual matrix/term dimensions and work per block across devices.

If the simple scatter loses specifically through destination contention, permit
one follow-up: combine same-destination updates within a warp or use a limited
private partial buffer followed by reduction. Include the extra instructions,
scratch and reduction pass in timing. Do not expand this into an open-ended
search without new evidence.

## Decision and follow-up

- Retain a candidate when it passes correctness and gives a repeatable
  **10–15% or greater whole-step improvement** on a relevant target case.
  Publish mixed results; an explicit opt-in can be useful without a universal win.
- Do not make scatter the default solely from one model or one GPU. Consider
  case/device-specific selection only after representative measurements; avoid
  materially regressing other cases (investigate repeatable losses above 3%).
- If it fails the accuracy gates or delivers no meaningful full-step gain,
  retain gather and record the negative result. Do not hold the FP32 release for
  this experiment.
- Treat thread count as a separate tuning dimension afterward. The Si-O L26
  result (3.276 to 2.487 us/atom) is a 24% time reduction, or 1.32x throughput;
  it is not evidence for a universal 192-thread default.
- Defer Tensor Cores for L26–L28: only about 5–10% of the measured kernel is in
  candidate stages, giving an ideal elimination ceiling of about 1.05–1.11x.
  Revisit selected L24 models, the exact L12 workload, or training only when
  profiling shows a sufficiently large matrix-compatible share.

Deliverables: opt-in implementation and focused tests, reproducible benchmark
scripts, raw evidence and concise accuracy/performance tables, and a documented
keep/drop/default decision. No production trajectories or training runs are
part of this experiment.
