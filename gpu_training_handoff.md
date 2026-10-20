# GPU training for MTP in MLIP-3 — handoff

Brief for the agent implementing the CUDA loss + gradient for `mlp train` in this fork
(`/beegfs/home/pmaslov/mlip-3_gpu`, branch `lammps-interface`, HEAD 9ded1c9 or later). Read this
file first, then `gpu_cuda_inference.md` §0 (overview), §10 (GPU inference kernel design), §22,
§25–§27 (the CPU training gradient you are porting). Section numbers below (§N) refer to that file.

**Status 2026-10-20: M1, M2, M3 done, least-squares steps on the GPU too** (§31, §32: full level-24
fit 303 s on 1 H200 + 8 cores vs 1595 s on 96 CPU cores). Earlier status: **M1 and M2 done** (§29, §30 of `gpu_cuda_inference.md`). M1: level-24 loss +
gradient on the A100 in 6.4 µs/atom (upper bound, shared GPU; gate was ≤ 30), gradients within 2e-14
of the CPU; kernels `src/gpu/mtpr_cuda_train.{h,cu}`, driver `src/gpu/grad_test_gpu.cpp`, scripts in
`bench/gtrain/`. M2: `mlp train --gpu=true` (`src/gpu/mtpr_cuda_loss.{h,cpp}`, hook in
`NonLinearRegression::CalcObjectiveFunctionGrad`), one GPU process per GPU serving its share of the
node's ranks; fits agree with the CPU to ~1e-9 in the loss after 30 iterations; level-24 BFGS iteration
0.83 s (1 A100 + 4 ranks) vs 2.91 s (48 cores); scripts and logs in `bench/m2/`. Next: M3.

## 1. Goal and scope

Evaluate the training loss and its gradient with respect to all MTP coefficients on an NVIDIA A100,
for plain MTP potentials, so that a level-24 fit runs on one or two A100s about as fast as on 4–5
CPU nodes.

- **Potentials:** non-magnetic MTP (`mbasis_size == 1`) with an `RBChebyshev` or `RBChebyshev_repuls`
  radial basis — the same coverage as the CPU fast paths. Anything else stays on the CPU code.
- **Target:** level 24 (the user's C/N fits) first; level 16 must also work. FP64 throughout.
- **Hardware:** A100 (sm_80). The K40s (sm_35) are out of scope for level 24: even the inference
  kernel does not fit their 48 KB shared memory there (§3). The build must still compile for
  sm_35 (fat binary `--gpu=sm_35,sm_80`); at run time, fall back to the CPU when the device cannot
  hold the kernel.
- **Out of scope for now:** extrapolation grades / selection, magnetic potentials, the user's
  `--type_scaling` options (they live only in `~/my_mlip-3`, not in this repo).

## 2. Where the computation is (CPU, as of 9ded1c9)

```
mlp train  (src/mlp/mlp_commands.cpp:595, constructs MLMTPR + MTPR_trainer)
 -> MTPR_trainer::Train -> NonLinOptimize (BFGS, src/mtpr_trainer.cpp)
     -> per evaluation: CalcObjectiveFunctionGrad(training_set)        (src/non_linear_regression.cpp)
          for each cfg on this rank: AddLossGrad(cfg)
            Configuration cfg = orig
            p_mlip->CalcEFSForGrad(cfg)      forward pass; MLMTPR caches moments + their energy derivatives per site
            loss_, dLdE, dLdF[atom], dLdS     from the residuals and the weights (wgt_energy/forces/stress)
            p_mlip->AddPenaltyGrad(...)
            p_mlip->AccumulateEFSCombinationGrad(cfg, dLdE, dLdF, dLdS, loss_grad_)
              per site: se_ders_weights[j] = dLdF[my_ind] - dLdF[inds[j]] + dLdS * vecs[j]
                        AccumulateCombinationGrad -> MLMTPR::AccumulateCombinationGradFlat   (src/mtpr.cpp)
     -> loss_ /= K, loss_grad_ /= K; MPI_Reduce(SUM) to rank 0 (mtpr_trainer.cpp:567-576); BFGS on rank 0
 -> LinOptimize (least squares for the linear coefficients; CPU) at BFGS iterations 25, 70, 100, 150,
    250, 400, at the end, and 6x per rescaling round (20-25 calls per fit)
```

`AccumulateCombinationGradFlat` (non-magnetic fast path, see §22, §26, §27) per site:

1. **Tables**, stored as columns over the n neighbors (`[k*n + j]`): radial basis values/derivatives
   `rv, rd` (`p_RadialBasis->CalcDers(d)` times `MLMTPR::scaling`), coordinate powers `cpow`, `1/d^k`
   (`ipk`, formed as `1/(d·d·…)`), radial functions per mu `rsum`, radial part per (mu, k) `rad`
   (value and derivative/d). The forms must match `mtpr_flat_site` exactly (see the comments there).
2. **Pass 1:** for each basic moment, the weighted sum over neighbors of its position derivative
   (`dloss_dsenders[i]`). Moments and their site-energy derivatives come from the forward-pass cache.
3. **Chain** over `alpha_index_times` (36170 products at level 24): one merged forward sweep
   (`dloss_dsenders` + the mixed term into `dloss_dmom`), then a backward sweep for `dloss_dmom`.
   Valid because the chain is ordered (`chain_ordered_`, checked in `Load`).
4. **Pass 2:** per basic moment and neighbor, contract into `acc[(mu*4 + {0..3})*n + j]`.
5. **Pass 3:** radial coefficients: `grad[(C*tc + to)*R*K + mu*R + xi] += rv[j][xi]*a + rd[j][xi]*b`
   per neighbor and mu (a, b from `acc`). Then the linear coefficients
   `grad[C*C*R*K + species]` and `grad[C*C*R*K + C + i] += se_weight*moment(amm[i]) + dloss_dsenders[amm[i]]`.

Gradient layout (`CoeffCount()`): radial block `C*C*R*K`, then `species_count` + `alpha_scalar_moments`
linear coefficients. Level-24 C/N: 4·6·8 = 192 + 2 + 864 = 1058.

GPU inference already exists and is the template: `src/gpu/mtpr_cuda.cu` (block-per-site kernel,
shared-memory layout around line 257, budget function around line 215, chain level scheduling built
on the host around line 567, fallback thread-per-site kernel that runs `mtpr_flat_site`),
`src/gpu/mtpr_cuda_pot.{h,cpp}` (`MLMTPR_cuda`, device selection `rank % ndev`, chunked streams,
device scatter). Design notes in §10, §11.

## 3. Measured facts to plan with

Level-24 C/N potential (`bench/train_c24/init.mtp`): 581 basic moments, 4991 moments, 36170 chain
products, K = 6, R = 8, max power 10, 864 scalar moments. Training set `train_short.cfg`: 476
configurations of ~215 atoms, ~91 neighbors per atom.

| quantity | value |
|---|---|
| CPU loss + gradient evaluation, 1 E5-2695 v2 core | 1.27 ms/atom (1.09 with `--avx`) |
| of which forward pass (`CalcEFS`) | 0.50 ms/atom |
| CPU phase split (§27): gradient fused loops / chain sweeps / forward | ~28% / ~22% / ~42% |
| A100 inference block kernel, level 24 | 8.95 µs/atom (4096 atoms), 13.1 µs/atom (one 215-atom cfg) |
| A100 inference block kernel, level 16 | 1.03 µs/atom |
| K40 inference, level 24 | 1147 µs/atom (falls back to the site kernel: 91 KB shared needed > 48 KB) |
| BFGS evaluations per iteration | 4.3 |
| CPU `LinOptimize`, 48 ranks, 96 cfgs | ~10 s per call |
| CPU 48 ranks, 96 cfgs: mean BFGS iteration (its 0–7) | 3.21 s |

The A100 numbers were measured while sharing the GPU with another job at ~60% load (upper bounds).
Target from these: one evaluation on the A100 at ≲ 25 µs/atom (forward + gradient), i.e. one A100
≈ 2 CPU nodes for level-24 training. Treat that as a hypothesis to check at milestone M1, not a fact.

## 4. Design constraints and suggestions

- **Shared memory is the main constraint.** The inference block kernel holds per site
  `8·((4 + 2K)·cnt + 2·amc + 12)` bytes ≈ 91 KB at level 24 (moments + their energy derivatives
  + neighbor tables). The gradient adds `dloss_dsenders` and `dloss_dmom` (2·4991 doubles = 80 KB)
  → ~171 KB, above the A100's opt-in limit (query `cudaDevAttrMaxSharedMemoryPerBlockOptin`,
  ~163 KB). Suggested split: the forward kernel writes each site's moments and energy derivatives to
  global memory (the GPU analogue of the CPU cache); the gradient kernel reads them (read-only, the
  working set of ~108 concurrent blocks × 80 KB fits the A100's 40 MB L2) and keeps `dloss_dsenders`,
  `dloss_dmom`, the neighbor tables and `acc` in shared memory (~120 KB). Do not copy the CPU's full
  per-(mu, k) `rad` table (2·K·max_pow = 132 doubles per neighbor at level 24, ~100 KB): like the
  inference kernel, keep the radial functions per (mu, j) in shared memory and form the coordinate
  powers and 1/d^k per thread in registers.
- **Chain sweeps:** reuse the inference kernel's level scheduling (host-built wave lists) for the
  forward sweep; the backward sweep of `dloss_dmom` needs its own wave lists (same idea as the
  inference backward pass).
- **Gradient reduction:** the radial block is per species pair and small (1058 doubles in total);
  accumulate per block in shared memory, then one atomicAdd per coefficient per block, or a two-stage
  reduction. Results then differ from the CPU by round-off (order of additions).
- **Residency:** upload the training set once (positions/vectors, neighbor lists, types, reference
  energies/forces/stresses, weights). Per evaluation only the coefficients change (1058 doubles in,
  loss + 1058 doubles out). Keep the per-site cache on the device between the forward and the
  gradient kernel.
- **Per-evaluation flow:** forward kernel over all local sites → per-configuration energy, forces,
  stress → residuals, `dLdE`, `dLdF`, `dLdS` (start on the host if simpler: forces are 3·atoms
  doubles) → per-neighbor `se_ders_weights` → gradient kernel → reduce → copy out → the existing
  `MPI_Reduce` and BFGS. `AddLossGrad` also calls `AddPenaltyGrad` once per configuration (it
  depends only on the coefficients); keep calling it on the host the same number of times.
- **Integration point:** `NonLinearRegression::CalcObjectiveFunctionGrad(training_set)` is the
  per-rank evaluation. A GPU path there (e.g. a virtual on the potential that evaluates a whole
  local training set, implemented by a CUDA class next to `MLMTPR_cuda`) keeps BFGS, MPI and
  `LinOptimize` untouched. Select it with an explicit option (e.g. an `mlp train` setting or env
  variable) and keep the CPU path as the reference and fallback.
- **Least squares stays on the CPU at first**, but it will dominate on a GPU node with few CPU cores
  (CPU work per call ≈ 2400 core-seconds for the full 476-cfg set; ~10 min per call on 4 cores ×
  20–25 calls). Either request enough cores with the GPUs, or port `CalcEFSComponents` /
  `CalcBasisFuncsDers` (forward-mode Jacobian of the basis functions, dense, GPU-friendly) and the
  `AddToSLAE` matrix assembly (a cuBLAS `dsyrk`-style update) in a later milestone.
- **Multi-GPU:** one GPU per MPI rank, as in inference (`cudaSetDevice(rank % ndev)`); `cnode69`
  has 2 A100s.

## 5. Milestones and acceptance

- **M1 — prototype kernel (decision gate).** A standalone driver (like `bench/grad24/grad_bench.cpp`)
  that, for a level-24 and a level-16 configuration and random energy/force/stress weights, computes
  the gradient on the GPU and compares it with the CPU `AccumulateEFSCombinationGrad` (after
  `CalcEFSForGrad`). Accept: max relative difference ≲ 1e-11 of the largest component. Report
  µs/atom for forward + gradient on the A100 against the CPU 1.27 ms/atom. Go on only if one A100 is
  worth about ≥ 1.5–2 CPU nodes (≤ ~30 µs/atom); otherwise write up why and stop.
- **M2 — `mlp train` on the GPU.** Device-resident training set, the GPU evaluation inside
  `CalcObjectiveFunctionGrad`, MPI unchanged. Accept: on `bench/train_c24/sub96.cfg`, 30 iterations,
  loss agreeing with the CPU run to ~1e-6 relative over the 30 iterations (the CPU code itself moves
  by round-off, §22, §26); timing per BFGS iteration vs the CPU 48-rank run (3.21 s, its 0–7). Also
  the Pd case (`bench/train_pd`) and `mlp test` 75/75 unchanged on the CPU path.
- **M3 — full fit.** 476 configurations, 1–2 A100s, with `LinOptimize` either on enough CPU cores or
  ported; compare wall time with the CPU fit on 96 cores (not measured yet: estimate ~1 h).
- Write each milestone up as a new numbered section of `gpu_cuda_inference.md` (§29 onwards) and
  update its §0 overview; keep the numbers measured, label estimates.

## 6. Build, run, test

- **Build on a compute node** (the login node kills parallel compiles):
  ```bash
  srun -p mpi -N1 -n1 -c 24 -x cnode21 --time=40 bash -c '
    source /etc/profile.d/modules.sh; module load compilers/gcc-9 mpi/impi-5.0.3
    export PATH=/beegfs/home/pmaslov/miniconda3/envs/cuda118/bin:$PATH
    ./configure --blas=embedded --gpu=sm_35,sm_80 && make -j20 mlp libinterface'
  ```
  `--no-mpi` for a serial build. CUDA 11.8 (the `cuda118` conda env) is required for sm_35; nvhpc's
  CUDA 12 cannot target it. Load modules in the same shell (`module load … | tail` runs in a
  subshell). Reconfiguring recompiles everything (objects depend on `make/config.mk`). Build test
  drivers in a copy under `bench/` (git-ignored) rather than changing `make/config.mk` of the tree.
- **GPUs:** A100s on `cnode69`, partition `new`, `--gres=gpu:a100:1`; often fully used by the user's
  own jobs. Short tests can run inside one of the user's running jobs with
  `srun --jobid=<running job> --overlap ...` — the user allowed this once for a 5–10 minute bench;
  ask before doing it again, and do not touch other users' jobs. K40s: partition `gpu`
  (`cnode61-67`), usually idle. Do not wrap a pending `srun` in `timeout` (it cancels the job);
  use `sbatch` for anything that may queue.
- **Test data** (all under `bench/`, git-ignored; never commit the user's `.mtp` / `.cfg` files):
  `train_c24/init.mtp` + `train_short.cfg` / `sub96.cfg` / `sub4.cfg` (level 24),
  `slae/cn16.mtp` + `slae/cn8.cfg` (level-16 C/N), `train_pd/curr.mtp` + `train150.cfg` (Pd),
  `diamond_4096.cfg`, `diamond_13824.cfg`; self-test pairs in `test/self-test/` (e.g.
  `learned.mtp` + `2comp.cfgs`, `PdAg_20g_str.mtp` + `20g_Selected.cfgs`).
- **Reference tools:** `src/tools/grad_parity_test.cpp` (fast vs general CPU gradient),
  `bench/opt34/grad_dump.cpp` (prints gradients in `%a` through the training path),
  `bench/grad24/grad_bench.cpp` (times one `CalcObjectiveFunctionGrad`),
  `src/gpu/parity_test_gpu.cpp` and `src/gpu/bench_gpu.cpp` (GPU inference),
  `bench/train_c24/c24_cmp.sbatch` (48-rank 30-iteration training timing; env `ONLY`, `TAG`,
  `NEWBIN`), `mlp test` (run in a copy of `test/self-test` with a `temp/` directory; expect 75/75).
- **Profiling:** `perf record` works on the `mpi` nodes; use `addr2line` / `gdb` from
  `module load devtoolset/11` (the system binutils cannot read gcc-9 debug info). Nsight tools for
  the GPU if available in the CUDA env.
- `sacct` is down on this cluster; take timings from your own logs.

## 7. Working rules from the user

- The user commits; do not commit unless asked (then as `Masvelll
  <104564656+Masvelll@users.noreply.github.com>` plus the Claude co-author line). Never push.
- Measure rather than estimate, and say which numbers are estimates. Where results change, say by
  how much (round-off level is acceptable for the GPU path; document it).
- Keep the CPU paths bit-identical to what they are now; the GPU path is opt-in.
- Exclude `cnode21` (node failures) from jobs.

## 8. Kickoff prompt

> Implement GPU (CUDA) evaluation of the MTP training loss and gradient in this MLIP-3 fork.
> Start by reading `gpu_training_handoff.md` (the brief) and the sections of
> `gpu_cuda_inference.md` it lists. Work towards milestone M1 first: a standalone prototype that
> computes the level-24 gradient on the A100 and matches the CPU `AccumulateEFSCombinationGrad` to
> ~1e-11, with timing against the CPU. Stop at the M1 decision gate and report the numbers before
> integrating into `mlp train`. Do not commit; ask before running inside my GPU jobs.
