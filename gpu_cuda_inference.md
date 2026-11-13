# MLIP-3 performance work (GPU inference, CPU inference, training) — implementation guide & handoff

This document is both a **human build/usage guide** and a **handoff brief for a
Claude Code session running on the GPU cluster**. It started as the plan for GPU (CUDA)
inference (§1–§15) and became the record of all performance work on this fork: the CPU
inference path (§16–§20, §23, §27) and training (§21–§27). §0 summarizes what changed and
where things stand; the numbered sections are the dated design notes with the measurements.

---

## 0. Performance changes at a glance (as of 9ded1c9, GPU checks of §28, GPU training §29–§32, GPU occupancy §33)

All CPU timings are on Xeon E5-2695 v2 (`mpi` partition, 24 cores per node); GPU timings on
an A100 (`cnode69`) or K40s (`gpu` partition). Scripts and inputs are in `bench/` (git-ignored).

### What changed

| area | change | main code | effect on results | commit | § |
|---|---|---|---|---|---|
| GPU inference | CUDA MTP kernel (block per site, level-scheduled chain, pipelined transfers, forces scattered on the device), LAMMPS direct GPU path, one GPU per MPI rank, K40 + A100 fat build | `src/gpu/` | GPU vs CPU: FP64 round-off (~1e-13) | 8a79d78 | 9–15 |
| packaging | LAMMPS interface bundled in `interface-lammps/`, built against `lib/` | `interface-lammps/` | — | 82d7625, 421f32f | `interface-lammps/README.md` |
| CPU inference | flat evaluator for non-magnetic MTP: radial part tabulated per (mu, k) instead of per basic moment | `src/mtpr_flat_core.h`, `MLMTPR::CalcSiteEnergyDersFlat` | bit-identical | 81f7496 | 18 |
| CPU inference | direct LAMMPS path: no `Configuration` rebuilt per step, per-atom energies from the same pass | `src/external/interface.cpp`, `AnyLocalMLIP::CalcEFSLammps` | bit-identical | f23f1cc | 19 |
| CPU inference | two-pass kernel with tables stored as columns over the neighbors (vectorized), no stored moment Jacobian | `src/mtpr_flat_core.h` | bit-identical | b9a9c03 | 20 |
| training | gradient w.r.t. coefficients: per-neighbor tables (§21), then regrouped so the inner work no longer scales with the radial basis size (§22) | `MLMTPR::AccumulateCombinationGradFlat` | §21 none; §22 round-off (~1e-14 relative) | 4cce528, 67e120d | 21, 22 |
| build | opt-in `./configure --avx`; objects depend on `make/config.mk` | `configure`, `Makefile` | bit-identical | 84c4b2c | 23, 27 |
| training | least-squares step (`LinOptimize`): weights evaluated once per equation instead of per matrix element, matrix filled row by row | `MTPR_trainer::AddToSLAE` | bit-identical | 5ee5d19 | 24 |
| training | gradient reuses the moments of the forward pass (`CalcEFSForGrad` cache) and skips the site-energy derivatives nobody reads; radial tables formed as in the forward pass | `basic_mlip.h`, `non_linear_regression.cpp`, `mtpr.cpp` | round-off (the table change); the cache itself none | 3638b94 | 25, 26 |
| training + inference | merged chain sweep, fused per-neighbor loops, column-wise gradient tables, four in-order sums at a time | `mtpr.cpp`, `src/mtpr_flat_core.h` | bit-identical | 9ded1c9 | 27 |
| GPU training | CUDA loss + gradient w.r.t. all coefficients (forward kernel keeping the moments per site, gradient kernel, level-scheduled chain with grouped sums); `mlp train --gpu=true`, one GPU process per GPU serving its share of the node's ranks | `src/gpu/mtpr_cuda_train.{h,cu}`, `src/gpu/mtpr_cuda_loss.{h,cpp}`, `non_linear_regression.cpp` | GPU vs CPU: gradient round-off (≤ 2e-14 relative), fits after 30 iterations ~1e-9 in the loss; CPU path bit-identical | 733d3ac, 277c495 | 29–31 |
| GPU training | least-squares steps (`LinOptimize`) on the GPU: per-site forward derivatives of the scalar moments, row assembly, weighted SYRK/GEMV kernels | `src/gpu/mtpr_cuda_train.cu`, `mtpr_trainer.cpp`, `src/gpu/slae_test_gpu.cpp` | GPU vs CPU system ≤ 1.4e-14 relative; fits as above; CPU path bit-identical | dbba477 | 32 |
| GPU inference | block-kernel variants (moments in shared memory or in a global slot per block, register caps), the fastest chosen at run time by timing the first force calls; levels 26–28 and level 24 on a K40 now run on the block kernel instead of the thread-per-site fallback | `src/gpu/mtpr_cuda.cu` | GPU vs CPU: round-off as before (thermo identical to 12 digits) | 0adb7d0 | 33 |
| CPU inference | moment chain summed per destination in registers, four destinations at a time (gather form, 8- or 5-byte terms); per-neighbor scratch 64-byte aligned | `src/mtpr_flat_core.h`, `MLMTPR::BuildFlatChain`, `CalcSiteEnergyDersFlat` | bit-identical (configure's builds; FMA builds: last bits) | f49c56e | 34 |

"Bit-identical" / "none" means the change leaves every result that was checked unchanged
to the last bit (energies, forces, stresses, gradients, fitted potentials: `parity_test`
gives 0.0, LAMMPS `%.17g` dumps and fitted `.mtp` files compare equal). So CPU inference is
still bit-identical to the original MLIP-3. Only the training gradient changed, at §22 and
§26, by round-off: about 1e-14 relative per gradient, which the optimizer and the linear
solves amplify over many iterations (fitted coefficients differed by up to 2.5 % after 100
iterations on the Pd set, §22). A fit is reproducible for a fixed number of MPI ranks;
changing the rank count moves it much more than any of these changes (§22). Magnetic
potentials keep the general loops everywhere.

### Where things stand

MD, Au/Cu slab of §12 (802 atoms, level-16-size MTP, ~35 neighbors per atom), timesteps/s:

| cores | MLIP-2 production | original MLIP-3 | now | now, `--avx` |
|---|---:|---:|---:|---:|
| 1 | 10.3 | 7.26 | 44.9 | 47.1 |
| 24 (1 node) | 220 | 155 | 920 | 961 |
| 48 (2 nodes) | 354–363 | 258 | 1141–1258 | 1225–1280 |

At 48 cores each rank has 16–17 atoms and the step is about half communication, so repeat
runs scatter by up to 10 %; the AVX difference there is within that scatter (§27). Thermo
output matches the original MLIP-3 and MLIP-2 in all printed digits at 1 rank (§18), and the
MLIP-3 versions match each other at 24 and 48 ranks too.

Training, level-24 C/N potential (`~/diamond/mtp24CN`: 581 basic moments, 36170 products in
the moment chain, 866 linear coefficients), 96 configurations of ~215 atoms, 48 ranks:

| | user's `my_mlip-3` (original code, icc + MKL) | §22 | now |
|---|---:|---:|---:|
| one BFGS iteration (~4.3 loss + gradient evaluations) | 38.1 s | 5.09 s | 3.21 s |
| one least-squares step | 27.0 s | 19.4 s | 10.1 s |

Iteration times are means over BFGS iterations 0–7 (only 8 ran with `my_mlip-3`; over 0–24
the §22 and current builds average 4.65 and 2.93 s, the numbers used in §26–§27); a
least-squares step is the gap between two rescaling trials.

One loss + gradient evaluation, 1 core: level-24 C/N 2.06 → 1.27 ms per atom (1.09 with
`--avx`), level-16 C/N 0.34 → 0.21, Pd 0.16 → 0.10 (§25 baseline → §27). On the full Pd
set (2578 configurations, 100 iterations, 48 cores) the original code took 784 s and §22
136 s; the later changes were not rerun end to end on it. A full level-24 fit like the
user's (476 configurations, ~450 iterations, 96 cores; 10–22 h with `my_mlip-3`) should now
take about an hour (estimate from the 96-configuration runs).

GPU vs CPU: the ratios of §12 were measured against MLIP-2 on the CPU, which the current CPU
code beats by 3.1–4.4× on the Au slab. On that system one A100 (2964 timesteps/s) is now
about 2.5× 48 cores, and 3 K40s (431) are slower than one node. Bulk systems were not
remeasured against the current CPU code.

### Switches and tests

- `MLMTPR::fast_site_energy = false` forces the general loops everywhere (the parity tests
  use it as the reference); `MLIP_LAMMPS_DIRECT=0` makes LAMMPS go through
  `Wrapper::Process()` instead of the direct path; `./configure --avx` and `--gpu=sm_XX`
  select the builds; `pair_style mlip ... gpu=true` selects the GPU at run time, and the
  `MLIP_GPU_*` variables tune it (§10; `MLIP_GPU_VARIANT` forces a block-kernel variant, §33).
  `pair_style mlip ... precision=fp32` evaluates the sites in FP32 (§39).
  `MLIP_FLAT_CHAIN=0` keeps the CPU moment chain as loops, `=5` stores its terms in 5 bytes (§37).
- `src/tools/parity_test.cpp`: CPU inference vs the general loop (expect 0.0).
  `src/tools/grad_parity_test.cpp`: training gradient vs the general loop (~1e-14).
  `src/gpu/parity_test_gpu.cpp`: GPU vs CPU. `mlp test`: 75 unit tests, including MTP fitting
  and loss-gradient tests.

### Open

- Training: the sweeps over the moment chain are about a third of an evaluation and have
  little exact headroom left (§27); `CalcBasisFuncsDers` and a division in `AddToSLAE`
  (§24); a BFGS iteration costs 4.3 evaluations, which only an optimizer change (changing
  the fits) would reduce (§25).
- GPU training (§29–§32, milestones M1–M3 of `gpu_training_handoff.md`): `mlp train --gpu=true`
  evaluates the loss, its gradient and the least-squares systems on the GPU. The full level-24 fit
  (476 configurations) takes 303 s on 1 H200 + 8 CPU cores against 1595 s on 96 E5 cores, with the
  same result up to the round-off spread of the CPU code itself (§31). BFGS evaluations are now three
  quarters of a GPU fit. Pre-existing, found on the way: the loss is normalized by the rank-padded
  configuration count, so fits depend on the rank count (§30); the printed loss includes a
  regularization term that depends on the trainer's state (§31). Not tested: 2 GPUs in one fit, the
  least-squares kernel on an A100 (compiled; its 160 KB fit the A100's limit).
- GPU block-kernel occupancy (§33): automatic variant choice, 1.3× (level 16) to 2–2.5× (levels
  24–26) and 4.6–5.8× (level 28) over the previous kernel on A100 / H200; ahead of lammps-mtp-kokkos
  everywhere except large potassium cells (H200, RTX 4500). Not yet measured: V100, several MPI ranks
  per GPU. The benchmark dashboard is not updated yet.
- GPU at level 24 (§28): the A100 runs the level-24 forward pass of MD ~55× an E5 core; the K40
  could not (shared memory) and was slower than one core — since §33 it runs the global variant. The training forward kernel of §29 computes
  the same forces ~3.7× faster than that inference kernel (different measurements); not tried for
  MD. Not rerun: 2× A100 MPI; the GPU vs CPU comparison of §12 for bulk systems.

---

## 1. Scope (agreed)

- **Inference only.** No training on GPU. The target is fast energy/force/stress
  evaluation for MD via LAMMPS. (Training was later sped up on the CPU, §21–§27.)
- **Plain MTP only** (non-magnetic `MLMTPR`). The magnetic-moment basis
  (`cfg_magnetic_basis_*`, the `M×M` loop) is out of scope; with magnetics off
  `M = 1` and that loop collapses.
- **1 GPU per MPI rank.** Each LAMMPS rank drives its own GPU on its local+ghost
  atoms (domain decomposition), same execution model as the mlip-2 `nbh` mode.
  Device selection: `cudaSetDevice(rank % deviceCount)`.
- **Separate GPU build target.** The existing CPU build stays untouched and must
  keep building on machines without CUDA. GPU code is opt-in.
- **Precision: FP64 throughout.** MTP forces need double precision; do not switch
  to float. Expect a meaningful but not enormous speedup vs FP32 ML workloads.
- **LAMMPS interface unchanged.** Reuse the interface at
  `../interface-lammps-mlip-2/` (the `MLIP_init / MLIP_calc_nbh / MLIP_calc_cfg /
  MLIP_finalize` extern-C functions). The GPU work lives *below* `CalcEFS`;
  LAMMPS never sees it. (In the end the MLIP-3 interface was used and is now bundled in
  `interface-lammps/`; the GPU and CPU direct paths add `CalcLammps` / `CalcEFSLammps`, §10, §19.)

---

## 2. Cluster environment

- **Claude Code runs on the login node** (has internet to the Anthropic API).
- **GPU is available on an interactive node** — grab one before building/testing
  kernels, e.g.:
  ```bash
  salloc --gres=gpu:1 --time=... --partition=...   # adjust to your cluster
  # then, on the interactive node:
  module load cuda/<version>                        # environment modules
  nvcc --version && nvidia-smi
  ```
- **CUDA is provided via environment modules** (`module load cuda/...`). Fill in
  the exact version/partition/account for your site.

> The build system is generated by `./configure` into `make/config.mk`, which
> sets `CXX`, `CXX_MPI`, `CPPFLAGS`, `CXXFLAGS`, `LDLIBS`, etc. See §6.

---

## 3. Where the computation lives (verified code map)

Inference call path:

```
LAMMPS pair_MLIP::compute()                 interface-lammps-mlip-2/.../pair_MLIP.cpp
  -> MLIP_calc_nbh / MLIP_calc_cfg          src/external/interface.cpp  (MLIP_CalcCfgForLammps)
       builds a Configuration + Neighborhoods from LAMMPS neighbor lists
  -> Wrapper::Process(cfg)                  src/wrapper.cpp:221
       -> p_mlip->CalcEFS(cfg)              src/basic_mlip.cpp:287
            for (Neighborhood& nbh : cfg.nbhs)   <-- THE HOT LOOP (basic_mlip.cpp:297)
                CalcSiteEnergyDers(nbh)           <-- per-atom work, MLMTPR: src/mtpr.cpp:832
            + force/stress scatter               basic_mlip.cpp:307-319
```

**The GPU target is the loop at `src/basic_mlip.cpp:297`.** Each iteration is
independent (site energy + its derivatives w.r.t. neighbor positions), so the
natural mapping is **one CUDA thread-block per neighborhood**, threads across
neighbors/basis functions.

### 3.1 Per-neighborhood algorithm (`MLMTPR::CalcSiteEnergyDers`, `src/mtpr.cpp:832`)

Non-magnetic simplification: `M = 1`, so the `ii/jj` loops at `mtpr.cpp:904-933`
vanish and the coefficient index at `mtpr.cpp:926` collapses to

```
idx = (type_central * C + type_outer) * K * R + mu * R + xi
```
where `C = species_count`, `K = radial_func_count`, `R = p_RadialBasis->size`
(number of Chebyshev polynomials), `mu = alpha_index_basic[i][0]`.

Steps per neighborhood:

1. **Moment accumulation** (`mtpr.cpp:873-973`): loop neighbors `j` × basic
   moments `i` (`alpha_index_basic_count`) × Chebyshev `xi` (`R`).
   - Radial basis values/ders from `p_RadialBasis->CalcDers(dist)` scaled by
     `scaling`.
   - Powers of distance / coordinates (`dist_powers_`, `coords_powers_`).
   - Accumulate `moment_vals[i]` and `moment_jacobian_(i, j, {0,1,2})`.
   This is the FLOP-dominant part.
2. **Non-elementary moments** (`mtpr.cpp:987-992`): contraction over
   `alpha_index_times` — a **sequential dependency chain**, keep it ordered.
3. **Site energy** (`mtpr.cpp:995-998`): `linear_coeffs(type_central)` plus a
   linear combination of `moment_vals[alpha_moment_mapping[i]]`.
4. **Backprop → forces** (`mtpr.cpp:1005-1032`): seed
   `site_energy_ders_wrt_moments_`, reverse the times-chain, then multiply by
   `moment_jacobian_` to produce `buff_site_energy_ders_[j]`.

Outputs consumed by the caller: `buff_site_energy_` (scalar) and
`buff_site_energy_ders_[j]` (Vector3 per neighbor), scattered to forces/stresses
at `basic_mlip.cpp:307-319`.

### 3.2 Read-only data to upload once (per potential, at init)

From `src/mtpr.h`:
- `regression_coeffs` (flat `std::vector<double>`; radial block size = `Rsize()`,
  linear block = `LinSize()`).
- `alpha_index_basic` (`int[·][4]`, count `alpha_index_basic_count`).
- `alpha_index_times` (`int[·][4]`, count `alpha_index_times_count`).
- `alpha_moment_mapping` (`int[·]`, count `alpha_scalar_moments`).
- Radial basis parameters (Chebyshev: `size`, `min_val`, cutoff, `scaling`).
- Scalars: `species_count (C)`, `radial_func_count (K)`, `RadialBasis->size (R)`,
  `alpha_moments_count`, `alpha_scalar_moments`.

### 3.3 Per-call data to upload (per `compute()`)

Ragged `Neighborhood` (`src/configuration.h:24`) must be **flattened to SoA**:
`count`, `my_type`, `my_ind`, and for each neighbor `inds`, `vecs` (x/y/z),
`dists`, `types`. Use a CSR-style offset array + padding so blocks read
coalesced.

---

## 4. Phased plan

Each phase is independently testable. Do them in order.

### Phase 1 — Flat CPU evaluator + numerical parity test  *(no GPU needed)*
Add an `MLMTPR`-derived evaluator that (a) flattens the neighborhood ragged
vectors and the coeff/index tables into contiguous SoA arrays and (b) recomputes
`CalcSiteEnergyDers` from those flat arrays with identical math. Prove it matches
the existing CPU `CalcEFS` to ~1e-12 on the self-test configs (see §5). **This is
the risky part** (data layout + exact numerical reproduction); locking it down
first makes the `.cu` kernel a near-transcription.

### Phase 2 — CUDA kernel
Translate the flat evaluator to a `__global__` kernel, one block per
neighborhood. Host wrapper: upload flat cfg → launch → download `site energy` +
`buff_site_energy_ders_`. Keep the force/stress scatter on the host at first
(simplest correct version). Verify parity again (§5).

### Phase 3 — LAMMPS integration + build target
GPU `MLMTPR` variant selected by a settings flag; `cudaSetDevice(rank % ndev)`;
new `make libinterface-gpu` (see §6); reuse the mlip-2 `pair_MLIP` unchanged.
Verify against a short CPU LAMMPS run (energies/forces per step).

### Phase 4 — Optimization
Coalesced loads; `regression_coeffs` / index tables in `__constant__` or shared
memory; move force scatter on-device with `atomicAdd`; CUDA streams to overlap
H2D/compute/D2H; tune block size vs typical `nbh.count`.
(Done — what was actually built is described in §10.)

---

## 5. Verification (parity against the CPU reference)

The existing CPU path is ground truth. Use it at every phase.

- **Harness:** `test/examples/03.calculate_efs` computes EFS on a set of configs.
  Run it with the CPU build and with the new evaluator/kernel, then diff
  energies, forces, and stresses.
- **Inputs:** self-test configs & coefficients in `test/self-test/` (e.g.
  `126cfgs1type.cfg`, `60small_cfgs_2type.cfg`, `2comp.cfgs`, plus the shipped
  `.mtp` coefficient files). Cover 1-species and multi-species.
- **Tolerance:** energies/forces should match to ~1e-10..1e-12 (double). Any
  larger discrepancy = a bug in the flattening or the moment/backprop order
  (especially the `alpha_index_times` chain, which must stay sequential).
- **Existing regression tests:** `test/autotest.sh` / `test/Makefile` — keep them
  green for the CPU build.

Recommended: add a dedicated unit test under `src/test_suite/` that calls both
the reference `CalcEFS` and the flat/GPU evaluator on the same `Configuration`
and asserts max abs/rel error on energy and every force component.

---

## 6. Build system changes

Current CPU flow (unchanged):
```bash
./configure [--compiler=gnu|intel] [--blas=...]   # writes make/config.mk
make libinterface                                  # -> lib/lib_mlip_interface.a
```
`make/config.mk` defines `CXX`, `CXX_MPI`, `CPPFLAGS`, `CXXFLAGS`, `LDLIBS`.
The interface library rule is in `Makefile` (`libinterface`, ~lines 96-119);
sources are gathered at lines 21-31.

To add GPU support without disturbing the CPU build:
1. **configure:** add a `--gpu` flag that, when set, writes into `make/config.mk`:
   - `CUDA = 1`, `NVCC = nvcc`, `NVCCFLAGS = -O3 -arch=sm_<XX> --std=c++14`
     (set `sm_XX` to the cluster GPU, e.g. `sm_80` for A100, `sm_90` for H100),
   - append `-lcudart` (and `-L$(CUDA_HOME)/lib64`) to `LDLIBS`.
2. **Makefile:** add a pattern rule to compile `.cu` with `$(NVCC)`, add a
   `libinterface-gpu` target that includes the `.cu` object(s) in the archive,
   guarded by `ifdef CUDA`. Keep `.cu` files isolated (e.g. `src/gpu/`) so the
   non-CUDA build never touches them.
3. **LAMMPS link:** the interface `.a` now pulls in CUDA runtime; ensure the
   LAMMPS `Makefile.lammps` for the mlip package adds `-lcudart -L<cuda>/lib64`
   (edit `../interface-lammps-mlip-2/LAMMPS/Makefile.lammps.template`).

> Confirm on the cluster: exact `-arch` for the GPU (`nvidia-smi` +
> `nvcc --list-gpu-arch`), CUDA module version, and host compiler `nvcc` uses
> (`-ccbin`).

---

## 7. Gotchas / correctness notes

- **No `throw` in device code.** The CPU version throws `MlipException` on bad
  species count (`mtpr.cpp:871`, `:894`). Do those checks on the host before
  launch.
- **No `std::vector::resize` inside the compute path.** The CPU code reallocates
  scratch (`moment_jacobian_`, `dist_powers_`, etc.) per neighborhood — on GPU
  pre-size everything to the max over the configuration.
- **`alpha_index_times` chain is order-dependent** — forward (`:987`) and reverse
  (`:1011`) passes must preserve iteration order. Do not parallelize across that
  index without respecting dependencies.
- **Ghost atoms:** neighborhoods for ghost atoms are empty (`nbh.count == 0`,
  see `interface.cpp:150`). Skip them.
- **Repulsive term** (`mtpr.cpp:976-983`) only fires for the
  `RBChebyshev_repuls` radial basis and `dist < min_val`; include it if that
  basis is used.
- **Force scatter races:** neighbors are shared between atoms; if scattering on
  device use `atomicAdd`, or do the scatter on host from per-neighborhood
  results (Phase 2 default).

---

## 8. Kickoff prompt for the cluster Claude session

Paste something like this into Claude Code on the login node:

> I'm implementing GPU (CUDA) inference for MLIP-3, plain MTP only, 1 GPU per MPI
> rank, as a separate build target, keeping the mlip-2 LAMMPS interface. Read
> `doc/gpu_cuda_inference.md` for the full plan and code map. I have an
> interactive GPU node available and CUDA via `module load`. Start with **Phase 1**:
> the flat CPU evaluator + a parity test against `CalcEFS` using
> `test/self-test/` configs. Build with `./configure && make libinterface` and
> verify before we touch CUDA.

---

## 9. Status checklist

- [x] Phase 1: flat CPU evaluator + parity test passing (~1e-12)
      — `src/gpu/mtpr_flat_core.h` + `mtpr_flat.h` + `parity_test.cpp` (since §18: `src/mtpr_flat_core.h`, `src/tools/parity_test.cpp`); **bit-exact (0.0)**
      vs `CalcEFS` on 1/2/3-species potentials incl. `RBChebyshev_repuls` (462 cfgs).
- [x] Phase 2: CUDA kernel, host-side scatter, parity passing on GPU
      — `src/gpu/mtpr_cuda.{h,cu}` + `parity_test_gpu.cpp`; A100 (sm_80) parity
      ~1e-13..1e-14 (FP64 round-off). One thread/site; per-site scratch, CSR SoA batch.
- [x] Phase 3: `libinterface-gpu` target + LAMMPS link + 1-GPU/rank device select
      — `./configure --gpu[=sm_XX]` writes CUDA vars to `make/config.mk`;
      `make libinterface-gpu` archives GPU objects + `-DMLIP_CUDA` wrapper.
      Runtime select: `pair_style mlip load_from=... gpu=true` → `MLMTPR_cuda`
      (`src/gpu/mtpr_cuda_pot.{h,cpp}`), `cudaSetDevice(rank % ndev)`.
      Verified in LAMMPS (serial, `../interface-lammps-mlip-3`, 1621-atom Cu, 20 MD
      steps): thermo identical to all printed digits vs CPU; 3.2x faster already.
      NOTE: serial-LAMMPS link needs MLIP's `mpi_stubs.cpp.o` weakened (done in
      `preinstall.sh` via `objcopy --weaken`) to avoid collision with LAMMPS STUBS.
- [x] Phase 4: optimization — see §10. LAMMPS (1 A100 vs 1 CPU core, level-16
      C/N MTP): 4097 atoms 1.23 s / 200 steps (Phase 3: 22.1 s, CPU: 283 s);
      thermo identical to 15 digits, forces/site energies agree to ~1e-13.
- [x] Kepler (K40) support + MPI multi-GPU — see §11. One CUDA 11.8 fat build
      (sm_35 + sm_80) runs on the K40 (`gpu` partition) and the A100s; MPI LAMMPS
      verified on 1–3 K40s per node and 6 K40s on 2 nodes (results = CPU MPI run).
- [ ] 2× A100 MPI run (cnode69 was busy).

---

## 10. Phase 4 design and performance notes

**Kernel** (`src/gpu/mtpr_cuda.cu`, `mtpr_block_kernel`): one thread block per site,
default 64 threads (`MLIP_GPU_TPB`).
- stage 0: neighbor geometry (rebuilt from positions, optional cutoff filter with
  order-preserving block compaction), radial functions per (mu, j) into shared memory;
- stage 1: one thread per basic moment, summing neighbors in the CPU order;
- stage 2: `alpha_index_times` chain *level-scheduled* (`build_chain_sched`): the
  chain is split into dependency levels (3 for a level-16 MTP); threads own distinct
  target moments and apply that target's terms in the original order, so results are
  bit-identical to the sequential chain. Validity is checked at upload; otherwise a
  serial chain on thread 0 is used (`MLIP_GPU_SERIAL_CHAIN=1` forces it);
- stage 3: one thread per neighbor recomputes the jacobian row on the fly (per-thread
  power tables) and contracts it with dE/dmoment — no `aib*count*3` jacobian scratch;
  forces are scattered with `atomicAdd` (last-bit run-to-run variation possible), the
  virial per site and reduced in fixed order by `mtpr_virial_reduce`.
- Fallback: the Phase 2 thread-per-site kernel (`MLIP_GPU_KERNEL=site`, or when a
  neighborhood exceeds shared memory / R > 32 / max power > 15).

**Data movement**: all device buffers and pinned host staging are persistent and
grow-only. "Positions mode": per call the host sends atom positions + types once and,
per neighbor, only an atom index (+ packed lattice shift for MLIP-built periodic
images) — 4–8 bytes instead of 40. Sites are submitted in chunks (~128 sites, max 16
chunks, `MLIP_GPU_CHUNKS`) that are copied on one stream and computed on 4 compute
streams while the host fills the next chunk. One D2H copy returns site energies,
per-atom forces and the virial.

**LAMMPS direct path**: if the `Wrapper` only does EFS with the GPU MTP (no ab initio,
fitting, sampling, selection, error checks, LOTF or cfg writing — `Wrapper::GpuDirect`),
`MLIP_CalcCfgForLammps` calls `MLMTPR_cuda::CalcLammps` with the raw LAMMPS full
neighbor list: no `Configuration`/`Neighborhood` is built; the per-site lists are
memcpy'd and the cutoff (`r < CutOff()`, same arithmetic as the interface) is applied on
the device. Site energies for `compute pe/atom` come from the GPU too (the regular
interface recomputes them on the CPU). `MLIP_GPU_DIRECT=0` disables it (testing).
Any other configuration goes through `Wrapper::Process` → `MLMTPR_cuda::CalcEFS`
(positions mode; explicit-vector GPU path if a neighbor vector is not a lattice
translate of the position difference).

**Measured** (A100-PCIE-40GB, cnode69; `bench/fitted16.mtp`: level-16, 2 species,
K=4, R=8, 130 basic moments, 969-term chain, 5 Å cutoff; LAMMPS serial, NVT 2800 K,
inputs in `bench/` and `bench/phase4/`):

| atoms | CPU, 1 core (s / 200 steps) | Phase 3 GPU | Phase 4 GPU | vs CPU | vs Phase 3 |
|------:|---------:|--------:|--------:|------:|------:|
|   513 |    35.6  |  14.7   |  0.274  | 130×  |  54×  |
|  1729 |   119.8  |  17.9   |  0.612  | 196×  |  29×  |
|  4097 |   283.4  |  22.1   |  1.228  | 231×  |  18×  |
| 13825 |  ~954 (20-step run ×10) |  –  |  3.95   | 241×  |   –   |

These are whole-MD-loop times. At 13825 atoms the MLIP pair part is ~7 ms/step and
LAMMPS's own CPU neighbor-list rebuilds dominate (62% of the loop with
`neighbor 0.3 bin`); `neighbor 1.0 bin` + `neigh_modify delay 0 every 1 check yes`
brings the loop to 2.34 s / 200 steps (pair time unchanged, 14 instead of 54 rebuilds).

Standalone (`src/gpu/bench_gpu.cpp`, `MLMTPR_cuda::CalcEFS` incl. host-side flattening
of MLIP neighborhoods): 4096 atoms 108.6 → ~3.6 ms/call, 13824 atoms 172 → ~11.4 ms/call;
in that path the host fill (~8 ns/neighbor) is the limit, the GPU work is hidden.

**Where the remaining time is**: single-launch kernel ≈ 0.58 µs/site (13824 sites:
8 ms), ~10% of A100 FP64 peak. Register-limited occupancy (~100 regs);
`__launch_bounds__` variants gained ≤ 6% (not adopted here; adopted with a run-time choice
among variants in §33, where they gain 1.3× at level 16). A further 2–4× needs an
algorithmic restructure (e.g. factor each basic moment into shared radial (mu, k) and
angular (ax, ay, az) parts per neighbor, transposed stage 1 with warp reductions).

**Tools**: `bin/parity_test_gpu <pot> <cfgs> [tol]` (per-neighbor and full CalcEFS
paths vs CPU; correct 2-species pair is `learned.mtp` + `2comp.cfgs`),
`bin/bench_gpu <pot> <cfg> [reps] [cpu_ref]`, `MLIP_GPU_TIMING=1` (per-call host
timing on stderr). Build them like the parity test, adding `-DMLIP_CUDA`, the CUDA
include dir and `-lcudart`. Nsight Compute counters are not permitted on cnode69
(`ERR_NVGPUCTRPERM`); Nsight Systems works.


## 11. Kepler K40 and MPI / multi-GPU (2026-10-04)

**Why CUDA 11.8**: the `gpu` partition (cnode61–67, 3× Tesla K40s each, driver 470 =
CUDA 11.4) needs sm_35 code. CUDA 12 (nvhpc/23.1) has no Kepler support; CUDA 11.8 is
the last toolkit with sm_35 and it also has sm_80, so one fat binary serves both
partitions (CUDA 11.x minor-version compatibility lets the 11.8 runtime run on driver
470; A100 driver is 12.4). Toolkit: conda env `cuda118`
(`conda create -n cuda118 -c nvidia/label/cuda-11.8.0 cuda-nvcc cuda-cudart-dev`;
all binaries need glibc <= 2.17).

**Code changes for Kepler**: double `atomicAdd` is sm_60+, so `atomic_add_f64` uses a
CAS loop on older GPUs; default block size is 160 on sm < 60 (Kepler's 16-blocks/SM cap
makes small blocks starve occupancy; 1.8x vs 64) and 128 otherwise (A100, ~7% vs 64).

**Build** (gcc-9; the MPI LAMMPS objects in `mylammps/src/Obj_mpi` were compiled with
gcc 11, so link LAMMPS-MPI under `module load devtoolset/11`):
```bash
source /etc/profile.d/modules.sh; module load compilers/gcc-9
export PATH=/beegfs/home/pmaslov/miniconda3/envs/cuda118/bin:$PATH
# serial library -> lmp_serial
./configure --no-mpi --blas=embedded --gpu=sm_35,sm_80 && make libinterface-gpu
# MPI library (Intel MPI 5.0.3, same MPI as lmp_mpi) -> lmp_mpi_gpu
module load mpi/impi-5.0.3
./configure --blas=embedded --gpu=sm_35,sm_80 && make libinterface-gpu
```
Both modes write `lib/lib_mlip_interface.a`; it now depends on `make/config.mk`, so a
reconfigure always rebuilds it (before, switching modes could silently leave the other
mode's archive). Copies kept in `../interface-lammps-mlip-3/lib_mlip_interface_{serial,mpi}_gpu.a`;
`LAMMPS/Makefile.lammps.template` links `libcudart` from the `cuda118` env. LAMMPS
binaries: `../interface-lammps-mlip-3/lmp_serial` and `lmp_mpi_gpu` (both CUDA 11.8).
Note `mylammps/lib/mlip/lib_mlip_interface.a` holds whichever library was linked last —
copy the matching one in (and `objcopy --weaken mpi_stubs.cpp.o` for serial) before
`make serial` / `make mpi`.

**GPU selection**: node-local rank (`MPI_Comm_split_type(MPI_COMM_TYPE_SHARED)`) mod
number of visible GPUs; if MLIP itself was built without MPI, the launcher's
`MPI_LOCALRANKID` / `OMPI_COMM_WORLD_LOCAL_RANK` / `MV2_COMM_WORLD_LOCAL_RANK` /
`SLURM_LOCALID` is used. Rank 0 prints the map, e.g.
`MLMTPR_cuda: rank 0 -> cnode61:GPU0/3, rank 1 -> cnode61:GPU1/3, ...`.
Run one MPI rank per GPU.

**Launching** (Intel MPI 5.0.3; Slurm has no PMI library for it here):
```bash
# one node, 3 K40s
srun -p gpu --gres=gpu:kepler:3 --ntasks=1 --cpus-per-task=12 bash -c \
  'mpiexec.hydra -bootstrap fork -n 3 lmp_mpi_gpu -in in.lammps'
# several nodes: Hydra must run on a compute node (the login node's hostname
# miptstorage.cluster does not resolve there) and uses ssh between nodes
salloc -p gpu -N 2 --ntasks-per-node=3 --gres=gpu:kepler:3 \
  ssh cnode61 'cd $PWD; I_MPI_FABRICS=shm:tcp mpiexec.hydra -bootstrap ssh \
     -hosts cnode61,cnode62 -ppn 3 -n 6 lmp_mpi_gpu -in in.lammps'
```
(`-bootstrap slurm` from the login node hangs.)

**Results** (`bench/k40/`, level-16 C/N MTP, NVT 2800 K, `neighbor 1.0 bin`, s / 100 steps):

| atoms | 1 K40 | 3 K40 (1 node) | 6 K40 (2 nodes) | 1 A100 |
|------:|------:|------:|------:|------:|
|  4097 |  5.39 |  1.88 |   –   |  0.38 |
| 13825 | 18.0  |  6.12 |  3.31 |  1.14 |

Single K40 ~= 1/15 of an A100 (FP64 1.4 vs 9.7 TFLOP/s, CAS atomics); vs one CPU core
of a K40 node a single K40 is ~45x (standalone 4096-atom benchmark).
Correctness: GPU vs CPU MPI runs at np = 1, 2, 3 (one node) and 6 (two nodes) give
identical thermo and forces / per-atom energies within ~4e-13 (the initial
structure differs between rank counts because `create_atoms random ... overlap`
depends on the decomposition, so each np is compared with a CPU run at the same np).

## 12. GPU vs CPU-MPI comparison (2026-10-04)

`bench/cpu_vs_gpu/`. CPU = production MLIP-2 LAMMPS (`/home/pmaslov/binaries/lmp_mpi_mlp_mc`,
Intel MPI 2020, `srun`) on `mpi` nodes (2× Xeon E5-2695 v2, 24 cores/node). GPU = MLIP-3
GPU build (`lmp_serial` / `lmp_mpi_gpu`). Both use a level-16 2-species MTP (130 basic
moments, 969-term chain, 5 Å). Timesteps/s (higher is better):

| system | CPU 1 core | CPU 12 | CPU 24 (1 node) | CPU 48 (2 nodes) | 1 K40 | 3 K40 | 6 K40 | 1 A100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Au/Cu slab, 802 atoms (`in.Au111`, 300 K) | 10.3 | 112 | 220 | 354 | 165 | 431 | – | 2964 |
| diamond C/N, 4097 atoms | 0.55 | – | 12.1 | 23.2 | 18.6 | 53.2 | – | 262 |
| diamond C/N, 13825 atoms | – | – | 3.83 | 7.49 | 5.56 | 16.3 | 30.2 | 87.5 |

- 1 K40 ≈ 18 E5-2695v2 cores on the 802-atom slab, ≈ 35–38 cores (1.5 nodes) on 4–14k
  atoms; 3 K40 (one gpu node) beat 48 cores on every system; 1 A100 ≈ 8–12× 48 cores.
- Same trajectory: MLIP-2 CPU and MLIP-3 GPU (K40 and A100) runs of `in.Au111` at 1 rank
  give identical thermo at step 300 (all printed digits); the `.mtp` files are shared.
- CPU 48-rank efficiency on 802 atoms is ~72% (Comm 28% in the production log) and
  further cores help little; the GPU per-step cost is latency-bound for small systems
  (K40: ~6 ms/step at 802 atoms).

## 13. Dynamics check: MSD of Au adatoms (2026-10-04)

`bench/msd/` (inputs, logs, dumps, `analyze_msd.py`, `state_msd.py`, `msd_cpu_vs_gpu.png`).
`in.Au111` from `/home/pmaslov/gold_mtp/md_mtp_clust_Au` (all-Au slab, 792 atoms) with
3 deposited Au adatoms, 500 K, 1 ns after deposition, seeds i = 1–4. CPU: MLIP-2 production
binary, 48 cores; GPU: MLIP-3, 3× K40 (371 vs 427 steps/s). First 50 ps discarded;
multi-origin lateral (xy) MSD, D = slope/4 over 20–200 ps (10⁻⁶ cm²/s, mean ± SEM over seeds):

| | CPU | GPU |
|---|---:|---:|
| lateral MSD per atom at 10 ps (Å²) | 5.72 | 5.61 |
| D per atom | 8.1 ± 1.9 | 10.5 ± 3.6 |
| D of the 3-atom centre of mass | 7.3 ± 1.6 | 8.0 ± 2.2 |
| state-resolved D, isolated adatoms (5–40 ps) | 13.3 ± 8.5 | 15.7 ± 3.3 |
| state-resolved D, bonded atoms (5–40 ps) | 11.1 ± 2.0 | 8.3 ± 1.5 |
| seeds where the trimer stays together | 2 of 4 | 1 of 4 |

No statistically significant difference (all within ~1σ). Seed-to-seed spread is dominated by
whether the trimer dissociates (intact trimer D ≈ 2–3, dispersed adatoms ≈ 8–19), so tighter
error bars need more seeds rather than longer runs.

## 14. Comparison with lammps-mtp-kokkos (RichardZJM, 2025-11) (2026-10-08)

`github.com/RichardZJM/lammps-mtp-kokkos` (MIT): LAMMPS-native `pair_style mtp/kk`
(thread-parallel, one thread per atom) and `mtp/small/kk` (block-parallel), FP64, whole MD
step on the GPU via Kokkos, both store the per-neighbor moment Jacobian in device memory
(hence its `chunksize` option), block variant level-schedules the chain in exactly 3 waves
with global atomics. Also GPU extrapolation grades (active learning). Built in
`/beegfs/home/pmaslov/mtp-kokkos-bench` (copy of mylammps 22 Jul 2025, Kokkos 4.6.2,
CUDA 11.8, CMake; the `pair_mtps*` files must sit in `src/`, not `src/KOKKOS/`, for CMake;
runtime needs `LD_LIBRARY_PATH=<cuda118>/lib`). Run with
`-k on g 1 -sf kk -pk kokkos newton on neigh half`, `chunksize 32768`.

Same inputs (`bench/vs_kokkos/`), 1× A100, level-16 C/N MTP, skin 1.0 Å; loop time (Pair):

| atoms | this work | mtp/kk (thread) | mtp/small/kk (block) | speed-up vs best |
|------:|---:|---:|---:|---:|
| 4097, 200 steps | 0.75 s (0.49) | 7.69 s (3.57) | 1.32 s (1.24) | 1.75× |
| 13825, 200 steps | 2.18 s (1.32) | 9.70 s (5.37) | 4.13 s (4.06) | 1.89× |
| 32769, 100 steps | 2.53 s (1.53) | 8.73 s (7.72) | 4.82 s (4.77) | 1.90× |
| 64001, 100 steps | 4.99 s (2.95) | 13.62 s (11.01) | 9.26 s (9.20) | 1.86× |
| Au slab 802, 2000 steps | 0.65 s (0.52) | 20.8 s (8.96) | 3.34 s (0.98) | 5.2× |

Step-0 energy and pressure identical (12 printed digits) for all. Their non-pair time is
~0 for bulk inputs (neighbor lists on GPU) while ours is ~40% of the loop (CPU neighbor
lists), yet our force kernel is ~3× faster (Pair 2.95 vs 9.20 s at 64k atoms). Combining
both — this kernel inside a Kokkos pair style — would give roughly 3× over mtp/small/kk.
On the Au slab their runs pay for non-Kokkos fixes (`nve/noforce`, `balance`, dynamic group)
syncing host/device every step. Not tested: their thread variant with chunks ≥ natoms at
64k atoms (VRAM ~30 GB), K40, their CPU `pair_style mtp`.

## 15. Streams / concurrency headroom (2026-10-08)

- Within one simulation, streams are essentially exhausted. In the LAMMPS direct path, varying
  the chunk count (= copy/compute stream overlap) changes the loop time by ≤ 6–10 % on the A100
  and < 1 % on the K40. Per force call: Au 802 atoms on the A100, 0.25 ms = 0.15 ms GPU wait +
  0.07 ms API submission; on the K40, 6.0 ms = 5.9 ms GPU. Steps are a strict dependency chain
  (forces → integrate → neighbor list), so there is nothing left to overlap. Small leftovers:
  2 chunks instead of the automatic 7 for ~800 atoms (−6 %), CUDA Graphs to cut the ~0.07 ms
  of launch/copy API overhead per step for small systems (estimated 10–20 % on the A100).
- Across independent simulations (ensembles/seeds), a small system leaves the A100 mostly
  idle. With CUDA MPS (user-startable inside the job:
  `export CUDA_MPS_PIPE_DIRECTORY=$TMPDIR/mps_pipe CUDA_MPS_LOG_DIRECTORY=$TMPDIR/mps_log;
  nvidia-cuda-mps-control -d`), 4 concurrent 802-atom runs on one A100 give 6200 aggregate
  steps/s vs 2920 for one run (2.1×); 8 runs give no further gain. Without MPS, concurrent
  processes time-slice and are slower than one run (0.64×). Not tested on the K40, where
  the kernel already keeps the GPU busy.

## 16. CPU-side headroom in the original MLIP-3 code (2026-10-10)

Single core (E5-2695 v2), level-16 MTP, `CalcEFS` (scratch code in `bench/cpu_opt/`):

| evaluator | 4096 atoms | vs MLMTPR |
|---|---:|---:|
| `MLMTPR::CalcSiteEnergyDers` (original) | 2720 ms | 1× |
| `MLMTPR_flat` (non-magnetic flat arrays, already in `src/gpu/`, bit-exact) | 1526 ms | 1.78× |
| flat + radial sums hoisted out of the basic-moment loop (per mu, not per moment) | 836 ms | 3.25× |

Energy identical, forces within 4e-14 (bit-exact if `/d` is kept instead of `*inv_d`).
Not applied to the repo yet. Other visible inefficiencies, unmeasured: magnetic accumulators
and Jacobians filled for non-magnetic potentials; `GetRBTypeString() == "..."` per neighbor;
per-site resize/zero of the stored Jacobian; `interface.cpp` rebuilding a `Configuration`
(per-neighbor `emplace_back`, `std::set` of ghosts) every step; `SiteEnergy()` recomputed
per atom when LAMMPS asks for per-atom energy (doubles the cost).

## 17. CPU side of a GPU run: several MPI ranks sharing one GPU (2026-10-10)

In a GPU run the remaining CPU work is LAMMPS's (neighbor lists, integration, comm). On the
A100 it is 34–62 % of a large run; on the K40 < 4 % (kernel-bound). Without touching code,
`lmp_mpi_gpu` with N ranks on ONE A100 under CUDA MPS parallelises that CPU work (all ranks
map to GPU 0). Loop time in s (C/N: 200 steps at 13825, 100 at 64001; Au: 2000 steps):

| ranks on 1 A100 | 13825, skin 1.0 | 13825, skin 0.3 | 64001, skin 1.0 | Au slab 802 |
|---|---:|---:|---:|---:|
| 1 (no MPS) | 2.31 | 3.93 | 4.91 | 0.67 |
| 2 (MPS) | 1.80 | 2.60 | 3.92 | 0.65 |
| 4 (MPS) | 1.57 | 1.98 | 3.42 | 0.65 |
| 8 (MPS) | 1.46 (1.6×) | 1.65 (2.4×) | 3.19 (1.5×) | 0.68 |

Launch: start MPS (see §15), then `mpiexec.hydra -bootstrap fork -n 8 lmp_mpi_gpu ...` in a
job with 8 CPUs and one GPU. No gain for the 802-atom slab (already latency-bound). The
installed binaries lack LAMMPS's OPENMP package, so threaded neighbor builds
(`-sf omp -pk omp N`) were not tested.

## 18. CPU fast path in `MLMTPR` (2026-10-10)

The headroom of §16 is now in the CPU code. `MLMTPR::CalcSiteEnergyDers` runs the flat core
(`src/mtpr_flat_core.h`, shared with the GPU fallback kernel) for non-magnetic
potentials with the `RBChebyshev` / `RBChebyshev_repuls` radial basis; magnetic potentials
and other bases keep the general loop. The radial part of a basic moment depends only on
(mu, k = ax+ay+az), so it is tabulated once per neighbor (K × max power entries) instead
of once per basic moment, with the divisions of the general loop kept, so results are
bit-identical. `MLMTPR::fast_site_energy = false` forces the general loop (the parity tests
use it as the reference). `MLMTPR_flat` is now only the table holder for the GPU code and
rejects potentials the flat evaluators do not cover.

Layout: the shared core moved from `src/gpu/` to `src/mtpr_flat_core.h` and the CPU parity
test to `src/tools/parity_test.cpp` (a standalone program, kept outside the directories the
Makefile compiles into the library), so `src/gpu/` holds only CUDA code and a build without
`--gpu` reads nothing from it. Build the test with
`g++ -O3 -std=c++11 -Iblas/cblas -Isrc src/tools/parity_test.cpp lib/lib_mlip_interface.a lib/lib_mlip_cblas.a -lgfortran -o bin/parity_test`
(serial library).

Fixed on the way: `mtpr_flat_radial` did not freeze the `RBChebyshev_repuls` basis at
`min_val` (values clamped, zero derivatives), so the flat and GPU paths were wrong for
pairs closer than `min_val`; `parity_test <pot> <cfgs> [tol] [scale]` now compresses the
configurations to reach that branch (the GPU parity test does not, so the GPU side of this
fix is verified only through the shared routine).

Checks: `parity_test` 0.0 on E, F and stress for the four pairs of §5 phase 1, PdAg at
scale 0.7 and 0.5, and `al_fe_mag`; `mlp test` 75/75 with an unchanged log;
`parity_test_gpu` on the A100 passes with the block and the `site` kernel (K40 not rerun).

Speed, 1 core, `CalcEFS`, 4096-atom C/N diamond, level 16: 2716 → 720 ms (3.78×).

LAMMPS, Au slab of §12 (802 atoms, `bench/cpu_vs_gpu/cpu_fast.sbatch`, `mpi` nodes, all
three binaries launched the same way with `srun`), timesteps/s:

| cores | MLIP-2 production | MLIP-3 before | MLIP-3 fast path | vs MLIP-2 | vs MLIP-3 before |
|---|---:|---:|---:|---:|---:|
| 1 | 10.3 | 7.26 | 25.7 | 2.5× | 3.5× |
| 24 (1 node) | 220 | 155 | 525 | 2.4× | 3.4× |
| 48 (2 nodes) | 363 | 258 | 770 | 2.1× | 3.0× |

Thermo output at 1 rank is identical in all printed digits for the three binaries. At 48
ranks Pair is still 65 % of the loop and Comm 27 % (16–17 atoms per rank). MLIP-3 before the
change was 30 % slower than MLIP-2 on this system.

## 19. LAMMPS interface: direct CPU path (2026-10-10)

A `perf` profile of the §18 binary on the Au slab (1 rank) gave 87 % in `mtpr_flat_site`,
5.5 % in `memset`, and about 5 % in the interface (`MLIP_CalcCfgForLammps`, malloc/free of
the per-step `Configuration` and its neighborhoods, the `std::set` of ghosts). On one rank
of a 48-rank run: kernel 47 %, MPI progress/wait about 40 %, memset 3 %, interface 2–3 %.

- `AnyLocalMLIP::CalcEFSLammps` (virtual, default "not provided") evaluates EFS straight from
  the LAMMPS neighbor list; `MLMTPR` implements it with `CalcEFSLammpsBySites`, which reuses
  one `Neighborhood` for all atoms and calls `CalcSiteEnergyDers`, so it also serves magnetic
  potentials and other radial bases. `MLIP_CalcCfgForLammps` takes it when the wrapper only
  calculates EFS (`Wrapper::EFSOnly()`: no ab initio, fitting, sampling, selection, error
  check, LOTF or cfg writing); everything else still goes through `Process()`.
  `MLIP_LAMMPS_DIRECT=0` forces `Process()` for testing. The GPU potential keeps its own
  `CalcLammps`.
- Per-atom energies come from the same pass (before, every site was evaluated a second time
  when LAMMPS asked for them) and are written at the atom index `ilist[ii]`.
- The `memset` was the zeroing of the moment Jacobian (130 × neighbors × 3 doubles per site)
  in the flat core; every entry is assigned exactly once, so the pass is gone.

Checks: a `%.17g` dump of forces and per-atom energies after 100 steps is byte-identical
between the direct path and `Process()`; `parity_test` 0.0 on the seven cases of §18;
`mlp test` 75/75 with an unchanged log; `parity_test_gpu` passes on the A100 (both kernels).

1 core, 4096-atom C/N diamond `CalcEFS`: 720 → 641 ms (4.25× over the original loop).
Au slab (`bench/cpu_vs_gpu/cpu_fast3.sbatch`), timesteps/s:

| cores | MLIP-2 production | §18 | §19 | §19 vs MLIP-2 |
|---|---:|---:|---:|---:|
| 1 | 10.3 | 25.7 | 29.2 | 2.8× |
| 24 (1 node) | 220 | 525 | 610 | 2.8× |
| 48 (2 nodes) | 358 | 776 | 862 | 2.4× |

Of the 1-rank gain (+14 %), about 9 % is the Jacobian zeroing and 4 % the interface.

## 20. Vectorized two-pass CPU kernel (2026-10-11)

`mtpr_flat_site` (`src/mtpr_flat_core.h`) is rearranged; every value is still obtained by
the same operations in the same order, so results stay bit-identical.

- All per-neighbor quantities (coordinate powers, radial functions, the radial table per
  (mu, k)) are stored as columns over the neighbors. Basic moments are the outer loop and
  neighbors the inner one, so the inner loops run over contiguous arrays and the compiler
  vectorizes them, including the divisions of the radial table.
- Moments are summed in neighbor order (products vectorized into a temporary, then a
  scalar sum), which keeps the reference rounding.
- The derivatives are accumulated in a second pass after the chain backpropagation, so the
  moment Jacobian (130 × neighbors × 3 doubles per site here) is no longer stored. The
  scratch is `mtpr_flat_nbr_scratch(P)` doubles per neighbor (65 for this potential); the
  GPU fallback kernel allocates the same.

What was tried (1 core, 4096-atom C/N diamond `CalcEFS`, prototypes in `bench/cpu_opt/twopass/`):

| variant | time |
|---|---:|
| §19 kernel | 638 ms |
| two passes, tables per neighbor (no stored Jacobian only) | 666 ms |
| two passes, tables as columns over neighbors | 478 ms |
| + radial table built column-wise (adopted) | 419 ms |
| adopted, `mtpr.cpp` compiled with `-mavx` | 394 ms |

Dropping the Jacobian alone does not help; the gain is from vectorization. The build still
uses plain `-O3` (SSE2) by default; AVX is opt-in with `./configure --avx` (§23).

Checks: `parity_test` 0.0 on the seven cases of §18; `mlp test` 75/75 with an unchanged log;
`parity_test_gpu` on the A100 passes with both kernels; the `%.17g` LAMMPS dump of forces
and per-atom energies is byte-identical to the §19 one on the direct and `Process()` paths.

Au slab (`bench/cpu_vs_gpu/cpu_fast4.sbatch`), timesteps/s:

| cores | MLIP-2 production | §19 | §20 | §20 vs MLIP-2 |
|---|---:|---:|---:|---:|
| 1 | 10.3 | 28.9 | 38.9 | 3.8× |
| 24 (1 node) | 220 | 610 | 798 | 3.6× |
| 48 (2 nodes) | 361 | 864 | 1029–1179 | 2.9–3.3× |

The two 48-rank runs differ by 15 % (the earlier builds repeated within 2 %); at 1.0–1.2 ms
per step and 16–17 atoms per rank the run is dominated by communication and its noise
(Pair is 55 % of the loop).

## 21. Training: gradient routine (2026-10-11)

Case: the Pd active-learning set (`bench/train_pd/`, copy of `/home/pmaslov/Pd_mtp/active`:
1 species, level-16-size MTP with 130 basic moments, 2578 configurations of 16/32/96 atoms),
`mlp train curr.mtp train.cfg --iteration_limit=100`.

Profile before (1 core, 150 configurations, 5 iterations): `MLMTPR::AccumulateCombinationGrad`
81 %, `CalcBasisFuncsDers` 6 %, `mtpr_flat_site` 3 %, `AddToSLAE` 2.5 %, `pow` 3 %. On one
rank of a 48-rank run of the full set the gradient routine is also about 80 %; the linear
solves, rescaling and selection are a few percent together.

Change (`src/mtpr.cpp`, non-magnetic potentials only, magnetic ones keep the general loop):
per neighbor, everything that does not depend on the basic moment is tabulated (radial
values and derivatives times 1/d^k per (k, xi), the coefficient-weighted ones per
(mu, k, xi), the radial sums per (mu, k)); the loop over the radial basis functions runs
over contiguous arrays, with one branch-free instance per combination of zero powers
(`GradRadialLoop`) so it vectorizes. Same operations in the same order: the fitted `.mtp`
is byte-identical.

| | before | after |
|---|---:|---:|
| 1 core, 150 cfgs, 5 iterations | 452 s | 254 s (1.78×) |
| 48 cores, full set, 100 iterations | 785 s | 405 s (1.94×) |

Checks: output potentials byte-identical in both runs; `mlp test` 75/75 with an unchanged
log (includes the MTPR fitting and loss-gradient tests); `parity_test` 0.0 on seven cases.

What limits the exact version: per (neighbor, basic moment, radial function) there is still
a division and three dependent additions, i.e. count × 130 × 8 inner iterations per site.
Regrouping the sums (contract the basic moments with the backpropagated derivatives first,
then one pass over the radial functions per neighbor) removes the factor of the radial
basis size, at the price of round-off-level differences in the gradient. Not done.

## 22. Training: regrouped gradient (2026-10-11)

`MLMTPR::AccumulateCombinationGradFlat` (`src/mtpr.cpp`) replaces the tabulated path of §21
for non-magnetic potentials (any radial basis); magnetic ones keep the general loop, and
`fast_site_energy = false` forces the general loop everywhere.

The general loop keeps, for every basic moment, its derivatives w.r.t. all radial
coefficients (neighbors × basic moments × radial basis size of work, plus the per-site
tables) and contracts them with the backpropagated derivatives at the end. Now:

1. tables as columns over the neighbors (as in §20) and a first pass giving the moments and
   the weighted sums of their position derivatives;
2. the chain: forward, backward, and the forward/backward passes of the force term, as before;
3. a second pass that contracts the basic moments, per neighbor and radial function index
   mu, into four numbers (and gives the site energy derivatives);
4. only those are multiplied by the R radial basis values and derivatives of the neighbor.

The inner work is neighbors × basic moments + neighbors × K × R instead of neighbors ×
basic moments × R. The summation order differs from the general loop, so gradients agree
to round-off, not bit for bit.

Checks: `src/tools/grad_parity_test.cpp` (random combination of energy, forces and stresses,
general loop vs regrouped): max relative difference 4e-16 … 3e-14 on five potential/cfg
pairs and the Pd potential, 0 for the magnetic pair; `mlp test` 75/75 with an unchanged log.

Pd set, 100 BFGS iterations (see §21 for the case):

| | original | §21 (bit-exact) | regrouped |
|---|---:|---:|---:|
| 1 core, 150 cfgs, 5 iterations | 452 s | 254 s | 127 s |
| 48 cores, full set | 784 s | 405 s | 136–142 s (5.6–5.8×) |
| 24 cores, full set | – | – | 284 s |

How much the fit changes (48 ranks, 100 iterations, final loss 0.00661316 vs 0.00661317
for the original code):

| compared with regrouped on 48 ranks | loss difference at iteration 50 / 70 / 99 | largest relative change of a linear coefficient |
|---|---|---:|
| same binary, 48 ranks again | 0 / 0 / 0 | 0 |
| original code, 48 ranks | 0 / 4e-8 / 2e-6 | 2.5 % |
| same binary, 24 ranks | 0 / 9e-7 / 1e-7 | 52 % |
| same binary, 47 ranks | 3e-3 / 3e-3 / 3e-3 | 55 % |

So a run is reproducible for a fixed rank count, the regrouping moves the result less than
going from 48 to 24 ranks does, and the trajectories separate only after about 60
iterations (round-off amplified by the optimizer and the linear solve at step 70). The
47-rank run already differs by 0.3 % in the loss at iteration 50; not investigated, and
not checked with the original code.

## 23. Opt-in AVX build (2026-10-15)

`./configure --avx` adds `-mavx` to `CXXFLAGS` (all C++ code; the embedded BLAS and the CUDA
objects are unchanged) and warns if the configuring host has no AVX. The binaries then need
AVX on every node that runs them. All objects now depend on `make/config.mk`, so any
reconfigure (`--avx`, `--gpu`, `--enable-debug`, ...) recompiles them; before, objects
built under the previous configuration were silently reused.

No FMA is generated (`-mavx` alone, and E5-2695 v2 has none), so the results do not change:
the `%a` dump of energies, forces and stresses from both the general loop and the fast path
is byte-identical between a plain and an `--avx` serial build on the seven cases of §18
plus `fitted16.mtp` + `diamond_512.cfg` and the Pd `curr.mtp` + `train150.cfg`;
`parity_test` 0.0; `mlp test` 75/75; the fitted `.mtp` of the Pd training run below is
byte-identical; LAMMPS thermo of the Au slab is identical at 1, 24 and 48 ranks.

Timings on E5-2695 v2 (scripts in `bench/avx/`, `bench/cpu_vs_gpu/cpu_avx.sbatch`; LAMMPS
binary `lmp_mpi_cpufast_avx` in interface-lammps-mlip-3):

| case | plain | `--avx` | change |
|---|---:|---:|---:|
| 4096-atom C/N diamond `CalcEFS`, 1 core (3 rounds) | 414 ms | 379–382 ms | +9 % |
| same system in LAMMPS, 1 rank, 20 steps (2 rounds) | 8.68 s | 8.15 s | +6 % |
| Pd training, 150 cfgs, 5 iterations, 1 core | 127.5 s | 123.6 s | +3 % |
| Au slab LAMMPS, 1 rank, steps/s (2 rounds) | 38.7–38.8 | 38.1–38.2 | −2 % |
| Au slab, 24 ranks | 795–798 | 781–787 | −1 % |
| Au slab, 48 ranks | 1310–1348 | 1345–1358 | +1–3 % (noise) |

The gain depends on the neighbor count: about 157 neighbors per atom in the diamond, 35 in
the Au slab. On the Au slab (1 rank, `perf stat`) the AVX build executes 13 % fewer
instructions in the same number of cycles (IPC 2.44 → 2.12), with no AVX/SSE transition
penalties (`OTHER_ASSISTS.AVX_TO_SSE` and `SSE_TO_AVX` both 0); `mtpr_flat_site` is 95 %
of the time in both builds. Ivy Bridge executes 256-bit loads and divisions as two 128-bit
halves, and with ~35 neighbors the vector loops are short, so the narrower instruction
stream buys nothing there. Hence opt-in: worth it for dense systems or long cutoffs, not
for the Au slab.

Update (§27): with the fused loops of §27, `--avx` gives +5 % on the Au slab too and 11–16 %
in training.


## 24. Training: least-squares step for the linear coefficients (2026-10-15)

Case: the user's level-24 C/N potential (`~/diamond/mtp24CN/init_mymlp/init.mtp`: 2 species,
581 basic moments, 36170 products in the moment chain, 864 scalar moments, so the SLAE has
n = 866), 96 of the 476 configurations of `train_short.cfg` (~215 atoms, ~91 neighbors per
atom), `bench/train_c24/`. Their own fits use `~/my_mlip-3` (upstream MLIP-3 plus their
type-weighting options, Intel compiler + MKL) on 96–144 cores and took 10–22 h.

48 ranks, before this change: one BFGS iteration 40 s with `my_mlip-3`, 5.35 s with this
code (§22; same loss values). `LinOptimize` (`mtpr_trainer.cpp`) runs at BFGS steps 25, 70,
100, 150, 250, 400, at the end, and six times per rescaling round (the user's fits had 1–6
rounds, i.e. about 20–25 calls per fit); it took 27 s with `my_mlip-3` and 20 s here, about
four BFGS iterations each. One-rank profile of a run dominated by it: `AddToSLAE` 27 %,
`pow` 35 % (the force weight `wgt_forces`, which calls `pow`, was evaluated inside the
n² × atoms × 3 loop), `CalcBasisFuncsDers` 30 %.

Change (`AddToSLAE`): weights are evaluated once per equation; the matrix is filled row by
row, over contiguous copies of the force components of blocks of 8 atoms, so the inner loop
is stride-1. Each element still receives the same terms, computed by the same operations, in
the same order, so the SLAE and the fitted potential are bit-identical.

Checks (serial, fitted `.mtp` compared byte for byte with the unchanged build): Pd 22 cfgs,
level-16 C/N 8 cfgs, `unlearned3.mtp` (pre-training, 85 rescaling trials), level-24 C/N
2 cfgs (40 rescaling trials) — all identical; `mlp test` 75/75; the 48-rank level-24 run
below gives a byte-identical `.mtp`.

| | before | after |
|---|---:|---:|
| level-24 C/N, 2 cfgs, 1 iteration + 40 rescaling trials, 1 core | 847 s | 399 s |
| one `LinOptimize`, 48 ranks, 96 cfgs | 20 s | 10 s |
| 30 iterations + 14 `LinOptimize`, 48 ranks, 96 cfgs | 425 s | 293 s |

Profile after: `CalcBasisFuncsDers` 66 %, `AddToSLAE` 21 % (now bound by the division in
`x*d/(d + fn*avef)`, kept for bit-exactness; with the default `norm_by_forces = 0` it is
`(x*0.1)/0.1`), `CalcEFSComponents` 5 %, `memset` 4 %. `CalcBasisFuncsDers` propagates the
derivatives w.r.t. all 91 × 3 neighbor coordinates through the 36170 products: 11 MB per
atom, streamed from L3/memory. In a full level-24 fit the least-squares steps are now about
10 % of the time (about 17 % before); the rest is the BFGS gradient.

Not done (left for later): neighbor-tiled `CalcBasisFuncsDers` (bit-exact, maybe 1.5–2× on
that part, about 3 % of a full fit); dropping the `(x*0.1)/0.1` division in `AddToSLAE`
(about 20 % of `LinOptimize`, but 1 ulp per term, so not bit-exact).

## 25. Training: profile of the BFGS gradient at level 24 (2026-10-15)

Driver `bench/grad24/grad_bench.cpp` times `NonLinearRegression::CalcObjectiveFunctionGrad`
(one loss + gradient evaluation, what each BFGS function evaluation does per rank); built with
`-g`, profiled with `perf`, samples mapped to source lines with the devtoolset-11 `addr2line`
(the system one cannot read gcc-9 debug info). Level-24 C/N potential, 4 configurations,
863 atoms, 90 neighbors per atom, 1 core:

| | ms per atom |
|---|---:|
| one evaluation (loss + gradient), level 24 | 2.06 |
| of which `CalcEFS` (`mtpr_flat_site`: energy, forces) | 0.57 |
| one evaluation, level-16 C/N, same configurations | 0.34 |

A BFGS iteration costs 4.3 evaluations (43 for 10 iterations, counted with a gdb breakpoint;
the line search alternates and reduces steps), which with 2 configurations per rank gives the
5.35 s per iteration seen at 48 ranks.

Share of one evaluation:

| part | share |
|---|---:|
| forward pass `mtpr_flat_site`: pass 2 (derivatives per neighbor) | 11 % |
| forward pass: pass 1 (tables, basic moments) | 7 % |
| forward pass: chain forward + backward | 10 % |
| gradient pass 2: P and its derivatives | 6 % |
| gradient pass 2: site-energy derivatives (gx, gy, gz) | 10 % |
| gradient pass 2: contractions acc0..acc3 | 10 % |
| gradient pass 1: basic moments | 4 % |
| gradient pass 1: weighted position derivatives | 10 % |
| gradient chain: forward + backward (energy) | 8 % |
| gradient chain: the three force-term sweeps | 16 % |
| tables, radial-coefficient pass, rest | ~8 % |

About 60 % is per (basic moment × neighbor) vector work and about 35 % the indirect scalar
sweeps over the 36170 products. The gradient routine recomputes what the forward pass already
had: tables, basic moments, chain forward and backward (~13 %), and the site-energy
derivatives (~10 %), which no training caller reads (`AccumulateEFSCombinationGrad` ignores
`buff_site_energy_ders_`; only the default `CalcSiteEnergyDers`, overridden by `MLMTPR`, does).

The chain of this potential is ordered (no operand is used before its last contribution;
multiplicities 1 for 46 % of the products, up to 12), so the forward sweeps can be merged and
forward-pass moments reused without changing any result.

Options (not done): (1) skip the site-energy derivatives in the training path, ~10 %, exact;
(2) reuse the moments and their energy derivatives from the forward pass (~80 KB per atom),
~13 %, exact if both kernels compute them identically; (3) merge the chain forward sweep with
the force-term forward sweep, a few %, exact; (4) fuse the per-neighbor loops of passes 1 and
2 and use `--avx`, perhaps 10–15 %. Together perhaps 1.5× per evaluation. The number of
evaluations per BFGS iteration is a property of the optimizer; changing it changes the fits.

## 26. Training: gradient without the forward-pass recomputation (2026-10-15)

Options 1 and 2 of §25:

1. `MLMTPR::AccumulateEFSCombinationGrad` (now virtual in `AnyLocalMLIP`) sets a training flag
   for its per-site calls; `AccumulateCombinationGradFlat` then skips the site energy and its
   derivatives w.r.t. the positions (nobody reads them there).
2. `AnyLocalMLIP::CalcEFSForGrad` (new virtual, default `CalcEFS`) is what
   `NonLinearRegression::AddLossGrad` calls before the gradient. In `MLMTPR` it runs `CalcEFS`
   while `CalcSiteEnergyDersFlat` copies each site's moments and their site-energy derivatives
   into a cache (2 × 4991 doubles per atom at level 24, ~17 MB per 215-atom configuration). The
   next `AccumulateEFSCombinationGrad` on the same configuration uses it instead of recomputing
   the basic moments, the chain forward pass and the backpropagation; each site is checked by
   neighbor count and first distance, and the cache is dropped after that call.

For 2 to be exact, the gradient routine now forms 1/dist^k and the radial parts exactly as
`mtpr_flat_site` (`1/(d·d·…)` and `/d`, previously `(1/d)·(1/d)·…` and `·(1/d)`): its moments are
then bit-identical to those of the forward pass and of the general loop. This one change moves
the gradient by round-off.

Checks: the gradient via (a) the base-class routine, (b) with the training flag and (c) with
flag and cache is bit-identical on 7 potential/configuration pairs (1079 configurations,
`bench/slae2/test/grad_paths.cpp`); relative difference to the general loop
(`grad_parity_test`) 4e-16 … 3e-14, as before; `mlp test` 75/75; MPI+CUDA build compiles.

| one loss + gradient evaluation, 1 core | before | after |
|---|---:|---:|
| level-24 C/N, ms per atom | 2.06 | 1.61 |
| level-16 C/N, ms per atom | 0.34 | 0.29 |
| Pd (level-16 size, 1 species), ms per atom | 0.16 | 0.13 |

Level-24 C/N, 96 configurations, 48 ranks, 30 iterations: BFGS iteration 4.64 → 3.68 s, whole
run (with 14 `LinOptimize`) 293 → 267 s; the loss agrees in all 8 printed digits over the 30
iterations, the fitted coefficients differ by up to 7e-4 relative.

## 27. Training and inference: merged sweep, fused loops, overlapped sums (2026-10-16)

Options 3 and 4 of §25, plus two more changes found in a new profile. Every change keeps
each value's operations and their order, so results are bit-identical to §26:

- **Merged force-term sweep** (`AccumulateCombinationGradFlat`). With the cached moments the
  chain forward pass is gone from training (so option 3 as stated no longer applied); instead
  the forward sweep of `dloss_dsenders` and the mixed sweep are one pass. Exact when every
  moment is complete before it is used as a factor; `Load` checks this (`chain_ordered_`) and
  the two separate passes are kept otherwise.
- **Fused per-neighbor loops**: gradient pass 1 (weighted position derivatives), gradient
  pass 2 in training (contractions acc0..acc3) and pass 2 of `mtpr_flat_site` (site-energy
  derivatives) are one loop per basic moment each, with the zero coordinate powers resolved at
  compile time (8 template instances), instead of 3–5 loops through temporary columns.
- **Column-wise tables in the gradient**: 1/dist^k and the radial parts are formed one column
  over the neighbors at a time, as in `mtpr_flat_site`, so the divisions vectorize (the §26
  per-neighbor version had raised the tables from 1.5 to 5 % of an evaluation).
- **Overlapped in-order sums**: the basic moments (`mtpr_flat_site` pass 1) and the gradient's
  weighted sums are summed over the neighbors in order, which bit-exactness requires and which
  makes each sum a chain of dependent additions; four moments are now summed in the same loop,
  each still in order, so the four chains overlap. `mtpr_flat_nbr_scratch` grows by 2 doubles
  per neighbor (CPU and the GPU fallback kernel size their scratch with it).

Checks: CPU parity (flat kernel vs general loop) 0.0 on 9 cases (incl. PdAg ×0.7/×0.5,
level-24 C/N, the magnetic pair); gradients (training, non-training, energy-only paths) and
fitted `.mtp` files (Pd, level-16 C/N, unlearned3, level-24 C/N) byte-identical to §26;
`mlp test` 75/75; A100 GPU parity passes with the block and the `site` kernels; LAMMPS
`%.17g` dumps of forces and per-atom energies and the thermo byte-identical to
`lmp_mpi_cpufast` (C/N diamond and Au fcc, 1 and 4 ranks, direct and `Process()` paths);
the 48-rank level-24 training run gives a byte-identical `.mtp`. Gradients of a `--avx`
build are byte-identical to the plain build.

One loss + gradient evaluation, 1 core, ms per atom (`bench/opt34/`):

| | §26 | merged sweep, fused gradient loops, column tables | + forward kernel, overlapped sums | + `--avx` |
|---|---:|---:|---:|---:|
| level-24 C/N | 1.61 | 1.35 | 1.27 | 1.09 |
| level-16 C/N | 0.29 | 0.23 | 0.21 | 0.17 |
| Pd | 0.13 | 0.11 | 0.10 | 0.09 |

Level-24 C/N, 96 configurations, 48 ranks, 30 iterations: BFGS iteration 3.68 → 2.93 s, run
267 → 239 s (plain build).

The forward kernel is also the LAMMPS kernel. Au slab, timesteps/s (`cpu_opt.sbatch`, binary
`lmp_mpi_cpufast_opt` in interface-lammps-mlip-3, thermo identical):

| cores | §20 (`lmp_mpi_cpufast`) | now |
|---|---:|---:|
| 1 | 39.0 | 44.9 (+15 %) |
| 24 | 788–796 | 920 (+16 %) |
| 48 | 1028–1107 | 1141–1192 (+8–11 %, noisy) |

`--avx` on top (`cpu_optx.sbatch`, `lmp_mpi_cpufast_opt_avx`, thermo identical): 1 core
44.8 → 47.1, 24 cores 914 → 961 timesteps/s (+5 %); 48 cores 1169–1258 vs 1225–1280 (noise).
With the fused loops AVX now pays on the Au slab as well (§23 had −2 % to +3 % there).

## 28. GPU inference at level 24; K40 parity after the CPU changes (2026-10-19)

`src/gpu/bench_gpu.cpp` against the serial CUDA build of 9ded1c9 (`bench/opt34/cuda2s`,
sm_35 + sm_80), script `bench/opt34/gpu_l24.sh`; GPU `CalcEFS` (flatten + kernel + scatter) vs one
CPU core, µs per atom:

| case | K40 block | K40 site | A100 block | A100 site |
|---|---:|---:|---:|---:|
| level-24 C/N, 4096-atom diamond (90 neighbors) | 1147 | 1147 | 8.95 | 73.6 |
| level-24 C/N, 13824-atom diamond | 1197 | 1197 | 9.02 | 32.9 |
| level-24 C/N, one 216-atom training configuration | 4011 | 4010 | 13.1 | 773 |
| level-16 C/N, 4096-atom diamond | 12.7 | 212 | 1.03 | 18.8 |

One E5-2695 v2 core takes ~500 µs/atom at level 24 and ~90 at level 16 (the K40 node's core:
539 and 92.5). On the A100: ~55× an E5 core at level 24, so one A100 ≈ 2.3 `mpi` nodes for the
force calculation. The A100 ran inside one of the user's GPU jobs (`srun --jobid --overlap`) while
that job kept the GPU ~60 % busy, so its times are upper bounds; the level-16 case is close to its
earlier unshared speed. Forces agree with the CPU to ~1e-13 everywhere.

On the K40 the block kernel cannot run at level 24: it keeps per site
`8·((4 + 2K)·cnt + 2·amc + 12)` bytes in shared memory, ~91 KB here, above the K40's 48 KB, so
every site falls back to the thread-per-site kernel and the GPU is 2× slower than one CPU core.
Level-24 MD therefore belongs on the CPU nodes or the A100, not the K40s. (Superseded by §33: the
global variants keep the moments out of shared memory and run level 24 on the K40 block kernel.)

K40 `parity_test_gpu` passes for `learned.mtp`, `PdAg_20g_str.mtp` and the level-24 C/N potential
with both kernels (worst 1.6e-12), the first K40 check since §18.

GPU training is handed off in `gpu_training_handoff.md` (A100 only; the gradient needs ~170 KB per
site, above the A100's ~163 KB shared memory, so part of it must live in global memory).

## 29. GPU training, milestone M1: loss gradient on the A100 (2026-10-19)

Brief: `gpu_training_handoff.md`. New, not yet wired into `mlp train`: `src/gpu/mtpr_cuda_train.{h,cu}`
(host API + kernels) and `src/gpu/grad_test_gpu.cpp` (GPU vs CPU check and timing). Non-magnetic MTP,
RBChebyshev[_repuls], FP64. Built outside the tree against the serial CUDA library of 9ded1c9
(`bench/gtrain/build.sh`; the Makefile does not compile the new `.cu` yet).

**API** (device counterpart of `CalcEFSForGrad` + `AccumulateEFSCombinationGrad`): the training set
is uploaded once (per neighbor: vector, distance, type, atom index); per evaluation
`mtpr_train_set_coeffs`, `mtpr_train_forward` (energies, forces and stresses back to the host, so the
residuals and weights can stay in the existing host code), then `mtpr_train_grad_begin / grad /
grad_end` with dLdE per configuration, dLdF per atom and dLdS per configuration, giving the gradient
summed over the set.

**Kernels.** Both are persistent (one block per site at a time, blocks loop over the sites) and
work in one array of dynamic shared memory whose regions are reused between phases.

- Forward: per-neighbor tables (x, y, z, 1/d, 1/d^k, radial functions per mu) → basic moments
  (a warp sums four moments at a time, lanes over the neighbors, a 6-shuffle butterfly) → chain
  forward → site energy → chain backward → the moments and their energy derivatives are stored per
  site in global memory (8.2 GB for the 476-configuration set at level 24) → derivatives w.r.t. the
  neighbor vectors, per (piece of ≤ 32 basic moments with the same mu) × (tile of 32 neighbors), with
  partial sums in a per-block global scratch. Forces and stresses are then summed in fixed order by
  two small kernels (no atomics).
- Gradient (`AccumulateCombinationGradFlat` on the device): tables with the derivative weights
  w_j = dLdF[centre] − dLdF[j] + dLdS·v_j → pass 1 (dloss_dsenders of the basic moments, as the
  moments) → chain: forward sweep of dloss_dsenders, then one backward sweep of dloss_dmom that also
  forms the mixed term (dm[x] += c·(ds[o]·sed[w] + dm[w]·mv[o]) per product in which x is a factor;
  valid because every factor is complete before use, which `mtpr_train_create` checks) → linear
  coefficients → pass 2 (contractions a0..a3 per piece and neighbor) → pass 3 (radial coefficients,
  a warp per (mu, xi)). Each block adds into its own slot of a global gradient array; a last kernel
  sums the slots in fixed order.
- Chain sweeps are level-scheduled (3 forward + 3 backward levels at level 24). A target's entries
  are summed by a group of g lanes (g per level, the largest power of two ≤ the mean entries per
  target, ≤ 32) and reduced with shuffles; this matters for the backward level onto the 581 basic
  moments, which has 56802 entries and up to 1397 for one target. Entries are packed in 8 bytes.
- Shared memory at level 24: the forward kernel needs 2·4991 doubles (79.9 KB, 2 blocks per SM);
  the gradient kernel keeps dloss_dsenders, dloss_dmom and a copy of the moments and their
  derivatives, 4·4991 doubles = 159.7 KB (1 block of 512 threads per SM), or reads the latter two from
  global memory with 79.9 KB (2 blocks per SM). The tables are rebuilt after the chain instead of
  being kept. On a device whose shared memory is too small the kernels can run from a global-memory
  workspace (`MLIP_GPU_TRAIN_WS=global`; used to check level 24 on the K40).
- Not bit-identical to the CPU: chain sums in a different order, butterfly sums over the neighbors,
  FMA contraction, `·(1/d)` instead of `/d`. Repeated GPU evaluations are bit-identical.

**Correctness** (`grad_test_gpu <pot> <cfgs>`: random energy, force and stress weights per
configuration as in `bench/opt34/grad_dump.cpp`, gradient summed over the configurations, compared with
the CPU fast path; max |GPU − CPU| / max |CPU|):

| potential, configurations | device | gradient | forces | stresses |
|---|---|---:|---:|---:|
| level-24 C/N `init.mtp`, `sub4.cfg` (863 atoms) | A100 | 2.0e-14 | 1.2e-14 | 6.7e-14 |
| level-24 C/N, same, global-memory workspace | K40 | 2.0e-14 | 1.2e-14 | 6.7e-14 |
| level-16 C/N `cn16.mtp`, `cn8.cfg` | A100, K40 | 8.2e-15, 8.5e-15 | 8.4e-15 | 4.7e-14 |
| `PdAg_20g_str.mtp` (3 species, RBChebyshev_repuls), `20g_Selected.cfgs` | A100, K40 | 7.2e-16, 5.4e-16 | 1.1e-15 | 2.0e-15 |
| Pd `curr.mtp`, `train150.cfg` | A100, K40 | 1.3e-14, 1.4e-14 | 1.6e-15 | 5.1e-15 |
| `learned.mtp` + `2comp.cfgs`, `trained.mtp` + `126cfgs1type.cfg`, `unlearned3.mtp` + `20g_Selected.cfgs` | K40 | ≤ 4.6e-15 | ≤ 1.6e-15 | ≤ 2.9e-15 |

The acceptance threshold of the brief (1e-11) is met with three orders of magnitude to spare; the
worst single component (among those above 1e-6 of the largest) differs by ≤ 3.4e-13 relative.

**Timing**, A100-PCIE-40GB (`cnode69`), inside one of the user's jobs (`srun --overlap`; that job had
the GPU ~56 % busy when the run started, so these are upper bounds). One evaluation = forward (incl.
the copy of energies, forces and stresses to the host) + gradient (incl. the upload of the weights and
the copy of the gradient), µs per atom:

| case | forward | gradient | total | one CPU core | GPU / core |
|---|---:|---:|---:|---:|---:|
| level 24, `sub96.cfg` (96 cfgs, 20.6k atoms) | 2.37 | 3.87 | 6.24 | 1270 (E5-2695 v2, §27) | 200× |
| level 24, full `train_short.cfg` (476 cfgs, 102k atoms) | 2.43 | 3.93 | 6.36 | 750 (EPYC 7713 of cnode69, on `sub4.cfg`) | 118× |
| level-16 C/N, `sub96.cfg` | 0.48 | 0.78 | 1.26 | 210 (E5, §27) | 170× |
| Pd, `train150.cfg` (36 neighbors per atom) | 0.39 | 0.66 | 1.05 | 100 (E5, §27) | 95× |

The full set takes 0.65 s per evaluation. Kernel variants at level 24 on `sub96.cfg` (µs per atom;
single runs on a shared GPU, so differences of a few percent are not significant):

| variant | forward | gradient | total |
|---|---:|---:|---:|
| default: 512 threads; gradient with the moments in shared memory, 1 block per SM | 2.37 | 3.87 | 6.24 |
| 1024 threads | 2.54 | 3.79 | 6.33 |
| forward also compiled for 1 block per SM (128 registers) | 3.27 | 3.91 | 7.18 |
| moments read from global memory, 2 blocks per SM, 512 threads (64 registers) | 2.45 | 4.16 | 6.61 |
| same, 256 threads | 3.58 | 4.66 | 8.25 |
| pieces of 16 / 64 basic moments | 2.45 / 2.33 | 4.18 / 3.87 | 6.63 / 6.20 |

Share of block time (default, level 24): forward — moments 18 %, chain forward 20 %, chain backward
28 %, position derivatives 28 %, rest 7 %; gradient — pass 1 26 %, chain forward 16 %, chain backward
28 %, pass 2 23 %, rest 7 %. The chain sweeps are now about half of both kernels.

The training forward kernel computes the same forces as the inference block kernel of §10, which
needed 8.95 µs/atom for level 24 in §28 (a different measurement: 4096-atom diamond, including the
host-side flattening); its design (larger blocks, grouped chain sums, warp-per-moment passes) might
also speed up level-24 MD. Not tried.

**Decision gate.** The brief asked for ≤ ~30 µs per atom (one A100 ≥ 1.5–2 CPU nodes); measured 6.4,
so one A100 does a level-24 loss + gradient evaluation as fast as ~200 E5-2695 v2 cores (~8 `mpi`
nodes), counting the CPU at its single-core speed (the 48-rank runs are slower per core than that). Estimate, not
measured: a BFGS iteration on the 96-configuration set (4.3 evaluations) would take ~0.6 s plus host
work, against 3.21 s on 48 ranks. With the gradient this cheap, `LinOptimize` (CPU; ~2400 core-seconds
per call on the full set, extrapolated from the 96-configuration runs; 20–25 calls per fit) will
dominate a GPU fit unless the job has many CPU cores or it is ported (M3).

Not done in M1: integration into `mlp train` (M2); batching of the training set when the
per-site cache (80 KB per atom at level 24) does not fit in GPU memory; 2 GPUs; the Makefile rule.

## 30. GPU training, milestone M2: `mlp train --gpu=true` (2026-10-19)

The kernels of §29 now evaluate the loss and its gradient inside `mlp train`. Opt-in:
`mlp train pot.mtp train.cfg --gpu=true` (trainer setting `gpu`; CUDA builds; ignored with a warning
otherwise). BFGS, the `MPI_Reduce` of the loss and gradient, and `LinOptimize` are unchanged.

**How it works** (`src/gpu/mtpr_cuda_loss.{h,cpp}`, called from
`NonLinearRegression::CalcObjectiveFunctionGrad`):

- The ranks of a node are split into one group per GPU (node-local rank mod number of GPUs). The
  group's first rank, its leader, gathers the group's configurations once (neighbor vectors,
  distances, types, indices) and keeps them on its GPU.
- Per evaluation the leader runs the forward kernel and scatters each rank its configurations'
  energies, forces and stresses (`MPI_Scatterv`); every rank forms the loss, its derivatives and the
  penalty with the CPU path's own code (`AddLossDers`, split out of `AddLossGrad` without changing
  its arithmetic); the derivatives go back (`MPI_Gatherv`) and the leader adds the GPU gradient of the
  whole group to its `loss_grad_`. The other ranks contribute only their penalty gradients, so the
  trainer's `MPI_Reduce` gives the same sums as before.
- So all the job's cores still do `LinOptimize`, the GPU gets one large batch per evaluation instead of
  one per rank, and changes to the loss weights on the host apply to the GPU path too.
- Set up at the first evaluation and again if the training set or the potential's structure changes;
  the coefficients, `scaling` (changed by `Rescale`) and the radial basis range (mindist update) are
  sent each evaluation. Each rank keeps a copy of its configurations without neighbor lists for the
  computed energies, forces and stresses.
- Falls back to the CPU, per group and with a warning: no GPU on the node, a site too large for the
  device's shared memory (the K40 at level 24), not enough free GPU memory (the per-site cache needs
  80 KB per atom at level 24), or a potential the kernels do not cover (magnetic, other radial basis).
- `MLIP_GPU_TRAIN_TIMING=1` prints the parts of each evaluation (rank 0, stderr).

Other changes: `MLMTPR::GetFlatPot` (public; the flat tables, now also used by `MLMTPR_flat`),
`mtpr_train_set_coeffs` takes the flat potential (coefficients plus scaling and radial range),
`mtpr_train_upload_set` checks the free GPU memory, Makefile rules for the two new GPU objects, `--gpu`
in the `mlp train` help.

**CPU path unchanged.** Fitted `.mtp` files byte-identical between HEAD and the working tree (serial
builds: Pd 20 iterations, level-16 C/N 20, `unlearned3` 10, level-24 C/N 5); level-24 C/N on
`sub96.cfg`, 48 ranks, 30 iterations: `.mtp` byte-identical to the 9ded1c9 run of §27; `mlp test` 75/75;
GPU inference parity (`parity_test_gpu`, K40) passes for `learned.mtp`, `PdAg_20g_str.mtp`, level-16 C/N.

**GPU path vs CPU**, 30 iterations each (the closing `LinOptimize` + `Rescale` included where noted).
"Loss lines" compares the 30 printed `BFGS iter` values (6 digits); "final loss" is the loss of the
fitted potentials at full precision (`bench/m2/loss_eval`).

| case | ranks, GPUs | loss lines | final loss (rel.) | coefficients (rel., max / median) |
|---|---|---|---|---|
| Pd `curr.mtp`, `train150.cfg` | 12, 3 K40 | all equal | 8.6e-10 | 1.3e-4 / 1.3e-7 |
| level-16 C/N `cn16.mtp`, `sub96.cfg` | 12, 3 K40 | all equal | 1.6e-9 | 4.0e-4 / 4.3e-10 |
| same | 5, 3 K40 (vs CPU, 5 ranks) | all equal | 4.8e-9 | 3.3e-3 / 3.6e-9 |
| same | 24 on 2 nodes, 6 K40 | all equal | 5.4e-10 | 2.0e-3 / 6.6e-10 |
| same, serial build (no MPI), 10 iterations | 1, 1 K40 | all equal | | |
| level-24 C/N `init.mtp`, `sub96.cfg`, global-memory workspace | 12, 3 K40 (vs CPU, 48 ranks) | all equal | 3.4e-9 | 4.3e-4 / 3.9e-7 |
| level-24 C/N `init.mtp`, `sub96.cfg` | 4, 1 A100 (vs CPU, 48 ranks) | all equal | (run stopped after BFGS) | |

Repeated GPU fits are byte-identical (Pd, 12 ranks, three runs with `mpiexec.hydra`). A run started
with `srun` (PMI2) instead gives coefficients differing by ~1e-12 relative; so does the CPU path, since
Intel MPI then reduces in another order.

Fallback: the level-24 potential on the K40 node without `MLIP_GPU_TRAIN_WS=global` prints one warning
per GPU ("a site needs 79856 bytes of shared memory, the device has 49152") and trains on the CPU.
Two-node runs on the `gpu` partition need `I_MPI_FABRICS=shm:tcp` (with the default DAPL fabric the
Intel MPI start-up hangs between those nodes); MPI start-up over TCP took ~1 min there.

**Time per BFGS iteration** (mean over iterations 1–24, from the stamped logs):

| case | CPU | GPU |
|---|---:|---:|
| Pd, `train150.cfg`, 12 ranks of a K40 node | 0.418 s | 0.212 s (3 K40) |
| level-16 C/N, `sub96.cfg`, 12 ranks of a K40 node | 1.847 s | 0.560 s (3 K40) |
| same, 5 ranks | 4.514 s | 0.695 s (3 K40) |
| same, 24 ranks on 2 K40 nodes | – | 0.298 s (6 K40) |
| level-24 C/N, `sub96.cfg` | 2.91 s (48 E5 cores, §27 run) | 0.83 s (1 A100 + 4 ranks) |

The A100 run (inside one of the user's 4-CPU jobs, GPU ~58 % busy with it, so upper bounds; stopped
after the 30 BFGS iterations): an evaluation takes 138 ms (forward 48–58 ms including the scatter, loss
on the host 0.5 ms, gradient 78–99 ms including the gather), 6.7 µs per atom, against 0.56 s on 48
cores (4.1×); a BFGS iteration has 5.2 evaluations here, which take 0.72 of its 0.83 s, the rest is the
BFGS update and saving the potential. The `LinOptimize` at iteration 25 took 78 s on the job's 4 shared
cores (14 s on 48 cores), longer than the 25 BFGS iterations before it (20 s).

**Rank count and the loss scale (pre-existing, CPU and GPU alike).** `MPI_LoadCfgs` pads every rank
to the same number of configurations with empty ones, and `NonLinOptimize` divides the loss and the
gradient by the padded total. With 96 configurations on 5 ranks that is 100: the loss at iteration 0 is
69.3065 instead of 72.1943 (×0.96), and BFGS follows another path (after 30 iterations the loss,
renormalized to 96 configurations, is 1.7 % higher; GPU and CPU at 5 ranks agree with each other). This explains the unexplained 0.3 % of the
47-rank Pd fit in §22: 2578 configurations pad to 2585 on 47 ranks (×0.9973) but to 2592 on both 24 and
48 ranks, which is why 24 and 48 ranks agreed and 47 did not. Not changed here (it changes CPU fits); the
fix would be to divide by the number of non-empty configurations.

**Fixes after review (2026-10-19, after 733d3ac).** (1) `MtprCudaLoss` re-gathered the
configurations only when the training-set vector's address or size changed, and the loss weights
read the selection state (`fitting_items`) from copies made at that setup; configurations replaced
or moved in place, or reselected, were then evaluated stale. Now every evaluation compares a
fingerprint of each rank's set (sizes, lattices, cutoff, types, positions, neighbor counts; O(atoms))
and re-syncs `fitting_items` from the originals. `bench/m2/stale_test` (level-16 C/N, `cn8.cfg`,
`select_factor` 0.5, GPU vs CPU on the changed set): with 733d3ac the loss differed by 14 % after
replacing one configuration and moving another's atoms, and by 4.4 % after flipping the selection
state; now by 2e-15 and 3e-15. (2) The shared-memory check ignored the forward kernel's static
256 bytes, and a failing kernel attribute aborted the run; the check now counts each kernel's static
shared memory (`cudaFuncGetAttributes`) and such failures fall back to the CPU. Level 24 on the K40
with `MLIP_GPU_TRAIN_SHMEM=79900` (new testing knob: assumed per-block limit) is rejected with
"needs 80112 bytes" (79856 + 256); with 200000 the attribute fails and the GPU path is declined
instead of aborting. The 30-iteration Pd and level-16 GPU fits are byte-identical to before.

**Next (M3).** A full level-24 fit (476 configurations, ~450 iterations) on 1–2 A100s. Estimate, not
measured: ~5 evaluations × 0.65 s per iteration ≈ 25 min of GPU time on one A100, half on two; the
20–25 `LinOptimize` calls (~2400 E5 core-seconds each, extrapolated) need many cores in the same job,
e.g. ~10 min in total on 64 cores of `cnode69`, otherwise they dominate. Not tested: 2 A100s
(both are usually busy), the whole fit including the closing least-squares steps on the A100.

## 31. GPU training, milestone M3: full level-24 fit (2026-10-20)

The full fit of `gpu_training_handoff.md`: level-24 C/N `bench/train_c24/init.mtp` on all of
`train_short.cfg` (476 configurations, 102134 atoms), default `mlp train` settings, run to
convergence. Both runs pad the set to 480 configurations (§30), so they minimize the same loss.

- CPU reference: 96 ranks on 4 `mpi` nodes (E5-2695 v2; the user's usual setup), CPU path of 733d3ac
  (`bench/m3/m3_cpu.sbatch`, log `bench/m3/log_cpu`).
- GPU: `mlp train --gpu=true` on 1 H200 NVL + 48 ranks (AMD EPYC 9554) on the user's other cluster
  (`calc`, partition `AMD9554-H200NVL-common`, node node211-02), working tree after the review fixes
  of §30, built there with gcc 11.5, Intel MPI 2021.17, MKL 2025.3 and CUDA 12.9
  (`bench/m3/calc/`: `env.sh`, `build.sh`, `m3_h200.sh`, logs). The A100 on `cnode69` was not
  free for a 48-core job (another user's 120-core job on the node), and a pending 48-core GPU job
  kept the user's melt jobs off both idle A100s, so it was cancelled.

**H200 check first** (`grad_test_gpu`, GPU otherwise idle): gradient vs CPU 2.0e-14 (level 24) and
8.3e-15 (level 16), repeated evaluations bit-identical. Level 24, µs per atom per evaluation:
3.10 with the defaults, 2.67 with the moments read from global memory and 2 blocks per SM
(`MLIP_GPU_TRAIN_MS=0 MLIP_GPU_TRAIN_BPS=2,2`; on the A100 this variant was slower, §29), 2.73 with
1024 threads; full set 3.09 (0.32 s per evaluation); level 16 0.61. One H200 is ~190× a core of
its node (576 µs/atom) and ~410× an E5 core (1270). The M3 run used the 2-blocks variant.
Since a1eacde the 2-blocks variant is the default on sm_9x (§38); every H200 fit before that set it by
environment variables.

| full fit | CPU, 96 E5 cores | 1 H200 + 48 EPYC cores |
|---|---:|---:|
| total wall time | 1595 s (26.6 min) | 604 s (10.1 min) |
| BFGS iterations (both stop on "small decrease in 50 iterations") | 250 | 250 |
| time in BFGS iterations | 1142 s (median 4.15 s per iteration) | 230 s (0.83 s) |
| least-squares steps at iterations 25, 70, 100, 150 | 107 s | 91 s |
| after BFGS: least squares + 2 rescaling rounds (12 trials), error report, selection | 340 s | 281 s |
| loss at the last BFGS iteration | 0.24634193 | 0.24634145 |

The H200 run made 830 evaluations (3.3 per iteration), each 273 ms (forward 114 ms, gradient 159 ms,
loss on the host 0.1 ms): 227 of the 230 s. So the BFGS part is 5.0× faster than on 96 cores and
the whole fit 2.6×; the least-squares steps, now on 48 faster cores, are 62 % of the GPU run. A second
GPU or a GPU least-squares step would shorten the BFGS part or the rest, respectively.

**Same fit?** The printed BFGS losses are identical to iteration 44 and then differ in the 8th digit
(4e-8 up to iteration 200, 1.9e-6 at iteration 249). The final potentials, after the closing
least-squares and rescaling steps, differ more (median relative coefficient difference 1.3e-3, the
worst weakly determined ones up to 49 %), but fit equally well:

| training errors of the fitted potential | CPU | H200 |
|---|---:|---:|
| energy per atom, RMS | 4.33963 meV | 4.34020 meV |
| forces, RMS | 0.332649 eV/Å | 0.332677 eV/Å |
| stresses, RMS | 15.2709 | 15.2744 |

The CPU code alone moves as much when only the rank count changes: the same fit on 48 CPU ranks
(2 `mpi` nodes, 3124 s; `bench/m3/log_cpu48`) also first differs from the 96-rank run at iteration
45, ends 4.8e-6 away in the last BFGS loss (the H200 run: 1.9e-6), and its final coefficients differ
from the 96-rank ones by a median 1.9e-3 and at most 52 % (H200: 1.3e-3 and 49 %); its training
errors are 4.34014 meV, 0.332618 eV/Å and 15.2757. So the GPU fit agrees with the CPU fit as well as
two CPU runs with different rank counts agree with each other.

**The printed loss depends on the trainer's state (pre-existing).** `MLMTPR::AddPenaltyGrad` adds,
per configuration, Σ c_i² · `reg_vector[i]` over the linear coefficients, not multiplied by
`penalty_weight`. `reg_vector` is set by each least-squares solve (proportional to the SLAE
diagonal) and is 1e-10 in a new trainer. With this potential's large linear coefficients that term
is ~7.54 for a new trainer and ~0.004 during the fit: the fitted potentials score 7.72 at iteration 0
of a new `mlp train` run, and the original fit falls from 7.31 to 0.258 at its first least-squares
step (iteration 25). The energy, force and stress terms of the fitted potentials are 0.004, 0.237 and
0.001, as the error report implies. (The "final loss" values of §30 include this term with
`reg_vector` = 1e-10; they still compare the potentials, but are not the training loss.)

Fixed on the way: with gcc + `mkl_rt`, MKL's default threading layer needs Intel's OpenMP runtime,
which is not loaded; the selection step after the error report then died with `symbol lookup error:
... omp_get_num_procs` (the fitted potential was saved, its selection state was not). Setting
`MKL_THREADING_LAYER=SEQUENTIAL` (in `calc/env.sh`) fixes it; the rerun's potential is byte-identical
to the first run's, now with the selection state. Builds with the embedded BLAS are not affected.

## 32. GPU training: least-squares steps on the GPU (2026-10-20)

After §31 the least-squares steps (`MTPR_trainer::LinOptimize`, 17 per full fit: iterations 25, 70,
100, 150, the final one and 12 rescaling trials) were 62 % of a GPU fit and needed many CPU cores.
They now run on the GPU too, with `mlp train --gpu=true` (`MLIP_GPU_TRAIN_SLAE=0` keeps them on the
CPU). Only the 866 × 866 solve stays on the CPU (rank 0, milliseconds).

**What is computed.** Each step builds, per configuration, one energy row, 3N force rows and 9 stress
rows over the C + 864 linear coefficients (`MLMTPR::CalcEFSComponents`) and accumulates
M = Σ w x xᵀ, v = Σ w y x and Σ w y² (`AddToSLAE`). The rows need, for every atom, the derivatives
of the 864 scalar moments w.r.t. every neighbor vector: forward differentiation through the
36170 chain products in 3·(neighbors) directions, ~11 MB of intermediates per atom on the CPU.

**How** (`src/gpu/mtpr_cuda_train.cu`, `mtpr_train_slae`):

- `train_jac_kernel`, one block of 1024 threads per site at a time: the moments with the current
  (just orthogonalized) coefficients, then one pass per neighbor j: the derivatives of the basic
  moments w.r.t. j's vector, then the level-scheduled chain for the three components at once
  (`run_chain3`; targets are set, not accumulated, since they start from zero), and the scalar
  moments' derivatives are written out. The moments and the three-component derivatives of all
  4991 moments stay in shared memory: 160 KB at level 24, which fits the A100 and the H200.
- `slae_energy_rows`, `slae_force_rows` (the sites centered on an atom minus the entries naming it,
  through the reverse neighbor index), `slae_stress_rows`: the rows of a batch of configurations
  (batches sized to half the free GPU memory, at most 8 GB), in fixed order.
- `slae_syrk` (64 × 64 tiles, row chunks summed in fixed order) and `slae_gemv`: M and v, in FP64
  without cuBLAS (no new link dependency, e.g. for LAMMPS). Repeated runs are bit-identical, and so
  are runs with 512 and 1024 threads.
- Host: every rank forms the weights and targets of its configurations' rows with the formulas of
  `AddToSLAE` (and the scalar and equation count exactly as there), sends them to its GPU process,
  which adds the group's M and v to its `lin_matrix` / `lin_vector`; the existing `MPI_Reduce` and
  `SolveSLAE` follow (`MTPR_trainer::AddToSLAEGpu`, `MtprCudaLoss::Slae`). As `AddToSLAE`, it sets the
  fit log to 8 digits, which the log format depended on.

**Checks.** `src/gpu/slae_test_gpu.cpp` (random positive row weights, reference targets; M and v
against sums formed from `CalcEFSComponents`): max difference 1e-15 … 1.4e-14 of the largest
element, worst element ≤ 1.3e-13, on level-24 C/N (H200; K40 with the global-memory workspace),
level-16 C/N, `learned.mtp`, `PdAg_20g_str.mtp` (3 species, RBChebyshev_repuls) and Pd. In
`mlp train` (level-16 C/N, 96 cfgs, 30 iterations, 12 ranks, 3 K40): all 30 printed losses equal with
GPU and with CPU least squares, and equal to the CPU run; condition numbers of the rescaling trials
equal. CPU path: `mlp test` 75/75, fitted `.mtp` byte-identical to HEAD.

**Speed**, one H200 (idle), level 24: 36 µs per atom per step with 1024 threads (46 with 512): 3.7 s for
the full 476-configuration set, against ~22 s on the 48 EPYC cores of §31 and an estimated 610 s on
one of them (5.97 ms/atom measured on 4 configurations). The derivative kernel is ~90 % of a step,
and within it the chain sweep 91 % (random shared-memory gathers, the entry table read from L2 once
per neighbor); packing more directions per pass would need slot reuse by liveness (not done).

**Full fit** (the M3 fit of §31, 1 H200 + 8 ranks, `calc`, `bench/m3/calc_ls/`):

| full level-24 fit (476 cfgs, 250 BFGS iterations, 12 rescaling trials) | wall time | least squares |
|---|---:|---:|
| 96 E5 cores (CPU) | 1595 s | 447 s |
| 1 H200 + 48 EPYC cores, least squares on the CPU (§31) | 604 s | 372 s |
| 1 H200 + 8 EPYC cores, least squares on the GPU, 512 threads | 322 s | 80 s |
| 1 H200 + 8 EPYC cores, least squares on the GPU, 1024 threads | **303 s** | 61 s (17 × 3.58 s) |

The BFGS iterations (230 s) are now three quarters of the fit, the least squares a fifth, the rest
(start-up, error report, selection) ~12 s. Same fit as before: the 1024- and 512-thread runs give
byte-identical potentials; against the 96-core CPU fit the printed losses first differ at iteration 63,
the last BFGS loss by 1.6e-6, and the training errors are 4.34012 meV/atom, 0.332676 eV/Å, 15.2733,
inside the spread of the CPU runs with different rank counts (§31). On the K40 the GPU least squares
is slower than the CPU's (110 vs 92 s for the level-16 test above); that card is not a target.

## 33. Block-kernel occupancy: variants and automatic choice (2026-10-21 – 2026-10-26)

Commit 0adb7d0 on branch `gpu-occupancy-autoselect`; working notes and every job script in
`gpu_occupancy_handoff.md`, raw outputs in `mlip2paper_bench/logs/kernel_auto/`, summary in
`mlip2paper_bench/logs/kernel_auto_results.txt`. Measured on calc (one LAMMPS rank, µs/atom/step) and
on the local K40s.

**Why.** The §10 kernel is latency-bound, not arithmetic-bound. 102 registers per thread allow 4 blocks of
128 threads per SM (25 % occupancy), and from level 22 the moments and their derivatives (2·amc doubles in
shared memory) dominate a block: ~88 KB at level 24, ~156 KB at 26, ~281 KB at 28. So 1 block per SM at
levels 24–26 on A100/H200, and level 26 on a V100 or level 28 anywhere fell back to the thread-per-site
kernel. Nsight Systems (calc): the kernel gains 1.38–1.45× from A100 to H200, about SMs × clock.

**Variants** (`bk_variants` in `src/gpu/mtpr_cuda.cu`; the per-site arithmetic is the same in all):

| variant | moments + derivatives | register cap (`__launch_bounds__(128, n)`) | sm_80 |
|---|---|---|---|
| `shared` (§10 kernel) | shared memory | – | 102 regs, no spills |
| `shared8` / `shared6` | shared memory | 8 / 6 blocks per SM | 64 / 80 regs, ~200 / ~45 B spill stores |
| `global` | one slot per block in a global workspace; a fixed grid (SMs × blocks per SM) loops over the sites | – | 96 regs, no spills |
| `global8` / `global6` | as `global` | 8 / 6 blocks per SM | ~210 / ~85 B spill stores |

The workspace has 4 regions (one per compute stream) of max-grid × 2·amc doubles: ~20–30 MB at level 16,
~0.8–1.4 GB at levels 26–28 (H200).

**Automatic choice** (`MLIP_GPU_VARIANT=auto`, the default; `shared` … `global6` force one):
- The production path times whole calls (`mtpr_cuda_host` → end of `mtpr_cuda_finish`, wall time per
  site): it skips the first call (allocations), times each variant once in table order, gives a second
  call only to variants within 1.25× of the best, keeps the fastest and prints one line on stderr
  (`mtpr_cuda: block kernel global8 chosen; us/site per call: ...; tuning 8 calls, 0.38 s (0.15 s more
  than global8)`). Calls with fewer sites than 8 × SMs are not timed (they do not fill the GPU; small
  `mlp calc-efs` configurations keep the default, the §10 kernel).
- LAMMPS re-creates the potential on every `run` with setup (`PairMLIP::init_style` →
  `MLIP_finalize` + `MLIP_init`), so the choice is kept per process, device, block size and potential
  (hash of the sizes and coefficients) and reused; without that the timed run of a benchmark re-tuned and
  lost the tuning cost, 1.2–1.5 % at level 26.
- In auto mode a chunk whose neighborhoods do not fit the chosen shared variant runs with the fastest global
  variant instead of the thread-per-site kernel. A forced variant keeps the old behavior.
- The register-capped variants need 128-thread blocks: with any other block size (`MLIP_GPU_TPB`, or 160
  on Kepler) auto leaves them out, and forcing one caps the block size at 128.

**Results, calc** (before = the benchmarked e182d95 kernel; auto picked `shared8` at level 16 and `global8`
from level 22 on both GPUs, both repeats):

| GPU | K16 | Al16 | Si-O L22 | L24 | L26 | L28 |
|---|---|---|---|---|---|---|
| A100 before | 0.1637 | 0.3532 | 1.337 | 4.724 | 7.142 | 32.57 (thread-per-site) |
| A100 auto | 0.1297 | 0.2682 | 1.021 | 1.939 | 3.643 | 7.080 |
| gain | 1.26× | 1.32× | 1.31× | 2.44× | 1.96× | 4.60× |
| H200 before | 0.1235 | 0.2525 | 0.856 | 1.950 | 5.257 | 21.76 (thread-per-site) |
| H200 auto | 0.0966 | 0.1873 | 0.668 | 1.172 | 2.089 | 3.786 |
| gain | 1.28× | 1.35× | 1.28× | 1.66× | 2.52× | 5.75× |

Auto is within ±2.5 % of the best forced variant in every case and within 0.5 % at levels 22–28 (separate
12 s runs scatter by ~±3 % at level 16; interleaved repeats agree within 0.4 %). Tuning takes 7–11 calls,
0.09–0.89 s per run, of which 0.01–0.18 s is extra over running the winner throughout. Thermo over 10 MD steps
is identical to the CPU path in all 12 printed digits for every variant (K level 16, c-Si at level 26,
c-Si and quartz at level 28; the last `press` digit, 2–6e-12 relative, differs as it already did for
e182d95), and `parity_test_gpu` passes for every variant. V100: not measured (its node was drained).

**Against lammps-mtp-kokkos** (§14; `mlip2paper_bench` sweeps rerun with the final build on 2026-10-27, both codes in the
same job, one rank per GPU; `scripts/calc/gpu_sweep*.sh`, `gpu_levels_sio.sh` with `OURS=lmp_serial_gpu_auto`, outputs in
`mlip2paper_bench/logs/m3/`): time of their faster variant (`mtp/small/kk` block or `mtp/kk` thread) divided by ours,
> 1 = we are faster; in brackets the same ratio for e182d95 in the 2026-10-20/21 sweeps. The RTX 4500 Ada (calc, low FP64
rate) takes the V100's place, whose node was drained; their code was built for it with Kokkos `ADA89`.

| GPU | K L16 128k | Al L16 131k | Mo L16 128k | c-Si L18 | c-Si L22 | c-Si L24 | c-Si L26 | quartz L26 |
|---|---|---|---|---|---|---|---|---|
| A100 | 1.30 (1.13) | 2.43 (1.94) | 2.59 (1.91) | 2.39 (1.92) | 1.77 (1.49) | 1.53 (0.68) | 1.46 (0.74) | 1.74 (0.85) |
| H200 | 0.94 (0.77) | 1.81 (1.35) | 1.94 (1.38) | 1.86 (1.29) | 1.66 (1.30) | 1.57 (0.94) | 1.48 (0.59) | 1.92 (0.65) |
| RTX 4500 Ada | 0.68 | 1.30 | 1.55 | 1.09 | 1.16 | 1.14 | 1.16 | 1.44 |

(Si-O cells: c-Si 13 824 atoms, α-quartz 15 552.) The level-24/26 deficit is gone on every GPU. What is left is potassium, their
own benchmark with 8 neighbors per atom, where one 128-thread block per atom leaves most threads idle: we lead at every size on
the A100 (1.27–2.47×) but their thread-per-atom variant is faster from 128 000 atoms on the H200 (0.87–0.94×) and from 8 000 atoms
on the RTX 4500 (0.64–0.76×). On the RTX 4500 all six variants are within ~5 % of each other (FP64 throughput, not occupancy,
limits it). Thermo of every run is identical to the CPU path in 12 digits (pressure 1.8e-12 at level 20, as before).
lammps-mtp-kokkos was not run at level 28.

**K40** (`gpu` partition, CUDA 11.8, `--gpu=sm_35,sm_80`, `bench_gpu` on the 4096-atom diamond cells of §28,
µs per atom; register-capped variants forced at 128 threads):

| case | before (§28) | `shared` | `global` | `shared8` / `global8` / `global6` | auto (pick) |
|---|---:|---:|---:|---:|---:|
| level-16 C/N | 12.65 | 10.90 | 11.79 | 12.32 / 11.16 / 10.85 | 10.90 (`shared`) |
| level-24 C/N | 1147 (thread-per-site) | thread-per-site | 107.2 | – / 114.2 / 111.7 | 107.2 (`global`) |

1.16× at level 16 and 10.7× at level 24: one K40 is now ~8.5× and ~5× a core of its node (92.5 and
539 µs/atom, §28) instead of 0.5× at level 24. Auto compares `shared` and `global` (160-thread blocks).
`parity_test_gpu` passes for every variant (worst 1.7e-12); auto ran 5000 calls at level 16 and 600 at
level 24 without a fault.

**Kepler fault.** With the site body inlined into the kernels, the CUDA 11.8 ptxas -O3 code faulted on the K40
("illegal memory access"): `shared` at 128 threads in ~35 % of short runs, `global6` in ~40 %, and the
default path (`shared` at 160 threads) within 3–40 s of a 2000-call run. The original kernel did not (0/24
short runs, 2000 calls). `cuda-memcheck` (memcheck, racecheck, synccheck) found nothing and did not
reproduce it; the per-thread stack limit, the frame size and the shared-memory atomics were ruled out by
experiment (bisection on four nodes); ptxas -O1, or making the site body a real call, removed it. Most
likely a ptxas code-generation problem for sm_35, not root-caused. The code therefore makes the site body
`__noinline__` for sm < 50 only: newer GPUs keep the inlined body, also in a fat binary. A K40-only build can
add `-Xptxas -O1` to `NVCCFLAGS` in `make/config.mk` (also stable in all tests) for more speed on the K40:
level 16 8.06, level 24 77 µs/atom. Not for builds that include newer GPUs: ptxas options apply to every
target, and -O1 costs them 2–8 % (H200) to 21 % (A100, level 28) on calc.

**Other findings.** The global variants are sensitive to the L1 / shared-memory split: forcing the maximum
shared carveout makes them 12–20 % slower on the H200, so the code leaves the split to the driver.
`parity_test_gpu`'s absolute energy tolerance (1e-9) fails on a 4096-atom cell in its LAMMPS path, which
sums site energies in its shuffled `ilist` order (1.9e-8 of 2·10⁴ eV, identical for every variant
including `shared`, the old kernel's code); use a relative tolerance or 1e-7 for large cells.

## 34. Training: rescaling trials without reassembling the least-squares system (2026-11-11)

`MTPR_trainer::Rescale` tries five values of `scaling` per round and solved each with a full
`LinOptimize`: 12 of the 17 least-squares assemblies of the level-24 fit of §32 (44 of its 61 s on the
H200), and almost all of the time after BFGS on the CPU. `scaling` multiplies every radial function, so
a linear basis function with k radial factors is multiplied by (s′/s)^k, and the system for s′ is
D·M·D, D·v of the system for s, D = diag((s′/s)^k) (k = 0 for the species constants;
`MLMTPR::LinBasisDegrees` from the chain). CPU and GPU paths alike.

- `LinOptimize` (now `BuildSLAE` + `SolveAndSpreadSLAE`) keeps the assembled system (summed over the
  cores, not regularized; rank 0) with the radial coefficients, radial range, `scaling` and set it was
  built for. `LinOptimizeRescaled` uses it when those are bitwise unchanged, else the caller runs
  `LinOptimize`.
- One `Orthogonalize()` does not make the radial functions orthonormal after BFGS (its projection
  divides by the wrong norm; overlaps up to 0.09 remain, three calls converge to 1e-16). The old trials
  each repeated it, so all but the first two used converged functions. `Rescale` now repeats it until
  the coefficients stop changing (1e-15) before the trials; the first trial then assembles the system
  once and the rest rescale it. Without this the fast path gave other potentials (median coefficient
  difference 9e-3 at level 24; another final scaling for `unlearned3.mtp`).
- `MLIP_RESCALE_DIAG=0`: the old path, byte-identical to before (fitted `.mtp` and logs: Pd, level-16
  and level-24 C/N, `unlearned3`, `PdAg_20g_str`, serial; the first three also on 4 ranks).
  `MLIP_RESCALE_DIAG=check` also assembles each trial's system and prints the largest deviation:
  ≤ 1.3e-14 of the largest element in those cases, 3.3e-16 on the H200 at level 24. `mlp test` 75/75.

**Full level-24 fit** (§31–§32; 1 H200 + 8 ranks, `calc`, both runs in one job, `bench/rescale/calc/`):

| | new | `MLIP_RESCALE_DIAG=0` |
|---|---:|---:|
| total wall time | 273.8 s | 313.1 s |
| after the last BFGS iteration | 15.9 s | 55.5 s |
| least-squares assemblies | 6 | 17 |
| two rescaling rounds | 4.2 s | 43.7 s |

Same fit: BFGS traces identical, the same scaling chosen in both rounds, condition numbers of the
trials within 4.7e-6 (the first trial, where the old path was not yet converged; the old path's own
values for one scaling differ by 1.6e-6 between rounds), radial coefficients within 1.5e-15, linear
coefficients median 1.1e-7 (largest difference 6e-7 of the largest coefficient), training errors equal
in all printed digits (4.34012 meV/atom, 0.332676 eV/Å, 15.2733). The old path's potential is
byte-identical to the fit of §32. On the CPU (one core, `bench/rescale/`): the rescaling phase of a
level-24 test (2 configurations) 466 → 22 s, level-16 (8 configurations) 66.5 → 2.6 s; chosen scalings
and round sequences equal in all eight runs, condition numbers within 3e-4 (first trials after BFGS)
and 1.5e-4 (others), error reports equal to 5 digits.

Not explained: an earlier job with the first version of this change followed another BFGS trajectory
from iteration 71 (last loss 0.24634029 instead of 0.24634154) in both of its runs, although the two
builds differ only in code that runs after BFGS; runs within a job agree.

## 35. GPU training on two H200s (2026-11-11)

The fit of §34 (commit 4af4b6e, fast rescaling) with the job's GPUs restricted by
`CUDA_VISIBLE_DEVICES`, three runs in one job on `calc` (`bench/rescale/calc/multigpu/`). No code
change: the ranks of a node are split over the visible GPUs (§30); each of the two groups gets 238
configurations and 51067 atoms.

| full level-24 fit | 1 H200, 8 ranks | 2 H200, 8 ranks | 2 H200, 16 ranks |
|---|---:|---:|---:|
| total wall time | 275.2 s | 151.3 s (1.82×) | 142.4 s (1.93×) |
| BFGS iterations (832 evaluations) | 258.0 s | 137.7 s | 132.6 s |
| forward + gradient kernels per evaluation | 272.2 ms | 136.0 ms | 136.3 ms |
| other time per evaluation | 19.9 ms | 20.1 ms | 14.0 ms |
| least-squares assembly (6 per fit) | 3.58 s | 1.80 s | 1.80 s |
| after BFGS | 15.9 s | 12.3 s | 8.6 s |

The GPU work scales 2.00× (kernels) and 1.99× (least squares); both GPUs show the same utilization
and memory (12.8 GB each). What does not scale is ~20 ms of host time per evaluation (BFGS update,
saving the potential, reductions; less with more ranks) and the error report and selection step after
BFGS (CPU ranks, ~8 s on 8 ranks, half on 16). Same fit within the spread between rank counts (§31):
250 iterations, printed losses first differ at iteration 71 (≤ 7.3e-7), the same scaling chosen,
training errors 4.3407 / 4.3408 meV/atom, 0.33272 / 0.33273 eV/Å. Four GPUs were not free; estimate
from these parts, not measured: ~85 ms per evaluation, 80–95 s per fit.

The two BFGS trajectories of §34 are not a code difference: this job's 1-GPU run, with the binary
that reproduced the fit of §32 in another job, follows the other trajectory (last loss 0.24634029).
Runs within a job agree; which GPU or CPU pinning a job gets is the suspect, not checked.

## 36. GPU training: host time per evaluation (2026-11-12)

Where the ~20 ms per evaluation outside the kernels (§35) go, 8 ranks, level-24 set (measured on the
CPUs of `calc`, `bench/rescale/calc/hostovh/`; the H200s were not usable that day, so the fit itself was
not rerun):

| part | per evaluation |
|---|---:|
| `set_fingerprint` in `MtprCudaLoss::Prepare` (every neighbor of the rank's configurations: 1.1 M per rank) | 10.7 ms (16 ranks: 4.9–6.0) |
| saving the potential, once per BFGS iteration (10.7 ms on ceph, 7.3 ms on `/tmp`) | 3.2 ms |
| BFGS update | 0.8 ms |
| not separated (scatter/gather of the group, reductions, potential refresh and upload) | ~5 ms |

Change: inside the BFGS loop of `NonLinOptimize` the fingerprint is computed at the first evaluation
only (`gpu_set_unchanged_`, passed to `Prepare`; nothing changes the set inside the loop). Elsewhere,
and with `MLIP_GPU_TRAIN_SETCHECK=1`, it is computed at every call as before. `MLIP_TRAIN_TIMING=1`
prints the parts of each BFGS loop (rank 0, stderr); the per-evaluation line of
`MLIP_GPU_TRAIN_TIMING=1` also gives the time of the checks.

**Full level-24 fit**, 1 H200 NVL + 8 ranks on the HSE cluster (Xeon 6747P, OpenMPI 4.1.4, one job,
`bench/rescale/hse/`; kernels as on `calc`: forward 114.7 ms, gradient 158.6 ms):

| | new | `MLIP_GPU_TRAIN_SETCHECK=1` |
|---|---:|---:|
| total wall time | 263.2 s | 273.6 s |
| BFGS iterations | 247.3 s | 257.6 s |
| wall time per evaluation | 281.0 ms | 293.4 ms |
| checks per evaluation (median) | 0.30 ms | 11.8 ms |

Fitted `.mtp` byte-identical, BFGS traces identical. Left outside the kernels, per evaluation: saving
the potential 2.5 ms (8.3 ms per iteration, 2.1 s per fit), BFGS update 1.5 ms (1.2 s per fit), checks
0.3 ms, reductions 0.1 ms; once, 1.9 s at the first evaluation. The kernels are 92 % of the BFGS
iterations, the least squares 6 %. With 10 ranks: 262.7 s. Last BFGS loss 0.24634206 (8 ranks) and
0.24634104 (10 ranks) there: two more round-off trajectories next to the two of §35.

Checks (K40, `bench/rescale/k40_v3/`): `training_regression_test_gpu` (in-place edits of
configurations are still detected) passes, serial and 4 ranks on 2 GPUs; level-16 fit, 30 iterations,
4 ranks, 2 K40: fitted `.mtp` byte-identical with and without `MLIP_GPU_TRAIN_SETCHECK=1` and with
`MLIP_TRAIN_TIMING=1`, printed losses equal to the CPU run. CPU fits byte-identical to §34's; `mlp test`
75/75.

## 37. CPU moment chain in gather form; aligned scratch (2026-11-07 – 2026-11-08)

**Why.** At high levels the times chain (`alpha_index_times`) is almost all of a CPU evaluation: Si-O
level 26 has 82 520 entries (Al level 16: 969), ~85 % of the time on an EPYC 9554 core (forward 161 +
backward 113 of 321 µs per atom-step). Both loops add into memory: the forward loop's consecutive entries
mostly share their target (runs of 9.5 on average), so each waits ~7 cycles on store-to-load forwarding;
the backward loop does 10 loads and 2 stores per entry. That is why the lead over MLIP-2 at level 26 was
1.9× on the EPYC (the same loops, faster per neighbor in MLIP-2 there).

**What.** `mtpr_flat_site` takes an optional `MtprFlatChain` (built once in `Load` by
`MLMTPR::BuildFlatChain`) and then runs both directions with `mtpr_flat_gather`:
- *Gather form*: every destination sums its own terms, in the order the loops would add them, in a
  register, and is stored once. Forward: `m[i3]` sums `(c·m[i0])·m[i1]`; backward: `d[i1]` sums
  `(d[i3]·c)·m[i0]` and `d[i0]` sums `(d[i3]·c)·m[i1]`, entries in backward order, the `i1` term of an
  entry before its `i0` term. Same operations in the same order for every value: bit-identical.
- *Levels and lanes*: destinations are processed by dependency level (3 levels at level 26–28), so every
  value read is complete; this needs the chain to be ordered (`chain_ordered_`). Within a level the
  destinations, sorted by number of terms, are summed four at a time in lockstep, so four independent
  sums overlap; unequal lengths are split into groups of fewer lanes that continue the stored partial sums.
- *Terms*: 8 bytes (`p | q << 16` and `c` as a float) by default; `MLIP_FLAT_CHAIN=5` stores 5 bytes
  (indices, plus `c` as an index into a table of the ≤ 48 distinct multiplicities): 2.7 MB instead of
  4.3 MB per rank at Ta-V-Cr-W level 28 (the loops' table: 2.9 MB). The loops are kept when the chain is
  not ordered, an index needs more than 16 bits, a multiplicity is not exact in a float, or
  `MLIP_FLAT_CHAIN=0`. Host code only: the GPU fallback kernel keeps the loops (its machine code differs
  only by register renaming).
- *Aligned scratch*: LAMMPS' `pair_style mlip` re-creates the potential at every `run` with setup, so the
  per-neighbor buffer lands somewhere new each time; at 16-byte alignment that alone gave 10–30 % swings
  between runs on the Xeon (Al: 39.6 or 50.6 µs/atom-step for the same binary). The buffer now starts on
  64 bytes and its columns are padded to 4 doubles (`mtpr_flat_stride`; the device keeps the count).

Rejected on the way (standalone benchmark `mlip2paper_bench/chain/bench_chain.cpp`, real level-26/28
chains): register sums per run of equal targets (2.6× forward on the EPYC, but branch misses at run
ends); interleaved lanes with reset masks (more µops than they save); packed 8-byte entries for the
backward loop (unpacking costs more than the loads on Ivy Bridge); computing `d[i3]·c` once in the
backward loop (+11 %, kept by the gather anyway).

**Checks.** `parity_test` 0.0 on the self-test potentials (incl. PdAg ×0.7), Si-O level 26 (×1 and ×0.9)
and Ta-V-Cr-W level 28, with 8-byte terms, 5-byte terms and the loops; `mlp test` 75/75 with identical
logs; LAMMPS thermo and force dumps (`%.17g`, 20 steps, 1 and 4 ranks; Si-O L26, Ta-V-Cr-W L24/L28)
byte-identical to the f5cc519 binary on both CPUs. A `-march=znver4` build (FMA) differs in the last
bits: GCC fuses the loops' in-memory additions into FMAs but not the register sums (it avoids FMA chains
on Zen); configure's builds (plain, `--avx`) have no FMA.

**Speed** (µs per atom-step, LAMMPS, speedup over the f5cc519 binary; scripts `chain_ab_xeon.sh` and
calc `chain_ab_epyc.sh`, 2 rounds in alternating order; "loops" = this build with `MLIP_FLAT_CHAIN=0`,
i.e. only the aligned scratch):

| | f5cc519 | loops | 8-byte terms | 5-byte terms |
|---|---:|---:|---:|---:|
| EPYC 9554, 1 core, c-Si 512, Si-O L26 | 316.7 | 319.8 | **155.3 (2.04×)** | 188.6 (1.68×) |
| EPYC 1 core, Ta-V-Cr-W L28, 1024 atoms | 665.3 | 671.4 | **301.3 (2.21×)** | 372.7 (1.78×) |
| EPYC 1 core, fcc Al 6912, L16 | 15.1 | 14.1 | **12.7 (1.19×)** | 13.1 |
| EPYC 128 ranks, c-Si 110 592 | 2.826 | 2.851 | **1.646 (1.72×)** | 1.831 (1.54×) |
| EPYC 128 ranks, Ta-V-Cr-W 128 000 | 5.872 | 5.995 | 3.829 (1.53×) | **3.611 (1.63×)** |
| EPYC 128 ranks, Al 131 072 | 0.142 | 0.133 | 0.126 (1.13×) | 0.125 (1.14×) |
| Xeon E5-2695 v2, 1 core, c-Si 512 | 563.3 | 554.2 | 466.2 (1.21×) | **443.4 (1.27×)** |
| Xeon 1 core, Ta-V-Cr-W 1024 | 1105.2 | 1096.0 | 903.9 (1.22×) | **857.9 (1.29×)** |
| Xeon 1 core, Al 6912 | 40.07 | 37.59 | 36.92 (1.09×) | **36.82 (1.09×)** |
| Xeon 24 ranks, c-Si 13 824 | 26.66 | 23.78 | 20.38 (1.31×) | **18.95 (1.41×)** |
| Xeon 24 ranks, Ta-V-Cr-W 27 648 | 54.52 | 54.35 | 47.45 (1.15×) | **37.50 (1.45×)** |
| Xeon 24 ranks, Al 131 072 | 1.896 | 1.613 | 1.583 (1.20×) | **1.571 (1.21×)** |

Against MLIP-2 on the EPYC (campaign numbers): level 26 at 1 core 1.87× → 3.70×, at 128 ranks
1.87× → 3.18×; Ta-V-Cr-W level 28 at 128 ranks 1.47× → 2.39×; Al 4.90× → 5.50×. The 8-byte terms win on
Zen 4 unless the tables outgrow the L3 share of a fully loaded node (level 28); on the Xeon the 5-byte
terms win everywhere. The default is 8 bytes; choosing by table size (5 bytes above ~3 MB per rank) is
open.

## 38. GPU training: 2 blocks per SM by default on sm_9x (2026-11-13)

The H200 runs of §31–§36 all set `MLIP_GPU_TRAIN_MS=0 MLIP_GPU_TRAIN_BPS=2,2` (moments read from the
per-site cache in global memory, gradient kernel compiled for and launched with 2 blocks per SM); the
default copied the moments into shared memory with 1 block per SM, which is faster on the A100 (§29).
Now the default depends on the device: no moments in shared memory on compute capability 9.x, unchanged
elsewhere. `MLIP_GPU_TRAIN_MS=1` asks for the old variant (when it fits).

Check on 1 H200 NVL (HSE, job 4511385, OpenMPI build of a1eacde, 8 ranks, 30 BFGS iterations, runs in the
order new/old/old/new; scripts and log `bench/merge_kopt/hse/`), loss and gradient per evaluation:

| case | new default | old default (`MLIP_GPU_TRAIN_MS=1`) | speedup |
|---|---:|---:|---:|
| level-24 C/N, `train_short.cfg` (476 cfgs) | 286.0 / 286.2 ms | 330.8 / 330.5 ms | 1.16× |
| level-16 C/N, same set | 65.5 / 65.2 ms | 74.6 / 74.3 ms | 1.14× |
| Pd, `train150.cfg` | 19.3 / 18.7 ms | 21.0 / 24.4 ms | 1.1–1.3× |

Printed losses are equal between the variants; the fitted files differ in the last digits (another block
count, so another order of the per-block gradient sums) and are identical between repeats of a variant.
The full level-24 fit with no `MLIP_GPU_TRAIN_*` setting took 263.3 s and is byte-identical to the
fit of §36 (job 4507401, run with the two variables). Other devices take the unchanged code path.

## 39. Single precision inference: `precision=fp32` (2026-11-13)

Opt-in; FP64 stays the default and is unchanged (same results and timings). The study, with all
measurements and scripts, is `fp32_inference_plan.md`; this is the summary.

**What is FP32.** The values and the arithmetic within a site: radial tables, moments, the times chain
and its backward pass, the per-neighbor derivatives. FP64 stay the differences of the positions, the
site energy sum (it starts from the species constant, hundreds of eV for some potentials), the scatter
of the forces and every sum over sites. On the GPU the block kernel is `mtpr_block_site<WSG, T>` with
T = float (variants `sharedf`, `shared{8,12,16}f`, `globalf`, `global{8,12,16}f`, timed in auto mode
like the FP64 ones; the number is the `__launch_bounds__` block target), and the fallback is the FP32
thread-per-site kernel `mtpr_site_kernel_f`. On the CPU (also after a device failure) the evaluator is
`mtpr_flat_site_prec` with the same types (`MLMTPR::SetInferencePrecision`), a reference, not a faster
path.

**Speed** (LAMMPS step, FP32 over FP64 of the same binary): RTX 4500 Ada 5.4-8.3x at levels 16-24, 4.0x
at level 26, 2.6x at level 28; A100 1.27-1.60x; H200 1.25-1.55x; K40 1.3-1.6x (kernel). The FP32 kernel
needs 32-64 registers per thread instead of 64-102, so up to 16 blocks of 128 threads stay resident on
an SM of an A100 or H200 (12 on the RTX 4500, its thread limit), and the moments take half the memory.

**Accuracy.** Against FP64: energy <= 0.01 meV/atom, forces ~1e-5 eV/Å RMS (<= 1.2e-4 eV/Å worst
component), pressure < 1 bar, on C/N (levels 16, 24), Ta-V-Cr-W (4-28), Si-O (18-26), Al. 50 ps NVE runs
of Al, c-Si, Ta-V-Cr-W and diamond with an N interstitial show no drift beyond that of FP64, on the CPU
and on the GPU.

**Restriction.** The FP32 energy is rough at small displacements (1e-6 - 1e-5 eV per site, growing as
the square root of the number of atoms) while the forces stay accurate, so finite differences of the
energy disagree with the forces below steps of ~1e-2 Å. Minimizers with an energy line search (`min_style
cg` with either line search) stall, for the N interstitial in diamond 6.2 eV above the minimum; FIRE
converges like FP64 down to 1e-3 eV/Å, and ~1e-4 eV/Å is the force noise floor. This is stated in
INSTALL.md; the code prints no warning.

Tests: `parity_test_gpu <potential> <configs> <tol> fp32` (GPU FP32 against the FP64 CPU loop) and
`... fp32cpu` (against the CPU in FP32); `src/tools/precision_test.cpp`, `smoothness_test.cpp`,
`precision_integration_test.cpp`; scripts under `bench/precision/`.
