# Single and mixed precision for MTP inference: experiment plan

Branch `fp32-inference`, from `paper-2026-11` (683bbb6). Nothing here changes the paper revision or the
benchmark campaign running on it: every number in the paper stays FP64, and any precision option that
comes out of this work is opt-in, with FP64 as the default. Results will go into a new section of
`gpu_cuda_inference.md`; this file is the plan.

## 1. Question

Can MTP inference (LAMMPS MD, `mlp calc-efs`) run in FP32, fully or partly, with errors far below the
fitting error and with MD and relaxations that behave like FP64? If so, how much faster is the GPU
kernel? Training stays FP64 (least squares and BFGS need it).

## 2. What we know already

- **The GPU block kernel is not limited by arithmetic.** It runs at ~15 % of FP64 peak on a full H200
  (§33, kernel-opt notes). At levels 24–26 the times chain takes 55–81 % of the kernel time and
  stage 1 (radial functions and basic moments) 6–15 %. Its limits are memory traffic and occupancy.
- **Shared memory per block decides occupancy.** `block_shmem_bytes` = 8 × ((4 + 2K) × cnt +
  2 × alpha_moments_count + 12) + 8 × cnt bytes: the moments and their energy derivatives (`mom`,
  `sed`), per-neighbor tables and the neighbor indices. Si-O level 26 needs ~156 KB, so 1 block per SM;
  level 28 (~281 KB) fits on no GPU and runs only in the global-memory variants. With 4-byte values
  these sizes roughly halve.
- **FP64 throughput by GPU** (non-tensor, FP64 : FP32): H200 / H100 and A100 1 : 2, V100 1 : 2,
  K40 1 : 3, RTX 4500 Ada 1 : 64. The 4 Nov campaign found the RTX 4500 FP64-bound: all kernel
  variants within ~5 % of each other.
- **Tensor cores do not fit the hot part.** The times chain is a sparse bilinear contraction
  (D[x] += c × A[p] × B[q] over a fixed term list), not a dense GEMM. The per-neighbor moment sums could
  be written as small batched GEMMs (radial functions × neighbors × angular powers), but they are the
  minor share. The NVIDIA PET post (TF32x3 / BF16x9) applies to GEMM-dominated models and keeps FP32
  accuracy on purpose; there, plain one-pass TF32 broke NVE energy conservation and a 1e-3 eV/Å
  relaxation. That is the failure mode to test for here.
- **Specific risk for MTP: cancellation.** The site energy is c_type + Σ_i c_i B_i with B_i products of
  moments (the times chain). Fitted coefficients are large with alternating signs, so big terms cancel.
  The FP32 error scales like ε₃₂ (6e-8) × κ × energy scale, where κ = Σ|c_i B_i| / |Σ c_i B_i|. With
  κ ~ 1e4 that is ~1 meV/atom. κ of our potentials is unknown and probably grows with level. Forces add
  the backward chain and pass 2 on top.

## 3. Precision variants

Stages of `mtpr_flat_site` (src/mtpr_flat_core.h), the same order as the GPU block kernel:

| stage | content |
|---|---|
| S1 | radial basis, radial functions, powers of the neighbor vector, 1/d^k tables |
| S2 | basic moments (sums over neighbors) |
| S3 | times chain forward (non-elementary moments) |
| S4 | site energy: c_type + Σ c_i × moment |
| S5 | times chain backward (energy derivatives with respect to the moments) |
| S6 | pass 2: derivatives with respect to each neighbor vector |
| S7 | sums over sites: total energy, forces (neighbor scatter), virial (outside the site routine) |

| variant | values and arithmetic | accumulation |
|---|---|---|
| P64 | FP64 everywhere (current code, reference) | FP64 |
| P32 | FP32 in S1–S6 | FP32 within a site, FP64 in S7 |
| M1 | FP32 in S1–S6 | FP64 for the sums inside the site: moments (S2), S4, the per-neighbor derivative sums (S6) |
| M2 | M1, plus S3/S5 in FP32 with FP64 destinations (chain products in FP32, sums in FP64) | FP64 |
| Ssk | one stage at a time in FP32, the rest FP64 | FP64 |

The Ssk runs only attribute the error to stages; P32, M1 and M2 are the candidates. Positions,
neighbor vectors and distances come from LAMMPS in FP64 and are rounded at the start of S1. Memory use
(what decides the GPU speed) is 4 bytes for every table and moment in P32, M1 and M2.

## 4. Stage 0: occupancy estimate (no runs)

For each potential of §5 and each GPU (H200, A100, V100, RTX 4500, K40): shared memory per block and
blocks per SM for FP64 vs FP32 storage at the cell sizes of the campaign, from `block_shmem_bytes` with
4-byte values and the register counts of the current build. Output: a table of where FP32 can at most
double the resident blocks (levels 22–28, limited by shared memory) and where shared memory is not the
limit (level 16: registers allow 8 blocks of 128 threads per SM, so FP32 helps there only through fewer
registers and less memory traffic). This tells which GPU timings are worth doing in stage 4.

## 5. Stage 1: single-point accuracy on the CPU

**Code.** A precision-templated copy of `mtpr_flat_site` in a new header `src/mtpr_flat_core_prec.h`:
template parameters for the value type and the accumulation type, and a stage mask for the Ssk runs.
The production header stays untouched until the decision. A driver `src/gpu/precision_test.cpp` (same
build recipe as `parity_test_gpu.cpp`, but CPU only) loads a potential and a cfg file and evaluates
every configuration in P64 and in each variant. It reports:

- energy error per atom (max, RMS), force error per component (max, RMS, and relative to |F|), stress
  error;
- per site: κ (§2), the largest |moment| and |sed|, so that the error can be tied to the level;
- the stage that dominates the error (Ssk runs).

**Potentials and sets** (local paths, all fitted, no new fits needed):

| system | levels | potentials | configurations |
|---|---|---|---|
| C/N (the user's) | 16, 24 | `mlip-3_gpu/bench/fitted16.mtp`, `bench/slae/out_cn24_REF.mtp` | `bench/train_c24/train_short.cfg` (476) |
| Ta-V-Cr-W | 4–28 | `mlip2paper_bench/tavcrw/run/tav{04..28}.mtp` | `tavcrw/data/test_in.cfg`, `test_ood_0K.cfg`, `test_ood_2000K.cfg` |
| Si-O | 18–26 | `mlip2paper_bench/run/sio{18..26}.mtp` | `kernel_auto/sio_parity.cfg` (calc) and MD snapshots of the campaign cells |
| Al, Mo | 16 | `mlip2paper_bench/run/{al,mo}.mtp` | MD snapshots of the campaign cells |

Ta-V-Cr-W gives the trend over levels on one data set; C/N L24 is the production case.

**Proposed acceptance criteria** (to be agreed before the runs): on every set, energy error ≤ 0.1 meV/atom
(max), force RMS error ≤ 1 % of the potential's own fitting force RMS and ≤ 1 meV/Å, worst force
component ≤ 10 meV/Å. A variant that misses these at some level is reported with the level where it
stops working.

## 6. Stage 2: smoothness and force consistency

Rounding noise that is small on average can still break relaxations if the energy surface becomes
rough. For a few configurations per potential:

- move one atom along a line in steps of 1e-4 to 1e-2 Å, evaluate E in P64 and each variant, and
  measure the noise of E(x) around a smooth fit;
- compare analytic forces with central finite differences of the energy at several step sizes. The
  smallest step at which they still agree is the noise floor a minimizer will see.

## 7. Stage 3: MD and relaxation (LAMMPS, CPU path)

**Code.** An environment switch in the CPU evaluation of the branch (`MLIP_FLAT_PREC=64|32|m1|m2`,
default 64) that routes `CalcSiteEnergyDersFlat` through the templated core, so the existing LAMMPS
interface and inputs are used unchanged. Build: MPI LAMMPS on the Xeons (or EPYC on calc).

**Runs**, each in P64 and the candidate variants, same seeds:

- NVE energy conservation, 1 fs, 50 ps after equilibration: Al 500 atoms (600 K), c-Si 512 atoms with
  Si-O L26 (1500 K), Ta-V-Cr-W L28 2000 atoms (2000 K), C/N diamond 1000 C + 1 N interstitial with the
  user's L24 potential (2800 K, the production case). Metrics: drift (meV/atom/ns), fluctuation of the
  total energy, divergence time of the trajectories from P64 (should match the P64 run with perturbed
  last digits, i.e. normal chaotic divergence).
- Relaxation: a vacancy in Ta-V-Cr-W (L24, L28) and the N interstitial in diamond (L24), FIRE and CG to
  fmax 1e-3 eV/Å (and 1e-4 to see where it stops). Metrics: steps, final energy vs P64, whether it
  converges at all.
- NPT short runs for the C/N case: virial (pressure) noise.

## 8. Decision gate

Report stages 0–3 to the user. Continue to the GPU only if a variant (most likely M1 or M2) meets the
criteria of §5 on the production potentials, shows no NVE drift beyond P64's, and relaxes to 1e-3 eV/Å
like P64; and if stage 0 shows enough occupancy to gain. If only some levels pass, the option can be
offered per level with a clear statement of the limit.

## 9. Stage 4: GPU kernel (only after the gate)

- Template `mtpr_block_site` and the six block-kernel variants (src/gpu/mtpr_cuda.cu) on the value
  type, with FP64 accumulation where the chosen variant needs it; the thread-per-site fallback through
  the templated core. `block_shmem_bytes` takes the value size. The auto-selection cache key gets the
  precision.
- Opt-in by `pair_style mlip ... precision=fp32|mixed` (and an environment override for tests); FP64
  default; training and `mlp train --gpu` untouched.
- Checks: a tolerance-based parity test against P64 (the existing bit-level parity runs stay for P64),
  LAMMPS thermo vs the CPU variant of stage 3, 1000-call runs on the K40.
- Timing: A/B FP64 vs FP32 on H200, A100, RTX 4500 (calc, or the HSE test partition for single runs),
  on the campaign cases: Al/Mo/K L16, Si-O L18–26, Ta-V-Cr-W L4–28. Expected: largest gains on the
  RTX 4500 (FP64-bound) and at levels 22–28 on H200/A100 (occupancy); little at L16 on H200/A100.

## 10. Open points for the user

1. Acceptance thresholds of §5: fixed numbers, or relative to each potential's fitting error only?
2. Is a pure FP32 option wanted at all if a mixed variant is nearly as fast?
3. Which systems matter most besides the C/N production potential?

## 11. Stage 1 results (2026-11-13)

Code: `src/mtpr_flat_core_prec.h` (templated copy of `mtpr_flat_site`, loop-form chain, host only) and
`src/tools/precision_test.cpp`; build against the serial `lib/lib_mlip.a` of this worktree
(`./configure --no-mpi`, devtoolset-11, `g++ -O2 -std=c++11 -ffp-contract=off`, no FMA). Sweep:
`bench/precision/run_stage1.sh` (job 29326915, partition `new`), raw output in `bench/precision/results/`.
The templated copy in FP64 matches the production path exactly (0.0 on every set). Errors are against
production FP64; all sums over atoms (S7) are FP64 in every variant.

Sets: Ta-V-Cr-W L4–28 on `test_in` (1338 cfgs, 51795 atoms), `test_ood_2000K` (108), `test_ood_0K` (9);
C/N L16 and L24 on `train_short.cfg` (476 cfgs, 102134 atoms; contains close-contact cfgs with forces
up to ~5000 eV/Å, RMS force 29 eV/Å at L24); Si-O L18–26 on `sio_parity.cfg` (2 cells, 4168 atoms,
no reference data, near-relaxed). Al/Mo not run (no cfg set yet).

Worst case over all sets of a system (max over cfgs; force RMS over all components):

| system | variant | E max meV/atom | F RMS meV/Å | F RMS / fit F RMS | F max meV/Å | stress max MPa |
|---|---|---|---|---|---|---|
| Ta-V-Cr-W L4–28 | P32 | 0.017 (L28) | 0.0084 (L28) | 7.3e-5 | 0.27 (L28) | 0.53 |
| | M1 | 0.0045 | 0.0080 | 7.0e-5 | 0.20 | 0.47 |
| | M2 | 0.0039 | 0.0037 | 3.2e-5 | 0.041 | 0.24 |
| C/N L16 | P32 | 0.0036 | 0.0074 | 2.8e-5 | 0.13 | 0.52 |
| | M2 | 0.0028 | 0.0061 | 2.3e-5 | 0.19 | 0.57 |
| C/N L24 | P32 | 0.017 | 0.071 | 2.5e-6 | 11 (on ~kV/Å cfgs) | 2.5 |
| | M1 | 0.0055 | 0.056 | 1.9e-6 | 6.8 | 1.6 |
| | M2 | 0.0054 | 0.056 | 1.9e-6 | 7.1 | 1.3 |
| Si-O L18–26 | P32 | **0.43** (L24) | 0.0081 | – | 0.036 | 0.10 |
| | M1 | 0.0049 | 0.0061 | – | 0.030 | 0.11 |
| | M2 | 0.0049 | 0.0051 | – | 0.020 | 0.095 |

Findings:

- Every variant is 3–4 orders of magnitude below the fitting error: relative force error ~2e-6
  (|dF| RMS / |F| RMS) everywhere, ≤ 7e-5 of the fit force RMS. The proposed limits of §5 hold for all
  variants except P32 energy on Si-O and the absolute 10 meV/Å component limit on the C/N L24 close-contact
  configurations (relative error there is the same ~2e-6; the limit should be relative to |F|).
- P32's Si-O energy error (0.2–0.4 meV/atom, mostly a bias) comes from the site energy sum in FP32
  starting at the species constant (−631 / −562 eV: FP32 spacing 6e-5 eV at that size). Adding the
  constant (or the whole S4 sum) in FP64 removes it: M1 is ≤ 0.005 meV/atom there. A pure FP32 option
  should therefore keep at least S4 in FP64 (one double add per site); P32 as defined is not a candidate.
- κ grows with level (median 1 at L4, ~30 at L16–24, 200–400 at L28 and Si-O L24–26, ~100 for C/N L24),
  with sum|c_i B_i| up to 5e3 eV (Ta-V-Cr-W L28) and 3.5e4 eV (C/N L24) per site, but the observed errors
  stay far below ε32 × sum|c_i B_i|: the rounding errors of the terms do not add up coherently.
- Error attribution: the per-neighbor part (Tab32) and the chain (Chain32) contribute comparably at
  L16–24; at L28 and C/N L24 the chain dominates the forces. M2 (FP64 chain sums) halves the force error
  at L24–28 relative to M1; M1 vs P32 differs mainly in energy.
- Open: these are single points. Rounding noise is not smooth in the positions, so stages 2 (E(x) scans,
  finite differences) and 3 (NVE drift, relaxations to 1e-3 eV/Å) are still the deciding tests: the
  per-atom energy noise ~1e-3 meV/atom RMS means ~1e-3 eV of total-energy noise in a 1000-atom cell,
  which is the scale at which an energy-based line search could stall.

## 12. Stage 2 results (2026-11-13)

Code: `src/tools/smoothness_test.cpp` (the test potential class moved to `src/tools/precision_mtpr.h`, which
also adds the variant **P32e** = P32 with the site energy sum S4 in FP64, the fix of §11). Sweep:
`bench/precision/run_stage2.sh` (job 29326916), raw output in `bench/precision/results2/`. Scans of 101
points, s = −5e-3 .. 5e-3 Å, step 1e-4 Å, along D: **all** = every atom along F/|F| (the first direction of a
line search), **atom** = the atom with the largest |F| along its force. Energy noise = RMS of
E_v(s) − E_P64(s) after removing a degree-4 fit (total energy, eV); s_min = 10 × noise / |dE/ds| = the
smallest step whose energy change stands out of the noise.

P32e in stage 1 (rerun of the worst sets): energy max 0.0093 meV/atom (C/N L24), 0.0051 (Si-O L24),
0.0053 (Ta-V-Cr-W L28); forces identical to P32. So the Si-O energy problem of P32 is fully fixed by S4 in FP64.

Energy noise along a line, all atoms moving (eV; FP64 for comparison):

| case | N | dE/ds eV/Å | P64 | P32 | P32e | M1 | M2 | s_min (M2) Å |
|---|---|---|---|---|---|---|---|---|
| Ta-V-Cr-W L16, 2000 K | 54 | −19.8 | 1e-13 | 1.8e-5 | 5.5e-6 | 3.8e-6 | 3.4e-6 | 1.7e-6 |
| Ta-V-Cr-W L24, 2000 K | 54 | −19.6 | 2e-13 | 5.6e-5 | 9.4e-6 | 6.5e-6 | 5.3e-6 | 2.7e-6 |
| Ta-V-Cr-W L28, 2000 K | 54 | −19.6 | 2e-13 | 1.0e-4 | 2.6e-5 | 2.7e-5 | 1.7e-5 | 8.5e-6 |
| Ta-V-Cr-W L28, test_in #807 | 128 | −26.5 | 5e-13 | 1.5e-4 | 4.0e-5 | 3.5e-5 | 2.1e-5 | 8.1e-6 |
| C/N L16, #405 | 215 | −43.7 | 9e-11 | 1.1e-4 | 9.1e-5 | 6.7e-5 | 6.9e-5 | 1.6e-5 |
| C/N L24, #405 | 215 | −57.8 | 6e-11 | 2.7e-4 | 1.7e-4 | 1.5e-4 | 9.8e-5 | 1.7e-5 |
| Si-O L24, near-relaxed | 4096 | −5.2 | 5e-9 | 1.7e-2 | 8.2e-4 | 5.4e-4 | 5.1e-4 | 9.7e-4 |
| Si-O L26, near-relaxed | 4096 | −0.052 | 4e-9 | 1.7e-2 | 1.7e-4 | 1.4e-4 | 1.1e-4 | 2.2e-2 |

Findings:

- **The energy is rough in every FP32 variant.** The noise is 5–7 orders of magnitude above FP64 and
  grows like σ_site √N with σ_site ≈ 1–2 µeV (Ta-V-Cr-W) to ~7 µeV (C/N L24, Si-O): the per-site FP32
  arithmetic (tables and chain), not the summation. M1 and M2 cut it by only 20–40 % vs P32e; P32's
  extra noise on Si-O is again the FP32 S4 sum.
- **The forces stay accurate and nearly smooth**: the error of dE/ds = −F·D is 1e-6 – 7e-5 eV/Å, its
  rough part a bit smaller; M2 halves it at L24–28. A force-only method (MD integration, FIRE) sees forces
  ~100× below a 1e-3 eV/Å convergence threshold.
- **But forces and energy are no longer consistent at small scales.** Central differences of the FP32
  energy match the forces only down to h ≈ 1e-2 Å (best agreement ~1e-3 – 5e-3 eV/Å, truncation-limited
  above); below that the difference is noise, ~1 eV/Å at h = 1e-4 Å and tens of eV/Å at 1e-6 Å. FP64
  agrees to ~1e-8 eV/Å at h ≈ 1e-5 Å.
- **Consequence for relaxations:** an energy-based line search cannot resolve steps below s_min. For
  the near-relaxed 4096-atom Si-O L26 cell (max |F| 0.018 eV/Å) s_min is already ~0.02 Å for the best
  variant, and it grows as 1/|F| on the way to fmax 1e-3 eV/Å — the TF32 failure mode of the NVIDIA post.
  Line searches that rely on forces (LAMMPS `min_modify line quadratic`, FIRE) should be unaffected;
  `backtrack` (energy-only acceptance) is expected to stall. Stage 3 tests this directly.
- **Candidates for stage 3:** P32e (pure FP32 + FP64 site energy sum; cheapest on the GPU) and M2
  (FP64 sums everywhere; lowest force and energy noise, but FP64 adds in the chain, which costs on the
  RTX 4500). M1 is dropped: it adds FP64 work for little gain over P32e. P32 is dropped (§11).
