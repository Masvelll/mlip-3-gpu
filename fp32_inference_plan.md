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

**Code.** An environment switch in the CPU evaluation of the branch (`MLIP_FLAT_PREC=64|32|p32e|m2`,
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

Report stages 0–3 to the user before the GPU port. Assess static errors relative to the fitted
potential's errors and the user's intended observables; the proposed §5 numbers are diagnostics,
not universal limits. A candidate should show no materially increased NVE drift relative to FP64
at the same timestep, accounting for finite-trajectory variability. Assess dynamics and each
minimizer separately: successful FIRE relaxation does not imply successful CG line search, and CG
failure alone does not disqualify an MD mode. Confirm that stage 0 offers a plausible occupancy or
throughput gain. Report any restrictions by potential, level, and intended use explicitly.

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
  FIRE is expected to tolerate this better. LAMMPS `min_modify line quadratic` also checks energy,
  so it can still stall; both CG line searches need actual Stage 3 testing. See §13.
- **Candidates for stage 3:** P32e (pure FP32 + FP64 site energy sum; cheapest on the GPU) and M2
  (FP64 sums everywhere; lowest force and energy noise, but FP64 adds in the chain, which costs on the
  RTX 4500). M1 is dropped: it adds FP64 work for little gain over P32e. P32 is dropped (§11).

## 13. Stage 3 implementation and reference correction (2026-11-13)

Implemented CPU-only `MLIP_FLAT_PREC=64|32|p32e|m2` in the LAMMPS/Wrapper interface,
with FP64 as the unchanged default. Pure P32 is included as a comparison, as agreed in
Claude session `e203c50c-1e4f-4fbd-8520-94b6667f3734` after §12 was written.
The environment switch does not affect direct `mlp train` or `mlp calc-efs` commands;
C++ callers can opt in with `MLMTPR::SetInferencePrecision`. Wrapper training, selection,
and GPU combinations reject reduced precision. Unsupported basis/fast-path configurations
and mixed-precision gradient preparation also reject it. No GPU kernel has been changed.

Scripts and usage: §14 below. Experiments use an isolated MPI build,
`-ffp-contract=off`, identical FP64-equilibrated starting states, FP64 re-evaluation of
saved coordinates/velocities, and a last-digit velocity perturbation of FP64. Reported
energy drift and drift of FP64 energy on each trajectory are measured separately.
Relaxations use max **per-atom force norm**, with final forces rechecked in FP64.
The 1e-4 target continues from each method's own 1e-3 result. Ta-V-Cr-W vacancy cells
contain 127 atoms; the MD cell contains 2000 atoms. Raw files and private potentials
remain ignored under `bench/precision/stage3/`.

**C/N model correction:** §5 and stages 1–2 used `bench/slae/out_cn24_REF.mtp`.
Inspection of `bench/slae/exact.sh` and its training log shows that this is a regression-test
output (one training iteration on `cn2.cfg`), not the production fitted potential.
Its FP64 1001-atom diamond/interstitial reference becomes unstable at 2800 K with both
1 fs and 0.5 fs timesteps. This does not establish a precision problem. The old C/N
numbers remain valid for that particular file, but must not be called production results.

The actual files in `~/diamond/mtp24CN/` were checked. Short MD pilots pass for the
historical benchmark `init/fitted24.mtp`, MD's `md/curr.mtp`, and the newest fitted file
found, `init_mymlp/fitted4_24_short.mtp` (2026-01-17). The latter is used for Stage 3
production C/N runs and repeat single-point accuracy tests. SHA256:
`cc5c58900a9b7592acba81febb083d3c1557c4e2ee56f418870f0c3494a229c6`.
The failed regression-model experiments are preserved separately.

Completed Ta-V-Cr-W vacancy results already demonstrate the distinction between
minimizers: FIRE reaches 1e-4 eV/Å in FP64, P32, P32e, and M2 at L24 and L28.
Both CG line searches sometimes stop with `linesearch alpha is zero` above the requested
force tolerance, including quadratic. This corrects the earlier prediction that quadratic
would be unaffected. Results and the status of pending long MD runs are recorded in §15 and the generated analysis files.

The proposed static-error limits are diagnostics, not a universal veto on a speed-oriented
mode. MD suitability and tight minimization suitability are assessed separately; chaotic
trajectory divergence is not itself a failure. A GPU-port decision still requires the MD
results and a hardware-specific speed/occupancy assessment.

## 14. Reproducing Stage 3

From `/beegfs/home/pmaslov/mlip-3_fp32` on this cluster:

```sh
mkdir -p bench/precision/stage3
sbatch -o bench/precision/stage3/build-%j.log bench/precision/build_stage3.sbatch
# After the build succeeds:
sbatch -o bench/precision/stage3/validation-%j.log bench/precision/validate_stage3.sbatch
sbatch --array=0-7%4 -o bench/precision/stage3/study-%A_%a.log bench/precision/stage3_jobs.sbatch --tag new-study
# After the calculations finish:
python bench/precision/analyze_stage3.py bench/precision/stage3/new-study
```

The build script snapshots sources to `bench/precision/stage3/source.tar`, compiles an
isolated MPI MLIP, then links the MLIP pair style into the installed LAMMPS 29 Aug 2024
Update 2 library without modifying that installation. It requires the existing LAMMPS
archive and main object under `~/mylammps/src`, modules `devtoolset/11` and
`mpi/impi-5.0.3`, and the cluster zlib runtime. It runs the precision integration test
on C/N and Ta-V-Cr-W inputs. The validation script runs the existing MLIP self-tests
and checks the LAMMPS environment switch. Private model files are not distributed.

Array indices: 0 Al NVE, 1 Si NVE, 2 Ta-V-Cr-W L28 NVE, 3 C/N NVE,
4 Ta-V-Cr-W L24 vacancy, 5 Ta-V-Cr-W L28 vacancy, 6 C/N relaxation, 7 C/N NPT.
Each job requests 32 CPU ranks on one node. Default equilibration is 5 ps NVT;
NVE runs for 50 ps and NPT for 5 ps, at 1 fs. The generated lattice sizes and seeds
are explicit in `stage3.py`; model and executable hashes, arguments, and job IDs
are saved with each case. An existing output directory is never overwritten.
For a quick smoke test, append `--equil 100 --steps 200 --dump-every 100` and use a new tag.
`--model /absolute/path/to/model.mtp` overrides the selected case's model explicitly.

For normal CPU LAMMPS inference:

```sh
MLIP_FLAT_PREC=p32e path/to/lmp_stage3 -in input.lammps
# input.lammps uses: pair_style mlip load_from=potential.mtp
```

Use `32` for pure FP32 within a site, `m2` for FP64 accumulation at the designated
stages, or `64`/unset for production FP64. Site-to-system sums remain FP64 in all
modes. CPU timings of these experimental loop evaluators do not estimate GPU speed.
The GPU work is still a separate next stage.

Analysis writes JSON including drift, energy fluctuations, block slopes, temperature,
pressure statistics, energy/force/pressure discrepancies on identical snapshots,
trajectory separation from FP64, and FP64 checks of relaxation endpoints. It compares
reported and re-evaluated energy slopes at **identical saved timesteps**; it also
retains the denser original thermo slope separately. Block slopes describe variability,
not confidence intervals. Short pilots establish execution correctness, not long-time
MD stability. Pointwise chaotic divergence is compared with the perturbed FP64 run.

## 15. Stage 3 results and running calculations

Implementation checks passed: exact E/F/stress agreement between production dispatch
and the Stage 1 evaluator in all modes, switching back to FP64, invalid precision and
unsupported fast-path rejection, mixed gradient rejection, LAMMPS GPU/training-combination
rejection, and identical default/explicit-FP64 thermo. All 75 existing MLIP self-tests
passed. Logs: `bench/precision/stage3/{link-29326952.log,validation-29326969.log,validation/mlptest.log}`;
production C/N dispatch also passed in job 29326971.

Completed FIRE endpoints, maximum per-atom force norm re-evaluated in FP64 (eV/Å),
requested tolerance 1e-4:

| system | FP64 | P32 | P32e | M2 |
|---|---:|---:|---:|---:|
| Ta-V-Cr-W L24 vacancy, 127 atoms | 7.34e-5 | 8.70e-5 | 8.70e-5 | 7.88e-5 |
| Ta-V-Cr-W L28 vacancy, 127 atoms | 8.35e-5 | 9.78e-5 | 9.78e-5 | 8.50e-5 |
| Production C/N L24 interstitial, 1001 atoms | 5.88e-5 | 5.98e-5 | 5.98e-5 | 6.76e-5 |

FIRE used similar iteration counts across modes. Energy-sensitive CG was less robust:
production C/N P32e and M2 quadratic endpoints were about 0.0034 and 0.0032 eV/Å,
respectively. Backtrack also stalled. Even FP64 backtrack stopped at 0.00045 eV/Å on
this C/N case, so the tight target was not reached by every reference minimizer.
These results support a force-based minimizer for reduced precision; they do not
justify declaring all relaxation methods interchangeable.

The complete Al 50 ps NVE run finished. FP64 energy slopes on the saved snapshots
(meV/atom/ns) were -0.0118 (FP64), -0.0075 (P32 and P32e), -0.0157 (M2), and +0.0024
(the last-digit-perturbed FP64 trajectory). No extra drift is apparent on this test;
a single trajectory and finite sampling do not constitute a universal conservation bound.
Maximum energy-reporting discrepancies were 0.000147 (P32), 0.000102 (P32e), and
0.000053 meV/atom (M2).

The fitted C/N single-point repeat covers 476 configurations / 102134 atoms. Its
fit energy RMS is 5.487 meV/atom and fit force RMS is 217.10 meV/Å on this set;
the templated FP64 check again agrees exactly with the production evaluator.

| variant | max energy error, meV/atom | force RMS error, meV/Å | max force-component error, meV/Å |
|---|---:|---:|---:|
| P32 | 0.01030 | 0.01577 | 0.3379 |
| P32e | 0.005263 | 0.01577 | 0.3379 |
| M2 | 0.004423 | 0.01016 | 0.2404 |

These precision errors are far below the fitting residuals. They replace the regression-model
numbers when discussing this fitted C/N model; they do not by themselves establish MD stability.

Longer calculations still running at this checkpoint: Si and Ta-V-Cr-W NVE in
array 29326965, production C/N NVE/NPT in array 29326970. The 476-configuration
production C/N accuracy repeat (job 29326971) has finished. Raw and analyzed output directories:

- `bench/precision/stage3/full`: Al/Si/Ta-V-Cr-W dynamics and alloy relaxations;
  also contains the explicitly failed regression-model C/N relaxation.
- `bench/precision/stage3/production`: fitted C/N dynamics and relaxation.
- `bench/precision/stage3/cn-production-singlepoints.txt`: fitted C/N accuracy repeat.
- `bench/precision/stage3/pilot-{benchmark,md,latest}`: checks of all three fitted C/N files.

The analysis scripts report incomplete cases explicitly. Final collection job 29326974 runs
after the long jobs and refreshes `full/analysis.{json,txt}` and
`production/analysis.{json,txt}`. No GPU go/no-go decision has been made yet.

## 16. Stage 0 results: occupancy estimate (2026-11-13)

Script: `bench/precision/stage0_occupancy.py` (no runs). Blocks per SM = min(shared memory per SM /
`block_shmem_bytes`, registers, thread and block limits), 128 threads per block (160 on the K40), best
variant of each family. Register counts of the FP64 paper build from the campaign logs (shared 102,
shared6 80, shared8 64, global 96, global6 80, global8 64) are assumed unchanged in FP32; the kernel's
static shared memory is ignored; the largest neighborhood is assumed (column nbrs). Each cell:
shared family FP64->FP32 / global family FP64->FP32.

| case | nbrs | moments | FP64 KB | FP32 KB | H200 (sm_90) sh / gl | A100 (sm_80) sh / gl | RTX 4500 Ada (sm_89) sh / gl | V100 (sm_70) sh / gl | K40 (sm_35) sh / gl |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Al L16 | 50 | 350 | 11 | 6 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 4->4 / 4->4 |
| Mo L16 | 40 | 350 | 10 | 5 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 4->4 / 4->4 |
| Ta-V-Cr-W L4 | 40 | 2 | 2 | 1 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 4->4 / 4->4 |
| Ta-V-Cr-W L8 | 40 | 18 | 3 | 2 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 4->4 / 4->4 |
| Ta-V-Cr-W L12 | 40 | 84 | 5 | 3 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 4->4 / 4->4 |
| Ta-V-Cr-W L16 | 40 | 350 | 10 | 5 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 8->8 / 8->8 | 4->4 / 4->4 |
| Ta-V-Cr-W L20 | 40 | 1352 | 26 | 13 | 8->8 / 8->8 | 6->8 / 8->8 | 3->7 / 8->8 | 3->7 / 8->8 | 1->3 / 4->4 |
| Ta-V-Cr-W L24 | 40 | 4991 | 83 | 42 | 2->5 / 8->8 | 1->3 / 8->8 | 1->2 / 8->8 | 1->2 / 8->8 | 0->1 / 4->4 |
| Ta-V-Cr-W L28 | 40 | 17366 | 277 | 139 | 0->1 / 8->8 | 0->1 / 8->8 | 0->0 / 8->8 | 0->0 / 8->8 | 0->0 / 4->4 |
| Si-O L18 | 50 | 718 | 17 | 9 | 8->8 / 8->8 | 8->8 / 8->8 | 5->8 / 8->8 | 5->8 / 8->8 | 2->4 / 4->4 |
| Si-O L20 | 50 | 1352 | 27 | 14 | 8->8 / 8->8 | 6->8 / 8->8 | 3->7 / 8->8 | 3->6 / 8->8 | 1->3 / 4->4 |
| Si-O L22 | 50 | 2621 | 48 | 24 | 4->8 / 8->8 | 3->6 / 8->8 | 2->4 / 8->8 | 2->3 / 8->8 | 1->1 / 4->4 |
| Si-O L24 | 50 | 4991 | 85 | 43 | 2->5 / 8->8 | 1->3 / 8->8 | 1->2 / 8->8 | 1->2 / 8->8 | 0->1 / 4->4 |
| Si-O L26 | 50 | 9396 | 154 | 77 | 1->2 / 8->8 | 1->2 / 8->8 | 0->1 / 8->8 | 0->1 / 8->8 | 0->0 / 4->4 |
| C/N L24 | 100 | 4991 | 91 | 46 | 2->4 / 8->8 | 1->3 / 8->8 | 1->2 / 7->8 | 1->2 / 7->8 | 0->1 / 3->4 |

Findings:

- **The global variants are limited by registers, not shared memory, in FP64**: 8 blocks per SM at every level
  (their shared memory holds only the per-neighbor tables), so 4-byte values add no resident blocks
  there. The campaign's auto-selection picks a global variant at the high levels (logged us/site:
  about 4.8 global vs 7.3 shared, and 3.6 vs 5.5), so 4-byte values in shared memory add no blocks
  to the path the campaign uses. This is not a hardware ceiling: 8 blocks of 128 threads are 50 % of
  the 2048 threads of an SM (H200, A100), and the limit of 8 follows from the FP64 build's 64
  registers per thread, which this table assumes for FP32 as well. With 48 registers 10 blocks fit,
  with 40 12, with 32 16 (100 %). The capped variants get their count from `__launch_bounds__(128, n)`,
  so an FP32 build can ask for n = 10-16 and the compiler either meets it or spills; pointers, indices
  and the FP64 accumulators do not shrink. The table also lists the most resident variant of a family,
  which is not necessarily the fastest.
  The premise of §4 that FP32 "can at most double the resident blocks at levels 22-28" holds only
  for the shared family.
- **Shared family:** FP32 lifts it from 1-2 to 2-5 blocks per SM at L24 (H200 2->5, A100 1->3,
  RTX 4500 1->2), from 1 to 2 at Si-O L26, and makes L28 fit at all on H200/A100 (0->1). Whether
  shared at 3-5 blocks beats global at 8 is a timing question; at L20-22 it reaches 6-8 blocks on
  H200/A100, where it may.
- **Up to L16-18 nothing changes** on H200/A100/RTX 4500: registers limit both families.
- **Where FP32 can still pay:** (1) half the memory traffic of the moments, which the global variants
  read and write in global memory (the times chain is 55-81 % of the kernel time and memory-bound);
  (2) FP32 arithmetic on the RTX 4500 (FP64 1:64), which is independent of occupancy; (3) fewer
  registers per thread, i.e. more resident blocks for both families (above), and less spilling.
  The chain indices, synchronization and host work stay, so these do not multiply into the overall
  speed-up. None of it can be estimated without a kernel: the next comparison is a compiled P32e
  kernel against the fastest FP64 variant, recording registers, local (spill) bytes and run time.

## 17. FP32 block kernel prototype: registers and timings (2026-11-13)

Code: 9c57b13. `mtpr_block_site<WSG, T>`; T = float is P32e with two deviations from the CPU variant: the
distance is computed in FP32 from the rounded neighbor vector, and the sums over a block's threads
(central-atom force, virial) are FP32 before they are added in FP64. FP64 stay the position
differences, the site energy sum and the force scatter. Variants `sharedf`, `shared{8,12,16}f`,
`globalf`, `global{8,12,16}f` (number = `__launch_bounds__(128, n)`), by name in `MLIP_GPU_VARIANT` or
timed against each other with `autof`; `auto` stays FP64. A neighborhood too large for a forced FP32
variant still goes to the FP64 thread-per-site kernel (to be fixed before this is an option).
Scripts: `bench/precision/gpu/{k40_build_test.sbatch,hse/fp32_ab.sh,calc/fp32_ab_calc.sh}`.

FP64 path: parity passes on K40, A100 and RTX 4500; timings equal the paper binary within 0.1 % (RTX 4500,
A100) and the 8f3c3f1 build (K40; there `shared` has 106 instead of 104 registers, same blocks per SM).

Registers per thread / local bytes (FP64 build: shared 102, shared8 64, global 96, global8 64; 768-1136 B):

| GPU | sharedf | shared12f | shared16f | globalf | global12f | global16f |
|---|---|---|---|---|---|---|
| A100 (sm_80) | 56 / 384 | 40 / 416 | 32 / 448 | 64 / 512 | 40 / 576 | 32 / 624 |
| RTX 4500 Ada (sm_89) | 56 / 384 | 40 / 416 | 48 / 416 | 64 / 512 | 40 / 576 | 56 / 544 |
| K40 (sm_35, 160 threads) | 69 / 768 | - | - | 77 / 768 | - | - |

On the A100 `global16f` reaches 16 blocks per SM (all 2048 threads); the RTX 4500 has 1536 threads per
SM, so 12 blocks is its limit and the 16-block bound is not honored.

LAMMPS, µs per atom per step, mean of two runs (they agree within 0.5 %); FP64 = `auto`, FP32 = `autof`
of the same binary; "3 Nov" = main before the kernel work of 10-13 Nov (f5cc519, calc binary):

| case | atoms | RTX 4500: 3 Nov | FP64 | FP32 | FP32/FP64 | A100: FP64 | FP32 | FP32/FP64 |
|---|---|---|---|---|---|---|---|---|
| K L16 | 128000 | 0.781 | 0.493 | 0.092 | 5.4 | 0.107 | 0.083 | 1.29 |
| Al L16 | 131072 | 1.853 | 1.636 | 0.211 | 7.8 | 0.258 | 0.202 | 1.27 |
| Ta-V-Cr-W L16 | 128000 | 1.141 | 1.155 | 0.150 | 7.7 | 0.185 | 0.146 | 1.27 |
| Si-O L22 | 13824 | 6.20 | 5.50 | 0.66 | 8.3 | 0.889 | 0.610 | 1.46 |
| Si-O L24 | 13824 | 9.68 | 8.71 | 1.23 | 7.1 | 1.722 | 1.126 | 1.53 |
| Ta-V-Cr-W L24 | 27648 | 7.08 | 7.09 | 1.17 | 6.0 | 1.678 | 1.048 | 1.60 |
| Si-O L26 | 13824 | 13.98 | 12.75 | 3.23 | 4.0 | 3.233 | 2.182 | 1.48 |
| Ta-V-Cr-W L28 | 16000 | 17.92 | 17.79 | 6.77 | 2.6 | 6.095 | 4.505 | 1.35 |

Chosen FP32 variants: RTX 4500 `shared12f` at L16, `globalf`/`global8f`/`global16f` above; A100
`shared12f`/`shared16f` at L16, `global16f` from L22. K40 (bench_gpu, kernel only, 4096-atom diamond,
C/N): L16 10.3 -> 6.3 µs/atom (1.6x), L24 85.8 -> 66.0 (1.3x).

H200 NVL (HSE job 4512628, same binary and cases as the A100; registers as on the A100 except `globalf` 68):

| case | FP64 | FP32 | FP32/FP64 | FP32 variant |
|---|---|---|---|---|
| K L16 | 0.079 | 0.057 | 1.38 | shared16f |
| Al L16 | 0.175 | 0.140 | 1.25 | shared16f |
| Ta-V-Cr-W L16 | 0.122 | 0.098 | 1.25 | shared16f |
| Si-O L22 | 0.559 | 0.361 | 1.55 | global16f |
| Si-O L24 | 0.969 | 0.627 | 1.55 | global16f |
| Ta-V-Cr-W L24 | 0.865 | 0.564 | 1.53 | global16f |
| Si-O L26 | 1.733 | 1.194 | 1.45 | global12f |
| Ta-V-Cr-W L28 | 3.079 | 2.470 | 1.25 | global12f |

Si-O L26 FP64 is the better of two runs (`global8`); in the other the tuning mistimed `global8`
(16.2 µs/site in one call), kept `global6` and ran at 2.05.

GPU FP32 errors against the CPU FP64 path (parity_test_gpu): Ta-V-Cr-W L8-28 <= 0.003 meV/atom and
0.08 meV/Å; C/N L24 (fitted model, 512 atoms) 0.003 meV/atom, 0.11 meV/Å; Si-O L26 0.0013 meV/atom,
0.02 meV/Å: the same as the CPU variants of §11 and §15.

Stage 3 NVE runs finished since §15 (50 ps, 1 fs; drift of the FP64 energy re-evaluated on each
trajectory, meV/atom/ns; "64p" = FP64 with a last-digit velocity perturbation):

| run | FP64 | P32 = P32e | M2 | 64p | spread of 10 ps block slopes |
|---|---|---|---|---|---|
| c-Si 512 atoms, Si-O L26, 1500 K | -0.12 | +0.27 | -0.08 | +0.07 | 0.3-2 |
| C/N 1001 atoms, L24 fitted, 2800 K | -0.07 | -1.32 | +0.32 | +1.41 | 4-18 |

No drift attributable to the precision: the reduced-precision runs lie within the spread of the two
FP64 runs. The reported energy of pure P32 on Si is 4 times noisier (0.029 vs 0.008 meV/atom) and off
by up to 0.09 meV/atom; P32e's equals FP64's. Ta-V-Cr-W L28 NVE is still running.

## 18. `precision=fp32` option and FP32 fallback (2026-11-13)

Code: 32fd0ab. `pair_style mlip load_from=... [gpu=true] precision=fp32` (default `fp64`; Wrapper setting
`precision`). GPU: `mtpr_cuda_upload(P, fp32)` takes the FP32 block variants as the candidates of auto
mode; CPU, and the CPU evaluator after a device failure: `SetInferencePrecision("p32e")`. Rejected with
fitting, selection, extrapolation control and LOTF, and for potentials without the flat fast path.
`MLIP_GPU_VARIANT` chooses among the variants of the requested precision (an FP64 name with fp32 is
ignored with a message; `autof` or an FP32 name without the option still switches to FP32, for tests).
`MLIP_FLAT_PREC` (§13) stays as the CPU experiment switch for the other variants.

Fallback: neighborhoods that the FP32 block variants cannot take (too large for shared memory after the
global variant was tried, `MLIP_GPU_KERNEL=site`, R or power limits) run `mtpr_site_kernel_f` = the
P32e core of `mtpr_flat_core_prec.h`, now `mtpr_flat_site_prec_core` on raw pointers (device-capable)
with the host wrapper `mtpr_flat_site_prec`; it reuses the scratch of the FP64 kernel as floats. CPU
results of the core are unchanged (precision_test output identical to §11, dispatch test passes).

Checks (K40 job 29326985, RTX 4500 calc job 155338; scripts `bench/precision/gpu/k40_option_test.sbatch`,
`calc/fp32_option_calc.sh`):

- FP64 default: parity 1e-13..1e-12 on both GPUs, also the thread-per-site kernel; fallback test passes;
  `precision=fp64` thermo identical to no option; CPU and GPU FP64 thermo identical over 10 MD steps.
- `parity_test_gpu ... fp32`: errors of FP32 size on every path (kernel, CalcEFS, LAMMPS list) for C/N
  L16/L24, Ta-V-Cr-W L8/L24/L28, Si-O L26: <= 0.007 meV/atom, <= 0.12 meV/Å. With
  `MLIP_GPU_KERNEL=site`, and with a forced `sharedf` that does not fit (Ta-V-Cr-W L28 on the K40), the
  errors are again of FP32 size (before: 1e-13, i.e. FP64). `fp32cpu` (against the CPU in FP32):
  differences of the same size, as two FP32 evaluations with different rounding (FMA) must have.
- LAMMPS 10 MD steps, Al 500 atoms / c-Si 512 atoms L26: GPU fp32 vs GPU fp64 relative differences
  temp 4e-8 / 1e-7, pe 1e-7 / 6e-9 (0.0004 meV/atom), press 2e-4 / 7e-5 (0.1-0.3 bar); CPU fp32 vs GPU
  fp32 of the same size. The three rejected settings stop LAMMPS with the message.
- Timing with the option equals `MLIP_GPU_VARIANT=autof` within 0.5 % (RTX 4500: Al L16 0.208, Si-O L24
  1.22, Ta-V-Cr-W L24 1.16, L28 6.72 µs/atom/step). 1000 FP32 calls on the K40 at L16 and 100 at L24 pass.

Ta-V-Cr-W L28 NVE (2000 atoms, 2000 K), modes finished so far: FP64 +0.011, P32 -0.019 meV/atom/ns
(block slopes 0.0-0.25): no drift.

Open: GPU FP32 MD and FIRE relaxation (the block kernel takes the distance from the rounded vector and
sums a block's threads in FP32, unlike the CPU variant of §15); a tolerance-based FP32 parity test in
the acceptance scripts; user documentation with the FIRE-not-CG restriction; stage 2 scans and NPT with
more snapshots for the fitted C/N model.

## 19. Checks of the GPU FP32 path and the C/N repeats (2026-11-13)

**GPU MD and relaxations** (RTX 4500 Ada, calc jobs 155355/155356, binary of 32fd0ab; driver
`bench/precision/stage3_gpu.py`, analysis `analyze_stage3_gpu.py`, job `gpu/calc/fp32_stage3_gpu.sh`).
The runs of §7 with `gpu=true`, FP64 against `precision=fp32`, from the starting files of the CPU study
(same FP64-equilibrated states), serial LAMMPS stable_22Jul2025_update1; frames re-evaluated with the
FP64 GPU path. GPU FP64 reproduces the CPU FP64 relaxations (same iterations, fmax, energies).

NVE, 50 ps, 1 fs: drift of the FP64 energy on each trajectory, meV/atom/ns (64p = FP64 with a
last-digit velocity perturbation); errors of the FP32 run on its 51 frames; wall time FP64 -> FP32:

| run | FP64 | FP32 | 64p | block slopes | F err RMS / max, eV/Å | P err RMS, bar | wall, s |
|---|---|---|---|---|---|---|---|
| Al 500 atoms, L16, 600 K | -0.007 | -0.003 | -0.016 | 0.0-0.3 | 7.9e-7 / 3.8e-6 | 0.18 | 49 -> 10 |
| c-Si 512 atoms, Si-O L26, 1500 K | +0.28 | +0.09 | +0.03 | 0.1-1.5 | 3.9e-6 / 1.9e-5 | 0.25 | 359 -> 98 |
| Ta-V-Cr-W 2000 atoms, L28, 2000 K | +0.015 | +0.007 | -0.006 | 0.0-0.3 | 1.0e-5 / 8.6e-5 | 0.045 | 1993 -> 716 |
| C/N 1001 atoms, L24 fitted, 2800 K | +3.6 | +1.6 | +1.3 | 3-28 | 1.5e-5 / 1.0e-4 | 0.77 | 933 -> 166 |

No drift attributable to the precision. Energy error of the FP32 runs <= 0.003 meV/atom. C/N NPT
(5 ps, 51 frames): P err 0.65 bar RMS against fluctuations of 32000 bar, F err 1.5e-5 / 1.2e-4 eV/Å.
The pressure error of the GPU kernel on C/N (0.65-0.77 bar) is above the CPU variant's (0.29 bar):
the virial sum over a block's threads is FP32.

Relaxations, largest per-atom force of the endpoint re-evaluated in FP64, eV/Å:

| system | method | FP64 @1e-3 | FP32 @1e-3 | FP64 @1e-4 | FP32 @1e-4 |
|---|---|---|---|---|---|
| Ta-V-Cr-W L24 vacancy, 127 atoms | FIRE | 9.5e-4 | 9.5e-4 | 7.3e-5 | 8.1e-5 |
| | CG quadratic | 8.5e-4 | 1.5e-3 stall | 6.1e-5 | 1.3e-3 stall |
| | CG backtrack | 5.3e-4 | 9.0e-3 stall | 7.5e-5 | 1.7e-3 stall |
| Ta-V-Cr-W L28 vacancy, 127 atoms | FIRE | 9.6e-4 | 9.7e-4 | 8.3e-5 | 1.06e-4 |
| | CG quadratic | 9.7e-4 | 3.6e-3 stall | 7.8e-5 | 2.8e-3 stall |
| | CG backtrack | 7.1e-4 | 1.1e-2 stall | 4.4e-5 | 1.1e-2 stall |
| C/N interstitial, 1001 atoms | FIRE | 9.0e-4 | 7.8e-4 | 5.9e-5 | 1.37e-4 |
| | CG quadratic | 6.5e-4 | 4.1e-3 stall | 3.7e-5 | 4.5e-3 stall |
| | CG backtrack | 7.8e-4 | 4.3e-2 stall | 4.6e-4 (energy tol.) | 1.2e-2 stall |

- **FIRE in FP32 converges to 1e-3** in every case with the iteration counts of FP64 and energies equal
  to FP64 within 2e-6 meV/atom. At the 1e-4 target it stops by its own (FP32) forces while the true force
  is up to 1.4 times the target: ~1e-4 eV/Å is the FP32 force noise floor of these potentials.
- **CG in FP32 stalls** ("linesearch alpha is zero") in every case. For the C/N interstitial the stalled
  endpoint is **6.2 eV above the minimum** that FIRE and FP64 CG reach (-9263.96 against -9270.12 eV),
  with forces of only 4e-3 - 4e-2 eV/Å: a wrong structure without an error. The CPU runs of §15 show the
  same endpoint energy for P32, P32e and M2 (not noted there). For Ta-V-Cr-W the stalled endpoints are
  within 0.002 meV/atom of the minimum but miss the force target.
- Consequence: `precision=fp32` is for MD and for force-based minimizers (FIRE) down to ~1e-3 eV/Å;
  `min_style cg` (and other energy line searches) must not be used with it.

**Stage 2 with the fitted C/N L24 model** (`run_stage2_cn.sh`, job 29326990, `results2b/`; cfgs #405,
#120, #333 of `train_short.cfg`, 215-217 atoms): energy noise along a line, all atoms moving, P32
2.7-3.3e-4, P32e 1.6-1.7e-4, M1 1.2-1.3e-4, M2 1.0-1.1e-4 eV (FP64 ~3e-10); error of dE/ds 2-4e-5 eV/Å;
finite differences agree with the forces down to h ~ 1e-2 Å. The same as the numbers of §12, which
used the regression-test model: its conclusions hold.

**C/N NPT with 51 frames** (CPU, `stage3/npt-dense`, job 29326991): P err RMS 0.29 bar (P32, P32e),
0.13 bar (M2); E err max 0.0046 / 0.0031 / 0.0028 meV/atom; F err RMS 1.5e-5 / 1.5e-5 / 9.6e-6 eV/Å.

Still open: user documentation (with the minimizer restriction, possibly a run-time warning), a
tolerance-based FP32 parity test in the acceptance scripts, the M2 mode of the CPU Ta-V-Cr-W NVE run
(array 29326965, still running) and its collection job.

## 20. Where the FP32 kernel's time goes; FP64-era switches in FP32 (2026-11-13)

**Method.** A profiling copy of the kernel (`bench/precision/gpu/prof/make_stop_cu.py` ->
`mtpr_cuda_stop.cu`, not in `src/`) leaves `mtpr_block_site` after a stage chosen at run time
(`MLIP_GPU_STOP`), so a stage's time is the difference of two `bench_gpu` runs (CalcEFS per atom, forced
variant; `prof_stages.sh`, `prof_calc.sh`, `prof_hse.sh`). Cells of 4096-8192 atoms (`sio_parity.cfg`,
diamond 4096, K bcc 8192, `tav_bcc_4394.cfg` from `make_tav_cfg.py`): smaller than the LAMMPS cases
of §17, so the 16-block variants are not fully used on the A100/H200. Jobs: calc 155444 (RTX 4500,
sm_89-only build), HSE 4513450 (H200), 4513453 (A100).

Kernel time by stage, µs per atom (complete minus the run stopped at entry; FP32 = `globalf` on the
RTX 4500, `global16f` on the A100, `global12f` on the H200; FP64 = `global` / `global8`):

| GPU, case | precision | stage 0+1 | chain fw | energy | chain bw | stage 3 | kernel |
|---|---|---|---|---|---|---|---|
| RTX 4500, Si-O L24 | FP64 | 3.08 | 0.63 | 0.10 | 1.65 | 3.01 | 8.47 |
| | FP32 | 0.05 | 0.02 | 0.11 | 0.46 | 0.24 | 0.88 |
| RTX 4500, C/N L24 | FP32 | 0.08 | 0.02 | 0.02 | 0.31 | 0.26 | 0.69 |
| RTX 4500, Si-O L26 | FP32 | 0.05 | 0.26 | 0.21 | 2.00 | 0.14 | 2.66 |
| RTX 4500, Ta-V-Cr-W L28 | FP64 | 3.62 | 2.66 | 0.36 | 7.97 | 2.96 | 17.57 |
| | FP32 | 0.23 | 1.34 | 0.66 | 4.09 | 0.32 | 6.64 |
| A100, Si-O L24 | FP64 | 0.12 | 0.20 | 0.16 | 0.59 | 0.31 | 1.38 |
| | FP32 | 0.10 | 0.12 | 0.00 | 0.56 | 0.20 | 0.98 |
| A100, Ta-V-Cr-W L28 | FP64 | 0.37 | 1.31 | 0.28 | 3.65 | 0.35 | 5.96 |
| | FP32 | 0.29 | 0.87 | 0.31 | 3.06 | 0.20 | 4.73 |
| H200, Si-O L24 | FP64 | 0.04 | 0.04 | 0.08 | 0.35 | 0.17 | 0.68 |
| | FP32 | 0.05 | 0.04 | 0.03 | 0.27 | 0.14 | 0.53 |
| H200, Ta-V-Cr-W L28 | FP64 | 0.22 | 0.55 | 0.31 | 2.07 | 0.16 | 3.31 |
| | FP32 | 0.12 | 0.41 | 0.21 | 1.61 | 0.14 | 2.49 |

- **Level 16:** on the RTX 4500 the FP32 kernel takes 0.01-0.03 µs per atom (FP64 0.4-2.2); the LAMMPS
  step of §17 (0.09-0.21) is then host and LAMMPS time. On the A100/H200 the L16 kernel is also within
  the noise of the host part of the call. Kernel work cannot speed level 16 up further.
- **Levels 24-28: the backward chain is 45-75 % of the FP32 kernel** on all three GPUs (and 43-63 % of
  the FP64 kernel on the A100/H200). On the RTX 4500 FP32 removed the arithmetic-bound stages 1 and 3
  (factors 10-100) and exposed it. On the A100/H200 the backward chain itself gains only 1.05-1.3x
  from FP32: it is not limited by the size of the values.
- Per term the backward chain costs 1.5-4 times the forward one (two entries per chain term, each an
  8-byte table read plus gathers from two arrays, `sed` and `mom`), i.e. 3-8 times in total.
- The serial site energy sum is 0-15 %, stage 3 4-37 % (largest at L24).

**Thread balance is not the cause.** `bench/kernel_opt/chain/chain_load.py`: the longest backward
target has 1397 (L24) / 2521 (L26) / 5012 (L28) entries against 66 / 90 / 150 forward, and the
critical path per block is ~4 times the forward one (2.4-3 times the ideal with split targets). But
ordering the targets longest first (`MLIP_GPU_CHAIN_SORT=1`, warp iterations 2.05 -> 1.3 times the ideal)
changes the FP32 timings by -3 .. +3 % (below), and the split, LPT-balanced backward chain tried in FP64 on the
H200 was 3-14 % slower (gpu-kernel-opt notes). Idle threads of a block cost nothing while other blocks
keep the SM busy; the pass is bound by its memory traffic per term.

**Existing switches with FP32** (RTX 4500, LAMMPS cases of §17, `autof`, calc job 155472,
`calc/fp32_knobs_calc.sh`; µs per atom per step, base = mean of two runs):

| case | base | CHAIN_SORT=1 | SPLIT3=0 | TPB=64 | TPB=96 | TPB=192 | TPB=256 |
|---|---|---|---|---|---|---|---|
| Si-O L24 | 1.256 | 1.234 | 1.304 | 1.795 | 1.264 | 1.319 | 1.494 |
| Ta-V-Cr-W L24 | 1.184 | 1.222 | 1.236 | 1.766 | 1.183 | 1.267 | 1.452 |
| Si-O L26 | 3.276 | 3.186 | 3.301 | 4.027 | 3.198 | **2.487** | 2.788 |
| Ta-V-Cr-W L28 | 6.863 | 6.710 | 6.701 | 8.495 | 6.899 | 8.251 | 7.848 |
| Ta-V-Cr-W L16 | 0.155 | 0.155 | 0.155 | 0.164 | 0.162 | 0.196 | 0.250 |

(TPB != 128 leaves only the uncapped variants.) Nothing helps in general: the stage-3 split stays on,
128 threads stays the block size; 192 threads gain 24 % for Si-O L26 only and lose 5-20 % elsewhere.

**What is left.** (1) A different backward pass, e.g. scatter form over the forward terms (one 8-byte
read per chain term instead of two, `sed[w]` held in a register, two atomic adds; FP32 only, results
then vary in the last bits from run to run as the forces already do): an experiment of uncertain
gain, bounded by the backward share (at most ~1.3-1.5x of the kernel at L24-28 if the pass became as
cheap as the forward one per term). (2) Block size as a tuned dimension (case-dependent, up to 24 %).
(3) The host side for level 16 and below. Tensor cores: only stages 1 and 3 (5-45 % of the FP32 kernel
at L24, 5-10 % above) are dense products; not worth it before (1).

## 21. Separate backward-chain experiment

The FP32 inference work through `7996e05` is merged into main.
The proposed opt-in scatter backward pass, dependency-order requirements,
correctness gates, benchmark matrix and keep/drop criteria are documented in
[`fp32_backward_plan.md`](fp32_backward_plan.md). This is a follow-up plan;
no scatter implementation is enabled by the inference merge.

## 22. Small cell, low level: carbon L12, 999 / 990 atoms on the RTX 4500 (2026-11-13)

The case of `bench/precision/diamond_l12_rtx_20261113` (Astra; 17.85 Å cell, 3000 K, skin 2 Å,
`precision=fp32`): step 0.30-0.32 ms, of which the potential kernel is 204 µs (Nsight, `test/gpu/timeline.md`
on branch fp32-lowlevel-chunks). The model is small: 46 basic moments, 117 chain terms, 29 scalar moments.
Driver `bench/precision/gpu/l12/l12_latency.py`, job `l12_latency_calc.sh` (calc 155626; LAMMPS with
the stop kernel of §20 built as `lmp_serial_gpu_fp32stop`, job 155625).

**Stage profile.** Static atoms (no integrator: every step is a force call on the same list, reused
on the device), kernel stopped after each stage; µs per force call, `shared8f`, one chunk
(`sharedf`, `shared12f` and the 990-atom cell agree within 3 µs per stage):

| | entry (host, LAMMPS, launch) | stage 0 | stage 1 | chain fw | energy | chain bw | stage 3 | kernel |
|---|---|---|---|---|---|---|---|---|
| cumulative | 85.0 | 110.8 | 237.3 | 242.6 | 247.7 | 254.3 | 287.9 | |
| stage | 85.0 | 25.8 | **126.5** | 5.3 | 5.1 | 6.6 | 33.6 | 202.9 |

The kernel total reproduces the Nsight figure. **Stage 1 (basic moments) is 62 % of the kernel**; the
chains and the energy sum together 8 %, stage 3 17 %, stage 0 13 %. In stage 1 each basic moment is
one thread that walks the ~90 kept neighbors and recomputes d^k and the coordinate powers by repeated
multiplication, with a division, for every (moment, neighbor) pair. With eight chunks the entry part is
20 µs longer (106 µs), the stages the same.

**Existing switches** (MD benchmark, frozen `lmp_serial_gpu_fp32b`, two runs each; ms per step, gain
over the default):

| setting | 999 atoms | | 990 atoms | |
|---|---|---|---|---|
| default (auto, 8 chunks) | 0.3055 | | 0.3344 | |
| 1 chunk | 0.3020 | +1.2 % | 0.3195 | +4.7 % |
| 1 chunk, `shared8f` | 0.3022 | +1.1 % | 0.3171 | +5.5 % |
| 1 chunk, `sharedf` / `shared12f` / `shared16f` | 0.310 | -1.4 % | 0.315-0.322 | +4..6 % |
| 1 chunk, `globalf` / `global12f` | 0.376 / 0.326 | -19 / -6 % | 0.394 / 0.333 | -15 / +1 % |
| 1 chunk, TPB 32 / 64 / 96 | 0.423 / 0.323 / 0.311 | -28 / -6 / -2 % | 0.438 / 0.331 / 0.340 | -24 / +1 / -2 % |
| 1 chunk, TPB 160 / 192 | 0.306 / 0.328 | -0.2 / -7 % | 0.311 / 0.352 | +8 / -5 % |
| 1 chunk, SPLIT3=0 | 0.3025 | +1.0 % | 0.3149 | +6.2 % |
| 1 chunk, CHAIN_SORT=1 | 0.3021 | +1.1 % | 0.3121 | +7.2 % |

(The 990-atom cell rebuilds its neighbor list during the runs, so its values scatter by 2-4 %; every
one-chunk setting gains there.) Nothing beyond the one-chunk gain. In particular more resident blocks
do not help: smaller blocks and the 12- and 16-block variants are slower. The expectation that this
size is limited by the number of sites in flight ("waves") was wrong; the kernel is limited by the
amount of work in stage 1.

**Candidate.** Per-neighbor power tables for stage 1 (the tables of the CPU flat core: one thread per
neighbor fills d^-k and the coordinate powers once, the moment threads then only multiply and add).
In FP64 this was tried as `MTPR_BK_TAB=2` (gpu-kernel-opt, bench/kernel_opt, not merged): stage 1 fell
5 times (C/N L24 on the A100: 0.26 -> 0.05 µs/atom), LAMMPS steps at low levels gained 4-18 % (A100:
K L16 -12 %, Al L16 -10 %, Ta-V-Cr-W L8 -18 %, Al 500 atoms -12 %; H200 Al L16 -4 %), but the tables cost
shared memory and occupancy at L24-28 (up to 1.6x slower) and the K40 lost, so it was dropped. In FP32
the tables are half the size, and for this case stage 1 is 126 of 203 µs: at the FP64 experiment's
factor the kernel would be ~100 µs and the step ~0.20 ms (1.5x). As extra FP32 variants timed by auto
mode, the high levels would keep the present kernels. Not implemented.
