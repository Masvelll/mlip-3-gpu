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
