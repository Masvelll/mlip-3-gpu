# One-GPU MD and fitting recommendations

For FP64 MD with extrapolation control, see [active grades and MPI sampling](../active_grade/README.md).

The benchmarks below compare the `v1.0.0` baseline (`fcef831`) against the MD
code (`ab72c52`, `final9`) and fitting code (`b84a4e7`, `train10`) now merged
into `main`. On `main`, `MLIP_GPU_TRAIN_FAST=ordered` and FP64
`MLIP_GPU_INFER_FAST=1` (on `sm_80+`) are enabled by default. Rebuild the
library, LAMMPS pair style and `mlp` after updating. See
[installation](../../INSTALL.md), [MD commands](mps/README.md) and
[fitting commands](tensor/README.md).

## Which settings to start with

| Workload | First choice | When to change it |
|---|---|---|
| One MD trajectory | One rank on CPU cores local to the GPU, `gpu=true`, original precision and default kernels. FP64 uses the fast arithmetic by default | If rebuilding neighbors costs time, try `MLIP_GPU_DEVICE_LIST=1`. With `precision=fp32` and large potentials, benchmark `MLIP_GPU_INFER_FAST=1` separately. `MLIP_GPU_INFER_FAST=0` restores the original FP64 kernels. |
| Independent short trajectories | Four MPS clients, one rank and one CPU core per client | Try eight when aggregate throughput matters more than individual latency and there is enough GPU memory. |
| Reproducing a fit | The default, `MLIP_GPU_TRAIN_FAST=ordered`, with the same precision, MPI layout and linear batch plan as the reference | For the original sweeps set `MLIP_GPU_TRAIN_FAST=0`. Add `MLIP_GPU_TRAIN_REUSE=1` to that for reuse alone. |
| Optimizing fitting time | Try `MLIP_GPU_TRAIN_FAST=1` in FP64, starting from the same model | Check the fitted file, loss trace, errors against labels and changes in held-out predictions before adopting it. |
| Concurrent fits | Give each fit a separate directory and the same `MLIP_GPU_TRAIN_SLAE_MIB` as its serial control | Check the actual GPU memory peak. The budget covers only the linear batches. |

To confirm on your hardware that the default fit writes the same file as the
original sweeps, run `test/gpu/check_defaults.sh` from the repository root on
a GPU node.

Keep LAMMPS displacement checks enabled. The device list requires a standalone
atomic MLIP pair style with direct evaluation. Check the log on each rank for
`device neighbor list enabled`. The fast arithmetic and the neighbor order
can each change the trajectory. Check CPU agreement at matched coordinates,
then inspect minimum distances and energy drift at the intended timestep.

## How much speedup to expect

Times below are medians within a single allocation for each comparison.
Batch wall times include worker startup and MPS shutdown. The single-rank
Si figures are steady-state loop rates. See the [MD results](mps/RESULTS.md)
for individual job IDs, CPU checks, memory, energy and the full timing matrix.

| Workload | Original | Revised | What changed |
|---|---:|---:|---|
| A100, 8 × 12,000 steps, 990 C atoms, FP32 | 27.05 s serial | 8.39 s with MPS, **4.84 s** combined | Eight clients, then fast arithmetic and device list |
| RTX 4500 Ada, same batch | 30.41 s serial | 10.88 s with MPS, **6.92 s** combined | Same settings |
| H200 NVL, same batch, earlier run | 26.23 s serial | **7.62 s** with MPS | Eight clients on the original code |
| A100, 3,600 steps, 26,730 C atoms, FP32 | 17.26 s | **7.48 s** | One rank, local CPU cores, fast arithmetic, device list, skin 3.5 → 1 Å |
| RTX 4500 Ada, same trajectory | 22.49 s | **9.78 s** | One rank and the same skin change |
| A100, Si–O L26 on 13,824 Si atoms, FP64 | 22.28 steps/s | **73.78** default *(29.71 with `INFER_FAST=0`)* | One rank, standard neighbor list (`MLIP_GPU_INFER_FAST=1` default for FP64) |
| RTX 4500 Ada, same Si cell, FP64 | 5.71 steps/s | **18.67** default *(9.60 with `INFER_FAST=0`)* | Same settings |
| A100, Si–O L26 on 13,824 Si atoms, FP32 | 33.40 steps/s | 45.16 default, **109.71** opt-in fast | One rank with the standard neighbor list |
| RTX 4500 Ada, same Si cell, FP32 | 23.76 steps/s | 39.85 default, **67.68** opt-in fast | Same settings |

For the larger carbon trajectory, eight ranks with MPS took 7.61 s on
the local A100 run and 9.95 s on RTX. Another A100 allocation with the
CPU cores on the other socket favored eight ranks, 8.03 s versus 10.47 s
with one rank. The GPU also changed. Measure the actual job length and
placement before committing more cores to a single trajectory.

## Fitting and Tensor Cores

These L24 fits used four MPI ranks and the same starting model for each
command. Times include MPI startup, optimization, checkpointing and the
final report. The last column compares fast and original predictions on
16 held-out configurations. See the [fitting results](tensor/RESULTS.md)
for the validation errors against labels and optimizer traces.

| GPU, training set and precision | Original | Ordered (default) | Fast (opt-in) | Max fast force change |
|---|---:|---:|---:|---:|
| A100, 320 configurations, FP64 | 304.25 s | **150.61 s** | **84.94 s** | 0.000672 eV/Å |
| A100, 96 configurations, FP64 | 87.52 s | 45.97 s | 27.35 s | 0.00000292 eV/Å |
| RTX 4500 Ada, 96 configurations, FP32 derivatives | 72.07 s | 41.92 s | 25.75 s | 0.00248 eV/Å |

Ordered mode (now the default) gave **2.02×** on the larger fit and preserved model files
and printed loss sequences in all nine ordered runs. Fast mode gave
**3.58×** on that fit and changed the model. The RTX row
uses both `--gpu_precision=fp32` and `MLIP_GPU_TRAIN_SLAE_FP32=1`.
The largest improvements came from reusing duplicate evaluations and
speeding up the moment calculations.

For [four simultaneous ordered fits](tensor/RESULTS.md#selected-ordered-fits),
MPS improved throughput by **1.26×** on both GPUs. All 96 workers matched
their one-rank serial control at a fixed linear budget of 8,192 MiB on
A100 or 3,072 MiB on RTX. These one-rank models differed from the
four-rank fits above. Preserve the rank layout as well as the batch
plan when reproducing a fit.

On the A100 FP64 L24 control with 96 configurations, enabling both Tensor
Core products increased fit throughput **9.3%** over the optimized scalar
CUDA path. This is the incremental gain from the matrix instructions.
The [radial](mps/RESULTS.md#tensor-cores-in-the-radial-functions) and
[angular](mps/RESULTS.md#tensor-cores-for-angular-moments) inference
prototypes gave inconsistent gains or slowed down. They are excluded
from the selected MD build.

## Correctness checks

- **MD** passed 112 initial and 1,284 final CPU FP64 checks across the
  [15 timed jobs](mps/RESULTS.md#validation-and-limitations) comparing
  the two builds. All 84 fixed-frame comparisons with standard arithmetic
  gave identical site and total energies. Tests also passed for 728 neighbor-list frames,
  72 native CUDA comparisons, four fallback checks and 48 CUDA memory and
  synchronization checks. The [FP64 NVE tests](mps/RESULTS.md#four-nve-trajectories-with-the-device-list)
  cover 12 ps of Al and 4 ps of quartz.
- **Fitting** passed [96 paired gradient and assembly tests](tensor/RESULTS.md#selected-kernels-and-correctness-checks).
  The ordered and default matrix and right-hand side dumps matched the
  original bytes. Four ordered MPI regression runs and 14 CUDA memory and
  synchronization checks passed.
- All 75 CPU self-tests, nine integration examples and 29 Python
  benchmark tests passed. The host layout tests passed under AddressSanitizer
  and UndefinedBehaviorSanitizer. CUDA 11.4 compiled the MD and training
  code for sm_35, sm_70 and sm_80. Kepler and Volta had compile checks only.

## Limits on these conclusions

- The hot carbon input is a timing workload. Some FP32 trials lost atoms,
  including a single ordinary process. A smaller timestep still left a
  force outlier on another seed. [Details and CPU rechecks](mps/RESULTS.md#carbon-at-3000-k)
  explain why completing this workload does not establish physical stability.
- FP64 fast training still changes summation order. A sensitive, short
  four-configuration fit changed a validation force component by **22.16 eV/Å**.
  The validation frames were outside each benchmark subset, but the
  starting potential may have seen them.
- CPU fallback is possible for large workspaces, including regular FP64
  L24 linear assembly on RTX. Check the dispatch log. The selected builds
  were measured on A100 and RTX. H200 results cover earlier MD runs only.
- Private datasets, potentials, executable files and raw logs are excluded.
  The [MD manifest](mps/results/manifest.json) and
  [fitting manifest](tensor/results/manifest.json) identify the runs and hashes.
