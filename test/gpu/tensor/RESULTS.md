# Faster MTP training on one GPU

[Run the tests](README.md) · [Fits](results/fits.csv) · [Medians](results/fit_medians.csv) ·
[Kernel timings](results/kernel_medians.csv) · [Assembly and gradient errors](results/kernels.csv) ·
[Training batches](results/ensembles.csv) · [Builds and input hashes](results/manifest.json) ·
[Recommended settings](../README.md)

**Start with `MLIP_GPU_TRAIN_FAST=ordered` to preserve an existing fit.**
On 320 configurations with the FP64 L24 model on A100, the selected
build cut training from **304.25 to 150.61 seconds (2.02×)** with identical
model files in all three repeats. `MLIP_GPU_TRAIN_FAST=1` took **84.94
seconds (3.58×)**. It changed the fitted file. The largest change in a
held-out force component was 0.000672 eV/Å. Ordered mode is now the default on
`main` (`MLIP_GPU_TRAIN_FAST=0` restores the original sweeps), while
`MLIP_GPU_TRAIN_FAST=1` remains opt-in. Check
the predictions on representative data before adopting the faster arithmetic.

**Tensor Cores helped most during training.** In an earlier matched
A100 comparison (`train8`) the angular sums
in the nonlinear gradient and the sparse derivatives of the linear system
together cut FP64 L24 time from 91.48 to 83.37 seconds on 320 configurations,
**1.10×** on top of the ordinary CUDA improvements. The largest
savings in a full fit came from evaluating the loss and gradient faster
and avoiding repeated evaluations. The [inference experiment](../mps/RESULTS.md#tensor-cores-in-the-radial-functions)
found changes from −3.0% to +2.6% on four A100 cases with the new
neighbor list. All corresponding RTX cases slowed down.

## Complete fits

All times below are wall seconds for `mpiexec … mlp train`, including MPI
startup, input, optimization, checkpoint writes, final rescaling and output.
The comparison starts each command in a fresh directory with an identical
copy of the initial potential. The timer stops before validation. We use
medians of three runs of each variant in one GPU allocation, reversing the
order on the middle repetition. Unless specified, four MPI ranks share
one GPU with one leader and one thread per rank. Each row has its own
reference. Differences of a few percent can be comparable to run-to-run
variation.

### Selected fitting build

The selected build `train10` (189203, `b84a4e7`) compares against
`fcef831`. Ordered mode omits empty halves of the warp reduction tree
and packs the forward sweeps of the regular linear step. It keeps the
term order in each occupied lane and the original site assignment to
blocks. The measurements below used the same initialized L24 potential
and one GPU per job. Each time is the median of three complete commands.
The [fast mode](README.md#try-a-fit) changes the arithmetic even in FP64.

| Job | GPU, configurations and precision | Original (s) | Ordered (s) | Fast (s) | Original / ordered | Original / fast | Max fast ΔF (eV/Å) |
|---|---|---:|---:|---:|---:|---:|---:|
| 189214 | A100, 320, FP64 | 304.25 | 150.61 | 84.94 | **2.02×** | **3.58×** | 0.000672 |
| 189213 | A100, 96, FP64 | 87.52 | 45.97 | 27.35 | 1.90× | 3.20× | 2.92e-6 |
| 189215 | RTX 4500 Ada, 96, FP32 derivatives | 72.07 | 41.92 | 25.75 | 1.72× | 2.80× | 0.00248 |

All nine ordered fits matched the original model bytes, the full sequence
of printed objectives, the 15 reported training errors and the CPU
predictions on 16 held-out configurations. These tests kept the precision,
software environment, inputs and MPI layout fixed within each job and
used one fit at a time. When sharing a GPU, also
[check the linear batch plan](#keeping-concurrent-fits-reproducible).

The 320 configurations contain 68,784 atoms. All variants completed
250 BFGS iterations. Ordered and fast mode reused 245 of 822 requests.
Wall time ranged from 303.73 to 304.51 s originally, 150.24 to 151.16 s
in ordered mode and 84.47 to 84.98 s in fast mode. Median loss and
gradient time was 263.28, 120.80 and 69.08 s, respectively. Linear solves
took 14.40, 12.91 and 3.51 s. Fast mode changed the held-out force RMS
from 0.698106 to 0.698113 eV/Å. Maximum energy and stress differences
were 5.12e-7 eV/atom and 0.000282 GPa.

The 96 configurations contain 20,600 atoms. Each fit reached 200
iterations. In ordered mode, A100 reused 195 out of 730 loss and
gradient requests and RTX reused 195 of 732. In fast mode, the A100
force RMS against the held-out labels stayed at 0.170275 eV/Å to
the reported precision. RTX changed from 0.170255 to 0.170281 eV/Å.
The last column reports the largest absolute difference between the
two saved models' predictions for an individual force component.
The RTX comparison uses `--gpu_precision=fp32` **and**
`MLIP_GPU_TRAIN_SLAE_FP32=1` throughout. The original, ordered and
fast paths all solve the assembled system in double precision.

The GPU tests covered A100 and RTX. Compilation included sm_90 machine
code. The optional H200 fitting check used an earlier build and was
canceled while still queued. There are no H200 fitting measurements.

### Earlier ordered implementation

The `train9` build (189026, training code at `3d79ad5`) schedules
1,024 threads for large ordered gradients when the workspace fits on
sm_80 and sm_89. It keeps the original assignment of sites to blocks
and the original warp reduction for each coefficient. Each test started
from the same L24 model. All three repetitions matched the reference
model and printed loss sequence in ordered mode.

| Job | GPU, configurations and precision | Original | Ordered | Fast | Original / ordered | Original / fast |
|---|---|---:|---:|---:|---:|---:|
| 189082 | A100, 320, FP64 | 303.35 | 160.91 | 84.42 | 1.89× | 3.59× |
| 189027 | A100, 96, FP64 | 86.77 | 49.24 | 27.75 | 1.76× | 3.13× |
| 189029 | RTX, 96, FP32 derivatives | 71.98 | 44.91 | 26.25 | 1.60× | 2.74× |

On the 320-configuration fit the ordered times ranged from 160.84 to
160.96 s. The 250 BFGS iterations requested 822 loss and gradient
evaluations. Ordered and fast mode reused 245 of them. Loss and gradient
time fell from 262.29 to 128.61 to 68.74 s, while linear solves took
14.38, 14.39 and 3.54 s. In fast mode the largest held-out component
changes were 5.12e-7 eV/atom, 0.000672 eV/Å and 0.000282 GPa. Force RMS
changed from 0.698106 to 0.698113 eV/Å. The ordered predictions were
identical. This tests one model, dataset and software stack.

On 96 configurations, jobs 189028 and 189030 checked the gradients and
linear systems. A100 FP64 forward plus gradient time was 94.57, 65.05
and 33.94 ms respectively. The earlier ordered kernel took 70.98 ms in
188899. RTX FP32 gave 69.06, 54.44 and 27.46 ms. The main advantage of
the wider block was on A100.

### Full fits with the angular and linear products

The `train8` build (188895, training sources at `9cc3253` and `64f9c6c`)
adds angular traces and, where useful, a matrix product over neighbors.
All rows compare with `fcef831` using the precision stated. The fast
column uses Tensor Cores in the linear step on these inputs. It also
uses them in the nonlinear step on the two A100 FP64 models. The
sparse column uses the ordinary CUDA implementations in both steps.
ΔF is the maximum change in a held-out force component in eV/Å between
the fast and original predictions.

| Job | GPU, model, configurations, precision | Original | Ordered | Sparse | Fast | Original / fast | Sparse / fast | ΔF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 188908 | A100 L24, 320, FP64 | 301.68 | 170.57 | 91.48 | **83.37** | 3.62× | 1.097× | 0.000672 |
| 188907 | A100 L24, 96, FP64 | 87.58 | 52.38 | 30.00 | **27.50** | 3.18× | 1.091× | 2.92e-6 |
| 188911 | A100 L24, 96, mixed | 62.09 | 41.26 | 23.09 | **21.79** | 2.85× | 1.060× | 0.00236 |
| 188910 | A100 L24, 96, FP32 derivatives | 60.97 | 39.97 | 22.52 | **21.65** | 2.82× | 1.040× | 0.00254 |
| 188909 | RTX L24, 96, FP32 derivatives | 72.26 | 45.18 | 26.50 | **25.60** | 2.82× | 1.035× | 0.00248 |
| 188912 | A100 L16, 96, FP64 | 37.86 | 22.06 | 15.34 | **14.48** | 2.61× | 1.059× | 0.0254 |

Every ordered fit above matched the original model and loss trace.
The 320-configuration fit used 68,784 atoms. The original, ordered and
fast runs all reached 250 iterations with 822 requests for the objective.
Both accelerated modes reused 245 evaluations. Loss and gradient time
fell from 260.90 to 139.33 to 67.90 s. Linear solves took 14.39, 14.32
and 3.46 s. Validation force RMS changed from 0.698106 to 0.698113 eV/Å
in fast mode. The L16 fits ran 550 iterations. There the fast path
needed four more objective evaluations than sparse CUDA, and changed
force RMS from 0.261045 to 0.260869 eV/Å. The other fits ran 200 iterations.

On RTX with eight ranks and FP64 derivatives (188915), the original
automatic linear step ran on CPU and took the full command to 259.70 s.
Forcing the original GPU workspace to `global` gave **111.62 s**. Fast
with explicit FP64 MMA took 31.21 s and fast with automatic sparse
CUDA took **28.81 s**, 3.87× over the GPU control. The latter fit differed
from the original automatic model by up to 0.00308 eV/Å in the held-out
force components.

The experimental compensated TF32 angular sum on RTX (188944) took
26.17 s compared with 26.90 s using traces on the same L24 fit with FP32
derivatives. Both used the same compensated linear step. The largest
held-out force difference from the original grew from 0.00248 to
0.00293 eV/Å. This small gain does not justify another default precision
choice. The [experiment generator](angular.py) keeps it separate.

### Isolating the two Tensor Core products

The `factors` control (189004) allows each FP64 matrix product to be
switched on separately. Times below include the entire four-rank fit
on the A100 with 96 configurations. The other optimizations stay on
in the last four columns. With the angular product off, the nonlinear
step uses traces. With the linear product off, it uses sparse CUDA.

| Job | Model | Repeats | Original | Both off | Linear only | Angular only | Both on |
|---|---|---:|---:|---:|---:|---:|---:|
| 189005 | L24 | 5 | 87.32 | 29.96 | 28.88 | 28.65 | **27.41** |
| 189006 | L16 | 3 | 37.11 | 14.99 | 15.04 | 14.01 | **13.94** |

On L24, linear solves fell from 2.02 to 1.24 s with the linear product.
The angular product cut loss and gradient time from 20.38 to 19.05 s.
All four variants made 535 evaluations. Turning both on improved fit
throughput by 9.3%. The maximum change in a validation force component
relative to the original ranged from 1.03e-6 to 2.92e-6 eV/Å.

On L16 the linear step took only 0.21 s even with the linear product
off. Its effect on total time was within the observed variation. The
angular product accounted for most of the gain. It also changed the
evaluation count from 1,143 to 1,147 and the maximum force difference
from 0.0129 to 0.0254 eV/Å. Each pair of L16 fits with the same angular
setting produced identical model files.

### Horner evaluation and the best ordinary CUDA comparison

The `train7` build (`3d5336e`, jobs 188789 and 188792) uses Horner's
rule for the angular polynomials and evaluates their derivatives at the
same time. The table compares complete fits to 96 configurations. Sparse
CUDA and MMA use the same nonlinear code, including this change. The
final column compares the faster of the two with the original code.

| Job | GPU, model, precision | Original | Ordered | Sparse CUDA | MMA | Best speedup |
|---|---|---:|---:|---:|---:|---:|
| 188805 | A100 L24 FP64 | 87.12 | 54.48 | 32.86 | **31.71** | 2.75× |
| 188809 | A100 L24 mixed | 61.76 | 42.94 | 25.51 | **24.41** | 2.53× |
| 188808 | A100 L24 FP32 derivatives | 59.89 | 41.22 | 24.85 | **23.99** | 2.50× |
| 188807 | RTX 4500 Ada L24 FP32 derivatives | 72.80 | 48.12 | 30.35 | **29.56** | 2.46× |
| 188810 | A100 L16 FP64 | 37.01 | 21.74 | 16.50 | **16.26** | 2.28× |

On the first row the original, options-off and ordered fits produced
identical files. So did the 34.36 s control using CUDA on the same
tiles and the 31.71 s MMA run. Both differed slightly from the original.
The maximum change to any held-out force component for the fastest mode
was 9.05e-7, 0.00265, 0.00291, 0.000956 and 0.0187 eV/Å, in row order.
The first four fits stopped at 200 iterations and the last at 550.

A separate A100 L24 FP64 test used 320 configurations with 68,784 atoms
and ran for 250 iterations (188806). Three runs each gave median times of
301.87 s originally, 177.73 s ordered, 103.34 s sparse CUDA and **99.49 s**
with MMA. This was **3.03×** against the original and **1.04×** against
sparse CUDA. Ordered kept the file identical while avoiding 245 of 822
objective evaluations. The fastest fit changed the largest held-out force
component by 0.000354 eV/Å. Its validation force RMS was 0.698101 eV/Å,
compared with 0.698106 originally.

For RTX mixed precision with **FP64** derivatives, job 188813 used eight
ranks. It gave 244.94 s with the original automatic CPU linear step,
111.20 s with the original global GPU workspace, 32.70 s with MMA forced
and 30.90 s with sparse CUDA, **3.60×** over the all-GPU control. The
last mode changed the largest held-out force component by 0.00377 eV/Å.
The diagnostic four-configuration runs (188811 and 188812) still had
large differences of up to 13.56 eV/Å after 30 steps.

### Isolating the linear step

These are `train6` (training code at `1647162`, builds 188681 and 188684)
against `fcef831` on L24. The 96 configurations have 20,600 atoms. The
sparse CUDA implementation skips every structural zero. The MMA
implementation groups eight output columns and pads their input lists.
All the remaining fast options are identical. Each row uses its stated
precision for the entire comparison.

| Job | GPU, configurations and precision | Original | Ordered | Sparse CUDA | MMA | Original / MMA | Sparse / MMA |
|---|---|---:|---:|---:|---:|---:|---:|
| 188695 | A100, 96, FP64 | 86.78 | 54.09 | 37.11 | 36.41 | 2.38× | 1.019× |
| 188696 | A100, 320, FP64 | 303.83 | 179.56 | 118.41 | 114.61 | 2.65× | 1.033× |
| 188698 | A100, 96, FP32 derivatives | 60.24 | 41.46 | 28.45 | 27.75 | 2.17× | 1.025× |
| 188697 | RTX 4500 Ada, 96, FP32 derivatives | 71.76 | 48.21 | 34.46 | 33.71 | 2.13× | 1.022× |

On A100 FP64 the **matched** CUDA control took 38.53 seconds. This used
the same padded tiles, batching and reduction order as MMA. Both produced
the same model file. The faster sparse CUDA comparison changes the layout
and batching too, and gave a slightly different file. The three FP64 MMA
runs took 36.03–36.56 seconds, vs 37.07–38.37 with sparse CUDA. For RTX
with FP32 derivatives those ranges overlap. The original, ordered and
fast runs all finished at iteration 200 on the 96-configuration input.

The 320-configuration set has 68,784 atoms. All four modes stopped
after 250 iterations with 822 requests. Ordered, sparse and MMA reused
245 each. Ordered mode matched the original model and logged objective
at every step for both sizes. For 320, the original / sparse / MMA
validation force RMS values were 0.698106 / 0.698108 / 0.698113 eV/Å.
The maximum force component changes from the original were 0.000117
for sparse CUDA and 0.000795 eV/Å for MMA.

### Keeping FP64 linear derivatives on the RTX 4500 Ada

In mixed precision the nonlinear evaluation uses FP32 and the derivative
step normally uses FP64. For L24 the original linear kernel requested
159,928 bytes of shared memory per block. It fell back to the CPU.
Job 188694 used eight ranks to compare that fallback with three GPU
alternatives on the same 96 configurations.

| Mode | Wall seconds | Linear seconds inside BFGS | Validation force RMS (eV/Å) | Max ΔF from original (eV/Å) |
|---|---:|---:|---:|---:|
| Original, automatic CPU linear step | 298.93 | 148.44 | 0.170255 | 0 |
| Original, `MLIP_GPU_TRAIN_WS=global` | 111.00 | 22.41 | 0.170240 | 0.00595 |
| Fast with FP64 MMA forced | 37.81 | 5.63 | 0.170278 | 0.00355 |
| Fast with automatic sparse CUDA | 34.96 | 4.01 | 0.170254 | 0.00397 |

The **3.18×** gain over the existing all-GPU setting is the more useful
comparison for a tuned installation. The larger 8.55× gain includes avoiding
the CPU fallback. Neither requires opting into FP32 linear derivatives.
The new path keeps nonlinear work in shared memory and allows temporary
linear tables in global memory. CPU performance is sensitive to the host,
placement and number of ranks. A separate four-rank prototype (188665)
took 442.30 seconds with CPU fallback, 113.83 with the old global setting,
38.87 with the matched control and 39.01 with FP64 MMA.

### Original, ordered and fast arithmetic

The following tests use `train5` (builds 188646 and 188649) and `fcef831`.
The control uses the new graph, reuse, checkpoint and batching code, with
ordinary CUDA products on the same eight-column tiles. Fast mode uses
matrix instructions for these rows. The last column compares fast to
the tiled control. It isolates the choice of multiplication more closely
than the speedup over the original.

| Job | GPU, model, precision | Original | Ordered | Control | Fast | Original / fast | Control / fast |
|---|---|---:|---:|---:|---:|---:|---:|
| 188655 | A100 L24 FP64 | 87.89 | 55.87 | 39.58 | 37.12 | 2.37× | 1.07× |
| 188657 | A100 L24 mixed | 62.17 | 43.93 | 31.66 | 29.68 | 2.10× | 1.07× |
| 188659 | A100 L24 FP32 derivatives | 60.84 | 42.52 | 29.32 | 28.60 | 2.13× | 1.02× |
| 188656 | RTX 4500 Ada L24 FP32 derivatives | 72.26 | 48.58 | 36.51 | 34.95 | 2.07× | 1.04× |
| 188658 | A100 L16 FP64 | 37.76 | 22.59 | 20.05 | 20.24 | 1.87× | 0.99× |

Mixed means `--gpu_precision=fp32` with the usual FP64 derivatives
for linear fitting. The FP32 derivative rows also set
`MLIP_GPU_TRAIN_SLAE_FP32=1`. These use compensated TF32 products in fast
mode. The original FP32 derivative implementation uses ordinary FP32.
The system and solve remain double precision. GPU precision was held fixed
within each comparison. In particular, the RTX result here requires the
additional derivative flag.

L24 used 200 BFGS iterations and L16 used 550. Both were allowed up to
1,000. Ordered mode preserved all five original model hashes, the logged
objectives at every step and the number of evaluation requests. It saved
195 actual evaluations on L24 and 543 on L16. Arithmetic changes can alter
the line search and number of evaluations. For example, on A100 with FP32
derivatives the tiled control requested 729 evaluations and fast mode
requested 733. Compare iterations, timings and validation together.

An earlier optimized build (`train4`) gave 87.50 → 36.01 seconds for
A100 FP64 (188554), 62.05 → 28.22 seconds for mixed (188556) and 72.06 →
33.61 for RTX with FP32 derivatives (188555). On 320 configurations it
gave **303.28 → 114.41 seconds, 2.65×**, on A100 in FP64 (188567).
Both fits reached the usual stopping condition after 250 iterations with
822 evaluation requests. The candidate reused 245 of them. The 96- and
320-configuration subsets have different validation sets.

### Where the savings came from

A single-pass experiment (188568, `train4`) held the GPU, L24 starting
model, 96 configurations, four ranks and precision (A100 FP64) fixed.
These times show overlapping effects and should not be added.

| Mode | Wall seconds | Actual evaluations | Checkpoint seconds in BFGS | Linear seconds in BFGS |
|---|---:|---:|---:|---:|
| Original | 86.73 | 730 | 1.87 | 4.56 |
| Candidate with options off | 87.19 | 730 | 2.03 | 4.50 |
| Exact reuse only | 68.05 | 535 | 2.09 | 4.49 |
| New linear step only | 81.93 | 730 | 2.08 | 1.24 |
| Packed nonlinear kernels and checkpoint cache | 50.11 | 730 | 0.48 | 4.51 |
| Same plus reuse | 40.82 | 535 | 0.43 | 4.50 |
| Fast without reuse | 45.14 | 730 | 0.54 | 1.25 |
| Fast with ordinary CUDA on the same tiles | 38.51 | 535 | 0.44 | 2.97 |
| Fast | 35.77 | 535 | 0.42 | 1.23 |

The timing inside BFGS excludes linear steps before and after the loop.
Every mode wrote checkpoints. Reuse alone preserved the original model
hash. Enabling reuse on top of each respective fast kernel also preserved
its model hash. The precision-switch and precision-audit runs (188569,
188570) confirmed reevaluation at the switch and zero reuse when the
alternate precision was checked every ten iterations.

## MPS for batches of fits

### Selected ordered fits

Jobs 189217 and 189218 used `train10` in ordered mode, four copies of
the 96-configuration L24 fit and one rank per fit. Each worker used
the stated linear budget in every mode. These are median wall seconds
to finish all four fits over three repeats, including process startup
and shutdown. Each mode used the same starting file.

| Job | GPU, precision | MiB per linear plan | Serial | 4 ordinary | 2 MPS | 4 MPS | 4 MPS vs serial |
|---|---|---:|---:|---:|---:|---:|---:|
| 189217 | A100 FP64 | 8192 | 203.12 | 191.45 | 172.27 | **161.14** | 1.26× |
| 189218 | RTX FP32 derivatives | 3072 | 183.08 | 159.45 | 156.90 | **145.48** | 1.26× |

All **96 workers** matched the model hash and full printed loss trace
of the corresponding one-rank serial fit. Both jobs yielded different
files from the four-rank fits in 189213 and 189215. The rank layout and
batch planning settings differed between the two comparisons. To
reproduce an existing fit, keep both fixed.

Four MPS clients increased the median duration of each individual fit
from 50.93 to 158.71 s on A100 and 45.76 to 145.34 s on RTX. Median
observed GPU memory peaks grew from 10,998 to 41,697 MiB and 4,631
to 17,321 MiB respectively. The linear budget covers only part of
each worker's memory use.

### Earlier fast fits

A different way to increase training throughput is to run several
independent fits on one GPU. Jobs 188775 and 188776 ran four copies of
the same 96-configuration optimization with `train6` and
`MLIP_GPU_TRAIN_FAST=1`. Each copy had one rank pinned to one CPU core.
All **96 fitted files and loss traces** matched the corresponding serial
reference on the same GPU. Identical inputs make this a reproducibility
and throughput test. An ensemble with different training subsets may have
unequal runtimes and memory needs.

The table gives median **seconds to finish all four** over three repeats.
Each batch includes process startup and shutdown, including the private
MPS daemon where used. Validation runs outside the timer. The final
column compares serial with four MPS clients.

| GPU, model, precision | Serial | 4 ordinary | 2 MPS | 4 MPS | Throughput gain |
|---|---:|---:|---:|---:|---:|
| A100 L24 FP64 | 175.43 | 185.11 | 140.60 | **121.43** | 1.44× |
| RTX 4500 Ada L16 mixed | 79.03 | 62.94 | 61.09 | **54.45** | 1.45× |

With four MPS clients, the median time per individual fit **increased**
from 43.88 to 121.26 seconds on A100 and from 19.74 to 53.56 on RTX.
The median of the observed GPU memory peaks grew from 11,152 to 42,313 MiB
and 4,919 to 18,473 MiB, respectively. Median GPU energy for the batch
fell from 37.28 to 32.08 kJ on A100 and from 12.11 to 10.68 kJ on RTX.
These readings exclude the rest of the machine. For a single fit, the
CUDA training changes above are more relevant.

The same A100 L24 FP64 test with `train8` (188952) finished in
122.67 s serially, 99.94 s with four ordinary clients, 95.92 s with
two MPS clients and **85.11 s** with four MPS clients. All 48 files
and traces matched. Four MPS clients delivered **1.44×** the serial
throughput and **1.17×** the ordinary concurrent throughput. The
median single fit grew from 30.91 to 84.92 s. Median GPU memory rose
from 11,162 to 42,353 MiB and GPU energy per batch fell from 25.86 to
22.54 kJ. Every worker planned six batches without an explicit budget.

### Keeping concurrent fits reproducible

On RTX, two L24 fits with FP32 derivatives took 60.10 seconds in series
and 45.82 with MPS (188951, `train8`). A different worker could plan its
linear solve while more GPU memory was in use. In every simultaneous
pair, one fit used three batches like the serial run and the other used
four. That changed the fitted file and loss trace with **both ordinary
processes and MPS**. Job 188973 reproduced the effect with the new
memory option left unset.

Setting `MLIP_GPU_TRAIN_SLAE_MIB` to the same value per worker in both
serial and concurrent runs fixed the batch count. These are medians of
three full runs on the same 96 configurations with `train8b`.

| Job | Fits | MiB per linear plan | Batches | Serial (s) | Ordinary (s) | 2 MPS (s) | 4 MPS (s) | Best vs serial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 188970 | 2 | 8192 | 3 | 60.57 | 48.73 | 46.11 | — | 1.31× |
| 188971 | 4 | 3072 | 8 | 120.74 | 88.40 | 92.77 | 80.44 | 1.50× |

All **66 files and traces** matched the serial reference with the
corresponding budget. The two budgets produced different models.
Observed peak GPU memory with two clients rose from 17,730 MiB with
automatic planning to 19,128 MiB at 8192. Four clients at 3072 used
17,329 MiB. A budget controls how the linear rows are grouped. Allow
space for the rest of the fit and check the actual peak.

## Timed GPU operations

### Selected kernels and correctness checks

Jobs 189205 and 189204 ran 96 paired gradient and linear assembly tests
on the L16 and L24 potentials, with a CPU reference on the four-configuration
subset. In all 24 ordered and 24 default trials the saved matrix and
right-hand side matched the original bytes. Every repeated evaluation
within a trial was identical. Times in this table are **milliseconds**
on the 96-configuration L24 input. The first three numeric columns give
forward plus gradient time and the other three give linear assembly time.

| GPU and precision | Original | Ordered | Fast | Original linear | Ordered linear | Fast linear |
|---|---:|---:|---:|---:|---:|---:|
| A100 FP64 | 94.53 | 61.03 | 33.92 | 1,052 | 945 | 239 |
| A100 FP32 derivatives | 59.62 | 44.95 | 23.47 | 829 | 682 | 197 |
| RTX FP32 derivatives | 70.18 | 51.16 | 27.96 | 1,131 | 999 | 419 |

Across the two models the largest fast-mode differences relative to
the largest absolute CPU component were 2.02e-14 for FP64 gradients
and 8.89e-7 for FP32 gradients. Matrix and right-hand side differences
were at most 3.63e-15 in FP64 and 2.95e-7 in FP32. The CPU reference
subset has 863 atoms. The larger tests use the original GPU matrix as
the reference. See [numerical limits](#cpu-checks-and-numerical-limits)
for the effect of conditioning on the solved coefficients.

Ordered regression tests passed on one and two ranks for A100 L24
(189206) and RTX L16 (189208). All **14** ordered L24 Compute Sanitizer
memory and synchronization checks passed (189207, 189209, 189210).
They cover gradients in both precisions on both GPUs, linear assembly
in both precisions on A100 and FP32 linear assembly on RTX. Regular
FP64 L24 assembly exceeds the RTX shared memory limit for these data.

### Tensor Cores inside each optimizer evaluation

The `train8` build (188895, control 188898) also uses FP64 MMA on the A100
to sum the angular moments and their derivatives over neighbors. The
corresponding ordinary CUDA algorithm uses traces to reduce the number
of direct sums. For L24 it computes 286 of the 581 basic moments directly.
The table gives **milliseconds** for 96 configurations. The nonlinear
time is the sum of the median forward and gradient times. Assembly
has its own timer. Each nominally identical algorithm was timed separately.

| Job | GPU, model, precision | Nonlinear original | Nonlinear traces | Nonlinear MMA | Assembly original | Assembly sparse | Assembly MMA |
|---|---|---:|---:|---:|---:|---:|---:|
| 188899 | A100 L24 FP64 | 94.43 | 36.37 | **33.89** | 1,052 | 432 | **238** |
| 188899 | A100 L16 FP64 | 18.78 | 9.65 | **8.84** | 170 | 34 | **24** |
| 188899 | A100 L24 FP32 derivatives | 59.09 | 23.46 | – | 827 | 344 | **197** |
| 188900 | RTX L24 FP32 derivatives | 70.85 | 28.14 | – | 1,121 | 526 | **416** |
| 188901 | RTX L24 mixed | 70.60 | 28.23 | – | 5,556 | **920** | 1,331 |
| 188901 | RTX L24 FP64 | 669.40 | 183.67 | – | 5,564 | **922** | 1,330 |
| 188917 | RTX L26 mixed, synthetic quartz | 177.42 | 62.04 | – | 8,360 | **1,786** | 1,878 |

On the first row the new angular product saves 2.48 ms per evaluation,
**7.3% higher throughput** than the trace method. Both use the same
Horner polynomials elsewhere. The linear comparison involves different
numbers of operations because sparse CUDA skips the tile padding.
The matched ordinary CUDA control using the same padded tiles took
670 ms for this row. The RTX mixed and FP64 references used global
workspace for assembly only. The dash means that the candidate uses
traces regardless of the choice of linear solver.

In the small CPU checks for 188899–188901 the largest normalized gradient
differences for the sparse and MMA modes were 2.03e-14 in FP64 and
8.89e-7 in FP32. For force components they were 1.70e-14 and 4.56e-6,
respectively. The normalization is described [below](#cpu-checks-and-numerical-limits).
The one- and two-rank regression tests passed (188897, 188906).
Memory and synchronization checks, plus L16 race checks, passed on
both devices (188896, 188902–188905). The host tests also check every
tile destination and trace dependency. Direct tests of the paired CPU
pass verified the predicted properties, coefficient gradients and
scaled selection matrix bit for bit.

The short precision-switch and precision-diagnostic fits (188913,
188914) again demonstrate sensitivity to optimization history. The largest
held-out force differences from the original were 21.65 and 22.16 eV/Å
respectively. These were deliberately truncated 30-iteration runs on
just four configurations. Reuse alone kept both files identical, and
turning off reuse with the fast arithmetic also reproduced its own file.

### Earlier kernel comparisons

The kernel benchmark separates warm forward, gradient and least-squares
assembly calls. The small test compares to the CPU. The timed L24 case
has 20,600 atoms, 62,760 rows and 866 unknowns. Entries below are median
milliseconds **per call** in jobs 188653 and 188654. Each forward and
gradient sample averages eight calls and each assembly sample averages
three. The full assembly includes forming the derivative rows, normal
matrix and right-hand side. It excludes the CPU solve.

| GPU and derivative precision | Forward original → fast | Gradient original → fast | Assembly original → tiled CUDA → MMA |
|---|---:|---:|---:|
| A100 FP64 | 35.44 → 17.75 | 59.18 → 28.75 | 1,052 → 670 → 237 |
| A100 FP32 | 24.42 → 12.31 | 34.62 → 19.31 | 828 → 340 → 200 |
| RTX 4500 Ada FP32 | 30.49 → 15.02 | 39.80 → 24.07 | 1,131 → 570 → 421 |

In A100 FP64, ordered mode took 26.84 ms forward, 44.19 ms gradient
and 1,052 ms for linear assembly. The original, options-off and ordered
linear systems had identical hashes for each input and precision. Timed
repeats checked the output of the gradient test and the binary system
dump within each mode.

### FP64 MMA, compensated TF32 and unpadded CUDA

These are `train6` assembly times in milliseconds per call on the same
96 configurations. The two RTX rows with FP64 derivatives differ in the
precision of the separate nonlinear benchmark.

| Job | GPU, nonlinear and linear precision | Original GPU | Matched CUDA | Sparse CUDA | MMA |
|---|---|---:|---:|---:|---:|
| 188686 | A100 FP64 / FP64 | 1,051 | 670 | 432 | **236** |
| 188686 | A100 FP32 / FP32 | 828 | 336 | 342 | **196** |
| 188687 | RTX FP32 / FP32 | 1,129 | 571 | 534 | **423** |
| 188688 | RTX FP32 / FP64 | 5,455 | 1,260 | **916** | 1,307 |
| 188688 | RTX FP64 / FP64 | 5,468 | 1,260 | **921** | 1,312 |

Both FP64 derivative rows in 188688 used the original global workspace
for **assembly only**, to keep the reference calculation on the GPU.
For L24 in 188695, 535 actual objective evaluations needed 25.77 seconds
including the host contribution. Linear work during BFGS took 1.24 seconds
with MMA. This explains why 1.83× faster assembly than sparse CUDA makes
relatively little difference to the whole fit.

A separate two-species test used 96 distorted quartz configurations
(20,736 atoms) with a different L24 model. On the earlier `train4`
builds (188577 and 188578), original / matched CUDA / MMA times were
695 / 511 / 189 ms on A100 FP64, 545 / 283 / 159 ms on A100 with FP32
derivatives and 756 / 433 / 322 ms on RTX with FP32 derivatives. These
are synthetic assembly and gradient tests only.

### Which multiplication matters

The [Gram experiment](results/gram.csv) changed only the dense normal
matrix product. On A100 L24 FP64 (188413) that part improved from
8.99 to 4.95 ms, with identical system hashes. The entire assembly went
from 1,052 to 1,048 ms, about 0.4%. The production code keeps the
original Gram kernel.

The useful matrix operation appears earlier. Each site has 864 scalar
moments and 581 basic moments in this model. Only 24,759 of the 501,984
possible scalar–basic derivatives are structurally present. The host
plan stores 42,112 values after grouping and padding for matrix instructions.
It computes these derivatives once per site and contracts them with all
neighbor derivatives. The separate one-column CUDA layout stores 24,759
values. Both layouts avoid repeating the full chain for each neighbor.
This distinction matters when attributing gains to the GPU hardware.

## Model agreement

For each fit the driver selects 16 distinct configurations outside its
training subset by matching the cell, species and Cartesian positions in
file order. These data check the benchmarked fit. They may have been used
to prepare the starting potential. They are not a test of transferability.
`mlp check_errors` provides energy per atom, force vector and stress tensor
RMS errors against the reference labels. The final three columns instead
show the largest componentwise **difference between predictions** of the
two saved files, evaluated on CPU at full precision. Energy is per atom.

| Job | Force RMS original → fast (eV/Å) | Stress RMS original → fast (GPa) | Max ΔE (eV/atom) | Max ΔF (eV/Å) | Max ΔS (GPa) |
|---|---:|---:|---:|---:|---:|
| 188655 | 0.170275 → 0.170275 | 1.10639 → 1.10639 | 8.93e-9 | 2.45e-6 | 3.43e-6 |
| 188657 | 0.170234 → 0.170267 | 1.10603 → 1.10680 | 1.06e-5 | 0.00381 | 0.00708 |
| 188659 | 0.170260 → 0.170292 | 1.10754 → 1.10631 | 6.20e-6 | 0.00345 | 0.00358 |
| 188656 | 0.170255 → 0.170262 | 1.10530 → 1.10501 | 1.18e-5 | 0.00271 | 0.00249 |
| 188658 | 0.261045 → 0.261417 | 4.25054 → 4.30030 | 4.72e-5 | 0.02169 | 0.05334 |
| 188567 | 0.698106 → 0.698113 | 4.43324 → 4.43327 | 5.77e-7 | 0.000795 | 0.000329 |

Ordered mode matched the reference predictions exactly for the 96-case
rows above. On L16 the faster arithmetic increased the stress RMS by
about 1.2% even in FP64. Its tiled CUDA and MMA fits gave identical
model files. Thus the changed fit in that case cannot be attributed to
matrix instructions alone. Truncated four-configuration diagnostics at
30 steps were much more sensitive. In 188569 and 188570 the largest
force differences reached 17.83 and 20.71 eV/Å. The same diagnostics
gave zero difference from enabling reuse alone. Do not infer model
equivalence from matching iteration counts, small gradient errors or
similar aggregate validation errors.

### CPU checks and numerical limits

On the four-configuration input (863 atoms) the table shows maxima across
the L16 and L24 sparse CUDA and MMA runs in 188686–188688. Each quantity
is the maximum absolute difference divided by the largest absolute CPU
component for that quantity. Values for the linear system compare the
assembled matrix and right-hand side separately.

| Site / derivative precision | Gradient | Energy | Force | Stress | Matrix | Right-hand side |
|---|---:|---:|---:|---:|---:|---:|
| FP64 / FP64 | 1.99e-14 | 1.26e-15 | 1.62e-14 | 6.69e-14 | 3.63e-15 | 8.77e-16 |
| FP32 / FP64 | 1.44e-6 | 1.02e-7 | 5.51e-6 | 8.64e-5 | 3.63e-15 | 8.77e-16 |
| FP32 / FP32 | 1.44e-6 | 1.02e-7 | 5.51e-6 | 8.64e-5 | 2.95e-7 | 7.25e-8 |

The largest relative changes in the solved coefficients were 6.72e-5
for FP64 derivatives and 1.97e-4 for FP32 derivatives. The largest
relative increases in regularized weighted squared residual on the CPU
system were 1.64e-7 and 8.16e-6, respectively. A sensitive solve can
amplify small differences in the assembled system.

On `train9`, A100 ordered L16 and L24 regressions passed on one and two
ranks (189083), as did L24 memory and synchronization checks in both
precisions (189084). On RTX, ordered L16 passed on both rank counts
(189095). Ordered L24 passed both gradient checks and FP32 linear
assembly under Compute Sanitizer (189096–189097). The RTX FP64 L24
linear workspace exceeds the available shared memory. Jobs 189085 and
189086 required GPU linear assembly there and stopped at the expected
CPU fallback. This case is excluded from GPU assembly timings.

The `train6` regression tests (188683, 188693) passed on A100 and RTX.
Compute Sanitizer found no errors in the small memory, synchronization
and L16 race checks (188682, 188689–188692). The host plan passed
AddressSanitizer and UndefinedBehaviorSanitizer checks on generated
graphs, templates and actual potentials. All 75 CPU self-tests and nine
CPU examples passed. The training code compiled for sm_35, sm_70 and sm_80
with CUDA 11.4. The older GPUs were compile checks only.

The [audit](README.md#audit-the-logs) covers 177 jobs across the build
history, including 648 complete fits, 330 batch workers and 1,135 paired
gradient and assembly tests. The data preserve earlier controls with
different batch plans and changed model files. The selected `train10`
checks account for 27 complete fits, 96 batch workers and 96 paired tests.
