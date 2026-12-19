# Experiments with CUDA training and Tensor Cores

See the [timings and accuracy measurements](RESULTS.md). Ordered mode
(`MLIP_GPU_TRAIN_FAST=ordered`) is the **default** and preserves the original
arithmetic and reductions (`MLIP_GPU_TRAIN_FAST=0` restores the original
sweeps); the faster arithmetic and Tensor Core paths (`MLIP_GPU_TRAIN_FAST=1`)
are **opt-in**. Run the initial comparison in FP64. Use separate
output files for each fit and compare predictions on configurations that
represent the intended use of the potential. Changing the arithmetic can
change the result even when the optimizer reaches the same stopping step.

## Try a fit

Follow the [CUDA build instructions](../../../INSTALL.md) and compile for
the GPU in the allocation, for example `./configure --gpu=sm_80` on A100.
Use a fresh build directory or a clean source tree. No additional libraries
are needed for the matrix instructions. Choose a non-magnetic MTP using the
Chebyshev or repulsive Chebyshev radial basis. The tiny bundled example is
useful for checking the command. Use the actual model and dataset for timing.

```bash
model=test/examples/01.train/06.almtp
train=test/examples/01.train/train.cfg
export MLIP_TRAIN_TIMING=1 MLIP_GPU_TRAIN_TIMING=1

MLIP_GPU_TRAIN_FAST=0 bin/mlp train "$model" "$train" --gpu=true --save_to=reference.almtp
bin/mlp train "$model" "$train" --gpu=true --save_to=ordered.almtp
MLIP_GPU_TRAIN_FAST=1 bin/mlp train "$model" "$train" --gpu=true --save_to=fast.almtp
```

Start in a shell without other `MLIP_GPU_TRAIN_*` settings. Use the same
MPI layout, iteration cap, convergence tolerance and initial file for each
fit. For the lowest-risk speedup try `ordered` first. Check both the saved
file and the training log. Ordered mode matched the original files on the
tested inputs. Other compilers, devices or datasets may behave differently.
Look for `packed chain`, `Tensor Core derivatives` or `sparse CUDA derivatives`,
and `BFGS reused` in the combined stdout and stderr log. Check
for CPU fallback, and run `bin/mlp check_errors fast.almtp validation.cfg`
and the corresponding reference check on the same held-out set.

| Variable | What it requests |
|---|---|
| `MLIP_GPU_TRAIN_REUSE=1` | Reuse the last evaluation when all coefficients match exactly. |
| `MLIP_GPU_TRAIN_FAST=ordered` | Default. Reuse, checkpoint cache and packed chains with the original powers and reductions. Pack the forward sweeps of the regular linear step. |
| `MLIP_GPU_TRAIN_FAST=0` | The original sweeps without reuse or caches. |
| `MLIP_GPU_TRAIN_TENSOR=1` | Used alone, request the new least-squares path with matrix instructions on eligible GPUs. |
| `MLIP_GPU_TRAIN_TENSOR=cuda` | Use ordinary CUDA with one warp per output column of the linear step. Disable matrix instructions for angular moments too. |
| `MLIP_GPU_TRAIN_FAST=1` | Enable reuse, checkpoint formatting cache, packed CUDA sweeps, fast angular moments and the new least-squares path. |
| `MLIP_GPU_TRAIN_FAST=1 MLIP_GPU_TRAIN_TENSOR=0` | Keep the original least-squares computation and disable matrix instructions for angular moments. |
| `MLIP_GPU_TRAIN_FAST=1 MLIP_GPU_TRAIN_REUSE=0` | Recompute all evaluations, useful for checking reuse. |
| `MLIP_GPU_TRAIN_SLAE_MIB=n` | Plan the linear batches with a fixed budget of `n` MiB, from 1 to 8192. Useful when several fits share a GPU. |

`--gpu_precision=fp32` changes the site calculations in the nonlinear fit.
The default linear step still uses FP64. Setting
`MLIP_GPU_TRAIN_SLAE_FP32=1` **as well** requests FP32 derivatives in that
step. With the new solver this enables compensated TF32 products. The
assembled matrix, right-hand side and CPU solution stay in double precision.
No new path silently substitutes TF32 for a requested FP64 computation.

## How it works

The BFGS loop sometimes starts a step by requesting the evaluation it
just accepted. [The trainer](../../../src/mtpr_trainer.cpp) checks the
coefficient bytes after the MPI broadcast and requires every rank to agree.
It reuses the normalized local loss and gradient and repeats the reductions.
The first evaluation, a new linear solve and a precision switch require
fresh results. `MLIP_GPU_TRAIN_PREC_CHECK` disables reuse when positive.
Both fast modes serialize immutable index lists once per nonlinear loop.
Each checkpoint still includes current coefficients and the full topology.
For the final report with nonmagnetic energy-only selection, both fast
modes also reuse the CPU moments from each predicted configuration
to compute its energy gradient. The selector still scales the gradient
and queues the original training configuration. The extra snapshots are
limited to 128 MiB of moment values and at most 1,048,576 neighbor pairs
per configuration. Larger cases use separate evaluations.

[The nonlinear kernels](../../../src/gpu/mtpr_cuda_train.cu) build tables
of powers of the unit bond vector and their Cartesian factors once per
neighbor. Products in each dependency level are grouped by row length.
A warp reads consecutive terms, with several lanes sharing long rows.
Larger graphs can use 1,024 gradient threads if the shared workspace fits.
In ordered mode this applies on sm_80 and sm_89 from 16,384 product
terms. The original grid size still determines which sites contribute
to each block. This preserves the summation order over sites.
Small graphs with fewer than 4,096 terms can use 256 forward threads
in the fast mode.

The fast path also groups complete sets of monomials by radial channel
and by the total exponent of y and z. [Horner's rule](../../../src/gpu/mtpr_horner.h)
then evaluates a polynomial and all three partial derivatives in one pass.
The gradient kernel evaluates a second polynomial using the same powers.
Neither operation divides by a Cartesian coordinate. The code checks
the exponent tuples before selecting this path. Incomplete bases and
explicit `MLIP_GPU_TRAIN_PIECE` settings retain the term-by-term loop.
Look for `Horner derivatives` in the GPU setup message.

For complete bases, `traced moments` means the two highest degrees
per channel are evaluated over neighbors. Lower ones follow by summing
three moments using `x² + y² + z² = 1` for a unit vector. The directional
derivative of this identity is zero, so the same sums work for gradients.
On sm_80 in FP64, `FP64 MMA moments` selects a different algorithm. Each
warp multiplies powers of x by radial functions times powers of y and z
over neighbors in an 8 × 8 tile. Two FP64 products with the same
accumulator give the derivative by the product rule. This runs on
every nonlinear evaluation. Explicit `MLIP_GPU_TRAIN_TENSOR=cuda`
or `0` selects the trace calculation on that GPU.

Ordered mode uses powers of the original coordinates and distance.
It preserves the original terms in each lane and the gradient grid
that determines how partial sums are grouped. It removes empty halves
of a warp reduction when every target in that warp is short. The same
packing applies to all three components of the regular forward derivative
in the linear step. This step keeps the original sum order and precision.
Both packed paths need
compute capability 8.0 or newer, the usual 512-thread
setting, shared memory and no `MLIP_GPU_TRAIN_MS` or
`MLIP_GPU_TRAIN_BPS` override. The ordinary kernels cover other shapes.

For **linear** fitting, the old derivative kernel walks the moment graph
for each neighbor. The new one differentiates the scalar moments with
respect to their basic moments once per site. It multiplies these sparse
derivatives by the basic moment derivatives with respect to the neighbor
coordinates. The [host plan](../../../src/gpu/mtpr_jac_plan.h) groups
eight output columns with overlapping inputs and pads the inner dimension
to a multiple of four. The [device code](../../../src/gpu/mtpr_cuda_jac.cuh)
uses warp-level matrix instructions for this product. FP64 uses `m8n8k4`.
The FP32 option splits each input into a TF32 high part and a rounded
residual, and accumulates high × high and both cross products in FP32.
The residual × residual term is omitted. Stress and force contributions,
the right-hand side and the batching also change summation order.

With `MLIP_GPU_TRAIN_FAST=1` the FP64 **linear** product uses MMA on sm_80 and sm_90.
On sm_89 the FP64 path uses ordinary CUDA. Each warp skips structural
zeros for one scalar and transposes the results in shared memory. The
explicit `MLIP_GPU_TRAIN_TENSOR=1` override requests MMA there too.
MMA requires a compatible kernel image compiled for compute capability
8.0 or newer. The launch checks
the kernel attributes, graph and dynamic shared memory. The extra derivative
and tile buffers use up to 512 sites, capped at 1 GiB and one quarter of
the linear batch budget. Per-atom virials are charged to the batch too.
If only the moments fit in shared memory, the new derivative kernel can
put its temporary tables in global memory and keep the nonlinear kernels
in shared memory. This matters for L24 on the RTX 4500 Ada, where the
original linear step can fall back to CPU even with `--gpu_precision=fp32`.
If an individual configuration would exceed that budget with these buffers,
the solver uses the original derivative path. The usual CPU fallback still
applies when GPU training cannot accommodate the calculation.

## Reproduce the comparisons

Run from the root of a clean checkout. The CPU tests need a C++11 compiler
and Python 3.8+. Install NumPy for binary matrix comparisons. The unit test
for those dumps skips itself without NumPy.

```bash
T=test/gpu/tensor
g++ -std=c++11 -O2 -Wall -Wextra -I. "$T/plan_test.cpp" -o /tmp/mlip_jac_plan
/tmp/mlip_jac_plan MTP_templates/??.almtp
python3 -m unittest discover -s "$T" -p 'test_*.py'
```

The C++ test compares the sparse reverse derivative to an independent dense
forward derivative. It accepts additional text MTPs and includes generated
graphs with shared subexpressions, repeated factors, signed coefficients
and invalid dependencies. It checks every destination in the angular
tiles and every trace dependency too.

For a serial CPU checkout configured with `./configure --no-mpi --compiler=gnu --blas=embedded`,
check bitwise equality of the paired CPU pass and the original two calls
including the scaled selection rows with

```bash
make -j 4 mlp libinterface
g++ -std=c++11 -O3 -Isrc -Iblas/cblas "$T/post_test.cpp" \
    lib/lib_mlip_interface.a lib/lib_mlip_cblas.a -lgfortran -o /tmp/mlip_post_test
/tmp/mlip_post_test test/examples/02.check_errors/{pot.almtp,train.cfg}
```

### Slurm runs

The benchmark jobs assume Linux, one GPU per job, MPI, CUDA, `taskset` and
the scheduler's CPU affinity settings. Load the toolchain in the submitting
shell (or set `MLIP_ENV_SCRIPT` to a shell snippet that loads your modules),
and optionally set `MLIP_BLAS` (`mkl` when `MKLROOT` is set, otherwise
`embedded`). Choose the CPU and GPU partitions and GPU resource request for
your cluster.

Set `MLIP_FIT_INPUTS` to the absolute path of a directory containing two
compatible, initialized potentials named `cn16.mtp` and `init.mtp`, small
and representative training sets named `sub4.cfg` and `sub96.cfg`, and a
larger file named `train_short.cfg` with at least 16 other configurations.
For the synthetic quartz kernel comparison (`QUARTZ=1` in `bench.sbatch`),
set `MLIP_QUARTZ_INPUTS` to the directory containing `sio*.mtp` and
`quartz_relaxed_2x.data`.
Use text CFGs with the id, type and three Cartesian positions first in
`AtomData`. These data are external. The measured inputs are identified
by SHA-256 in the [manifest](results/manifest.json).

For a within-job comparison, build both trees and the matched control
first. The example uses an sm_80 GPU. Use fresh directories. Set
`CPU_PARTITION`, `GPU_PARTITION` and `GPU_RESOURCE` in your shell.

```bash
T=test/gpu/tensor
mkdir -p bench/reference bench/candidate
git archive fcef831 | tar -xf - -C bench/reference
git archive HEAD | tar -xf - -C bench/candidate

sbatch --wait -p "$CPU_PARTITION" "$T/native.sbatch" bench/reference sm_80
sbatch --wait -p "$CPU_PARTITION" "$T/native.sbatch" bench/candidate sm_80
sbatch --wait -p "$CPU_PARTITION" "$T/build.sbatch" bench/candidate bench/control 80 control

gpu=(-p "$GPU_PARTITION" --gres="$GPU_RESOURCE" --mem=24G)
sbatch "${gpu[@]}" "$T/check.sbatch" bench/candidate
SANITIZE=1 sbatch "${gpu[@]}" "$T/check.sbatch" bench/candidate
MODES="base ordered control sparse fast" sbatch "${gpu[@]}" "$T/bench.sbatch" \
    bench/candidate bench/reference bench/control
sbatch "${gpu[@]}" "$T/fit.sbatch" bench/candidate \
    --reference bench/reference/bin/mlp --control bench/control/bin/mlp \
    --iterations 1000 --repeats 3 --ranks 4 --precision fp64 --modes base,ordered,control,sparse,fast
```

The regression job includes one and two ranks, an empty-rank case, injected
CUDA failures and dispatch fallbacks. `SANITIZE=1` runs memcheck and
synccheck with [tiny.cfg](tiny.cfg), which includes an isolated atom.
Use `TOOLS=racecheck POTS=cn16 SANITIZE=1` to check for shared-memory races.
For the RTX 4500 Ada, build for sm_89. To compare FP32 derivatives use
`PRECS=fp32` in the kernel job and `--precision fp32jac` for the fit.
For L24 with FP64 derivatives use `BASE_GLOBAL=1 PRECS=mixed` and
`MODES="base control mma fast"` in the kernel job. That setting applies
`MLIP_GPU_TRAIN_WS=global` only to the reference assembly. For the fit,
`--precision fp32 --modes base,global,mma,fast --reference-cpu-linear`
requires the original automatic path to use CPU least squares only in
`base`. All modes must still run forward and gradient on the GPU. Use a
longer time allocation for this control. For the
synthetic kernel data, set `QUARTZ=1` and `MLIP_QUARTZ_INPUTS` to a
directory with `sio24.mtp` and `quartz_relaxed_2x.data`. The generator
expects 72 atoms, 24 Si and 48 O, in an orthogonal cell.

### Several fits per GPU

The [batch job](ensemble.sbatch) runs the same four one-rank fits in
separate directories, using one CPU core for each active fit. It times
serial, two MPS clients, four MPS clients and four ordinary processes.
The timer includes starting and stopping the private MPS daemon. For a
smaller GPU start with `--count 2`. Check the memory use of one whole
fit before choosing how many copies to run. The [MPS requirements](../mps/README.md#run-a-batch)
also apply here. Run this in the same setup as the Slurm example above.
All fits use fast arithmetic unless you pass `--ordered`.

```bash
sbatch "${gpu[@]}" "$T/ensemble.sbatch" bench/candidate \
    --model init --trainset sub96 --precision fp64 --count 4 --repeats 3
```

**Keep the batch plan fixed for a reproducibility check.** By default
the linear step uses half the free memory at planning time, up to 8 GiB.
When another worker has already allocated its buffers, a smaller budget
can split the same data into more batches and change the reduction order.
This can change BFGS even without MPS. Pass `--slae-mib 8192` to this
script, or set `MLIP_GPU_TRAIN_SLAE_MIB=8192` for `mlp train`, to use
the usual large-GPU plan for every client. Use a smaller number if
needed. Use the same setting for the serial reference too.

The value controls how the rows are grouped. The program allocates
space for the largest batch, plus the training data, per-site cache,
normal equations and other workspaces. Measure the actual peak before
increasing concurrency. A configuration that cannot fit or a failed
allocation can still trigger CPU fallback. Check the log for
`fixed linear batch budget` and any fallback.
The [summary](summarize.py) checks that the fitted file and objective
trace match serial for fixed-budget jobs. The sparse linear paths also
report the number of site slots and batches, which must match as well.
The regular solver in ordered mode leaves those two columns blank.

This tests contention and reproducibility with an identical starting
potential. For an actual ensemble vary the initial potential or sampling.
The script saves logs, timings, model hashes and objective trace hashes.
Its temporary fitted files are discarded. Use [fit.py](fit.py) to compare
held-out predictions.

### What the scripts compare

[fit.py](fit.py) alternates mode order on successive repetitions, copies
the same initial model to a fresh directory, runs `mlp train`, hashes
the saved model, runs `check_errors` and saves prediction differences
from a [CPU driver](predict.cpp). Validation is outside the timer.
Use `--model cn16` for the smaller basis, or `--trainset train_short
--subset 320` for the larger training set. Set an appropriate Slurm
wall time for longer runs. Each fit has a 1,200-second timeout.

| Fit mode | Implementation |
|---|---|
| `base` | Reference executable, original settings. Always include this mode first. |
| `global` | Reference executable with `MLIP_GPU_TRAIN_WS=global` throughout the fit. |
| `default` | Candidate binary, original settings. |
| `ordered` | Packed kernels with original powers, original linear path, reuse and checkpoint cache. |
| `reuse` | Reuse only. |
| `bfgs` | Packed kernels and checkpoint cache, original linear path, reuse off. |
| `plain` | Same as `bfgs`, with reuse. |
| `tensor` | New linear path only. |
| `noreuse` | Fast path with reuse off. |
| `control` | Fast nonlinear path with [ordinary CUDA](control.py) on the same sparse linear tiles. On sm_80 this retains FP64 MMA moments. |
| `sparse` | Fast path with a separate nonzero list for each scalar, ordinary CUDA arithmetic. |
| `linear` | FP64 matrix instructions for linear derivatives only. Requires the `factors` control. |
| `angular` | FP64 matrix instructions for nonlinear moments only. Requires the `factors` control. |
| `mma` | Fast path with explicit matrix instructions, including FP64 on sm_89. |
| `fast` | All fast paths, including reuse. |
| `peer` | Same flags as `fast` with a second executable supplied via `--peer`. |

For an A100 FP64 comparison using a single test binary, build with
`test/gpu/tensor/build.sbatch bench/candidate bench/factors 80 factors`.
It uses `control.py --independent` to decouple the two choices. Run
`fit.sbatch bench/factors` with the usual reference and predictor plus
`--precision fp64 --modes base,sparse,linear,angular,fast`. The driver
checks each selection against the messages in the training log.

`fp64`, `fp32` and `fp32jac` in [fit.py](fit.py) mean FP64 throughout,
mixed nonlinear fitting with FP64 linear derivatives, and mixed fitting
with FP32 linear derivatives respectively. In the **kernel** script,
`PRECS=fp32` requests FP32 derivatives too. `PRECS=mixed` keeps FP64
derivatives with FP32 site calculations. [bench.sbatch](bench.sbatch)
compares small cases to the CPU, checks deterministic repeats and writes
the linear system in binary. The control restores ordinary products while
retaining the new Jacobian layout, batch sizes and reductions. Its source
is generated from the candidate in a separate directory.

The `phases` argument to [build.sbatch](build.sbatch) compiles counters
for the original block stages. The `gram` argument builds [profile.cu](profile.cu)
and [syrk.cuh](syrk.cuh) for [screen.sbatch](screen.sbatch). The latter
replaces only the dense matrix product and was tested with `fcef831`.
The separate [radial experiment](radial.py) takes an inference source
file from `d85341b` or `ab72c52`, a mode (`radloop` or `radmma`) and a new output file.
Build each source in its own tree following the [LAMMPS campaign](../mps/README.md).
The second campaign used `v9a`, a precursor to `ab72c52` with the same
radial and power routines. Use `--modes ne1.d1.k10,ne1.alt.d1.k10,ne1.f1.d1.k10,ne1.alt.f1.d1.k10`
with `radloop` as reference and `radmma` as candidate on the single-species
FP64 carbon and aluminum cases. Both kernels use a 1 Å skin here.

The [angular experiment](angular.py) generates separate test-only
sources for the models in [the results](RESULTS.md). Use source
revision `67f5a00` with the current test scripts to reproduce the
original variants. These prototypes were compiled for sm_80 and sm_89.
Use only a matching native image. For training, use `train-tf32` as
the fourth argument to `build.sbatch`, then compare `--modes base,fast,peer`
with `--peer bench/experiment/bin/mlp` and `--precision fp32jac` on RTX.
For inference, run the following command and copy the two generated files
into `src/gpu` of a separate build tree before compiling the interface.

```bash
python3 test/gpu/tensor/angular.py src/gpu infer-fp64 bench/angular
```

Use `infer-fp64` and `infer-lane` on A100 with FP64, and `infer-tf32` on
RTX with FP32. These variants only affect `MLIP_GPU_INFER_FAST=1` when
power tables are active and the angular basis is complete. One TF32
carbon test exceeded its energy tolerance. The prototypes are for
measurement only.

### Audit the logs

Run [summarize.py](summarize.py) with the Slurm output directories and
numeric job IDs for each type of job. Each directory should have the
`*-JOB.out` files and corresponding `fit/JOB` subdirectories. Keep
the first binary dump per kernel variant and all logs and metadata.
For example, replace these job numbers with your own.

```bash
python3 test/gpu/tensor/summarize.py --dest bench/summary --raw . \
    --builds 1001 1002 1003 --checks 1004 1005 --kernels 1006 --fits 1007 --ensembles 1008
```

The audit verifies file hashes, loop timers, loss traces, GPU evaluation
counts, expected dispatch, exact matches for equivalent fit modes, CPU
reference checks and relative differences of the upper triangle and right-hand
side. Compare timing ratios within one job. Verify the size and physical
significance of validation changes for your dataset separately.
