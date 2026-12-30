# Build and test MLIP-3

Run the build commands from the MLIP source directory using GNU Make.

## Requirements

- **CPU.** A C++11 compiler (for example, GNU `g++`, Intel oneAPI `icpx`,
  classic Intel `icpc`, or Clang `clang++`). The bundled BLAS also uses matching
  C and Fortran compilers (`gcc`/`gfortran`, `icx`/`ifx`, `icc`/`ifort`); if no
  Fortran compiler is available, `./configure` falls back to a pure-C++ BLAS
  (`--blas=none`).
- **MPI (optional).** MPI wrappers matching your C++ compiler (for example,
  `mpicxx`/`mpicc`/`mpif90` or `mpifc`, Intel oneAPI `mpiicpx`/`mpiicx`/`mpiifx`,
  or classic Intel `mpiicpc`/`mpiicc`/`mpiifort`).
- **CUDA (optional).** The CUDA toolkit, including `nvcc`, CUDA headers, and
  `libcudart`. The CUDA sources compile in C++14 mode and require a host
  compiler supported by that toolkit.

Make the compilers for your chosen build available on `PATH`, or pass them
explicitly to `./configure`.

## CPU build

To build the MLIP executable with automatic compiler, BLAS, and MPI selection,
run

```bash
./configure
make -j 4 mlp
```

This produces `bin/mlp`. To test the executable, run `make test` from the same
directory. It runs the self-test and the examples under `test/examples/`.
For an MPI build, the self-test uses `mpirun -n 3`.

### Configuration options

Run `./configure --help` to list all options. Each invocation writes a fresh
`make/config.mk` and prints the selected toolchain, so pass all your choices in
the same command.

- **MPI.** Enabled automatically when an MPI wrapper (`mpicxx`, `mpicc`,
  `mpiicpx`, or `mpiicpc`) is on `PATH`, or when `CXX_MPI` is set. Add
  `--no-mpi` to force a serial build.
- **Compiler preset.** `./configure` uses GNU (`g++`) when it is on `PATH`,
  even if Intel compilers are loaded too, because LAMMPS's generic `mpi` and
  `serial` targets build with it. Without `g++` it falls back to Intel oneAPI
  (`icpx`), classic Intel (`icc`), then Clang (`clang++`). Override with
  `--compiler=gnu|intel|oneapi|clang`. Use GCC 9 or newer where possible:
  GCC 4.8.5 was up to 2.6 times slower than GCC 11 in our `mlp calculate_efs`
  tests.
- **Other compilers and custom flags.** Override any compiler, wrapper, or flag
  by passing `VAR=VALUE` arguments to `./configure` (ambient `CC`/`CXX`/`FC`
  environment variables from modules or conda are ignored), for example:

  ```bash
  ./configure --no-mpi CXX=clang++ CC=clang FC=gfortran
  ./configure CXX_MPI=CC CC_MPI=cc FC_MPI=ftn   # Cray wrappers
  ```

  Supported variables are `CC`, `CXX`, `FC`, `CC_MPI`, `CXX_MPI`, `FC_MPI`,
  `CPPFLAGS`, `CXXFLAGS`, `CFLAGS` (or `CCFLAGS`), `FFLAGS`, `LDFLAGS`, and
  `FLIBS` (Fortran runtime library when using the bundled BLAS, e.g.
  `-lgfortran` or `-lifcore`). You can also edit `make/config.mk` directly after
  `./configure`; `make` recompiles automatically when `make/config.mk` changes,
  and re-running `./configure` overwrites manual edits.
- **BLAS.** `./configure` selects MKL when an Intel compiler (`intel` or
  `oneapi`) is used with a nonempty `MKLROOT`; otherwise it uses the bundled
  BLAS (`embedded`) if a Fortran compiler is found, or the pure-C++ fallback
  (`none`). Override with `--blas=embedded|mkl|openblas|none`:
  - **MKL:** set `MKLROOT` and pass `--blas=mkl`. With non-Intel compilers, set
    `MKL_THREADING_LAYER=SEQUENTIAL` (or `GNU`) at runtime if MKL reports
    missing OpenMP symbols.
  - **OpenBLAS:** pass `--blas=openblas` (system installation) or
    `--blas=openblas --blas-root=/path/to/openblas` (headers under `include/`,
    `libopenblas.{a,so,dylib}` under `lib/` or `lib64/`).
  - **Pure C++ fallback:** pass `--blas=none` if you have no Fortran compiler or
    external BLAS.
- **AVX.** On x86-64, GNU C++ 9 and newer build both baseline and AVX
  versions of the batched FP64 MTP kernels by default. MLIP checks CPU
  support at runtime. This also covers active grading with the bundled
  BLAS and pure C++ fallback. Set `MLIP_CPU_AVX=0` before launch to
  test the baseline kernels. Other compilers use their configured target.
  Adding `--avx` enables AVX for the entire C++ build. Such a binary
  requires AVX on every CPU regardless of the environment setting.

## Automatic CPU kernel selection

Repeated FP64 inference with plain `RBChebyshev` MTPs can use generated
AVX2 kernels. GNU builds on x86-64 Linux include them by default when the
C++ compiler supports C++17 and Python 3.7+ is available to the build.
Configure reports whether it included them. The default kernels cover the
graphs of the bundled `MTP_templates`. They serve every potential trained
from one of these templates, with any number of species, if it keeps the
template's `radial_basis_size` and `radial_funcs_count`. Other potentials,
training and grading use the release evaluator. The kernels take about
30 CPU seconds to compile and add 14 MB to the interface library.
Configure with `--no-cpu-kernels` to omit them. Rattle remains optional.

When upgrading from v1.1.0, recompile C++ clients that use `MLMTPR`.
The new cache changes the class layout in all builds. Relink LAMMPS
with the rebuilt interface library after changing the registry.

To generate kernels for other graphs as well, list their potentials:

```bash
printf '%s\n' test/examples/03.calculate_efs/pot.almtp test/self-test/learned.mtp > cpu.models
./configure --compiler=gnu --cpu-models=cpu.models
make -j4 mlp libinterface
```

To include CUDA with the same CPU registry, specify the GPU targets
when configuring. This example covers A100, RTX 4500 Ada and H200.

```bash
./configure --compiler=gnu --cpu-models=cpu.models --gpu=sm_80,sm_89,sm_90
make -j4 mlp libinterface-gpu
```

List one potential per line, using absolute paths or paths relative to
the list. Blank lines and lines beginning with `#` are ignored. Use simple
paths without whitespace or shell metacharacters. The generator expects
one-line integer index tables as written by MLIP. It reports unsupported
entries at build time. Other potentials remain usable normally at runtime.
Identical graphs share a kernel, including when coefficients or species
counts differ.
When changing or renaming models, update the list and run make again.
Changes to listed files also regenerate the registry. Run
`python3 -B test/cpu/registry.py` to check incremental rebuilds.

Add `--rattle=/absolute/path/to/kit` to configure for a second candidate.
The tested [third-party Rattle kit](https://github.com/oh-meh/rattle-unofficial-build/releases/tag/3237c14-1)
uses [compiler revision `3237c1496`](https://github.com/anthropics/rattle/commit/3237c1496bb7566637d2bacf51c67d8c984d4e56).
The kit needs `bin/rattle` and
the compiled standard library crates under `lib`. This uses Rattle's
**unproved** shared-library mode. Use only a trusted kit and build tree.
Keep the generated `obj/cpu/<graph>/libmtp_rattle.so` files available at
their original absolute paths on the execution nodes. If a module is
missing, automatic selection can still use C++ or native. Manual library
links with Rattle require `-ldl`. Rebuild after changing toolkits.

Use the same commands and LAMMPS inputs as usual. The build embeds C++
kernels and complete graph descriptors. There is no runtime compiler.
Only the generated C++ objects request AVX2. Rattle additionally requires
x86-64-v3. The host checks these features before calling generated code.
Other user-supplied compiler flags can still require a newer CPU globally.

For 46 basic moments (L12) and compact 130-basic-moment models
(L16 with up to 512 moments and 1,024 products), generated C++
accumulates 24 at a time across neighbors. The product chain stays
unrolled. For other models with 128–866 basic moments, the C++
generator can accumulate 12 at a time and evaluate ordered product groups
across eight sites. This path is limited to 17,366 moments, 180,069
product terms, 2,445 scalar moments and integer multiplicities of
magnitude at most 2²⁴. These bounds cover the tested L16–L28 alloy
models. Larger reverse passes can split the final dependency level
into bands of 256 gradient sources when source order permits. All
contributions to each sum stay in their original order. Both blocked
paths compute derivatives in groups of 16 basic moments.

### Selection and controls

For eligible batches of eight sites, each MPI rank measures six batches
with rotating order using the same actual neighbors. On each batch the
selector warms each backend once immediately before timing one evaluation.
Native results go to the caller during calibration. Generated
times include packing and conversion back to the native scatter format.
Candidates must exactly match finite site energies and every neighbor
derivative, beat native on at least five batches, and take at most 92% of
the native time by median paired ratio. When both qualify within 4% of
each other and the last generated calls took at most 128 microseconds
each, the dispatcher checks their relative speed again on that batch.
It alternates the order, warms each kernel and times blocks of one to
eight calls. After four warmup pairs, the median of six paired ratios
decides. A failed numerical check still disqualifies that candidate.

If all available candidates were correct but none qualified, the
dispatcher checks for inconsistent timings. Two or more measurements
at least 8% faster than native and one at least as slow trigger a
single retry on six fresh batches. The same acceptance criteria apply
to the new measurements. This gives a rank interrupted during startup
another chance to qualify. Consistently slow kernels receive no retry.
`MLIP_CPU_TRACE=1` prints `MLIP_CPU_RETRY` with the initial median ratios
when this happens. The final timing report includes both windows in
`tune_us` and the last window only in `samples` and the backend ratios.

The winning candidate is reused without timing until the model is reloaded or its species
layout changes. Separate decisions cover average neighbor counts up to
16, up to 48 and above 48. For a single evaluation or a short run,
use `MLIP_CPU_BACKEND=native` to skip calibration. When measuring
startup, time the entire LAMMPS `run` command. Its reported loop
time excludes the initial force evaluation where selection can occur.

Plain LAMMPS `run` commands can recreate the potential. On Linux, each
process retains up to eight completed timing results for such reloads.
Reuse requires the identical registered graph, coefficients, atomic
numbers, basis parameters, available kernels, rank and communicator size,
CPU affinity and neighbor bucket. Models above 32,768 coefficients or
setups without affinity information still calibrate per instance. A new
instance has its own scratch and checks any suggested generated kernel
against native on its first eligible batch. A failed check discards the
timing result and keeps native. Explicit backend requests bypass the
timing cache.

Keep the generated libraries in place for the lifetime of the process.
Rattle modules stay mapped after use. A missing, unreadable or replaced
file disables that module on the next setup. Restart the process after
rebuilding a module. Restoring the original file allows it to be used
again after setup.

Partial batches, empty or highly uneven lists, unregistered graphs,
mixed precision, magnetic and repulsive models, fused grading, and
gradient-cache fills retain the native path. Coefficients and basis
parameters are read afresh. Model matching checks the complete ordered
index arrays and scalar mapping.

* `MLIP_CPU_BACKEND=auto` is implicit with a registry. Use `native`, `stock`
  or `off` to disable generated evaluation. `cpp` and `rattle` request a
  particular implementation after one validation batch. Unavailable or
  invalid requests fall back to native. Set controls before loading a model.
* `MLIP_CPU_CACHE=0` disables reuse across setups. The current model
  still selects only once per neighbor bucket.
* `MLIP_CPU_TRACE=1` prints initialization, timing ratios (candidate time
  divided by native), chosen implementation and calibration cost in
  microseconds. Negative candidate ratios mean unavailable or rejected.
  `paired_ratio` gives Rattle time divided by C++ time in the extra
  comparison, or -1 when there was no completed comparison.
  A cache hit reports the original ratios and `samples=0`. The current
  setup cost includes fresh validation. Explicit controls skip timing
  and report zero for a validated candidate.
* Above 65,536 product terms or 8,192 moments, auto compares native
  only with the grouped C++ kernel when available. It keeps native
  otherwise. Set `MLIP_CPU_TUNE_LARGE=1` to measure all available
  candidates, including the large Rattle image. An explicit `cpp`
  or `rattle` request also bypasses this size guard.
* `MLIP_CPU_AVX=0` disables generated candidates and retains the ordinary
  build's behavior for native CPU kernels.

For the focused validation suite use the model list above and add
`--no-mpi --blas=embedded` at configure time. Run
`bash test/cpu/dispatch.sh` after building `libinterface`. Pass
`--rattle` to the test for the mixed build. Use an AVX2 host for
the C++ tests and an x86-64-v3 host for the Rattle tests. On Linux,
`bash test/cpu/cache.sh` exercises reuse, rejection, eviction and affinity
changes using a private test registry. Run `python3 -B test/cpu/plan.py`
to check grouped scheduling, sparse and interleaved destinations, and
generated C++ parity. Append model paths to audit the exact order of
every forward and reverse sum in those graphs.

For an MPI build with the same model list, link one LAMMPS executable
against v1.1.0 and another against the new library. On an AVX2 host
run `bash test/cpu/lammps.sh path/to/release/lmp path/to/new/lmp` from
the repository root. This checks registered FP64 runs, automatic kernel
selection, FP32 fallback and fused grading against the reference.

## CUDA build

Choose a compute capability supported by your GPU and CUDA toolkit (for example,
check `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`, or pass
`--gpu=auto` on a machine with the target GPU attached). For an A100 (compute
capability 8.0), build with

```bash
./configure --gpu=sm_80
make -j 4 mlp
```

The shorthand forms `--gpu=8.0`, `--gpu=80`, and `--gpu` also target compute
capability 8.0. A comma-separated list (for example, `--gpu=sm_80,sm_90`) builds
for multiple targets. `./configure` also embeds PTX (`compute_XX`) for the
highest requested architecture so the binary can JIT-compile on newer GPU
generations with a compatible driver. Compiler, BLAS, and MPI selection work as
in the CPU build.

If `nvcc` rejects your default system compiler or you want to specify its host
compiler, pass `CUDA_HOST_CXX=/path/to/g++` to `./configure` (adds `-ccbin` to
`NVCCFLAGS`). For non-standard CUDA installations, pass `NVCC=...`,
`CUDA_LIBDIR=...`, and `CUDA_INCDIR=...`.

GPU training and inference support non-magnetic MTPs with the `RBChebyshev`
or `RBChebyshev_repuls` radial basis. To request GPU training on the supplied
example and save the fitted potential to a separate file, run

```bash
bin/mlp train test/examples/01.train/06.almtp test/examples/01.train/train.cfg \
    --gpu=true --save_to=fitted.almtp
```

GPU training uses FP64 by default. To evaluate each atom's contribution to the
loss and gradient in FP32, add `--gpu_precision=fp32` to the training command.
Accumulation, coefficients, and BFGS updates stay in FP64. Least-squares
assembly also defaults to FP64. To try FP32 derivatives in that step, set
`MLIP_GPU_TRAIN_SLAE_FP32=1` for the same mixed-precision command. The
assembled system and its solve remain in FP64.

By default GPU training skips repeat evaluations at identical BFGS points
and packs the moment chains while keeping the original powers and
reductions. This is `MLIP_GPU_TRAIN_FAST=ordered`. On the tested inputs it
writes the same fitted file as the original sweeps, which
`MLIP_GPU_TRAIN_FAST=0` restores. The more aggressive
`MLIP_GPU_TRAIN_FAST=1` changes the arithmetic and enables sparse linear
derivatives using CUDA or Tensor Cores. It can change the fitted model
even in FP64. When sharing a GPU, the free memory at startup can affect
the reduction order. See [running several fits per GPU](test/gpu/tensor/README.md#several-fits-per-gpu)
for a fixed batch budget and [the training guide](test/gpu/tensor/README.md)
for precision controls and validation.

GPU inference on compute capability 8.0 and newer uses normalized
coordinate powers and warp reductions by default, in FP64 and with
`precision=fp32`. This changes the order of floating-point operations.
Set `MLIP_GPU_INFER_FAST=0` for the original arithmetic. Runs with
extrapolation control and older GPUs always use the original kernels.

The [one-GPU recommendations](test/gpu/README.md) cover settings, performance
and limitations for both MD and fitting. For LAMMPS benchmarks with several
processes, see the [MPS launcher and controls](test/gpu/mps/README.md).

### Automatic GPU kernel selection

The default `MLIP_GPU_GRAPH=auto` first uses the v1.1.0 block tuner.
After eight comparable calls, eligible models on sm_80+ can try
cooperative graph sums, specialized L12 FP32 moment kernels, L16
power tables or larger thread blocks. Each arithmetic has its own
candidates. There are no additional build requirements.
The CPU model registry is independent of GPU selection.

Larger blocks depend on the compute capability, the arithmetic and the
model size. They were measured on an H200 NVL, an A100 80GB PCIe and
an RTX 4500 Ada. Other GPUs with the same compute capability follow
the same rules. The table lists the trial block size in threads for
models of the size of the bundled templates:

| GPU | Arithmetic | L20 | L22 | L24 | L26 | L28 |
|---|---|---|---|---|---|---|
| sm_90 | FP64 | | | 256 | 512 | 512 global, small calls |
| sm_90 | FP32 | 256, small calls | 256 | 256 | 512 | 1024 |
| sm_90 | FP32, `MLIP_GPU_INFER_FAST=0` | 256 | 256 | 256 | 512 | |
| sm_80 | FP32, `MLIP_GPU_INFER_FAST=0` | | 256 | 512 | 384 global | |
| sm_89 | FP32, `MLIP_GPU_INFER_FAST=0` | 384 | 512 | | 384 global | |

Global kernels keep per-site scratch in global memory. They are only
tried where the release kernel does the same. Small calls have fewer
than eight sites per SM. A replay of one chunk can favor wide blocks
that lose once all chunks share the GPU. FP32 trials at L20 and L22
therefore stop above 2,048 sites per call. With `MLIP_GPU_INFER_FAST=0`,
FP32 trials at L26 stop above 4,608 sites on sm_90 and 2,048 on sm_80.
On sm_89 they have no limit for larger blocks. At L24, where graph sums
are their only candidate, they stop above 2,048 sites. The L12 FP32
moment kernels stop above 2,048 sites on sm_80 and 4,608 on sm_90.

The tuner replays up to 2,048 sites of the first chunk. It compares
energies, per-site virials and scattered forces for up to 8,192
atoms against the release kernel at the same coordinates. A nonfinite
value or a component error above `epsilon * (1 + abs(reference))`
disables the extra paths for that model, GPU and precision. Epsilon
is 1e-9 in FP64 and 5e-5 in FP32. These checks cover the sampled
frame. Reduction order can change, so later frames can diverge.

The calibration step returns the release result. A candidate needs
four wins in five rotated trials and at least 5% lower median kernel
time. Otherwise the release choice stays active. The tuner caches
up to 64 decisions per process, keyed by model, GPU, precision,
release kernel, output mode and workload. The `mtpr_cuda: adaptive`
log lines report trials and reuse. Data movement, list processing and
calibration costs can dominate short runs.

* Set `MLIP_GPU_GRAPH=0` and leave `MLIP_GPU_VARIANT` unset to use
  the v1.1.0 dispatch policy. Keep the same precision, arithmetic and
  neighbor options when comparing loop times.
* `MLIP_GPU_GRAPH=1` forces cooperative contractions where supported.
  This diagnostic mode skips the automatic numerical and timing checks.
* Explicit kernel and layout overrides take precedence. With
  `MLIP_GPU_INFER_FAST=0`, FP64 keeps the release kernels and FP32 only
  tries the larger blocks and graph sums listed above.
* Training, grading, repulsive models and older GPUs keep their
  existing execution paths.

Run `make -f test/gpu/dispatch/Makefile policy` for the CPU-only
policy tests. On an sm_80+ GPU with a CUDA-configured checkout, run
`make -j4 -f test/gpu/dispatch/Makefile check`. The latter builds
the CUDA interface and compares serial or single-rank MPI inference
against general FP64 CPU evaluation. It uses synthetic coefficients
on the bundled L12, L16, L20 and L24 templates and requires Python 3.7+.
The tests also check overrides, repulsion and reordered basic moments.
Append `CHECK_ARGS=--sm80` on an A100, `--sm89` on an RTX 4500 Ada or
`--sm90` on an H200 to also check the larger blocks of the table. For
older GPUs append `CHECK_ARGS=--legacy` to check the fallback.

On sm_80+ with a CUDA-enabled LAMMPS build, check the device neighbor
list and force-only calls before, during and after three list rebuilds.
The test uses prescribed motion and compares with CPU FP64 at identical
positions. It also checks the disabled path. The release executable is
optional. Append `--mpi` to launch a single process through mpiexec.
Run both MPI tests from a writable working directory visible to the
rank. They create a private temporary directory there so the inputs
survive separate MPI launches on clusters that clear local scratch
between steps.

```bash
python3 -B test/gpu/dispatch/lammps.py /path/to/new/lmp --reference /path/to/release/lmp
```

## LAMMPS interface

Build `lib/lib_mlip_interface.a` with `make -j 4 libinterface` after CPU
configuration or `make -j 4 libinterface-gpu` after CUDA configuration. The
bundled installer links this archive into a **LAMMPS 2022 or later** traditional
`make` source build (`src/Makefile`), importing the BLAS/Fortran and CUDA link
flags from `make/config.mk` (override with `MLIP_SYSLIB` or `MLIP_CUDA_LIBDIR`
if needed). Match the compiler toolchain, MPI mode, and MPI implementation of
MLIP and LAMMPS: an MLIP archive built with `--compiler=intel` or
`--compiler=oneapi` needs an Intel LAMMPS target (for example,
`intel_cpu_intelmpi`), otherwise the link fails on Intel runtime symbols such
as `_intel_fast_memcpy`.

Replace `/path/to/lammps` with the path to the LAMMPS source tree and pass the
LAMMPS `make` target matching your toolchain (for example, `mpi`, `serial`,
`g++_mpich`, `intel_cpu_intelmpi`, or a custom target in `src/MAKE/`):

```bash
./interface-lammps/install.sh /path/to/lammps mpi -j 4
```

For a serial build, use `serial` (or `g++_serial`) as the target. The installer
copies the resulting `lmp_<target>` executable to `interface-lammps/`. See the
[bundled interface instructions](interface-lammps/README.md) for additional
build options, and [interface-lammps/example/README.md](interface-lammps/example/README.md)
for ready-to-run CPU, GPU, and FP32 LAMMPS input scripts using the bundled Cu
potential.

To request GPU inference, set `gpu=true` in the LAMMPS input. For example,
with a fitted potential named `pot.almtp`, use

```text
pair_style mlip load_from=pot.almtp gpu=true
pair_coeff * *
```

Check the startup output for each rank's GPU assignment and any CPU fallback.
The defaults are CPU evaluation and FP64 precision. For mixed-precision
inference, append `precision=fp32` to the pair style. This evaluates each
atomic neighborhood in FP32 and accumulates sums over atoms in FP64.

For FP32 relaxation, use `min_style fire`. Small energy differences can be
noisy enough for `min_style cg` to stop early. Use FP64 for tight relaxations
and finite differences.
