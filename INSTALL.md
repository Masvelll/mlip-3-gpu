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

FP64 GPU inference on compute capability 8.0 and newer uses normalized
coordinate powers and warp reductions by default. This changes the order of
floating-point operations. Set `MLIP_GPU_INFER_FAST=0` for the original
kernels. With `precision=fp32` the original kernels remain the default,
since the fast ones are slower for some models and GPUs. Set
`MLIP_GPU_INFER_FAST=1` to try them. Runs with extrapolation control always
use the original kernels.

The [one-GPU recommendations](test/gpu/README.md) cover settings, performance
and limitations for both MD and fitting. For LAMMPS benchmarks with several
processes, see the [MPS launcher and controls](test/gpu/mps/README.md).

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
