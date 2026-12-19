# LAMMPS interface (`USER-MLIP`)

This directory bundles the LAMMPS `USER-MLIP` package (`pair_style mlip`) for
running CPU and CUDA GPU molecular dynamics with Moment Tensor Potentials
trained by **MLIP-3 GPU**.

> **Requirement:** LAMMPS 2022 or later, built with LAMMPS's traditional `make`
> source build (`src/Makefile`).

## Installation

1. **Obtain LAMMPS** (2022 or later; a fresh source tree is recommended):

   ```bash
   git clone -b stable https://github.com/lammps/lammps.git mylammps
   ```

2. **Build `lib/lib_mlip_interface.a`** in the MLIP-3 GPU root directory
   (matching the compiler toolchain and MPI mode you will use for LAMMPS):

   ```bash
   # CPU-only build (add --no-mpi for a serial build)
   ./configure
   make -j 4 libinterface

   # Or CUDA GPU build (replace sm_80 with your GPU compute capability)
   ./configure --gpu=sm_80
   make -j 4 libinterface-gpu
   ```

   See [../INSTALL.md](../INSTALL.md) for compiler presets, custom flags, BLAS,
   MPI, and CUDA options.

3. **Install `USER-MLIP` and build LAMMPS** from the MLIP-3 GPU root directory:

   ```bash
   ./interface-lammps/install.sh /path/to/lammps <lammps-target> -j 4
   ```

   For example, use `mpi` for a standard MPI build or `serial` for a serial
   build. `preinstall.sh` picks up `../lib/lib_mlip_interface.a` automatically
   (or `./lib_mlip_interface.a` if copied locally) and imports the BLAS/Fortran
   and CUDA runtime link flags from `make/config.mk`. When the build succeeds,
   `lmp_<lammps-target>` is copied into `interface-lammps/`.

### Optional environment variables

- `LAMMPS_EXTRA_PACKAGES` — space-separated list of extra LAMMPS packages to
  enable before building, e.g.
  `LAMMPS_EXTRA_PACKAGES="MANYBODY REPLICA PHONON" ./interface-lammps/install.sh ...`
- `MLIP_SYSLIB` — override the BLAS/Fortran runtime link flags written to
  `lib/mlip/Makefile.lammps` (defaults to `INTERFACE_SYSLIB` from
  `../make/config.mk`).
- `MLIP_CUDA_LIBDIR` — override the directory containing `libcudart` when
  linking a GPU-enabled archive (defaults to `CUDA_LIBDIR` from
  `../make/config.mk`).

### Tested MLIP + LAMMPS target combinations

- Serial MLIP (`--no-mpi`) + LAMMPS `serial` or `g++_serial`
- MPI MLIP + LAMMPS `mpi` or `g++_mpich`
- Intel MLIP + Intel MPI + LAMMPS `intel_cpu_intelmpi`
- Custom compiler/MPI setups: match MLIP's `make/config.mk` to a target in
  `lammps/src/MAKE/`

## Usage

Enable the pair style in your LAMMPS input script:

```text
pair_style mlip load_from=pot.almtp gpu=true
pair_coeff * *
```

- Omit `gpu=true` for CPU evaluation.
- Append `precision=fp32` for mixed-precision GPU MD (atomic neighborhoods in
  FP32, sums over atoms in FP64). For FP32 relaxations, use `min_style fire`
  (not `min_style cg`); use FP64 for tight relaxations, finite differences, or
  active-learning `extrapolation_control=true`.
- On compute capability 8.0+, FP64 GPU MD enables the fast kernels by default
  (`MLIP_GPU_INFER_FAST=0` restores the original kernels), while
  `precision=fp32` keeps the original kernels by default
  (`MLIP_GPU_INFER_FAST=1` opts in for large potentials). Set
  `MLIP_GPU_DEVICE_LIST=1` for GPU-built neighbor lists on standalone atomic
  systems (see [../test/gpu/README.md](../test/gpu/README.md)).
- Add `extrapolation_control=true` (FP64) for fused CPU/GPU active grading
  (see [../test/active_grade/README.md](../test/active_grade/README.md)).
- For multi-GPU MPI runs, use one MPI rank per GPU.

Ready-to-run CPU, GPU FP64, and GPU FP32 input scripts using a bundled Cu
potential are in [example/](example/README.md).

## Credits and license

Adapted from the upstream
[interface-lammps-mlip-3](https://gitlab.com/ivannovikov/interface-lammps-mlip-3)
plugin for [MLIP-3](https://gitlab.com/ashapeev/mlip-3) (Skoltech).
This bundled LAMMPS interface is distributed under the **GNU General Public
License v2+** (see [LICENSE](LICENSE)).
