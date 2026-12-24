# MLIP-3 GPU

[![CI](https://github.com/Masvelll/mlip-3-gpu/actions/workflows/ci.yml/badge.svg)](https://github.com/Masvelll/mlip-3-gpu/actions/workflows/ci.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2612.03837-b31b1b.svg)](https://arxiv.org/abs/2612.03837)
[![Release](https://img.shields.io/github/v/release/Masvelll/mlip-3-gpu)](https://github.com/Masvelll/mlip-3-gpu/releases)
[![License: BSD-2-Clause](https://img.shields.io/badge/License-BSD_2--Clause-blue.svg)](LICENSE)

MLIP-3 GPU adds CUDA acceleration (and optimized CPU fast paths) to **MLIP-3**
for fitting Moment Tensor Potentials (MTPs) and running molecular dynamics in
LAMMPS. Use the `mlp` executable to train and evaluate potentials, or build the
bundled LAMMPS pair style to run MD simulations. Both workflows support CPU and
NVIDIA GPU execution in FP64 or opt-in mixed precision (`fp32`).

For repeated inference, MLIP can compare [registered CPU kernels](INSTALL.md#automatic-cpu-kernel-selection)
and [eligible GPU kernels](INSTALL.md#automatic-gpu-kernel-selection)
with the native implementations at setup and during warmup. Each MPI
process caches its choices. The table below retains the performance
figures published in the v1.1.0 README.

## Performance highlights

| Benchmark | Result | Setup |
|---|---|---|
| **GPU MD vs. MTP-Kokkos** | **2–6× faster** | Level-16 metals, A100 / H200 (FP64) |
| **Mixed-precision MD (`fp32` vs. `fp64`)** | **~1.5× / ~3.5× faster** | A100 & H200 / RTX 4500 Ada |
| **MD throughput** | **709 ns/day** *(446 ns/day)* | 990 C atoms, level 12, 1× H200 *(1× RTX 4500 Ada)*, `fp32` |
| **Full level-24 training** | **~162× faster** *(1.02 vs. 165.71 min)* | 1× H200 (`fp32`) vs. original MLIP-3 on 64-core EPYC |

*See [arXiv:2612.03837](https://arxiv.org/abs/2612.03837) for paper benchmarks and [test/gpu/README.md](test/gpu/README.md) for settings and additional measurements.*

## Requirements

- **Minimum (CPU):** GNU Make and a C++11 compiler (GNU, Intel oneAPI/classic,
  Clang, etc.). MPI and Fortran are optional.
- **GPU (optional):** CUDA toolkit (`nvcc` and `libcudart`) with a supported
  host compiler.
- **MD (optional):** LAMMPS 2022 or later (traditional `make` source build).

See [INSTALL.md](INSTALL.md) for compiler presets, custom flags, BLAS/MPI
options, and CUDA setup.

## Quick start

### 1. Train a potential (`mlp`)

Build the `mlp` executable and fit the bundled example training set:

```bash
./configure
make -j 4 mlp
bin/mlp train test/examples/01.train/06.almtp test/examples/01.train/train.cfg \
    --save_to=fitted.almtp
```

To train on a GPU, add `--gpu=sm_XX` at configure time (matching your GPU
architecture, e.g. `sm_80` for A100 or `sm_90` for H100/H200) and `--gpu=true`
at runtime:

```bash
./configure --gpu=sm_80
make -j 4 mlp
bin/mlp train test/examples/01.train/06.almtp test/examples/01.train/train.cfg \
    --gpu=true --save_to=fitted.almtp
```

Add `--gpu_precision=fp32` for mixed-precision GPU training. Run `make test` to
verify your build, and see [test/examples/](test/examples/) for more `mlp`
commands (EFS evaluation, relaxation, active learning).

GPU training defaults to `MLIP_GPU_TRAIN_FAST=ordered` (exact reuse of
duplicate BFGS evaluations, cached checkpoint index lists, and packed moment
chains, matching the original fitted potentials; set `MLIP_GPU_TRAIN_FAST=0`
to restore the original sweeps). Opt-in `MLIP_GPU_TRAIN_FAST=1` enables faster
arithmetic and sparse CUDA / Tensor Core linear derivatives. See the
[GPU training options](test/gpu/tensor/README.md) and
[training benchmarks](test/gpu/tensor/RESULTS.md) for end-to-end times and the
effect on fitted potentials.

### 2. Run molecular dynamics in LAMMPS

Build the MLIP interface archive and compile LAMMPS with the bundled
`USER-MLIP` package:

```bash
./configure --gpu=sm_80            # omit --gpu=... for a CPU-only build
make -j 4 libinterface-gpu         # or: make -j 4 libinterface
./interface-lammps/install.sh /path/to/lammps mpi -j 4
```

Then enable the pair style in your LAMMPS input script:

```text
pair_style mlip load_from=pot.almtp gpu=true
pair_coeff * *
```

Omit `gpu=true` for CPU evaluation, or append `precision=fp32` for
mixed-precision GPU MD (use `min_style fire`, not `cg`, for FP32 relaxations).
On compute capability 8.0+, GPU MD uses fast radial arithmetic by default in
FP64 and FP32 (`MLIP_GPU_INFER_FAST=0` restores the original). MLIP times eligible
graph kernels against the release choice at the requested precision.
Set `MLIP_GPU_GRAPH=0` to keep release dispatch, including its fast paths.

For repeated FP64 CPU runs, GNU builds on x86-64 Linux include
[generated C++ kernels](INSTALL.md#automatic-cpu-kernel-selection) for
potentials trained from the bundled templates. One binary selects between
them, native and optional Rattle kernels. Configure with `--no-cpu-kernels`
to keep only the release evaluator.

For MD with an active set, add `extrapolation_control=true` in FP64.
See [CPU and GPU grading](test/active_grade/README.md) for MPI output
and trajectory replay. The [CPU measurements](test/active_grade/CPU_OPTIMIZATION.md)
compare plain MD, graded MD and standalone grading on Xeon and EPYC.
The [initial CPU and CUDA comparison](test/active_grade/RESULTS.md) covers
the combined evaluator on one and two ranks.

Ready-to-run CPU, GPU FP64, and GPU FP32 input scripts using a bundled Cu
potential are in [interface-lammps/example/](interface-lammps/example/README.md).

For several trajectories on one NVIDIA GPU, see the
[CUDA MPS launcher and benchmarks](test/gpu/mps/README.md). The guide also
covers MPI ranks sharing a GPU for a single trajectory and the large-model
moment-chain optimizations.

## Documentation

- [One-GPU MD and fitting recommendations](test/gpu/README.md) — settings, measured speedups, and limitations
- [INSTALL.md](INSTALL.md) — full build, compiler, BLAS, MPI, CUDA, and LAMMPS instructions
- [interface-lammps/README.md](interface-lammps/README.md) — LAMMPS interface options and supported targets
- [interface-lammps/example/README.md](interface-lammps/example/README.md) — minimal LAMMPS MD examples
- [test/examples/](test/examples/) — `mlp` CLI usage examples
- [doc/paper.pdf](doc/paper.pdf) — MLIP-3 paper and active-learning tutorial

## Citation

If you use this software in published work, please cite the MTP-GPU preprint
([arXiv:2612.03837](https://arxiv.org/abs/2612.03837)) together with the
MLIP-3 paper ([Podryabinkin et al., *J. Chem. Phys.* 159, 084112 (2023)](https://doi.org/10.1063/5.0155887);
preprint in [doc/paper.pdf](doc/paper.pdf)). See [CITING](CITING) for additional
MTP and active-learning references.

```bibtex
@misc{maslov2026mtpgpu,
  title         = {{MTP-GPU}: Accelerating moment tensor potential evaluation and training on graphics processors},
  author        = {Pavel Maslov and Mikhail Logunov and Alexander Shapeev and Nikita Orekhov},
  year          = {2026},
  eprint        = {2612.03837},
  archivePrefix = {arXiv},
  primaryClass  = {physics.comp-ph},
  url           = {https://arxiv.org/abs/2612.03837}
}
```

## Credits and license

This repository builds on [MLIP-3](https://gitlab.com/ashapeev/mlip-3),
developed at Skoltech by Alexander Shapeev, Evgeny Podryabinkin, Konstantin
Gubaev, and Ivan Novikov, and bundles the
[interface-lammps-mlip-3](https://gitlab.com/ivannovikov/interface-lammps-mlip-3)
LAMMPS plugin.

- MLIP-3 core: BSD 2-Clause License ([LICENSE](LICENSE))
- Bundled LAMMPS interface: GPL v2+ ([interface-lammps/LICENSE](interface-lammps/LICENSE))
