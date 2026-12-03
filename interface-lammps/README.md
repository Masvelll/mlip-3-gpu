# interface-lammps-mlip-3

> **Bundled copy.** In this repository (MLIP-3 with GPU inference) the interface lives in
> `interface-lammps/` next to MLIP itself, so steps 0 and 2 below reduce to:
>
> ```bash
> # in the repository root: build the MLIP library (CPU, or add --gpu[=sm_XX,...])
> ./configure [--no-mpi] [--gpu=sm_80] && make libinterface      # or: make libinterface-gpu
> # then build LAMMPS with it (serial MLIP -> "serial" target, MPI MLIP -> "mpi" target)
> cd interface-lammps && ./install.sh <path-to-lammps> <lammps-target>
> ```
>
> `preinstall.sh` picks up `../lib/lib_mlip_interface.a` automatically and imports the
> BLAS/Fortran and CUDA runtime link flags from MLIP's `make/config.mk` (override with
> `MLIP_SYSLIB` and `MLIP_CUDA_LIBDIR`). Extra LAMMPS packages: `LAMMPS_EXTRA_PACKAGES="REPLICA PHONON" ./install.sh ...`.
> GPU inference is selected in the input with `pair_style mlip load_from=pot.mtp gpu=true`.
> `precision=fp32` (default `fp64`) evaluates the atoms in single precision: faster on GPUs, for MD and
> for relaxation with `min_style fire` only, not with `min_style cg` (see INSTALL.md of MLIP).
> Ready-to-run CPU, GPU, and FP32 input scripts using the bundled Cu potential are in [`example/`](example/README.md).
> Upstream of this directory: https://gitlab.com/ivannovikov/interface-lammps-mlip-3 (GPL v2+).

An interface between LAMMPS and MLIP (version 3).
MLIP, Machine Learning Interatomic Potentials, is a software distributed
by the group of A. Shapeev from Skoltech (Moscow).
MLIP is an open-source software package available at https://gitlab.com/ashapeev/mlip-3.
After you have downloaded MLIP you can follow the instructions below to
make the MLIP-LAMMPS interaface.

Note: current version of the MLIP-LAMMPS interface works only with 
LAMMPS-2022 or later. Please, download this version of LAMMPS. 

## Installation

In order to install a MLIP plugin into LAMMPS:

0. Clone MLIP-LAMMPS interface

```git clone https://gitlab.com/ivannovikov/interface-lammps-mlip-3.git```

1. Clone the 2022 version (or later) of the LAMMPS code (we recommend using a previously uncompiled version of the code) 

```git clone -b stable https://github.com/lammps/lammps.git mylammps```
 
and place it in the same folder as `interface-lammps-mlip-3/`

2. Compile `lib_mlip_interface.a` in the MLIP folder

```make libinterface```

and place it in `interface-lammps-mlip-3/`

3. (optional) If additional LAMMPS packages are necessary they should be included at the end of the preinstall.sh file

```make yes-<package>```

e.g.

```make yes-manybody```

4. Compile LAMMPS  

```./install.sh <path-to-lammps> <lammps-target>```

e.g.

```./install.sh ../mylammps mpi```

If everything goes fine, the lammps binary will be copied to this folder

### Combination of LAMMPS and MLIP settings that work:

* MLIP and LAMMPS with default compiler (serial version) `make serial` 
* MLIP and LAMMPS with default compiler (parallel version) `make mpi` 
* MLIP with the GNU compiler and LAMMPS with `make g++_serial` 
* MLIP with the GNU compiler and mpich and LAMMPS with `make g++_mpich` 
* MLIP with Intel compiler and intel MPI and LAMMPS with `make intel_cpu_intelmpi`
* If you'd like to build with Intel and no MPI then you need to find a way to link LAMMPS with MKL
