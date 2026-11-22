# COMPILATION AND INSTALLATION PROCEDURE

## QUICK OVERVIEW
MLIP has a serial and parallel version. Building the serial version of MLIP
requires a modern C++ compiler (supporting c++11), parallel version requires
an MPI C++ compiler, as well as C and FORTRAN compilers.

The functionally MLIP is independent from other libraries like BLAS or LAPACK.
MLIP can work without this libraries using only the embedded version of BLAS
(although you are advised to use the high-performance libraries, e.g.,
Intel MKL or OpenBLAS).

MLIP build system consists of two step: configuration and compilation.
The configuration is performed by running:
```bash
./configure [OPTIONS]
```

Detailed descriptions of configuration options can be viewed by:
```bash
./configure --help
```

After configuration, the executables can be built with make command:
```bash
make <target-name>
``` 

For information about the build executables, execute
```bash
make help
```

## DETAILED INSTRUCTIONS

1. Configure the MLIP package build
First, start with executing the configuration script
```bash
./configure
```
The configuration attempts to set the correct values for various
system-dependent variables for compilation. The values related to BLAS are
autodetected in the case if Intel MKL is installed on the system.
If not, then the "embedded" BLAS (supplied with MLIP) will be used.
You can force to use the embedded BLAS with the `--blas=embedded` option:
```bash
./configure --blas=embedded
```
You can also force to use the GNU compiler with the `--compiler=gnu` option:
```bash
./configure --compiler=gnu --blas=embedded
```

By default, the parallel version of the MLIP is compiled. Compilation of serial
version can be done by specifying the `--no-mpi` option to configure':
```bash
./configure --no-mpi
```

The `--avx` option compiles the C++ code with AVX instructions (`-mavx`). The results
are unchanged. On CPUs with AVX (e.g. Xeon E5 v2) MD with an MTP becomes about 5% faster
and training about 10-15% faster. The executables and the library then run only on CPUs
with AVX:
```bash
./configure --avx
```
Changing the configuration recompiles all objects at the next `make`.

2. Build the MLIP executables
You can compile and build the MLIP executable by command:
```bash
make mlp
```

3. Install OpenBLAS (optional)
You may want to download and install the OpenBLAS library:
```bash
git clone https://github.com/xianyi/OpenBLAS.git
make -C OpenBLAS 
make PREFIX=./ -C OpenBLAS install
```
(You, of course, can download it directly from 
https://github.com/xianyi/OpenBLAS).
You should then configure MLIP with
```bash
./configure --blas=openblas --blas-root=<OpenBLAS path>
```

## BUILDING WITH GPU (CUDA) INFERENCE SUPPORT

GPU inference (plain, non-magnetic MTP only; FP64; one GPU per MPI rank) can be
enabled at configure time. It requires the CUDA toolkit (`nvcc`) in `PATH`
(e.g. `module load cuda` or `module load nvhpc`):
```bash
./configure --gpu               # defaults to sm_80 (A100)
./configure --gpu=sm_90         # H100, etc.
./configure --gpu=sm_35,sm_80   # fat binary, e.g. K40 + A100 (sm_35 needs CUDA <= 11.8)
make libinterface-gpu
```
Add `--no-mpi` for a serial library (serial LAMMPS) or omit it for an MPI one
(MPI LAMMPS, one GPU per rank on each node). This builds the same
`lib/lib_mlip_interface.a`, additionally containing the CUDA evaluator. The GPU path is selected at runtime by the `gpu=true` setting,
e.g. in LAMMPS:
```
pair_style mlip load_from=pot.almtp gpu=true
```
Without `gpu=true` (or in a non-GPU build) the CPU path is used, so one binary
serves both. See `gpu_cuda_inference.md` for design, parity tests and status.

### Single precision (optional)

`precision=fp32` evaluates each atom's neighborhood in single precision and keeps the sums over
atoms in double precision. It is a run-time setting of the same build; the default is `fp64`:
```
pair_style mlip load_from=pot.almtp gpu=true precision=fp32
```
Measured speed-up of an MD step over `fp64`: 1.25-1.6x on A100 and H200, 2.6-8x on an RTX 4500 Ada
(a GPU with slow double precision), 1.3-1.6x on a K40. Without `gpu=true` the CPU evaluates in the
same precision, for reference only: it is not faster than `fp64` there.

What changes, and what to use it for:

- Energies differ from `fp64` by less than 0.01 meV/atom, forces by about 1e-5 eV/Å RMS (1e-4 eV/Å
  worst component), pressure by less than 1 bar. Constant-energy MD shows no additional drift.
- **The energy is no longer smooth at small displacements** (noise of 1e-6 - 1e-5 eV per atom), while
  the forces stay accurate. Minimizers that accept steps by the energy therefore fail: `min_style cg`
  (tested with `min_modify line quadratic` and `backtrack`) stops early with "linesearch alpha is
  zero", possibly far from the minimum (in one test 6 eV above it) and without an error. `sd` and
  `hftn` use the same line searches and were not tested. **Relax with a force-based minimizer,
  `min_style fire`**, which converges like `fp64`.
- Forces cannot be converged below about 1e-4 eV/Å; use a force tolerance of 1e-3 eV/Å or larger,
  or `fp64` for tighter relaxations, finite-difference work (phonons, elastic constants by energy
  differences) and anything else that compares energies of nearly identical structures.
- It applies to inference only (not with fitting, selection or extrapolation control).

Details and measurements: `fp32_inference_plan.md`.

With the GPU, LAMMPS's own (CPU) neighbor-list rebuilds can become the dominant
cost of an MD step; a larger skin usually helps, e.g.
```
neighbor 1.0 bin
neigh_modify delay 0 every 1 check yes
```

### Mixed-precision GPU training (optional)

GPU fitting uses FP64 by default. To evaluate the local atomic contributions to
the loss and gradient in FP32, run

```bash
mlp train initial.mtp train.cfg --gpu=true --gpu_precision=fp32
```

The trainer accumulates the configuration quantities and parameter gradient in
FP64 and keeps the coefficients and BFGS updates in FP64. Least-squares assembly
also uses FP64 by default. To additionally enable FP32 derivatives in GPU
least-squares assembly, run

```bash
MLIP_GPU_TRAIN_SLAE_FP32=1 mlp train initial.mtp train.cfg --gpu=true --gpu_precision=fp32
```

The assembled system and its solve retain FP64 precision.

## BUILDING MLIP LIBRARY FOR INTERFACES WITH OTHER CODES (E.G. LAMMPS)

The LAMMPS interface is bundled in `interface-lammps/` (see its `README.md`): after
building the library, `cd interface-lammps && ./install.sh <path-to-lammps> <lammps-target>`.

```bash
make libinterface
```
This creates `lib/lib_mlip_interface.a` which should be used when building
other packages embedding MLIP.
The interface with MLIP is avaiable
[here](https://gitlab.com/ivannovikov/interface-lammps-mlip-3)
under a GNU Public License.

## TESTING THE MLIP BUILD
The build can be tested by running:
```bash 
make test
```
This launches a number of tests.
