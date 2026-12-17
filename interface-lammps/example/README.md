# LAMMPS + MLIP-3 examples

For FP64 MD with extrapolation control, see [active grades and MPI sampling](../../test/active_grade/README.md).

All examples in this directory use the bundled lightweight Cu level-8 potential
(`pot.almtp`). Run them from this directory after building `lmp_mpi` or
`lmp_serial` with `interface-lammps/install.sh`.

| Script | Description |
|---|---|
| `in.cu_md_cpu` | Bulk FCC Cu NVT MD (500 atoms, 300 K, 200 steps) on the CPU. |
| `in.cu_md_gpu` | Same MD on the GPU in FP64 (`gpu=true`); thermo matches `in.cu_md_cpu`. |
| `in.cu_md_gpu_fp32` | Same MD on the GPU in mixed precision (`gpu=true precision=fp32`). |
| `in.my` | Cu adatom deposition (`Cu_1621.data`) with active-learning extrapolation control. |

## Running

Serial build:

```bash
../lmp_serial -in in.cu_md_cpu
../lmp_serial -in in.cu_md_gpu
../lmp_serial -in in.cu_md_gpu_fp32
```

MPI build (use one rank per GPU for GPU runs):

```bash
mpirun -n 4 ../lmp_mpi -in in.cu_md_cpu
mpirun -n 1 ../lmp_mpi -in in.cu_md_gpu
```

The bulk MD scripts default to a 5×5×5 FCC supercell (500 atoms) so they finish
in a few seconds on a laptop. Pass `-v rep <N>` to scale to `4*N^3` atoms for
GPU benchmarking (for example, `-v rep 16` gives 16,384 atoms):

```bash
../lmp_serial -v rep 16 -in in.cu_md_gpu
../lmp_serial -v rep 16 -in in.cu_md_gpu_fp32
```
