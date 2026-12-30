# LAMMPS on one NVIDIA GPU

Use [replicas.py](replicas.py) when you have independent starting conditions
or want to test Intel MPI ranks on the same GPU. The launcher leaves the
LAMMPS binary unchanged. [Measurements](RESULTS.md) separate throughput,
time to finish one simulation, and changes to the CUDA kernels.

## Try the bundled example

Run from the repository root inside an allocation for **one GPU** and at
least four CPU cores. Set `LMP` to a CUDA-enabled LAMMPS executable with the
MLIP pair style, built as in the [installation guide](../../../INSTALL.md).
Use Python 3.8+, Linux `taskset` and the NVIDIA driver tools, including
`nvidia-cuda-mps-control`. The tested MPI launcher is Intel MPI with the
Hydra fork bootstrap. The scheduler must allow a private MPS daemon and
expose one device as `CUDA_VISIBLE_DEVICES=0` or a single GPU UUID.

```bash
T=test/gpu/mps
export MLIP_MPS_CU="$PWD/interface-lammps/example/pot.almtp"
export MLIP_GPU_CHUNKS=1 MLIP_GPU_LIST_REUSE=1

python3 "$T/replicas.py" --binary "$LMP" --input "$T/cu.in" \
    --out bench/cu-serial --count 4 --jobs 1
python3 "$T/replicas.py" --binary "$LMP" --input "$T/cu.in" \
    --out bench/cu-mps --count 4 --jobs 4 --mps
python3 "$T/replicas.py" --binary "$LMP" --input "$T/cu.in" \
    --out bench/cu-mpi --count 1 --ranks 2 --mps
```

The first two commands use the same four seeds. The third runs one simulation
on two ranks. This 500-atom, 200-step Cu input checks the installation. Startup
dominates its runtime. Keep it short. A separate 10,280-step run with the
example potential failed the endpoint pressure check.

## Run a batch

Use a fresh output directory for each command. Every launch runs from a
different seed directory. Give the input absolute paths to models, data,
includes and restart files. Keep output paths relative to isolate writes.
Use `${seed}` for the initial velocity seed. Choose `--first-seed` and
`--count` once, then vary `--jobs` and `--mps`. Reserve at least one CPU
per simultaneous process. Each process allocates a separate copy of the
model, workspace and neighbor data. Check free GPU memory before scaling up.

For the measured C L12 example, set `MLIP_MPS_CARBON` to an absolute directory
containing `model.mtp` and `990/structure.data`. These inputs are external.
The following commands require eight cores. They use the same kernel for both
measurements. The H200 run used `sharedtf`. Change or unset the variant for
other inputs. A variant ending in `f` selects mixed precision.

```bash
export MLIP_GPU_CHUNKS=1 MLIP_GPU_LIST_REUSE=1 MLIP_GPU_VARIANT=shared8tf
python3 "$T/replicas.py" --binary "$LMP" --input "$T/carbon.in" \
    --out bench/carbon-serial --count 8 --jobs 1
python3 "$T/replicas.py" --binary "$LMP" --input "$T/carbon.in" \
    --out bench/carbon-mps --count 8 --jobs 8 --mps
unset MLIP_GPU_VARIANT
```

Each `batch.json` records elapsed wall time and process IDs. Per-seed
`screen` files contain normal LAMMPS output. The timer includes MPS startup,
worker launch and shutdown. It excludes deck preparation and log validation.
The launcher pins workers, uses a private socket directory under `/tmp`, sets
one BLAS/OpenMP thread per worker, and quits only its own daemon. It checks
GPU mapping, failed processes, nonfinite output, dangerous neighbor builds
and MPS client IDs. The last check expects the server log format on the
drivers in [the manifest](results/manifest.json). For non-MPS concurrency,
omit `--mps` and keep `--jobs` unchanged. Inspect the physical behavior of
your own model and check energies and forces separately.

Use one Slurm task with `--cpus-per-task` set to the number of workers
or ranks. If the task's Linux affinity mask is larger than that count, the
launcher consults `scontrol show job -d` to identify the allocated CPUs.
On the tested A100 node, Slurm numbers each physical core with two thread
IDs and Linux exposes one. The launcher checks the mapped IDs against the
allowed mask before pinning any worker. Workers and ranks take the
allocated cores on the GPU's NUMA node first, as listed in the GPU's
`local_cpulist` in sysfs. The campaign prints these cores and records
them in `meta.json`. The order stays as allocated unless the job sees
one GPU or names it by UUID. Slurm can still place part of an allocation
on the other socket: a four-core job on the tested A100 node had two
cores on each socket.

## CUDA inference optimizations

With tiled rows, the host sorts independent targets by row length within
each dependency level. It interleaves groups of 16 targets in both
directions. Each target still accumulates its terms in order. The
global-workspace kernels load scalar products with one warp, retaining the
ordered FP64 energy sum. In FP64 both operands are broadcast to preserve the
multiply-add. In FP32 the warp broadcasts the rounded products. The final
backward level reads twelve FP32 or six FP64 operand pairs ahead of the sum.
Duplicate scalar indices and small scalar sets use the
serial energy loop. The tile builder drops back to contiguous rows if
padding would exceed twice the original term count. A dependency pattern
that cannot be scheduled takes the existing serial chain path.

For eight radial functions in the basis, both precisions use fixed-size
arrays and a fixed loop bound for the radial dot products. The default
force kernel can read the original Cartesian powers from shared memory.
On sm_80 this includes FP64 for graphs with fewer than 65,536 product
terms. On sm_89 it includes all ordinary FP64 graphs. If there is
insufficient space, the kernel recomputes powers as needed. On steps
that only need forces, the threads can initialize derivative seeds
independently when there are at least 16 distinct destinations and
the mapping has no repeats.

| Environment variable | Effect |
|---|---|
| `MLIP_GPU_CHAIN_TILE=0` | Use ordinary rows. This disables the grouped loads and the ordered warp energy sum. |
| `MLIP_GPU_CHAIN_TILE=1` | Request tiled rows, subject to the shape checks. |
| `MLIP_GPU_CHAIN_SORT=0` | Use moment order and disable tiling. |
| `MLIP_GPU_CHAIN_SORT=1` | Order each dependency level by decreasing row length. |
| `MLIP_GPU_SERIAL_CHAIN=1` | Run the reference sequential moment chain on thread zero. |
| `MLIP_GPU_INFER_FAST=1` | Use normalized coordinate powers on sm_80+ and warp reductions on tiled graphs. Changes floating-point order. Default on sm_80+. |
| `MLIP_GPU_INFER_FAST=0` | Use the original arithmetic. Always used with grading and below sm_80. |
| `MLIP_GPU_DEVICE_LIST=1` | Build the full LAMMPS list on the device when supported. Can change neighbor order. |

The defaults use tiles for FP32 on sm_80 and newer from 4,096 product terms
and FP64 on sm_80 and sm_90 from 32,768 terms. FP64 on sm_89 uses contiguous rows in
longest-first order from 32,768 terms. Elsewhere the original call-size
policy applies. These settings affect CUDA inference. The
[training guide](../tensor/README.md) documents the separate training flags.
Force accumulation across sites still uses atomics. Results on identical
coordinates and stability over a trajectory are separate tests.

The fast path (`MLIP_GPU_INFER_FAST=1`, default on sm_80+) uses powers of
the unit bond vector and factors
the reciprocal distance into the radial and angular derivatives. For
complete polynomial bases, [Horner's rule](../../../src/gpu/mtpr_horner.h)
calculates the polynomial and its derivatives together. On larger bases
the forward pass sums just the top two degrees of each radial channel.
For example, the identity `x² + y² + z² = 1` gives the degree-zero
moment as a sum of the three diagonal degree-two moments. This applies
from 128 basic moments in FP64 and 256 in FP32. Custom bases without
the required terms keep the direct sums.

On tiled graphs both sweeps assign a group of lanes to each long row and sum
their contributions with shuffles. In fast mode the energy reduction uses
a warp from 16 scalar entries if every scalar maps to a different moment.
Fast mode requests tiles in either precision from 32,768 terms on sm_80
and newer. The automatic block sizes for fast tiled execution are

| Device | Precision | Product terms | Threads per block |
|---|---|---:|---:|
| sm_80 | FP32 | 32,768–131,071 | 384 |
| sm_80 | FP32 | ≥131,072 | up to 1,024 |
| sm_80 | FP64 | ≥32,768 | up to 768 |
| sm_89 | FP32 | 12,288–65,535 | 384 |
| sm_89 | FP32 | ≥65,536 | 448 |

The global moment kernels on these two devices can use shared power
tables in FP64 and in FP32 from 32,768 terms up to 65,535 on sm_80
or 131,071 on sm_89. A shared moment kernel can reuse part of its own
workspace for these tables. Insufficient space takes the direct path.
Explicit tiling, sorting, block size and kernel settings still apply.
Check for `normalized powers`
and, for tiles, `warp backward and forward`
in the log. This path can change forces and trajectories. Check the
precision against the CPU with your own inputs before relying on it.
In the campaign, use `--modes ne1,ne1.alt,ne1.alt.f1` for the original
executable and the candidate with the original and with the fast
arithmetic (its default) on the same GPU. Modes without `.f1` set
`MLIP_GPU_INFER_FAST=0`.

### Building neighbor lists on the GPU

Rebuild both the MLIP library and the bundled LAMMPS pair style.
For example, to try the device list alone on one GPU, run

```bash
MLIP_GPU_DEVICE_LIST=1 "$LMP" -in in.mlip
```

Use `pair_style mlip … gpu=true` with an ordinary atomic system, a
standalone MLIP pair style, full atom participation and direct energy,
force and stress evaluation. Keep normal LAMMPS neighbor displacement
checks. Look for `mtpr_cuda: device neighbor list enabled` on each rank.
The option is independent of `MLIP_GPU_INFER_FAST` and MPS.

LAMMPS still exchanges atoms, shifts periodic ghosts and decides when
to rebuild. A stable CPU binning pass groups the local and ghost atom
indices. One warp per center counts neighbors within cutoff plus skin.
The host computes offsets for kernel selection. The GPU fills the full
list in the same bin order and retains it between rebuilds. This transfers
the bin data, counts and offsets in place of a full neighbor array.
The usual pair kernel
checks the actual distance again at every step. The new list can sum
neighbors in a different order from LAMMPS. Validate forces, pressure
and energy drift at your chosen precision.

Unsupported cases use the LAMMPS list. These include exclusions, hybrid
styles, molecular systems, sparse boxes that would need an excessive
number of bins and the thread-per-site path. A rank with no local
atoms uses the LAMMPS path too. The pair style keeps the same provider
until the next exchange. If a device list becomes unavailable partway
through a skin interval, the run stops because a new list at that point
would have a different displacement bound. `MLIP_GPU_LIST_REUSE=0`
rebuilds each call for diagnostics.

With either list, the updated pair style skips unused energy and virial
work when LAMMPS requests only forces. Per-atom energy requests retain
the full calculation. These tests cover global pressure and site energy.
The existing interface does not implement per-atom virial output.

## Reproduce the benchmark matrix

The [build job](build.sbatch) compiles MLIP and its LAMMPS pair style from an
isolated checkout. Set `LAMMPS_MPI` to a prebuilt MPI LAMMPS tree (and
optionally `MLIP_ENV_SCRIPT`, `MLIP_BLAS`, and `MLIP_GPU_ARCH`); it links the
existing MPI LAMMPS objects and records hashes. The campaign uses
`baseline/build/lmp` for the original binary and CPU checks. Supply
`--candidate fast8/build/lmp` for the revised binary. You can also use
independently built executables.

[run.sbatch](run.sbatch) runs one Slurm task on one GPU using the caller's
loaded toolchain (or sources `MLIP_ENV_SCRIPT` if set). Set the partition and
GPU resource request for your cluster, and set `MLIP_MPS_INPUTS` /
`MLIP_MPS_CARBON` when running external benchmark cases beyond the bundled
`cu500` example. Set `MLIP_PIN_CPUS=0` to skip narrowing the cpuset with
`taskset`. The helper uses `nvidia-smi`, GNU `date`, `tar` and an MPI
launcher. It writes one folder per job and restart under `results/` in the
submission directory.

```bash
sbatch --gres=gpu:1 -c 4 "$T/run.sbatch" --binary "$LMP" --cases cu500 \
    --precisions fp32,fp64 --modes ne1.c1,ne2.c1,e1.c1,e2.c1,e4.c1,p2.c1 --verify-end
sbatch --gres=gpu:1 -c 8 "$T/run.sbatch" --cold-batch \
    --binary "$LMP" --variant shared8tf --repeats 4
sbatch --gres=gpu:1 -c 8 "$T/run.sbatch" --cold-batch \
    --binary "$LMP" --trajectory c26730 --ranks 8 --steps 3600 \
    --variant shared8tf --repeats 4 --telemetry
sbatch --gres=gpu:1 -c 2 "$T/run.sbatch" --cold-batch \
    --binary baseline/build/lmp --candidate "$LMP" --trajectory c26730 \
    --device-list --verify-end --precision fp32 --steps 3600 --repeats 6 \
    --skin 3.5 --candidate-skin 1 --one-rank --telemetry
sbatch --gres=gpu:1 -c 8 "$T/run.sbatch" --binary "$LMP" --cases c990 \
    --precisions fp32 --modes ne1.c1,ne8.c1,e8.c1,e4.c1,p4.c1 \
    --seeds 8 --verify-end --repeats 4 --scale .85
sbatch --gres=gpu:1 -c 3 "$T/run.sbatch" --binary baseline/build/lmp \
    --candidate fast8/build/lmp --cases si24,si26,tav28 --precisions fp32 \
    --modes ne1,ne1.alt,ne1.alt.f1 --scale 2.1 --repeats 6 --verify-end
```

`--cold-batch` must come first. Add `--controls` to measure the same
fixed kernel serially, at two, four and eight MPS clients and with eight
ordinary processes. With `--candidate fast8/build/lmp` the runner pairs
each original timing with one using that binary and `MLIP_GPU_INFER_FAST=1`.
For independent trajectories this pairs one, four and eight workers unless
`--controls` is set. `--precision fp64` selects FP64 for this runner.
Use `--precisions` for the warm campaign.

For a single trajectory, `--trajectory c26730 --ranks 8` times one
ordinary process, eight ranks without MPS and eight ranks with MPS. It
uses the default chunk count. With `--telemetry`, [telemetry.py](telemetry.py)
reads the allocated GPU's NVML energy counter before and after each batch.
It also samples utilization and used memory every 0.2 s. On devices without
the counter it integrates power readings and labels the result `sampled`.
Use an exclusive GPU. The energy window includes log checks and is recorded
separately from elapsed time.

`--one-rank` keeps just the single-rank comparison. `--device-list`
uses the device list on the candidate along with faster arithmetic.
To compare just the list in a warm loop, use `--modes ne1.alt,ne1.alt.d1`.
For a fair comparison tune the skin separately on each path. The
3.5 and 1 Å values above were measured for one hot carbon input.

For an energy conservation check, use `--cold-batch --nve-case`. These
runs use one rank per seed, automatic kernel selection and one chunk.
The same seeds start at 600 K in serial, simultaneous ordinary processes,
and with MPS. A count of one selects serial only. Every run checks the
final geometry against the original FP64 CPU implementation after timing.
In these two examples, Al has 500 atoms and quartz has 576.

```bash
sbatch --gres=gpu:1 -c 8 "$T/run.sbatch" --cold-batch --nve-case al500 \
    --candidate fast8/build/lmp --precision fp32 --steps 12000 --count 8 --repeats 3 --telemetry
sbatch --gres=gpu:1 -c 4 "$T/run.sbatch" --cold-batch --nve-case quartz24 --cells 2 \
    --candidate fast8/build/lmp --precision fp64 --steps 4000 --count 4 --repeats 3 --telemetry
```

By default the input prints total energy every 20 steps and on the
last step. The summary exports `energy.csv` with the signed final minus
initial energy per atom, the sampled range and the slope of a straight
line fitted to total energy per atom versus time. The slope can include
short-time integration transients. For a convergence study, change
`--timestep-fs` and scale `--steps` and `--sample-every` to preserve
the physical duration and sampling times.

| Case | Source | Full atom count |
|---|---|---:|
| `cu500` | Bundled Cu model or `MLIP_MPS_CU`, generated FCC | 500 |
| `c990` | `MLIP_MPS_CARBON` as above | 990 |
| `c7920,c26730` | Replicate the same cell twice or three times per axis | 7,920, 26,730 |
| `al500,al16,al64` | `run/al.mtp`, generated FCC | 500, 16,384, 62,500 |
| `si18,si20,si22,si24,si26` | `run/sioNN.mtp` at each level and `run/si_relaxed_2x.data` | 13,824 |
| `quartz18,quartz20,quartz22,quartz24,quartz26` | Same models and `run/quartz_relaxed_2x.data` | 15,552 |
| `tav28` | `tav/tav28.mtp` and `tav/tavcrw_a3097.data` | 16,000 |

Set `MLIP_MPS_INPUTS` to the external directory containing `run/` and `tav/`.
Only Cu is bundled. The manifest contains the input hashes.
Use `--cells 2` to replicate the Si, quartz or TaVCrW cells twice on each
axis, giving 512, 576 and 1,024 atoms respectively.

`eN` starts N independent simulations. `pN` uses N ranks in one trajectory.
Prefix either with `n` to disable MPS. For example, `ne1` is one ordinary
process and `np4` is four ordinary MPI ranks. Suffixes can be combined.

| Suffix | Setting |
|---|---|
| `.c1` | One GPU submission chunk |
| `.vglobal16f` | Force the named kernel |
| `.t192` | Request 192 threads per block |
| `.s1`, `.i0`, `.b1` | Set chain sort, tile or serial control |
| `.k15` | Neighbor skin of 1.5 Å, in tenths of an Å |
| `.a25` | Set `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=25` per MPS client |
| `.alt` | Run the candidate executable |
| `.f1` | Enable the fast arithmetic |
| `.d1` | Require the device neighbor list on every rank |

`--seeds N` makes each mode finish the same N trajectories in waves.
The wave size must divide N. Without this option, each mode runs one wave.
`--scale` multiplies the timed steps in [campaign.py](campaign.py).
Odd and even repeats reverse the mode order. Every wave warms up and
synchronizes all simulations before timing. `--verify-end` compares each
last frame with a fresh CPU FP64 evaluation outside the timed interval.

## Verify the evidence

```bash
g++ -std=c++11 -O2 -Wall -Wextra -I. "$T/chain_test.cpp" -o /tmp/mlip_chain_test
/tmp/mlip_chain_test MTP_templates/??.almtp
python3 -m unittest discover -s "$T" -p 'test_*.py'
```

Pass one or more text `.mtp` files to `chain_test` for additional real-model
checks. The host test also covers generated dependency graphs, signed
multiplicities, squares, duplicate seeds, partial tiles and fallback cases.

The [native regression job](native.sbatch) exercises three CUDA entry points
and the repository's error-injection tests. [sanitize.sbatch](sanitize.sbatch)
runs CUDA memory and synchronization checks. Both use the build configuration
and link flags from the candidate tree (`make/config.mk`). The `--parity` runner replays saved frames from a
`--verify-end` run of `si24,si26,tav28` with `fp32,fp64` and `ne1.alt`.
Pass the original job's `logs.tar.gz` to `--archive`.
For FP64 tiles on A100 or H200, add `--tiled-fp64` to the parity command.
Pass `--small` instead to replay `c990,c26730,al16,si18` with shared
kernels, including a one-entry power table to exercise the local path.
`CHECK_TABLES=1` runs the sanitizer with small models and FP64 table
overflow cases. [list_check.sbatch](list_check.sbatch) takes the
candidate and reference executables as its two arguments. It compares
intermediate forces and full-output frames against the CPU during
atom migration, box shear and list changes.
The host bin test is `g++ -std=c++11 -O2 -I. test/gpu/mps/bins_test.cpp -o /tmp/bins_test && /tmp/bins_test`.

The carbon diagnostics use separate, untimed runs. Pass `--stability`
first to `run.sbatch`. It retains all worker outcomes. `--observe` adds
thermodynamics every ten steps and rolling coordinate dumps every twenty
steps. The default timestep is 1 fs. `--half` and `--quarter` shorten
it while keeping the duration fixed. `--detail` saves individual frames
near the failure in the 1 fs run with seed 20261123. Use
[recheck.sbatch](recheck.sbatch) with that result directory to repeat
the CPU checks. To replay a particular endpoint from a campaign archive,
pass `--frame-check --source results/JOB-0 --frame runs/WORKER/INDEX`
and specify both binaries. [frame.py](frame.py) checks that the coordinates
match modulo the periodic cell before comparing forces.

To audit the raw experiments, keep the job logs, `results/<job>-0/` and
each build's `build/{identities,lammps_objects}.sha256` under a common
site directory. Use one directory per site. The reports omit absolute paths,
GPU UUIDs, models, coordinates and raw logs.

```bash
python3 "$T/summarize.py" --audit-logs --dest bench/recomputed \
    bench/r/results/*-0 bench/hs/results/*-0 --replays bench/r/replays/*-0
```

Omit `--replays` when there are no stability runs. Pass
`--checks` followed by the native and sanitizer Slurm output files
to include their per-case results and hashes in the manifest. The separate
`frame-*.json` and `recheck.json` files are the outputs of the two
diagnostic scripts. They are outside the timing summary.
