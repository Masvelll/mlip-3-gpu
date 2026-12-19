# MLIP on one GPU with CUDA MPS

Measurements from December 2026 (originally run on `perf/mps-chain-layout`,
now merged into `main`). On `main`, `MLIP_GPU_INFER_FAST=1` is enabled by
default for FP64 on sm_80+ while FP32 keeps the original kernels by default.
[Commands, dependencies and controls](README.md) · [Timings](results/performance.csv) ·
[CPU checks](results/accuracy.csv) · [Frame replay](results/parity.csv) · [NVE energy](results/energy.csv) ·
[Job arguments and hashes](results/manifest.json) · [Training](../tensor/RESULTS.md) ·
[Recommended settings](../README.md)

The selected MD build is `final9` (`ab72c52`). A100 and RTX 4500 Ada
ran the combined build. H200 measurements cover the original code and
earlier changes only. The optional H200 follow-ups were still queued
when the campaign closed and were canceled before they started.

**For one simulation with a larger model, try the [updated CUDA kernels](#combined-inference-build) first.**
On 13,824 Si atoms with the level-26 Si–O model, one process at the
original FP32 precision reached 109.71 steps/s on A100 and 67.68 on
RTX 4500 Ada. These are **3.28× and 2.85×** the original rates. They
require `MLIP_GPU_INFER_FAST=1`, which changes floating-point order.
The default FP32 kernels gave 1.35× and 1.68×. There was little benefit
from adding MPS to the original large-model workloads.

**For a batch of short, independent simulations, start with four MPS clients.**
Eight gave the best wall time on the fixed-kernel FP32 carbon test, finishing the batch
2.9–4.1× faster than serial runs using the same fixed kernel. Four often
finished individual trajectories much sooner. Each client needs a CPU core
and its own GPU allocations.

With the optional [fast kernels and device list](#eight-trajectories-with-the-combined-build),
eight MPS workers finished the same batch **5.58× faster on A100 and
4.40× on RTX** than the original serial run. With just the new code,
eight MPS workers beat serial execution by 4.52× and 3.40×. These
comparisons include startup, a coordinate dump and shutdown.

**For one large carbon run, building the [neighbor list on the GPU](#device-neighbor-lists)
was more useful.** With the faster kernels, one rank reached **2.31× on
A100 and 2.30× on RTX** over the skin-tuned original. Both paths used
FP32. The list and the faster arithmetic are separate options.

The hot carbon system is a performance test. Several additional trials
lost atoms, including one running alone without MPS. See
[validation and limitations](#validation-and-limitations) before using that input.

**For a single simulation, benchmark MPI separately.** Four ranks helped
990-atom carbon on A100. Eight helped 16,384-atom aluminum on all three GPUs.
For 26,730 carbon atoms, eight ranks with MPS beat one rank by 2.35–2.94×
in a 936-step loop at a 2 Å skin. Increasing the skin sped up the one-rank
reference substantially. In a longer comparison using the better of two
skins for each mode, eight MPS ranks gained 1.48–1.73× over one rank.
One rank was usually sufficient at levels 24–28. There, changing the CUDA
moment evaluation had the largest effect.

## Eight trajectories with the combined build

The eight FP32 runs each did 12,000 steps. The FP64 runs each did
6,000 steps. All used 990 carbon atoms with the L12 potential, a 2 Å
skin, one submission chunk and `shared8tf` (FP32) or `shared8` (FP64).
Original means `fcef831`. Revised means `ab72c52` with both
`MLIP_GPU_INFER_FAST=1` and `MLIP_GPU_DEVICE_LIST=1`. Each row gives
median wall seconds to finish all eight trajectories, over three
alternating repeats with the same seeds. The final column compares the
best revised result with original serial execution.

| Job | GPU | Original serial | Original 4 MPS | Original 8 MPS | Revised serial | Revised 4 MPS | Revised 8 MPS | Combined |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 189198 | A100 FP32 | 27.047 | 8.827 | 8.393 | 21.870 | 6.423 | **4.843** | 5.58× |
| 189200 | RTX FP32 | 30.410 | 12.677 | 10.882 | 23.539 | 7.386 | **6.916** | 4.40× |
| 189199 | A100 FP64 | 29.523 | 13.141 | 12.100 | 20.132 | **5.619** | 5.715 | 5.25× |
| 189201 | RTX FP64 | 74.787 | 62.067 | 62.009 | 27.420 | 17.405 | **17.243** | 4.34× |

MPS alone sped up the original kernel by 3.22× and 2.79× in FP32.
For FP64 the corresponding gains were 2.44× and 1.21×. In the revised
FP64 runs the difference between four and eight clients was small,
but four clients finished individual trajectories much sooner. Median
worker time was 2.67 vs 5.38 s on A100 and 8.58 vs 17.05 s on RTX.
Peak memory on A100 rose from 2,473 to 4,141 MiB and on RTX from
1,217 to 1,996 MiB. On A100 the FP32 batch used 3.01 kJ in the
original serial run and 0.87 kJ with the revised code and eight clients.
RTX used 2.15 and 0.75 kJ. These are GPU readings only.

All **576** CPU endpoint checks passed. Maximum force differences were
3.36e-5 eV/Å in FP32 and 1.20e-13 eV/Å in FP64. Each CPU calculation used
the corresponding final geometry. The test does not require trajectories
to coincide after 6–12 ps. See the [seed sensitivity](#carbon-at-3000-k)
and [independent NVE runs](#four-nve-trajectories-with-the-device-list).

## Same eight trajectories, including startup

Jobs 188336, 4613889 and 188151 ran the original code (`fcef831`) on one GPU
each. Each batch did 8 × 12,000 steps for 990 carbon atoms with the L12
potential in mixed precision. The table gives median elapsed seconds over
four alternating repeats, from before starting MPS or the first process
through worker and daemon shutdown. Input generation and log checks are
outside the timer. Speedup is the ratio of the two median times.

| GPU | Serial | 4 MPS | 8 MPS | 8 vs serial | Auto kernel, serial → 8 MPS |
|---|---:|---:|---:|---:|---:|
| A100 PCIe 80 GB | 34.458 | 10.912 | 8.394 | **4.11×** | 32.930 → 9.501 (3.47×) |
| H200 NVL | 26.234 | 8.079 | 7.619 | **3.44×** | 26.699 → 7.647 (3.49×) |
| RTX 4500 Ada | 34.329 | 13.778 | 10.773 | **3.19×** | 35.390 → 12.799 (2.77×) |

All comparisons used one submission chunk and neighbor-list reuse. Fixed
FP32 runs used `shared8tf` on A100 and RTX, `sharedtf` on H200. Auto runs
allowed each process to tune. CPU, GPU and driver environments varied by
site. Compare modes **within a row**. A short job can spend a substantial
fraction of its time in process startup.

The A100 rerun used a stricter CPU mask. In the first run (188150), the
fixed-kernel comparison was 26.881 → 8.754 s (3.07×). Its serial time was
much shorter. The two jobs also differed in CPU locality to the GPU.
The change in that ratio cannot be attributed to CPU pinning alone.

A second series used the branch build (`pipe12`), kept the kernel fixed
and added two clients and eight simultaneous processes without MPS. Jobs
188280–188283 used the same seeds, four repeats and `shared8` for FP64.
FP64 ran 6,000 steps per trajectory, FP32 ran 12,000. The numbers are seconds.

| GPU and precision | Serial | 2 MPS | 4 MPS | 8 MPS | 8 ordinary | 8 MPS vs serial |
|---|---:|---:|---:|---:|---:|---:|
| A100 FP32 | 26.188 | 13.807 | 8.683 | 8.050 | 41.336 | 3.25× |
| RTX FP32 | 31.062 | 19.018 | 12.888 | 10.704 | 24.881 | 2.90× |
| A100 FP64 | 24.560 | 15.434 | 12.003 | 11.874 | 30.596 | 2.07× |
| RTX FP64 | 76.480 | 64.422 | 62.452 | 62.477 | 72.163 | 1.22× |

The mixed-precision A100 test illustrates the tradeoff. Median time per
trajectory rose from 3.26 seconds serially to 4.25 at four clients and 7.80
at eight. The whole batch saved only 0.63 seconds going from four to eight.
On RTX in FP64, median individual time rose from 31.25 seconds at four
clients to 61.69 at eight with almost no change in total time.

### GPU energy and memory

Jobs 188338 and 188320 repeated the fixed FP32 test with the stricter
launcher and measured [GPU telemetry](results/telemetry.csv). Each entry
is a median across four complete batches, except for maximum sampled
memory. The energy covers the whole GPU, including process startup and
validation. It excludes CPU and host memory power.

| GPU | Clients | Wall s | GPU kJ | Mean power W | Peak sampled MiB |
|---|---|---:|---:|---:|---:|
| A100 | Serial | 33.685 | 3.44 | 102 | 1,196 |
| A100 | 2 MPS | 17.534 | 2.38 | 136 | 1,647 |
| A100 | 4 MPS | 10.980 | 1.98 | 180 | 2,489 |
| A100 | 8 MPS | 8.441 | 1.82 | 215 | 4,173 |
| A100 | 8 ordinary | 42.930 | 4.61 | 110 | 4,175 |
| RTX | Serial | 31.059 | 2.31 | 75 | 609 |
| RTX | 2 MPS | 19.051 | 1.85 | 97 | 836 |
| RTX | 4 MPS | 12.857 | 1.62 | 126 | 1,233 |
| RTX | 8 MPS | 10.801 | 1.61 | 150 | 2,028 |
| RTX | 8 ordinary | 25.239 | 2.35 | 93 | 2,045 |

Eight MPS clients drew more power but reduced total GPU energy per batch
by 47% on A100 and 30% on RTX. NVML reported energy-counter deltas in
both tests. Maximum time outside the wall timer was 0.104 s. The memory
samples include driver reservations, so they differ from the warm snapshots.

### Warm checks on the identical seed set

Jobs 188128, 4613881 and 188129 used the original automatic kernel, one
chunk, four repeats and eight fixed seeds. Each trajectory ran 1,000 warmup
steps and 10,200 timed steps. All 480 final frames went through a CPU FP64
check. Rates below are **aggregate MD steps/s** including the wave boundary
markers. MPI ran each trajectory on four ranks, one trajectory at a time.
The last column reports the largest pre-timing device memory snapshots in
MiB with one ordinary process and with eight MPS clients.

| GPU | Serial | 8 ordinary | 4 MPS | 8 MPS | 4 MPI ranks with MPS | MiB, 1 → 8 |
|---|---:|---:|---:|---:|---:|---:|
| A100 | 3,228 | 1,950 | 9,541 | 12,135 (3.76×) | 4,642 (1.44×) | 429 → 3,418 |
| H200 | 6,554 | 2,642 | 19,004 | 22,707 (3.46×) | 6,453 (0.98×) | 553 → 4,407 |
| RTX | 3,303 | 3,184 | 7,395 | 7,342 (2.22×) | 3,413 (1.03×) | 210 → 1,640 |

Sixteen clients reached a plateau. In the 16-seed stress tests (188206 and
188209) with a fixed FP32 kernel, eight → sixteen clients changed A100
throughput from 14,624 to 14,632 steps/s and RTX from 9,950 to 9,676.
Memory rose from 3,407 to 6,776 MiB and from 1,629 to 3,220 MiB respectively.
See the lost-atom incident under [validation](#validation-and-limitations).

On 500-atom aluminum, jobs 188409 and 188408 used the same eight seeds
per mode, L16 FP32, 600 K NVE, 80 warmup and 10,200 timed steps per seed.
All 256 endpoint checks passed. The best setting varied with the GPU.

| GPU | Serial | 8 ordinary | 4 MPS | 8 MPS |
|---|---:|---:|---:|---:|
| A100 | 5,529 | 2,593 | 17,571 (3.18×) | 20,410 (3.69×) |
| RTX | 5,867 | 4,462 | 16,096 (2.74×) | 15,238 (2.60×) |

## How the workload changes the answer

An initial screen used three repeats per setting on the original code.
Each entry shows the best of 2, 4 and 8 independent MPS clients **/** the
best of 2, 4 and 8 MPI ranks on MPS. The reference is the faster single
ordinary process with automatic chunk count or one chunk. All rates use
the same wave clock. Independent modes in this screen ran one wave, so
concurrency changed the number of completed seeds. These maxima are useful
for choosing what to test. Prefer the fixed-seed tables above for estimates.

| System and precision | A100 | H200 | RTX |
|---|---:|---:|---:|
| Carbon 990 L12 FP32 | 4.18× / 1.49× | 3.62× / 1.14× | 2.54× / 1.13× |
| Carbon 990 L12 FP64 | 2.02× / 1.07× | 2.02× / 0.83× | 1.21× / 1.04× |
| Al 500 L16 FP32 | 3.57× / 0.97× | 3.66× / 0.90× | 2.98× / 1.10× |
| Al 500 L16 FP64 | 2.03× / 0.97× | 1.93× / 0.95× | 1.22× / 1.02× |
| Al 16,384 L16 FP32 | 1.68× / 1.46× | 1.93× / 1.58× | 1.81× / 1.54× |
| Al 16,384 L16 FP64 | 1.57× / 1.22× | 1.64× / 1.32× | 1.08× / 1.06× |
| Si 13,824 L24 FP32 | 0.90× / 1.00× | 0.83× / 1.01× | 1.06× / 1.00× |
| Si 13,824 L26 FP32 | 0.91× / 0.99× | 1.12× / 1.01× | 0.98× / 0.98× |
| TaVCrW 16,000 L28 FP32 | 0.91× / 1.01× | 1.12× / 1.05× | 1.06× / 1.04× |

Small cases used jobs 187999, 187994, 187993. Large cases used 187996,
4613864, 4613882, 188121 and 188125. The FP64 L24–28 results are in the
[timing table](results/performance.csv). Best MPI speedups there were
0.999–1.035×. None of these single-trajectory MPS comparisons reached 2×.

## One larger carbon trajectory

Replicating the 990-atom cell 3 × 3 × 3 gives 26,730 atoms. Jobs 188354,
188355 and 4613952 ran the same L12 potential and seed with FP32, 1 fs, 3,000 K,
a 2 Å neighbor skin and displacement checks every step. Each run used
150 warmup steps and 936 measured steps. These are median LAMMPS loop
steps/s over six alternating repeats (five on H200). The column labeled
MPS alone divides eight ranks with MPS by eight ranks without it.

| GPU | 1 rank | 4 ordinary | 8 ordinary | 4 MPS | 8 MPS | 8 MPS vs 1 | MPS alone |
|---|---:|---:|---:|---:|---:|---:|---:|
| A100 | 115.33 | 195.56 | 188.22 | 246.34 | 292.88 | **2.54×** | 1.56× |
| RTX | 104.72 | 172.34 | 171.62 | 184.40 | 245.83 | **2.35×** | 1.43× |
| H200 | 166.41 | — | 190.35 | 388.51 | 489.83 | **2.94×** | 2.57× |

The one-rank, one-chunk controls were 113.93, 104.53 and 167.14 steps/s
respectively. The
eight-rank MPS loops ranged from 289.0 to 310.4 on A100 and 242.7 to
247.6 on RTX. Ordinary eight-rank runs varied more, from 158.1 to 205.4
and 158.0 to 193.0. All 107 endpoints passed the CPU checks, including
the ten H200 repeats at 3.5 Å.

Why do the gains differ from 990 atoms? LAMMPS spent 62% (A100) and
57% (RTX) of the one-rank loop building neighbors. Eight ranks split that
CPU work across cores. With MPS, neighbor building took 21% and 18% of
the loop. At 990 atoms it took only about 8–9% of the one-rank loop.
The intermediate 7,920-atom cells (188349 and 188348) gained about 1.35×
and 1.39× with the best of two, four or eight ranks.

### Wall time, skin and rank count

Jobs 188358, 188357 and 4613967 used a fixed kernel (`shared8tf` on A100
and RTX, `sharedtf` on H200), 3,600 steps, a 2 Å skin and four alternating
repeats. This table includes startup,
MPI and MPS shutdown. The energy readings cover the allocated GPU only.

| GPU | 1 rank, s | 8 ordinary, s | 8 MPS, s | 8 MPS vs 1 | MPS alone | GPU kJ, 1 → 8 MPS |
|---|---:|---:|---:|---:|---:|---:|
| A100 | 31.612 | 20.715 | 15.214 | **2.08×** | 1.36× | 3.37 → 2.37 |
| RTX | 34.402 | 20.496 | 17.755 | **1.94×** | 1.15× | 2.65 → 2.09 |
| H200 | 23.593 | 19.607 | 11.353 | **2.08×** | 1.73× | 3.11 → 2.10 |

Jobs 188382, 188380 and 4613966 ran 3,120 timed steps after 150 warmup
steps on `chain2`, with `shared8tf` on A100 and RTX and `sharedtf` on H200.
Four repeats gave the following median loop rates in steps/s. All 84
endpoints passed. Each pair of rates
uses a **2.0 Å / 3.5 Å** skin. The last column compares the faster eight-rank
MPS rate with the faster single-process rate.

| GPU | 1 rank | 4 ordinary, 3.5 Å only | 8 ordinary | 8 MPS | Best 8 MPS vs best 1 |
|---|---:|---:|---:|---:|---:|
| A100 | 123.02 / 205.92 | 272.45 | 206.10 / 221.26 | 306.49 / 312.14 | **1.52×** |
| RTX | 106.72 / 162.43 | 203.49 | 208.72 / 205.65 | 241.12 / 223.96 | **1.48×** |
| H200 | 164.05 / 295.80 | 357.36 | 226.24 / 285.13 | 471.02 / 511.29 | **1.73×** |

Moving from 2 to 3.5 Å reduced the median number of one-rank neighbor
rebuilds from 104 to 16 on A100, 98 to 16 on RTX and 104 to 15 on H200.
Larger lists also cost more to transfer and filter. At 5 Å A100 and RTX slowed down in the
858-step screen (188377 and 188378). A100 was slightly faster at 4 Å than
3.5 Å in that shorter screen. Keep the displacement checks enabled and
retest with the actual structure, temperature and timestep.

With 16 allocated cores (188399, 188398), the best of three skins at 16 MPS
ranks was 367.36 steps/s on A100 (2 Å) and 256.83 on RTX (1.5 Å). These
medians cover four repeats of 910 timed steps. Ordinary 16 ranks at those
skins ran at 161.28 and 167.12 steps/s, giving 2.28× and 1.54× from MPS.
Against one process at 3.5 Å in the same jobs, the gains were **1.47× and
1.45×**. Against eight MPS ranks at 2 Å they were 1.11× and 1.16×. The
shorter timings varied with CPU placement. Sixteen ranks also slowed down
the aluminum cases in job 188390.

For 62,500 aluminum atoms, jobs 188261 and 188262 timed 720 steps after
80 warmup steps with four repeats. On A100 one rank went from 98.95
steps/s at 1 Å to 163.21 at 2 Å. Four MPS ranks at 1.5 Å reached 185.54
(1.14× over the faster one-rank setting). On RTX one rank went from
71.84 at 1 Å to 97.41 at 1.5 Å. Eight MPS ranks at 1.5 Å reached 129.72
(1.33×). The larger skins had zero neighbor rebuilds during this short
crystalline benchmark, compared with 22 at 1 Å.

On H200 (4613964), the same aluminum test went from 142.94 steps/s
at 1 Å on one rank to 295.06 steps/s at 1.5 Å with eight MPS ranks.
That 2.06× includes a large gain from the skin. With a fixed 1.5 Å skin,
one rank reached 255.98 steps/s, eight ordinary MPI ranks 162.56 and
eight MPS ranks 295.06. MPS was **1.15×** faster than the tuned single
rank. Four independent jobs at 1.5 Å delivered 306.07 aggregate steps/s
with MPS and 300.87 without it. This was a small benefit for a batch.

### Device neighbor lists

The original MPI tests used a CPU-built full LAMMPS list on every
rank. When the input was hot enough to trigger frequent rebuilds, adding
ranks could share that CPU cost. The next tests moved the distance
checks and list construction to the GPU. They kept LAMMPS atom migration,
ghosts and displacement checks. See [settings and limitations](README.md#building-neighbor-lists-on-the-gpu).

The following comparisons ran 3,600 steps of the same 26,730-atom
carbon test, FP32 on one GPU with one rank. Both builds used automatic
kernel selection. Each elapsed time includes launch, a final dump and
shutdown. A separate CPU evaluation checked each final configuration.
All candidates requested `MLIP_GPU_DEVICE_LIST=1 MLIP_GPU_INFER_FAST=1`.
Times are medians, with the order reversed on even repetitions.

| Job | GPU | Candidate | Repeats | Skin in Å, original → candidate | Wall s | Speedup | GPU kJ |
|---|---|---|---:|---|---|---:|---|
| 189022 | A100 | First list | 4 | 2 → 2 | 32.223 → 12.566 | 2.56× | 3.26 → 1.57 |
| 189020 | RTX | First list | 4 | 2 → 2 | 35.239 → 13.072 | 2.70× | 2.67 → 1.34 |
| 189023 | A100 | First list | 4 | 3.5 → 1 | 16.593 → 8.604 | 1.93× | 2.32 → 1.30 |
| 189021 | RTX | First list | 4 | 3.5 → 1 | 22.101 → 11.961 | 1.85× | 1.92 → 1.17 |
| 189070 | A100 | Force-only steps | 6 | 3.5 → 1 | 16.640 → 7.280 | **2.29×** | 2.29 → 1.02 |
| 189073 | RTX | Force-only steps | 6 | 3.5 → 1 | 22.888 → 10.297 | **2.22×** | 2.22 → 1.00 |

These are whole-path speedups. The first list build (`list1`, 189010)
used the fast kernels and one submission chunk. The force-only build
(`lforce`, 189052) also specializes eight radial basis functions, seeds
short moment graphs in parallel and skips unused energy and virial work
on the intervening steps. More frequent energy or pressure output can
reduce this benefit. The largest errors across the six jobs, including
the multi-rank comparisons, were below 1.4e-7 eV/atom, 2.7e-5 eV/Å and
0.16 bar. Each test used seed 20261112. Repeats measure runtime variation
and do not establish stability with other seeds.

The multi-rank comparisons used the same skin tuning and output schedule
as the third and fourth rows. The A100 first-list wall time was 8.604 s
with one rank, 16.174 s with eight ordinary ranks and 8.957 s with eight
MPS ranks. RTX took 11.961, 14.755 and 11.779 s. Peak sampled GPU memory
rose from 1,232 to 4,197 MiB on A100 and from 633 to 2,076 MiB on RTX
between one rank and eight MPS ranks. The eight-rank MPS loop itself
was faster, 5.81 vs 7.91 s on A100 and 8.59 vs 11.28 s on RTX. Longer
jobs can therefore give a different ranking.

The `final9` rerun used the 3.5 → 1 Å skins, the same seed and all
three rank arrangements. Times include startup and are in seconds.
The last column compares the original one-rank time to the best revised
time. Jobs 189178 and 189181 used five repeats and 189216 used four.

| Job | GPU | One rank original / revised | 8 MPI original / revised | 8 MPI + MPS original / revised | Combined |
|---|---|---:|---:|---:|---:|
| 189178 | A100, CPUs on other socket | 20.654 / 10.472 | 21.706 / 15.970 | 15.041 / **8.030** | 2.57× |
| 189216 | A100, CPUs on local socket | 17.262 / **7.481** | 19.028 / 16.127 | 14.259 / 7.610 | 2.31× |
| 189181 | RTX | 22.493 / **9.779** | 28.941 / 14.207 | 18.659 / 9.950 | 2.30× |

The two A100 allocations were on the same host with different GPUs,
different CPU masks and possibly different background load. They show
the variation a user may see. They do not isolate the cost of crossing
sockets. All **84** endpoint checks passed. The largest errors were
1.34e-7 eV/atom, 2.81e-5 eV/Å and 0.160 bar. For the local A100 run
the revised one-rank calculation used 1,232 MiB peak GPU memory and
1.00 kJ, compared with 4,197 MiB and 1.05 kJ for eight MPS ranks.
Loop time alone was 6.73 vs 4.53 s. On RTX it was 8.89 vs 7.22 s.
When the two wall times are close, try the simpler one-rank setup
first and retest for longer runs.

## Faster single-process CUDA evaluation

### Combined inference build

The `final9` build (`ab72c52`, 189159) includes fixed-size radial sums
for an eight-function basis, Cartesian power tables for both the
forward and force passes, and a shortcut when only forces are needed.
It also includes the earlier [angular changes](#fast-angular-derivatives).
Jobs 189164–189165 (A100) and 189161–189162 (RTX) tested four paths
in the same allocation. These are median **loop steps/s** over three
repeats with automatic kernel selection. No MPS. Each entry gives
`fcef831` → revised default → `MLIP_GPU_INFER_FAST=1` → fast plus
`MLIP_GPU_DEVICE_LIST=1`. The skin is the same across each comparison.

| Model, atoms | A100 | RTX 4500 Ada |
|---|---:|---:|
| C L12, 990 FP32 | 4,125 → 4,438 → 3,515 → 3,830 | 3,891 → 4,600 → 4,975 → 5,162 |
| C L12, 26,730 FP32 | 116 → 124 → 127 → 355 | 102 → 113 → 117 → 366 |
| Al L16, 16,384 FP32 | 301 → 340 → 369 → 664 | 289 → 357 → 407 → 728 |
| Si L18, 13,824 FP32 | 388 → 476 → 622 → 594 | 313 → 432 → 711 → 734 |
| Si L24, 13,824 FP32 | 65.59 → 81.28 → 200.69 → 199.85 | 61.21 → 77.93 → 161.10 → 161.45 |
| Si L26, 13,824 FP32 | 33.40 → 45.16 → 109.71 → 109.68 | 23.76 → 39.85 → 67.68 → 68.20 |
| TaVCrW L28, 16,000 FP32 | 14.41 → 19.56 → 45.89 → 48.42 | 9.26 → 15.96 → 25.02 → 26.18 |
| C L12, 990 FP64 | 1,910 → 3,133 → 3,234 → 3,744 | 685 → 1,284 → 2,052 → 2,096 |
| C L12, 26,730 FP64 | 77.15 → 110.11 → 120.07 → 290.47 | 24.57 → 43.53 → 64.19 → 100.21 |
| Al L16, 16,384 FP64 | 198 → 293 → 339 → 572 | 35.80 → 60.08 → 130.93 → 153.93 |
| Si L18, 13,824 FP64 | 223 → 395 → 467 → 475 | 31.74 → 50.15 → 122.07 → 120.76 |
| Si L24, 13,824 FP64 | 42.28 → 62.26 → 122.75 → 122.83 | 8.32 → 14.39 → 34.21 → 34.32 |
| Si L26, 13,824 FP64 | 22.28 → 29.71 → 73.78 → 73.57 | 5.71 → 9.60 → 18.67 → 18.65 |
| TaVCrW L28, 16,000 FP64 | 10.05 → 13.07 → 18.87 → 19.32 | 3.44 → 5.55 → 8.42 → 8.57 |

The list helps most when the CPU spends significant time rebuilding
neighbors. It changes little on large Si graphs. For small jobs check
the kernel choice and CPU placement. In particular, FP32 C990 with
automatic settings and fast arithmetic regressed on A100 in 189164.
The CPU cores were on the other socket from the GPU. The fixed-kernel
batch and the [whole-trajectory timings](#device-neighbor-lists)
cover different settings.

All **112 static and 336 endpoint checks** passed. Maximum FP32 errors
over the four jobs were 5.94e-6 eV/atom, 4.54e-5 eV/Å and 1.139 bar
(at most 28.3% of the case-specific limits). FP64 maxima were 1.35e-12
eV/atom, 2.04e-13 eV/Å and 4.11e-9 bar. When replaying the **same
coordinates** with matching kernel settings and standard arithmetic,
all 84 comparisons including repeat and disabled controls gave exactly
the same site and total energies. Maximum force and pressure differences
were 1.07e-14 eV/Å and 4.24e-10 bar (189166–189167, 189172–189173).

Separate A100 and RTX checks passed for 728 frames through list
rebuilds, exclusions, shear, migration and force-only calls (189160,
189163). There were 72 native CUDA comparisons plus four fallback tests
(189170–189171, 189176–189177) and 48 Compute Sanitizer memory and
synchronization checks (189168–189169, 189174–189175). An early FP64
prototype reserved too little space for shared moments when the
power tables overflowed. The corrected fallback drops just the optional
tables. These checks cover tight memory and one-entry tables.

### Fast angular derivatives

The `fast8` build (`67f5a00`, job 188870) evaluates angular derivatives
with Horner's rule and infers lower moments using tensor traces. The
[implementation guide](README.md#cuda-inference-optimizations) gives
the other changes, including thread counts. These tests use **one
process without MPS**. Each cell gives median LAMMPS loop steps/s for
the original (`fcef831`), revised default and `MLIP_GPU_INFER_FAST=1`.
The ratio compares the last with the first. Every row keeps precision
fixed. The top six rows have six alternating repetitions per mode.
The remaining rows have four. Jobs 188879–188886 ran on RTX and
188887–188894 on A100. No H200 measurement of this build is available.

| Model, atoms | A100 original → default → fast | RTX 4500 Ada original → default → fast |
|---|---:|---:|
| Si L24, 13,824 FP32 | 64.73 → 77.50 → **172.60** (2.67×) | 61.02 → 77.08 → **155.87** (2.55×) |
| Si L26, 13,824 FP32 | 33.28 → 43.69 → **100.85** (3.03×) | 23.40 → 37.61 → **65.93** (2.82×) |
| TaVCrW L28, 16,000 FP32 | 14.36 → 18.92 → **42.69** (2.97×) | 9.18 → 15.12 → **25.18** (2.74×) |
| Si L24, 13,824 FP64 | 42.38 → 52.24 → **114.85** (2.71×) | 8.29 → 9.06 → **33.44** (4.03×) |
| Si L26, 13,824 FP64 | 22.07 → 28.41 → **69.38** (3.14×) | 5.63 → 6.46 → **18.18** (3.23×) |
| TaVCrW L28, 16,000 FP64 | 9.97 → 12.61 → **18.78** (1.88×) | 3.43 → 4.23 → **8.38** (2.44×) |
| Quartz L24, 15,552 FP32 | 45.53 → 55.15 → **129.85** (2.85×) | 43.29 → 52.07 → **110.73** (2.56×) |
| Quartz L26, 15,552 FP32 | 25.35 → 32.94 → **81.93** (3.23×) | 20.04 → 29.56 → **52.79** (2.63×) |
| C L12, 990 FP32 | 4,094 → 4,198 → 4,991 (1.22×) | 3,863 → 3,857 → 4,411 (1.14×) |
| Al L16, 16,384 FP32 | 380.28 → 382.62 → 432.16 (1.14×) | 293.74 → 295.47 → 343.27 (1.17×) |

Si uses only the Si species of the Si–O model. Quartz uses both.
Tuning the original reduces some of the gains. The extra RTX controls
for FP32 L26 and L28 used `globalf` with 192 and 288 threads respectively,
reaching 29.45 and 11.55 steps/s. The fast kernel still gained
**2.24× and 2.18×**. In FP64, comparing against the better of the two
original settings in each job gave 3.57×, 2.74× and 2.05× on RTX.

Across all modes of those sixteen jobs we checked **117 static and 558
final frames** against the CPU. The largest FP32 differences were
5.94e-6 eV/atom, 5.41e-5 eV/Å and 1.145 bar, up to 33.4% of the
applicable tolerance. FP64 maxima were 1.08e-12 eV/atom, 2.01e-13 eV/Å
and 1.14e-9 bar. Agreement on individual geometries does not establish
long-term stability.

### Default layout and the H200 measurements

Jobs 188368, 188373, 188370 and 188375 compared the original `fcef831`
and `chain2` (`d85341b`) on the same GPU in the same allocation. Both used
automatic kernel selection, one ordinary process and the same precision.
Values are LAMMPS loop steps/s, with 35 warmup steps. The FP32 rows use
six alternating repeats of 300, 144 or 72 steps respectively. FP64 uses
five repeats of 212, 102 or 51 steps.

| Case | A100 original → revised | RTX original → revised |
|---|---:|---:|
| Si L24 FP32 | 66.40 → 80.32 (1.21×) | 59.77 → 75.36 (1.26×) |
| Si L26 FP32 | 33.68 → 44.61 (1.32×) | 23.32 → 37.37 (1.60×) |
| TaVCrW L28 FP32 | 14.58 → 19.12 (1.31×) | 9.17 → 15.21 (**1.66×**) |
| Si L24 FP64 | 42.37 → 52.34 (1.24×) | 8.21 → 8.96 (1.09×) |
| Si L26 FP64 | 22.35 → 28.87 (1.29×) | 5.62 → 6.45 (1.15×) |
| TaVCrW L28 FP64 | 10.01 → 12.67 (1.27×) | 3.35 → 4.12 (1.23×) |

Disabling tiles via `MLIP_GPU_CHAIN_TILE=0` in the revised binary brought
all six FP32 rates back within 0.3% of the original. On A100 the FP64
kernel uses tiles too. On Ada FP64 uses longest-first rows with contiguous
terms. The [implementation notes](README.md#cuda-inference-optimizations)
explain the thresholds and opt-outs.

Si here is pure crystalline silicon under the Si–O model. Jobs 188369
and 188374 also tested quartz (15,552 atoms with both species) at L20,
22, 24 and 26 with FP32. The gains were 1.05×, 1.11×, 1.21× and 1.28×
on A100 and 1.09×, 1.10×, 1.19× and 1.30× on RTX. For C L12, Al L16
and Si L18 the automatic policy retains the original layout. Ratios
ranged from 0.98× to 1.07× (188369, 188371, 188374, 188376).
Adding MPS to the faster L24–28 kernels bought little in the three-repeat
screen (188372, 188305). The best independent throughput increased by at
most 2% on A100 and 8% on RTX.

H200 showed the same pattern for a single trajectory. On `chain2`
(4613953, four repeats of 206, 99 or 50 steps), FP32 improved from
120.91 to 143.70 steps/s for Si L24, 61.32 to 82.86 for Si L26 and
26.71 to 36.63 for TaVCrW L28. The gains were **1.19×, 1.35× and 1.37×**.
For independent simulations, the earlier `pipe12` screen (4613928)
found an additional 4%, 13% and 19% from MPS on top of the faster code.
On the same revised binary the best MPI time improved by at most 6%.
Those estimates use three short repeats and different numbers of seeds.

The FP64 half of job 4613953 tested `MLIP_GPU_CHAIN_TILE=1` on H200.
Si L24 went from 77.16 to 84.34, Si L26 from 42.28 to 49.52 and
TaVCrW L28 from 19.94 to 23.00 steps/s (1.09×, 1.17× and 1.15×).
Without that flag the rates were 77.15, 42.52 and 20.00. Commit
`53c9688` enables this layout on SM90 automatically at the same size
threshold as SM80. These measurements used the explicit override.

### Tuning and costs

For RTX only, `MLIP_GPU_VARIANT=globalf` and `MLIP_GPU_TPB=224` gave
41.76 steps/s on Si L26. With 352 threads, TaVCrW L28 reached 17.70.
Those are 1.80× and 1.91× over the original automatic choices (23.20,
9.27), or 1.43× and 1.52× over the best original block sizes tested
(29.11 with 192 threads, 11.65 with 288). These comparisons used the
`pipe12` FP32 build (188330, 188331). Holding the block size identical
also helped (188293, 188294). Different block sizes can change the
neighbor derivative reduction order, so these remain manual settings.

The new layout adds per-row offsets and padding. One L28 schedule grew
from 4,576,576 to 5,102,352 bytes, while the tiled path needs only one
order instead of the two in the original auto mode. The compiled inference
object for three GPU architectures grew from 6.08 to 11.74 MB. Several
alternatives were slower or inconsistent, including a runtime stride,
bypassing the L1 cache and dictionary-compressing the terms. The manifest
retains these experimental build IDs for comparison.

### Optional faster arithmetic

The first version of `MLIP_GPU_INFER_FAST=1` (`combo2`, `b7007be`) added
normalized coordinate powers and a warp reduction for long backward
rows on tiled graphs. This changes rounding.
Jobs 188617 and 188621 compare the original, the revised default and
the fast option in the same `combo2` build. These are medians of five
loop rates in steps/s with automatic kernel selection. Each repetition
uses the original plus both revised modes. No MPS was used.

| Model | A100 original → default → fast | RTX 4500 Ada original → default → fast |
|---|---:|---:|
| Si L24 FP32 | 65.62 → 79.84 → 90.95 | 60.29 → 76.51 → 85.74 |
| Si L26 FP32 | 33.34 → 44.23 → 48.97 | 23.49 → 37.71 → 41.34 |
| TaVCrW L28 FP32 | 14.42 → 19.02 → 20.47 | 9.22 → 15.19 → 15.73 |
| Si L24 FP64 | 42.29 → 52.00 → 62.19 | 8.28 → 9.03 → 10.83 |
| Si L26 FP64 | 22.31 → 28.77 → 33.10 | 5.64 → 6.49 → 7.67 |
| TaVCrW L28 FP64 | 10.07 → 12.76 → 13.29 | 3.39 → 4.18 → 4.90 |

On C 990, Al 500 and Al 16,384 (188618, 188622), the fast option gave
1.13–1.14× on A100 and 1.17–1.24× on RTX in FP64 over the original.
FP32 was less consistent. For example, on A100 the large Al rate went
from 308.01 to 307.07 steps/s. The four combinations of ordinary or
normalized powers and contiguous or tiled rows brought the three-target
CUDA inference object to 22.22 MB.

Two FP32 tuning screens on RTX (188667, 188668) tested explicit
`MLIP_GPU_VARIANT=globalf` and `MLIP_GPU_TPB`. Si L26 reached 46.30
steps/s at 256 threads and 46.32 at 384, compared with 23.48 at the
original automatic setting and 29.36 at 192 on the original. TaVCrW
reached 21.45 at 448, compared with 9.29 at original auto and 11.74 at
288 on the original. The latter is 2.31× over auto and **1.83× over
the tuned reference**. Each size used three trials. Maxima selected
from a tuning sweep should be checked in a separate run.

#### Both moment sweeps and energy

The `fast7` build (`996aa2a`) uses a warp for long rows in both
directions and a parallel energy sum on eligible graphs. It also
changes the FP32 block size and use of shared power tables. All these
changes are behind the same `MLIP_GPU_INFER_FAST=1` setting. The table
gives loop steps/s on one process in automatic mode, original → branch
default → branch with the flag. The ratios compare the last with
the first. Jobs 188729–188731 and 188734–188736 used six alternating
repeats at 262, 126 and 63 steps respectively. FP64 jobs 188732 and
188737 used four repeats.

| Model | A100 | RTX 4500 Ada |
|---|---:|---:|
| Si L24 FP32 | 66.21 → 80.34 → **154.99** (2.34×) | 60.50 → 76.55 → **104.01** (1.72×) |
| Si L26 FP32 | 33.34 → 44.19 → **68.63** (2.06×) | 23.45 → 37.55 → **53.87** (2.30×) |
| TaVCrW L28 FP32 | 14.44 → 18.93 → **28.13** (1.95×) | 9.17 → 15.13 → **22.94** (2.50×) |
| Si L24 FP64 | 42.36 → 52.22 → 65.71 (1.55×) | 8.23 → 8.98 → 10.95 (1.33×) |
| Si L26 FP64 | 22.33 → 28.81 → 35.01 (1.57×) | 5.64 → 6.48 → 7.76 (1.38×) |
| TaVCrW L28 FP64 | 10.08 → 12.84 → 14.47 (1.44×) | 3.38 → 4.17 → 4.99 (1.48×) |

Two additional RTX controls in those jobs used `globalf` with 192
threads for Si L26 and 288 threads for TaVCrW L28 on the original.
They delivered 29.46 and 11.54 steps/s, reducing the corresponding
gains to **1.83× and 1.99×**. At 128 threads, the fast `globalf`
variant reached 40.16 and 16.30. Both the algorithm and the choice
of block size contributed.

For FP32 quartz with both species, jobs 188738 and 188733 used four
repeats. A100 improved from 45.06 to 98.99 steps/s at L24 and 25.33
to 44.85 at L26. RTX went from 42.77 to 70.77 at L24 and 19.96 to
34.81 at L26. On RTX L22, turning on fast mode slightly reduced
performance compared with the revised default (81.17 → 80.44).

#### Combined with MPS

Jobs 188672 and 188670 used `combo2` and the same eight 990-atom carbon seeds,
10,200 steps per trajectory, one chunk and `shared8tf` in FP32.
The table gives median aggregate steps/s for three repeats, excluding
startup. The last column changes both the execution method and kernel.

| GPU | Original serial | Fast serial | Original MPS ×8 | Fast MPS ×8 | Fast MPS / original serial |
|---|---:|---:|---:|---:|---:|
| A100 | 3,164 | 3,358 | 14,337 | 15,698 | 4.96× |
| RTX 4500 Ada | 3,610 | 3,746 | 10,242 | 10,679 | 2.96× |

In contrast, one 26,730-atom trajectory with a 3.5 Å skin, 1,560
steps and 8 MPS ranks gained 1.53× over the original one-process rate
on A100 (224.34 → 343.85 steps/s) and 1.42× on RTX (162.19 → 229.56).
Eight MPS ranks with the original already reached 316.05 and 220.85.
On one rank alone this fast option slowed this case by 6% and 4%
(188671, 188669). These settings are workload-dependent.

#### Including startup and shutdown

Jobs 188740 and 188742 paired the original with `fast7`, four repeats
per mode in the same allocation. They used 8 × 12,000 steps, `shared8tf`,
FP32, one chunk and identical seeds. The table gives wall seconds for
the whole batch. Energy is the median reading for the GPU only.

| GPU | Serial original / fast | 4 MPS original / fast | 8 MPS original / fast | Original serial / fast 8 MPS | GPU kJ, original serial → fast 8 MPS |
|---|---:|---:|---:|---:|---:|
| A100 | 35.591 / 33.760 | 11.784 / 10.511 | 8.280 / 7.831 | 4.55× | 3.40 → 1.64 |
| RTX | 30.254 / 29.020 | 12.471 / 12.159 | 11.080 / 10.453 | 2.89× | 2.17 → 1.43 |

Holding the fast kernel fixed, eight MPS workers gave **4.31× on A100
and 2.78× on RTX** over serial. Holding the eight workers fixed, the
arithmetic change alone gave 1.06× on each GPU. Running eight at once
increased the maximum sampled device memory from 1,196 to 4,173 MiB on
A100 and from 609 to 2,028 MiB on RTX compared with the original serial run.

For a single 26,730-atom trajectory, jobs 188741 and 188743 repeated
the same timing procedure with 3,600 steps and a 3.5 Å skin. Times are
seconds. The last column changes only whether the eight fast ranks use MPS.

| GPU | One rank original / fast | Eight MPI original / fast | Eight MPI + MPS original / fast | Original one / fast eight MPS | MPS alone |
|---|---:|---:|---:|---:|---:|
| A100 | 16.939 / 17.019 | 18.775 / 18.292 | 14.467 / 13.584 | 1.25× | 1.35× |
| RTX | 22.246 / 21.907 | 20.127 / 19.444 | 18.336 / 17.789 | 1.25× | 1.09× |

The cold jobs validate completion, atom counts and the MPS logs. The
separate warm jobs compare forces, energies and pressures against the CPU.

The `fast8` build (`67f5a00`) repeated these tests. The eight-seed batch
compares serial with eight MPS workers. The trajectory compares one rank
with eight MPI ranks under MPS. The final column compares the fast
eight-client MPS run with fast serial for the batch and with eight
fast ordinary MPI ranks for the trajectory.

| Job | Work, GPU | Serial original / fast (s) | 8 MPS original / fast (s) | Combined gain | MPS contribution |
|---|---|---:|---:|---:|---:|
| 188922 | 8 × C990, A100 | 29.80 / 28.73 | 8.18 / 6.43 | 4.64× | 4.47× |
| 188924 | 8 × C990, RTX | 32.08 / 29.47 | 10.70 / 9.29 | 3.45× | 3.17× |
| 188923 | C26730, A100 | 18.62 / 16.88 | 14.93 / 12.61 | 1.48× | 1.37× |
| 188925 | C26730, RTX | 23.68 / 22.28 | 18.79 / 17.01 | 1.39× | 1.15× |

### Independent NVE runs with CPU checks

These are complete 600 K runs with automatic kernels, one rank and
one chunk per worker. Aluminum used 500 atoms for 12 ps. Quartz used
the L24 model and 576 atoms for 4 ps. Three repetitions at a 1 fs step
used the same seeds and saved the last frame for a separate CPU check.
Each wall time in seconds includes the last-frame dump. CPU validation
is outside the timer. Ordinary and MPS columns use the faster `fast8`
binary with the indicated number of workers.

| Job | GPU, cell, precision | Workers | Original serial | Fast serial | Fast ordinary | Fast MPS | Overall | Fast serial / fast MPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 188990 | A100 Al FP32 | 8 | 22.98 | 21.25 | 36.29 | 5.01 | 4.59× | 4.24× |
| 188986 | RTX Al FP32 | 8 | 22.42 | 19.71 | 21.13 | 5.24 | 4.28× | 3.76× |
| 188991 | A100 quartz FP32 | 4 | 21.19 | 9.21 | 10.26 | 4.71 | 4.50× | 1.95× |
| 188987 | RTX quartz FP32 | 4 | 24.88 | 8.96 | 8.00 | 5.70 | 4.36× | 1.57× |
| 188992 | A100 Al FP64 | 4 | 14.56 | 12.53 | 19.88 | 4.69 | 3.11× | 2.67× |
| 188988 | RTX Al FP64 | 4 | 48.67 | 25.92 | 26.64 | 18.57 | 2.62× | 1.40× |
| 188993 | A100 quartz FP64 | 4 | 26.86 | 11.58 | 12.83 | 7.08 | 3.79× | 1.64× |
| 188989 | RTX quartz FP64 | 4 | 119.95 | 27.86 | 28.63 | 24.60 | 4.88× | 1.13× |

These eight jobs passed **720** final-frame checks. The worst error
was under 7% of the corresponding limit. Four more jobs (188994–188997)
used 0.5 fs, the same physical time and one repetition over four seeds.
All **96** additional checks passed. The [energy data](results/energy.csv)
give the minimum-to-maximum range, change and fitted slope per atom from
samples every 20 fs. For the faster MPS runs the median energy range
in µeV/atom fell from 21.38 to 4.49 on RTX FP32 Al and 185.47 to 43.76
on RTX FP32 quartz. A100 FP64 changed from 22.35 to 5.59 on Al and
188.78 to 46.96 on quartz. Slopes across the 1 fs and 0.5 fs tests
were below 0.015 µeV/atom/ps for Al and 1.17 µeV/atom/ps for quartz
in absolute value. These short tests check integration and individual
frames. They cannot establish long-term stability or model validity.

### Four NVE trajectories with the device list

Jobs 189132–189135 repeated the FP32 test with the `v9a` build (189105).
The candidates used `MLIP_GPU_DEVICE_LIST=1 MLIP_GPU_INFER_FAST=1`,
one rank per seed and a 1 Å skin. Times are median wall seconds over
three repetitions. All four seeds ran in every mode. Al ran for 12 ps
and quartz for 4 ps. The timestep was 1 fs throughout.

| Job | GPU, model | Original serial | Original MPS | Revised serial | Revised ordinary parallel | Revised MPS | Combined speedup | MPS vs revised serial |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 189132 | A100 Al | 11.58 | 4.59 | 9.20 | 17.45 | 2.87 | 4.04× | 3.21× |
| 189134 | RTX Al | 11.14 | 4.23 | 7.92 | 8.84 | 2.48 | 4.49× | 3.19× |
| 189133 | A100 quartz | 20.43 | 14.13 | 7.63 | 10.20 | 4.68 | 4.37× | 1.63× |
| 189135 | RTX quartz | 24.51 | 17.97 | 8.24 | 7.91 | 5.46 | 4.49× | 1.51× |

All **288** CPU endpoint checks passed. The largest error was below
6.6% of its limit. The largest measured energy range in µeV/atom
changed from 23.09 to 22.49 for Al and 196.06 to 190.75 for quartz.
With the revised kernels the median ranges were identical in serial
and MPS runs, 21.27 and 185.11 respectively. The Al results vary more
in wall time than in energy. For example, the three revised A100 MPS
batches took 2.77, 3.87 and 2.87 s.

The FP64 repeat used the combined `final9` build and the same settings
for cells, skin, seeds, timestep and duration. Times are seconds for
four complete trajectories per repetition.

| Job | GPU, model | Original serial | Original MPS | Revised serial | Revised ordinary parallel | Revised MPS | Combined speedup | MPS vs revised serial |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 189179 | A100 Al | 13.17 | 6.86 | 7.64 | 17.67 | 2.90 | 4.54× | 2.63× |
| 189182 | RTX Al | 49.21 | 39.31 | 15.38 | 16.54 | 9.69 | 5.08× | 1.59× |
| 189180 | A100 quartz | 26.76 | 19.11 | 10.22 | 12.40 | 6.81 | 3.93× | 1.50× |
| 189183 | RTX quartz | 122.60 | 119.24 | 27.67 | 29.46 | 27.08 | 4.53× | 1.02× |

All **288** FP64 CPU rechecks passed. The largest energy ranges across
the FP64 comparisons were 23.57 µeV/atom for Al and 194.62 µeV/atom for
quartz. The largest absolute fitted slopes were 0.0092 and 1.143
µeV/atom/ps respectively. For FP64 quartz on RTX, almost the entire
improvement came from the revised code. A single trajectory there
took a median of 6.90 s running serially and 26.90 s under four-way MPS.

### Tensor Cores in the radial functions

The [FP64 radial experiment](../tensor/radial.py) changes the two
matrix products for the radial values and derivatives on the
single-species models with eight basis functions. Both builds use
the same loop specialization. The second uses `mma.sync` for the
products. With `shared8`, one chunk and seven repeats on A100, the
median rates in job 188492 were as follows.

| Case | Ordinary CUDA steps/s | FP64 MMA steps/s | Change |
|---|---:|---:|---:|
| C 990 | 2,084.16 | 2,075.26 | −0.4% |
| Al 500 | 4,158.34 | 4,174.15 | +0.4% |
| Al 16,384 | 199.30 | 203.56 | +2.1% |
| Al 62,500 | 54.68 | 54.55 | −0.2% |

I repeated the experiment after specializing eight radial functions
and reusing powers in the force calculation. Both programs in this
comparison used the device list with a 1 Å skin and the same arithmetic
outside the radial product. These are median changes in FP64 loop
steps/s across four repeats per mode. Positive values favor MMA.

| Case | A100 (189145) | A100 fast | RTX (189146) | RTX fast |
|---|---:|---:|---:|---:|
| C 990 | +0.03% | +2.6% | −10.3% | −19.1% |
| C 26,730 | −1.4% | +0.2% | −11.7% | −19.5% |
| Al 16,384 | −1.0% | −1.3% | −3.3% | −8.0% |
| Al 62,500 | −3.0% | +2.0% | −3.3% | −8.0% |

All 128 final frames and 32 static checks passed. The two
comparisons (`v9radloop` and `v9radmma`, builds 189143 and 189144)
showed no consistent gain, so the radial MMA code remains a test.
The [training tests](../tensor/RESULTS.md) found a larger matrix
product in the derivatives for linear fitting.

### Tensor Cores for angular moments

The [angular prototypes](../tensor/angular.py) use matrix instructions
to sum over neighbors when the fast kernel has a power table. On A100
with FP64 (188920, four repeats), the change from `fast8` to MMA was
+0.7% and −3.4% on the 500 and 16,384 atom Al cells,
+1.7%, −1.9% and −2.9% on Si L18, L24 and L26, and −6.9% on TaVCrW
L28. A separate control kept the same work assignment and emulated
the matrix instruction with warp shuffles (188921). MMA gained 3–4%
over that control for Si L24 and L26, which did not make up for the
cost of rearranging the work. All 72 final frames passed.

A separate
RTX test of compensated TF32 (188947) compared `fast8` to this calculation
in FP32. Median loop rates changed by −1.4% to +0.7% across quartz L22
and L26, Si L24 and L26, and TaVCrW L28. The companion small-system run
(188946) failed the final CPU check on the fourth TF32 carbon trajectory.
The absolute differences were 1.0973e-6 eV/atom, 1.858e-5 eV/Å and
0.178 bar. The carbon energy limit is 1e-6 eV/atom. That incomplete job
is excluded from the timing data. The TF32 angular prototype is disabled
in normal builds.

## Validation and limitations

The final audit read the archived logs and compared the reported
results with the input and executable hashes. The 425 jobs in the
[timing and replay manifest](results/manifest.json) include 4,986 timed
comparisons, 4,441 initial CPU checks and 13,191 endpoint checks.
The same manifest records 43 separate device test jobs and 13 stability
diagnostics. The latter retain failed trajectories.

The 15 timed jobs comparing `final9` against the original include
**112 initial and 1,284 endpoint checks** across both builds and all
settings. They cover the single-rank loop, tuned rank counts, batches
of eight carbon simulations and four independent NVE simulations.
All passed. The largest error divided by its case-specific tolerance
was 0.3842 in FP32 and 0.0000361 in FP64. The CPU reference uses
each simulation's own coordinates. Fixed-frame replay and energy drift
address different questions and are reported separately.

### Comparing the CUDA kernels

The `fast7` comparisons in 188729–188738 include 78 static and 384
endpoint checks across **all** modes. Worst FP32 differences were
5.23e-6 eV/atom, 5.41e-5 eV/Å and 1.145 bar, at most 23% of any
case-specific threshold. FP64 maxima were 1.22e-12 eV/atom, 2.07e-13
eV/Å and 7.32e-10 bar. Fixed-frame comparisons of the original and
branch default (188724, 188728) had identical site and total energies.
FP32 forces and pressures matched, and FP64 differences were bounded by
2.23e-15 eV/Å and 7.28e-11 bar. The native and sanitizer jobs
(188721–188723, 188725–188727) passed on A100 and RTX.

The performance comparisons for `chain2` (188368–188371, 188373–188376)
include **82 initial checks and 376 endpoint checks** against CPU FP64.
The table gives maximum absolute differences over those checks. Each
number is a worst case, potentially from a different configuration.

| Site precision | Energy, eV/atom | Force component, eV/Å | Pressure component, bar | Largest fraction of case limit |
|---|---:|---:|---:|---:|
| FP32 | 5.224e-6 | 4.896e-5 | 1.128 | 0.236 |
| FP64 | 9.432e-13 | 2.052e-13 | 1.514e-9 | 1.47e-5 |

At **fixed coordinates** from full Si L24, Si L26 and TaVCrW L28 cells,
jobs 188363 and 188365 compared the original and revised implementations
with matching kernels and block sizes. All 36 [comparisons](results/parity.csv)
agreed exactly for site and total energies. FP32 forces and pressures
also agreed exactly. The largest FP64 differences were 2.23e-15 eV/Å in
force and 5.10e-11 bar in pressure. Force accumulation uses atomics.
Agreement on a frame does not imply identical trajectories.

Native tests on A100 and RTX (188364, 188366) passed for both precisions on
Si and quartz at L20, 22, 24 and 26 and TaVCrW at L28. The tests included
allocation and synchronization failure handling. The A100 sanitizer run
(188367) reported no errors in ten memory and synchronization checks.
The host schedule test passed on generated cases and real potential
tables, including under AddressSanitizer and UndefinedBehaviorSanitizer.
CUDA 11.4 compiled the inference changes for sm_35, sm_70 and sm_80. We
did not run these kernels on Kepler or Volta during this campaign.

### Carbon at 3,000 K

The 990-atom L12 input can develop very short distances and large forces.
In extended FP32 tests, jobs 188207 and 188339 lost atoms for seed
20261123. Job 188383 lost atoms for seed 20261116. They are excluded
from completed timings. The [diagnostic replays](results/stability.csv)
repeat specific seeds to investigate failure, so the counts below do
not estimate a failure probability for a population of starting conditions.

| Seed | Precision | Timestep, fs | Runs over 9.76 ps | Runs losing atoms |
|---|---|---:|---:|---:|
| 20261123 | FP32 | 1 | 524 | 21 |
| 20261123 | FP32 | 0.5 | 104 | 0 |
| 20261123 | FP32 | 0.25 | 52 | 0 |
| 20261123 | FP64 | 1 | 109 | 0 |
| 20261116 | FP32 | 1 | 68 | 0 |

An ordinary single process lost atoms in one of six A100 replays in job
188392. Other losses occurred in simultaneous ordinary runs and with MPS.
Some repeats used more frequent thermo output or wrote frames every step.
Round-off, output frequency and the initial state can affect the outcome.

In one detailed replay (188400), the closest pair at step 9,566 was
0.917 Å apart, below the potential's radial minimum parameter of 1.102 Å.
At step 9,572 that distance was 0.793 Å. The largest CPU FP64 force
component was already 1,839 eV/Å. One step later these were 0.552 Å and
262,382 eV/Å. [Independent CPU evaluations and 12 fs NVE restarts](results/recheck.json)
from saved positions and velocities (188403) also lost atoms at 1 fs,
starting at either step 9,566 or 9,570. The latter restart lost atoms
at 0.5 fs too. These short, unthermostatted restarts omit the original
thermostat history. They establish sensitivity to the timestep and frame
but cannot identify the original cause of the close approach.

A smaller step alone does not ensure the requested force tolerance.
With **0.25 fs** and a different seed, 20261114, both RTX and A100 reached
a configuration with atoms 300 and 455 only 0.843 Å apart. The maximum
FP32 force discrepancy was 0.001849 eV/Å, above the 0.0001 eV/Å screen.
Jobs 188405 and 188406 failed this endpoint check. We reloaded the last
frame of each run, verified all positions modulo the periodic cell and
evaluated it again on [RTX](results/frame-rtx.json) and
[A100](results/frame-a100.json) (188479, 188480). All 68 FP32 evaluations
gave the same 0.001842 eV/Å discrepancy for the reloaded frame. They
included the baseline and revised builds, one and eight ordinary processes
and eight MPS clients. All 68 FP64 checks were within 2.28e-13 eV/Å.
Changing concurrent execution did not resolve this precision issue.

Use the actual production model and thermodynamic conditions to check
minimum distances, forces, energy drift and validation errors. The bundled
Cu example passed at 200 steps (188223, 188291). Extending that smoke
test to 10,280 steps (188222) exceeded its pressure threshold as well.

### Measurement conditions

All runs used a single GPU per Slurm job. The primary site used a PCIe
A100 80 GB, an RTX 4500 Ada or an H200 NVL, CUDA 12.9, GCC 11.5, Intel
MPI 2021.17 and MKL. The second site's H200 runs used CUDA 12.9, Intel
MPI 2021.7 and the embedded BLAS. The LAMMPS build reused the site's
MPI objects and rebuilt the MLIP pair object and library. Compare builds
and modes within a job. Placement, other work on the host and clocks
can affect comparisons between jobs even on the same GPU model.

Some early Slurm CPU masks exposed an extra logical CPU at each end
of a noncontiguous allocation. Adjacent jobs could share a worker core.
Treat the placement in jobs 188150, 188160, 188195, 188206, 188269,
188304, 188319 and 188328 as preliminary. The revised launcher maps the
allocated Slurm thread pairs to Linux CPUs and pins the daemon and workers
within that set. A rerun using the revised launcher supplies the main
A100 cold timings above.

The [job manifest](results/manifest.json) records input and binary hashes
and benchmark options. The timings retain screening runs and experimental
binaries, including slower ones. Jobs with lost atoms, failed endpoint
checks, build errors or incomplete runs do not contribute rates. Raw
logs, private models and training data are kept outside the repository.
