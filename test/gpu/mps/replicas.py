#!/usr/bin/env python3
"""Run independent LAMMPS inputs or one Intel MPI calculation on one NVIDIA GPU."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import tempfile
import time


PCI = Path("/sys/bus/pci/devices")


def cpu_list(text):
    """Parse a Linux or Slurm CPU list such as 0-3,8."""
    cpus = set()
    for group in text.strip().split(","):
        lo, _, hi = group.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def assigned_cores(allowed, count, ids):
    """Intersect one Slurm task's allocation with the process affinity mask."""
    cpus = cpu_list(ids)
    # One test node advertises two Slurm thread IDs per physical core
    # but the OS exposes a single thread. Its mask has an extra CPU after
    # each non-contiguous range. Never use these extra CPUs for workers.
    if len(cpus) == 2*count and all((c ^ 1) in cpus for c in cpus):
        cpus = {c//2 for c in cpus}
    if len(cpus) != count or not cpus <= set(allowed):
        raise ValueError("Check Slurm CPU_IDs against the Linux CPU affinity mask")
    return sorted(cpus)


def gpu_cpus(env):
    """Linux CPUs on the NUMA node of the one visible GPU, or None if unknown."""
    visible = env.get("CUDA_VISIBLE_DEVICES", "").lower()
    if visible not in ("", "0") and not visible.startswith("gpu-"):
        return None
    try:
        rows = sp.run(["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"],
                      env=env, stdout=sp.PIPE, stderr=sp.DEVNULL, text=True, timeout=30,
                      check=True).stdout
    except (OSError, sp.SubprocessError):
        return None
    gpus = [[f.strip() for f in row.split(",")] for row in rows.splitlines() if row.strip()]
    if visible.startswith("gpu-"):
        gpus = [g for g in gpus if g[0].lower().startswith(visible)]
    # Device 0 is known only when the job sees a single GPU.
    if len(gpus) != 1 or len(gpus[0]) != 2 or gpus[0][1].count(":") != 2:
        return None
    domain, bus = gpus[0][1].lower().split(":", 1)
    try:
        return cpu_list((PCI / f"{domain[-4:]}:{bus}" / "local_cpulist").read_text())
    except (OSError, ValueError):
        return None


def near_first(cpus, near):
    """Put the CPUs in near first and keep the order within both groups."""
    near = near or set()
    return [c for c in cpus if c in near] + [c for c in cpus if c not in near]


def task_cores(env):
    """This task's CPUs, those on the GPU's NUMA node first."""
    allowed = sorted(os.sched_getaffinity(0))
    count = int(env.get("SLURM_CPUS_PER_TASK", len(allowed)))
    cpus = allowed[:count]
    if (len(allowed) > count and env.get("SLURM_JOB_ID") and
            env.get("SLURM_NTASKS", "1") == env.get("SLURM_JOB_NUM_NODES", "1") == "1"):
        info = sp.check_output(["scontrol", "show", "job", "-d", env["SLURM_JOB_ID"]],
                               text=True, timeout=15)
        ids, = re.findall(r"\bCPU_IDs=([0-9,-]+)", info)
        cpus = assigned_cores(allowed, count, ids)
    return near_first(cpus, gpu_cpus(env) if len(cpus) > 1 else None)


def run_batch(binary, deck, out, seeds, jobs, mps, env, ranks=1):
    """Measure from before MPS startup until all processes and MPS exit."""
    binary, deck, out = binary.resolve(), deck.resolve(), out.resolve()
    if not deck.is_file() or not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError("Check the LAMMPS executable and input paths")
    if any(s < 1 or s > 900000000 for s in seeds):
        raise ValueError("Invalid LAMMPS seed")

    def command(seed):
        return [str(binary), "-var", "seed", str(seed), "-in", str(deck), "-log", "none"]

    return run_workers(command, out, seeds, jobs, mps, env, ranks, check_lammps)


def check_lammps(work, ranks):
    text = (work / "screen").read_text()
    mapping = set(re.findall(r"rank (\d+) -> [^\s:]+:GPU(\d+)/(\d+)", text))
    if mapping != {(str(i), "0", "1") for i in range(ranks)} or "Loop time of " not in text:
        raise RuntimeError(f"Unexpected CUDA rank mapping in {work}")
    if re.search(r"^ERROR\b|\bnan\b|\binf\b|fallback|using the CPU|using auto", text, re.I | re.M):
        raise RuntimeError(f"Bad LAMMPS screen in {work}")
    if any(map(int, re.findall(r"Dangerous builds = (\d+)", text))):
        raise RuntimeError(f"Dangerous neighbor builds in {work}")


def run_workers(command, out, seeds, jobs, mps, env, ranks, verify):
    """Run isolated processes with a private MPS daemon and audit their PIDs."""
    cpus = task_cores(env)
    out = out.resolve()
    if any(not isinstance(s, int) or s < 1 for s in seeds):
        raise ValueError("Worker IDs must be positive integers")
    if jobs < 1 or ranks < 1 or jobs*ranks > len(cpus) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need distinct seeds and one allocated CPU per simultaneous rank")
    if jobs > 1 and ranks > 1:
        raise ValueError("Use --ranks for one MPI simulation at a time or --jobs for independent runs")
    visible = env.get("CUDA_VISIBLE_DEVICES", "")
    if visible != "0" and not re.fullmatch(r"GPU-[0-9a-fA-F-]+", visible):
        raise ValueError("Use one GPU exposed as CUDA_VISIBLE_DEVICES=0 or one GPU UUID")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    logs = out / "mps"
    logs.mkdir()
    if ranks > 1:
        pin = out / "pin.sh"
        pin.write_text("""set -eu
rank=${PMI_RANK:?missing Intel MPI rank}
cpu=$(echo "$MLIP_MPS_CORES" | cut -d, -f$((rank+1)))
echo "$$" > "pid.$rank"
exec taskset -c "$cpu" "$@"
""")
        env = dict(env, MLIP_MPS_CORES=",".join(map(str, cpus[:ranks])), I_MPI_FABRICS="shm")
    with tempfile.TemporaryDirectory(prefix="mlip-mps-", dir="/tmp") as pipe:
        # Even the non-MPS control uses a unique socket path to avoid other daemons.
        env = dict(env, CUDA_MPS_PIPE_DIRECTORY=pipe, CUDA_MPS_LOG_DIRECTORY=str(logs),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   I_MPI_PIN="0")
        todo = iter(seeds)
        active = {}
        records = []
        start = time.monotonic()
        if mps:
            sp.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True, timeout=20)
        try:
            while True:
                for cpu in cpus[:jobs]:
                    if cpu in active:
                        proc, record = active[cpu]
                        if proc.poll() is None:
                            continue
                        record["end_s"] = time.monotonic() - start
                        del active[cpu]
                        if proc.returncode:
                            raise RuntimeError(f"Worker failed in {out / str(record['seed'])}")
                    seed = next(todo, None)
                    if seed is None:
                        continue
                    work = out / str(seed)
                    work.mkdir()
                    cmd = command(seed)
                    if ranks == 1:
                        cmd = ["taskset", "-c", str(cpu)] + cmd
                    else:
                        cmd = ["mpiexec", "-bootstrap", "fork", "-n", str(ranks), "sh", str(pin)] + cmd
                    t0 = time.monotonic() - start
                    with (work / "screen").open("w") as screen:
                        proc = sp.Popen(cmd, cwd=work, env=env, stdout=screen,
                                        stderr=sp.STDOUT, start_new_session=True)
                    record = dict(seed=seed, pid=proc.pid, cpu=cpu, start_s=t0)
                    records.append(record)
                    active[cpu] = proc, record
                if not active:
                    break
                time.sleep(0.005)
        finally:
            for proc, _ in active.values():
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
            for proc, _ in active.values():
                try:
                    proc.wait(timeout=5)
                except sp.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            if mps:
                sp.run(["nvidia-cuda-mps-control"], input=b"quit\n", env=env,
                       check=True, timeout=30)
        wall = time.monotonic() - start
    pids = set()
    for row in records:
        work = out / str(row["seed"])
        verify(work, ranks)
        if ranks > 1:
            row["cpus"] = cpus[:ranks]
            row["rank_pids"] = [int((work / f"pid.{i}").read_text()) for i in range(ranks)]
            if len(set(row["rank_pids"])) != ranks:
                raise RuntimeError("Missing or repeated rank PIDs")
            pids.update(row["rank_pids"])
        else:
            pids.add(row["pid"])
    if mps:
        # Audit attachments after timing so measurement requires no polling of the daemon.
        server = (logs / "server.log").read_text()
        attached = {int(p) for p in re.findall(r"Status of client \{PID: (\d+), [^}]*\} is ACTIVE", server)}
        if pids != attached:
            raise RuntimeError("Could not verify all MPS client PIDs in " + str(logs))
    result = dict(wall_s=wall, jobs=jobs, mps=mps, runs=records, ranks=ranks)
    (out / "batch.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def stop(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="MPI-enabled lmp executable")
    parser.add_argument("--input", type=Path, required=True, help="Use ${seed} and absolute paths")
    parser.add_argument("--out", type=Path, required=True, help="New directory for all runs")
    parser.add_argument("--first-seed", type=int, default=20261112)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--ranks", type=int, default=1, help="Intel MPI ranks per trajectory with --jobs 1")
    parser.add_argument("--mps", action="store_true", help="Start and stop a private MPS daemon")
    args = parser.parse_args()
    seeds = list(range(args.first_seed, args.first_seed + args.count))
    batch = run_batch(args.binary, args.input, args.out, seeds, args.jobs, args.mps, os.environ, args.ranks)
    print(f"Completed {len(seeds)} trajectories in {batch['wall_s']:.3f} s")
