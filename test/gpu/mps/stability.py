#!/usr/bin/env python3
"""Replay one velocity seed. Preserve all outcomes separately from timed jobs."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import time

import campaign as c
from replicas import stop, task_cores


def deck(seed, precision, factor, observe, detail=False):
    # Keep both the warmup and the total duration fixed in physical time.
    script, _ = c.lammps("c990", precision, 8760*factor, seed-20261112, timestep_fs=1./factor)
    script = script.replace("run 1000\n", f"run {1000*factor}\n")
    if observe:
        script = script.replace("c_pc[6]\nthermo_modify", "c_pc[6] fmax\nthermo_modify")
        script = script.replace("thermo 1000000\n", """thermo 10
thermo_modify flush yes
dump watch all custom 20 frame.* id x y z vx vy vz fx fy fz
dump_modify watch format float %.17g maxfiles 3
""")
        if detail:
            script = (script.replace("thermo 10\n", "thermo 1\n")
                      .replace("all custom 20 frame.", "all custom 1 frame.")
                      .replace("maxfiles 3", f"maxfiles 8 delay {9520*factor}"))
    return script


def outcome(screen, code, steps, folder):
    if "rank 0 ->" not in screen or ":GPU0/1" not in screen or re.search(
            r"using the CPU|using auto|fallback", screen, re.I):
        raise RuntimeError(f"Unverified GPU in {folder}")
    lost = re.search(r"ERROR: Lost atoms: original 990 current (\d+)", screen)
    if lost and (not code or "MD_COMPLETE" in screen):
        raise RuntimeError(f"Inconsistent lost-atom result in {folder}")
    if not lost and (code or "MD_COMPLETE" not in screen or re.search(
            r"^ERROR\b|\bnan\b|\binf\b|Dangerous builds = [1-9]", screen, re.I | re.M)):
        raise RuntimeError(f"Unexpected failure in {folder}\n{screen[-600:]}")
    lines = [line.split() for line in screen.splitlines() if re.match(r"^\s*\d+\s+990\s+", line)]
    if not lines or (not lost and int(lines[-1][0]) != steps):
        raise RuntimeError(f"Missing thermo output in {folder}")
    temperatures = [float(line[2]) for line in lines]
    forces = [float(line[-1]) for line in lines if len(line) == 12]
    if not all(map(math.isfinite, temperatures + forces)):
        raise RuntimeError(f"Nonfinite output in {folder}")
    return dict(exit_code=code, lost=990-int(lost[1]) if lost else 0,
                last_step=int(lines[-1][0]), final_K=temperatures[-1],
                min_K=min(temperatures), max_K=max(temperatures),
                max_force=max(forces) if forces else None)


def wave(args, mode, rep, cores, script, env):
    exe, enabled, ranks, count, settings = c.options(mode)
    if ranks != 1 or settings or count > len(cores):
        raise ValueError("Use one eN or neN label per independent wave")
    c.switch_mps(enabled)
    path = args.work/f"{mode}-{rep}"
    path.mkdir()
    (path/"gate.sh").write_text("set -e\ntouch ready\nwhile [ ! -f ../go ]; do sleep 0.01; done\n")
    (path/"done.sh").write_text("exit 0\n")
    workers = []
    try:
        for i in range(count):
            d = path/str(i)
            d.mkdir()
            (d/"in").write_text(script)
            with (d/"screen").open("w") as stream:
                workers.append(sp.Popen(["taskset", "-c", str(cores[i]), str(exe), "-in", "in", "-log", "none"],
                                        env=env, cwd=d, stdout=stream, stderr=sp.STDOUT, start_new_session=True))
        deadline = time.monotonic() + 300
        while not all((path/str(i)/"ready").exists() for i in range(count)):
            if any(w.poll() is not None for w in workers) or time.monotonic() > deadline:
                raise RuntimeError(f"Warmup failed at {path}")
            time.sleep(.01)
        if enabled and c.clients() != sorted(w.pid for w in workers):
            raise RuntimeError("Incorrect MPS clients")
        (path/"go").touch()
        # A lost atom is a result here. Let the other trajectories finish.
        for i, w in enumerate(workers):
            code = w.wait(timeout=max(1, deadline-time.monotonic()))
            d = path/str(i)
            row = outcome((d/"screen").read_text(), code, 9760*args.factor, d)
            c.record("stability", dict(mode=mode, rep=rep, worker=i, pid=w.pid, **row))
            if row["lost"]:
                print("LOST", mode, rep, i, row)
        print("WAVE", mode, rep)
    finally:
        for w in workers:
            if w.poll() is None:
                os.killpg(w.pid, signal.SIGKILL)
                w.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("baseline/build/lmp"))
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--seed", type=int, default=20261123)
    timestep = parser.add_mutually_exclusive_group()
    timestep.add_argument("--half", dest="factor", action="store_const", const=2)
    timestep.add_argument("--quarter", dest="factor", action="store_const", const=4)
    parser.set_defaults(factor=1)
    parser.add_argument("--observe", action="store_true")
    parser.add_argument("--detail", action="store_true", help="Retain individual steps after 9.52 ps")
    parser.add_argument("--modes", default="ne1,e4,e8")
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    modes = args.modes.split(",")
    if args.repeats < 1 or len(modes) != len(set(modes)) or not 1 <= args.seed <= 900000000:
        parser.error("Use positive repeats, a valid seed and distinct mode names")
    args.binary = args.binary.resolve()
    c.args = args
    c.active = False
    cores = task_cores(os.environ)
    env = {k:v for k,v in os.environ.items() if not k.startswith("MLIP_")}
    env.update(MLIP_GPU_LIST_REUSE="1", MLIP_GPU_CHUNKS="1",
               MLIP_GPU_VARIANT="shared8tf" if args.precision=="fp32" else "shared8")
    if args.detail:
        args.observe = True
    script = deck(args.seed, args.precision, args.factor, args.observe, args.detail)
    model, data, _, _ = c.inputs("c990", False)
    meta = dict(job=os.environ["SLURM_JOB_ID"], gpu=(args.out/"gpu.csv").read_text().splitlines()[1].split(",")[1].strip(),
                seed=args.seed, precision=args.precision, dt_fs=1./args.factor,
                observe=args.observe, detail=args.detail, modes=modes, repeats=args.repeats,
                variant=env["MLIP_GPU_VARIANT"],
                binary=c.digest(args.binary), model=c.digest(model), data=c.digest(data))
    (args.out/"replay.json").write_text(json.dumps(meta, indent=2)+"\n")
    try:
        for rep in range(1, args.repeats+1):
            for mode in modes if rep%2 else modes[::-1]:
                wave(args, mode, rep, cores, script, env)
    finally:
        c.switch_mps(False)
    print("REPLAY_COMPLETE")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    main()
