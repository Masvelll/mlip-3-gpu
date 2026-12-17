#!/usr/bin/env python3
"""Compare grades on saved atomic LAMMPS frames, keeping the coordinates fixed."""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lmp", type=Path, help="MPI LAMMPS executable with MLIP")
    parser.add_argument("model", type=Path, help="MTP with an active set")
    parser.add_argument("data", type=Path, help="atomic LAMMPS data including masses")
    parser.add_argument("dump", type=Path, help="text dump with id x y z, same IDs and types")
    parser.add_argument("--boundary", nargs=3, default=["p", "p", "p"], choices=["p", "f", "s", "m"])
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--gpu", action="store_true", help="also check one and multiple CUDA ranks")
    parser.add_argument("--device-list", action="store_true", help="also check GPU-built lists")
    parser.add_argument("--save", type=float, default=2.0, help="simulate the sampling threshold")
    parser.add_argument("--stop", type=float, default=11.0, help="simulate the breaking threshold")
    parser.add_argument("--tolerance", type=float, default=1e-8, help="maximum scaled grade difference")
    parser.add_argument("--timeout", type=int, default=300, help="seconds per LAMMPS run")
    parser.add_argument("--csv", type=Path, help="write grades for each timestep")
    args = parser.parse_args()
    if args.ranks < 2 or args.tolerance < 0:
        parser.error("Use at least two ranks and a nonnegative tolerance")
    if args.device_list:
        args.gpu = True
    return args


def replay(args, directory, name, ranks, gpu=False, device_list=False):
    # Evaluate all frames, including those past the requested stop threshold.
    # Per-rank logs also test that each process saw the same global decision.
    script = f"""units metal
atom_style atomic
boundary {' '.join(args.boundary)}
read_data input.data
pair_style mlip load_from=input.almtp gpu={str(gpu).lower()} extrapolation_control=true log={name} threshold_break=0 save_extrapolative_to=
pair_coeff * *
thermo 1
rerun input.dump dump x y z
"""
    (directory / "in.replay").write_text(script)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MLIP_LAMMPS_DIRECT="1",
               MLIP_ACTIVE_DIRECT=str(int(name != "reference")), MLIP_GPU_DIRECT="1",
               MLIP_GPU_DEVICE_LIST=str(int(device_list)))
    command = shlex.split(os.environ.get("MPIEXEC", "mpiexec"))
    command += ["-n", str(ranks), str(args.lmp.resolve()), "-in", "in.replay", "-log", "none"]
    with (directory / "output").open("w+") as stream:
        result = subprocess.run(command, cwd=str(directory), env=env, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=args.timeout)
        stream.seek(0)
        output = stream.read()
    if result.returncode or (gpu and (":GPU" not in output or ":CPU" in output or "unavailable (" in output)):
        raise RuntimeError(f"{name} failed\n{output[-3000:]}")
    if device_list and "device neighbor list enabled" not in output:
        raise RuntimeError("The requested GPU neighbor list was unavailable")
    for rank in range(ranks):
        log = (directory / f"{name}.{rank}").read_text()
        values = [float(g) for g in re.findall(r"Sampling: cfg# \d+\s+grade: (\S+)", log)]
        if not values or not all(map(math.isfinite, values)):
            raise ValueError(f"{name} missing or invalid grades on rank {rank}")
        if rank == 0:
            global_grades = values
        elif values != global_grades:
            raise ValueError(f"{name} disagrees across ranks 0 and {rank}")
    return global_grades


def main():
    args = arguments()
    with args.dump.open() as stream:
        steps = [int(next(stream)) for line in stream if line.strip() == "ITEM: TIMESTEP"]
    columns = {}
    with tempfile.TemporaryDirectory(prefix="mlip-replay-") as work:
        directory = Path(work)
        for source, suffix in [(args.data, "data"), (args.model, "almtp"), (args.dump, "dump")]:
            (directory / ("input." + suffix)).symlink_to(source.resolve(strict=True))
        columns["reference"] = replay(args, directory, "reference", 1)
        for gpu in ([False, True] if args.gpu else [False]):
            for n in (1, args.ranks):
                name = ("gpu" if gpu else "cpu") + str(n)
                columns[name] = replay(args, directory, name, n, gpu)
        if args.device_list:
            columns["device_list"] = replay(args, directory, "device_list", args.ranks, True, True)

    reference = columns["reference"]
    if not steps or any(len(values) != len(steps) for values in columns.values()):
        raise ValueError("Expected one grade per dump frame, check timesteps and atom IDs")
    if args.csv:
        with args.csv.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["step", *columns])
            writer.writerows(zip(steps, *columns.values()))
    print(f"{len(steps)} frames, maximum reference grade {max(reference):.15g}")
    failed = False
    for name, values in columns.items():
        if name == "reference":
            continue
        errors = [abs(a-b)/max(1.0, abs(a), abs(b)) for a, b in zip(values, reference)]
        worst = max(range(len(steps)), key=errors.__getitem__)
        decisions = [t for t, a, b in zip(steps, values, reference)
                     if (a > args.save) != (b > args.save)
                     or (args.stop > args.save and (a > args.stop) != (b > args.stop))]
        print(f"{name} max scaled difference {errors[worst]:.3g} at step {steps[worst]}, "
              f"{len(decisions)} threshold disagreements")
        if decisions:
            print("First affected steps", *decisions[:10])
        failed |= errors[worst] > args.tolerance or bool(decisions)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
