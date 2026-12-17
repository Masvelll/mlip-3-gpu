#!/usr/bin/env python3
"""Measure full NVE loop times with grading every step and with grading off."""

import argparse
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import tempfile


def measure(args, exe, grade, work, probe=False):
    # The setup file defines the cell, species and masses, before pair_style.
    if args.initial_data:
        setup = "read_data initial.data"
        initialize = ""
    else:
        setup = args.setup.read_text() if args.setup else """lattice fcc 3.65
region box block 0 8 0 8 0 8
create_box 1 box
create_atoms 1 box
mass 1 63.546
"""
        initialize = f"""displace_atoms all random 0.005 0.005 0.005 89723
velocity all create {args.temperature} 4928459 mom yes rot yes dist gaussian
"""
    control = "extrapolation_control=true threshold_save=1e90 threshold_break=0" if grade else ""
    script = f"""units metal
atom_style atomic
boundary p p p
{setup}
pair_style mlip load_from=input.almtp gpu={str(args.gpu).lower()} {control}
pair_coeff * *
neighbor 1.0 bin
neigh_modify delay 0 every 1 check yes
{initialize}
fix int all nve
timestep 0.00025
thermo_style custom step pe pxx pyy pzz pxy pxz pyz
thermo_modify format float %.16g
thermo 100000
"""
    if probe:
        script += "run 0 post no\n"
    else:
        script += "run 14 post no\n" + f"run {args.steps} pre no post no\n" * 3
    (work / "in.bench").write_text(script)
    command = shlex.split(os.environ.get("MPIEXEC", "mpiexec"))
    command += ["-n", str(args.ranks), str(exe.resolve()), "-in", "in.bench", "-log", "none"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MLIP_ACTIVE_DIRECT="1", MLIP_LAMMPS_DIRECT="1", MLIP_GPU_DIRECT="1")
    if probe:
        env["GRADE_ITERS"] = str(args.steps)
    proc = subprocess.run(command, cwd=str(work), env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True, timeout=args.timeout)
    output = proc.stdout
    if proc.returncode or (args.gpu and (":GPU" not in output or ":CPU" in output or "unavailable (" in output)):
        raise RuntimeError(output[-3000:])
    if grade and exe == args.lmp and "fused EFS and active grade" not in output:
        raise RuntimeError("The chosen state or options did not enable fused grading")
    if probe:
        lines = re.findall(r"^PROBE (.+)$", output, re.MULTILINE)
        if len(lines) != 1 or len(lines[0].split()) != 9:
            raise RuntimeError(output[-2000:])
        atoms, value, low, high, *times = lines[0].split()
        if not math.isfinite(float(value)):
            raise RuntimeError(f"Nonfinite initial grade from {exe}")
        print(f"Initial grade {value}, {low} to {high} atoms per rank")
        return list(map(float, times)), int(atoms), float(value)
    loops = re.findall(r"Loop time of (\S+) on .*? for (\d+) steps with (\d+) atoms", output)
    if len(loops) != 4 or any(int(s) != args.steps for _, s, _ in loops[1:]):
        raise RuntimeError(output[-2000:])
    return [float(t)*1000/int(s) for t, s, _ in loops[1:]], int(loops[-1][2]), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lmp", type=Path)
    parser.add_argument("--old", type=Path, help="compare plain and graded MD with a previous LAMMPS build")
    parser.add_argument("--grade-probe", type=Path, help="also time CfgSampling::Grade on CPU")
    parser.add_argument("--old-grade-probe", type=Path, help="compare with a previous CPU grade probe")
    parser.add_argument("--model", type=Path, help="active state for --setup or --initial-data")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--setup", type=Path, help="LAMMPS cell and mass commands with absolute data paths")
    inputs.add_argument("--initial-data", type=Path, help="read fixed LAMMPS atomic data with masses and velocities")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--steps", type=int, default=40, help="steps per timing window")
    parser.add_argument("--temperature", type=float, help="temperature for generated velocities in K (default 500)")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if args.gpu and args.grade_probe:
        parser.error("--grade-probe requires a CPU run")
    if args.old_grade_probe and not args.grade_probe:
        parser.error("--old-grade-probe requires --grade-probe")
    if bool(args.model) != bool(args.setup or args.initial_data):
        parser.error("Provide --model together with --setup or --initial-data")
    if args.initial_data and args.temperature is not None:
        parser.error("--initial-data uses the velocities in the file, so omit --temperature")
    if args.temperature is None:
        args.temperature = 500
    if min(args.ranks, args.steps) < 1:
        parser.error("Choose positive rank and step counts")
    model = args.model or Path(__file__).resolve().parents[2] / "interface-lammps/example/pot.almtp"
    cases = [("graded", args.lmp, True), ("plain", args.lmp, False)]
    if args.old:
        cases = [("old-plain", args.old, False), ("old", args.old, True)] + cases
    if args.old_grade_probe:
        cases.append(("old-standalone", args.old_grade_probe, True))
    if args.grade_probe:
        cases.append(("standalone", args.grade_probe, True))
    with tempfile.TemporaryDirectory(prefix="mlip-bench-") as directory:
        work = Path(directory)
        (work / "input.almtp").symlink_to(model.resolve(strict=True))
        if args.initial_data:
            (work / "initial.data").symlink_to(args.initial_data.resolve(strict=True))
        medians = {}
        grades = {}
        atom_count = None
        for label, exe, grade in cases:
            probe = label.endswith("standalone")
            times, atoms, initial = measure(args, exe, grade, work, probe)
            if initial is not None:
                grades[label] = initial
            if not all(math.isfinite(t) and t > 0 for t in times):
                raise RuntimeError(f"Invalid timing for {label}. Check the output or increase --steps")
            if atom_count is not None and atom_count != atoms:
                raise RuntimeError(f"Atom count changed between runs from {atom_count} to {atoms}")
            atom_count = atoms
            medians[label] = statistics.median(times)
            unit = "ms/call" if probe else "ms/step"
            print(f"{label} {atoms} atoms, median {medians[label]:.5g} {unit}, windows",
                  *(f"{v:.5g}" for v in times), flush=True)
        if args.old:
            print(f"Speedup for plain MD {medians['old-plain']/medians['plain']:.3g}x")
            print(f"Speedup with active grading {medians['old']/medians['graded']:.3g}x")
        if args.old_grade_probe:
            a, b = grades["old-standalone"], grades["standalone"]
            print(f"Speedup for standalone grading {medians['old-standalone']/medians['standalone']:.3g}x")
            print(f"Scaled initial grade difference {abs(a-b)/max(1, abs(a), abs(b)):.3g}")
        print(f"Grading overhead {medians['graded']/medians['plain']-1:.1%}")
        print(f"Estimated extra time for grading {medians['graded']-medians['plain']:.5g} ms/step")


if __name__ == "__main__":
    main()
