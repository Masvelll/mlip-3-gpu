#!/usr/bin/env python3
"""Measure full NVE loop times with grading every step and with grading off."""

import argparse
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import tempfile


def measure(args, exe, grade, work, probe=False):
    # The setup file defines the cell, species and masses, before pair_style.
    setup = args.setup.read_text() if args.setup else """lattice fcc 3.65
region box block 0 8 0 8 0 8
create_box 1 box
create_atoms 1 box
mass 1 63.546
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
displace_atoms all random 0.005 0.005 0.005 89723
velocity all create {args.temperature} 4928459 mom yes rot yes dist gaussian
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
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MLIP_ACTIVE_DIRECT="1",
               MLIP_LAMMPS_DIRECT="1", MLIP_GPU_DIRECT="1")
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
        print(f"Initial grade {value}, {low} to {high} atoms per rank")
        return list(map(float, times)), int(atoms)
    loops = re.findall(r"Loop time of (\S+) on .*? for (\d+) steps with (\d+) atoms", output)
    if len(loops) != 4 or any(int(s) != args.steps for _, s, _ in loops[1:]):
        raise RuntimeError(output[-2000:])
    return [float(t)*1000/int(s) for t, s, _ in loops[1:]], int(loops[-1][2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lmp", type=Path)
    parser.add_argument("--old", type=Path, help="LAMMPS linked to the previous MLIP")
    parser.add_argument("--grade-probe", type=Path, help="also time CfgSampling::Grade on CPU")
    parser.add_argument("--model", type=Path, help="active state for --setup")
    parser.add_argument("--setup", type=Path, help="LAMMPS cell and mass commands with absolute data paths")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--steps", type=int, default=40, help="steps per timing window")
    parser.add_argument("--temperature", type=float, default=500)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if args.gpu and args.grade_probe:
        parser.error("--grade-probe requires a CPU run")
    if bool(args.model) != bool(args.setup) or min(args.ranks, args.steps) < 1:
        parser.error("Provide --model and --setup together and choose positive rank and step counts")
    model = args.model or Path(__file__).resolve().parents[2] / "interface-lammps/example/pot.almtp"
    cases = [("old", args.old, True)] if args.old else []
    cases += [("graded", args.lmp, True), ("plain", args.lmp, False)]
    if args.grade_probe:
        cases.append(("standalone", args.grade_probe, True))
    with tempfile.TemporaryDirectory(prefix="mlip-bench-") as directory:
        work = Path(directory)
        (work / "input.almtp").symlink_to(model.resolve(strict=True))
        medians = {}
        for label, exe, grade in cases:
            probe = label == "standalone"
            times, atoms = measure(args, exe, grade, work, probe)
            medians[label] = statistics.median(times)
            unit = "ms/call" if probe else "ms/step"
            print(f"{label} {atoms} atoms, median {medians[label]:.5g} {unit}, windows",
                  *(f"{v:.5g}" for v in times), flush=True)
        if args.old:
            print(f"Speedup with active grading {medians['old']/medians['graded']:.3g}x")
        print(f"Grading overhead {medians['graded']/medians['plain']-1:.1%}")
        print(f"Estimated extra time for grading {medians['graded']-medians['plain']:.5g} ms/step")


if __name__ == "__main__":
    main()
