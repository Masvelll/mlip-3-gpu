#!/usr/bin/env python3
"""Compare a carbon endpoint at fixed coordinates across precision and MPS settings."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess as sp
import tarfile

import campaign as c
from replicas import run_batch, stop


def periodic_box(dump):
    lines = dump.read_text().splitlines()
    if lines[4] != "ITEM: BOX BOUNDS pp pp pp":
        raise ValueError("Expected an orthogonal periodic box")
    bounds = [tuple(map(float, s.split())) for s in lines[5:8]]
    if any(not math.isfinite(hi-lo) or hi <= lo for lo, hi in bounds):
        raise ValueError("Invalid box length")
    return bounds


def compare(actual, ref, bounds=None):
    xyz, force, pe = actual
    xyz0, force0, pe0 = ref
    if len(xyz) != len(xyz0) or len(force) != len(force0) or len(pe) != len(pe0):
        raise ValueError("Incomplete frame")
    if bounds is None:
        displacement = max(abs(a-b) for a,b in zip(xyz,xyz0))
    else:
        size = [hi-lo for lo,hi in bounds]
        displacement = max(abs(math.remainder(a-b, size[i%3]))
                           for i,(a,b) in enumerate(zip(xyz,xyz0)))
    if displacement > (1e-10 if bounds is not None else 0):
        raise ValueError("Coordinates changed in the frozen calculation")
    diffs = [abs(a-b) for a,b in zip(force,force0)]
    return dict(max_displacement=displacement, max_force_error=max(diffs),
                atom=1+diffs.index(max(diffs))//3,
                energy_error_per_atom=abs(pe[0]-pe0[0])/990,
                max_pressure_error=max(abs(a-b) for a,b in zip(pe[1:],pe0[1:])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("baseline/build/lmp"))
    parser.add_argument("--candidate", type=Path, default=Path("chain2/build/lmp"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--frame", required=True, help="Worker subdirectory inside logs.tar.gz")
    args = parser.parse_args()
    base, candidate = args.binary.resolve(), args.candidate.resolve()
    data = args.work / "frame.data"
    cpu = args.work / "cpu"
    cpu.mkdir()
    with tarfile.open(args.source/"logs.tar.gz") as logs:
        data.write_bytes(logs.extractfile(args.frame + "/cpu/frame.data").read())
        for name in ("forces.dump", "screen"):
            (cpu/name).write_bytes(logs.extractfile(args.frame + "/" + name).read())
    original = c.snapshot(cpu, (cpu/"screen").read_text(), 990, True)
    bounds = periodic_box(cpu/"forces.dump")
    model = c.inputs("c990",False)[0]
    meta = dict(job=os.environ["SLURM_JOB_ID"], gpu=(args.out/"gpu.csv").read_text().splitlines()[1].split(",")[1].strip(),
                source=args.source.name, frame=args.frame, input_sha256=c.digest(data),
                model=c.digest(model), baseline=c.digest(base), candidate=c.digest(candidate), checks=[])
    env = {k:v for k,v in os.environ.items() if not k.startswith("MLIP_")}
    env.update(MLIP_GPU_LIST_REUSE="1", MLIP_GPU_CHUNKS="1")

    def deck(precision, gpu):
        script, _ = c.lammps("c990", precision, 0, 0, cpu=not gpu)
        # Match the CPU reference rebuilt from this frame, including wrapped coordinates.
        start = script.index("pair_style")
        end = script.index("displace_atoms")
        return (f"units metal\natom_style atomic\nboundary p p p\nread_data {data}\n" +
                script[start:end] + script[script.index("velocity all set"):])

    (cpu/"in").write_text(deck("fp64", False))
    with (cpu/"screen").open("w") as screen:
        sp.run([str(base), "-in", "in", "-log", "none"], env=env, cwd=cpu, check=True,
               timeout=90, stdout=screen, stderr=sp.STDOUT)
    ref = c.validate(cpu, 1, True, 990, 0)
    if periodic_box(cpu/"forces.dump") != bounds:
        raise ValueError("Cell changed in the frozen calculation")
    meta["original"] = compare(original, ref, bounds)
    meta["cpu_max_force"] = max(map(abs,ref[1]))
    for precision, variant in (("fp32","shared8tf"), ("fp64","shared8")):
        env["MLIP_GPU_VARIANT"] = variant
        control = None
        for label, exe in (("baseline",base), ("candidate",candidate)):
            for mode in ("ne1", "ne8", "e8"):
                count = int(mode[-1])
                target = args.work / f"{precision}-{label}-{mode}"
                script = args.work / (target.name+".in")
                # Each worker gets the identical, zero-velocity frame.
                script.write_text(deck(precision, True))
                batch = run_batch(exe, script, target, list(range(1,count+1)), count, mode=="e8", env)
                for worker in batch["runs"]:
                    val = c.validate(target/str(worker["seed"]),1,False,990,0)
                    if control is None:
                        control = val
                    row = dict(precision=precision, build=label, mode=mode, **compare(val,ref),
                               vs_ordinary=compare(val,control)["max_force_error"])
                    meta["checks"].append(row)
                print(label, precision, mode, row)
    (args.out/"frame.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    print("FRAME_COMPLETE")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    main()
