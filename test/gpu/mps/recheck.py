#!/usr/bin/env python3
"""Evaluate the last retained carbon frames on CPU and follow a short NVE segment."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess as sp
import tarfile

from campaign import digest, inputs

def decode(frame):
    lines = frame.splitlines()
    if lines[4] != "ITEM: BOX BOUNDS pp pp pp" or lines[8] != "ITEM: ATOMS id x y z vx vy vz fx fy fz":
        raise ValueError("Unexpected frame format")
    bounds = [tuple(map(float, s.split())) for s in lines[5:8]]
    rows = sorted([list(map(float, s.split())) for s in lines[9:]])
    if len(rows) != 990 or [r[0] for r in rows] != list(range(1,991)):
        raise ValueError("Incomplete trajectory")
    data = ["CPU replay", "", "990 atoms", "1 atom types", ""]
    for (lo, hi), d in zip(bounds, "xyz"):
        data.append(f"{lo:.17g} {hi:.17g} {d}lo {d}hi")
    data += ["", "Masses", "", "1 12.011", "", "Atoms # atomic", ""]
    for i, row in enumerate(rows,1):
        for j,(lo,hi) in enumerate(bounds,1):
            row[j] = lo + (row[j]-lo) % (hi-lo)
        data.append(f"{i} 1 " + " ".join("%.17g" % v for v in row[1:4]))
    data += ["", "Velocities", ""]
    for i, row in enumerate(rows,1):
        data.append(f"{i} " + " ".join("%.17g" % v for v in row[4:7]))
    closest = math.inf
    lengths = [hi-lo for lo,hi in bounds]
    for i, row in enumerate(rows):
        for r in rows[:i]:
            q = 0.
            for j, L in enumerate(lengths,1):
                d = abs(row[j]-r[j])
                q += min(d,L-d)**2
                if q >= closest:
                    break
            closest = min(q,closest)
    return "\n".join(data)+"\n", math.sqrt(closest), [x for r in rows for x in r[7:10]]


def calculate(exe, model, path, frame, dt=1., nve=False):
    path.mkdir()
    (path/"snapshot.data").write_text(frame)
    script = f"""units metal
atom_style atomic
atom_modify map yes
boundary p p p
newton on
read_data snapshot.data
pair_style mlip load_from={model} gpu=false precision=fp64
pair_coeff * *
neighbor 2 bin
neigh_modify every 1 delay 0 check yes one 20000 page 200000
timestep {dt*0.001:.17g}
thermo_style custom step atoms temp pe ke etotal fmax
thermo_modify format float %.17g lost error flush yes
thermo 1
fix integrate all nve
run 0
write_dump all custom out.dump id fx fy fz modify sort id format float %.17g
"""
    if nve:
        script += f"run {round(12/dt)} pre no\n"
    script += 'print "MD_COMPLETE"\n'
    (path/"in").write_text(script)
    with (path/"screen").open("w") as out:
        r = sp.run([str(exe), "-in", "in", "-log", "none"], cwd=path, timeout=90,
                   stdout=out, stderr=sp.STDOUT)
    log = (path/"screen").read_text()
    lost = "ERROR: Lost atoms:" in log
    if not lost and (r.returncode or "MD_COMPLETE" not in log):
        raise RuntimeError(log[-600:])
    thermo = [[float(x) for x in l.split()] for l in log.splitlines() if re.match(r"^\s*\d+\s+990\s+",l)]
    force = [float(v) for line in (path/"out.dump").read_text().splitlines()[9:] for v in line.split()[1:]]
    if len(force)!=2970 or not thermo:
        raise ValueError("Missing results")
    if nve:
        return dict(dt_fs=dt, lost_atoms=lost, last_time_fs=thermo[-1][0]*dt,
                    peak_K=max(row[2] for row in thermo), max_force=max(row[-1] for row in thermo))
    return force, thermo[0][3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("baseline/build/lmp"))
    parser.add_argument("--source", type=Path, required=True, help="Output of --stability --detail")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    rows = [json.loads(l) for l in (args.source/"stability.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["lost"])
    base = "runs/{}-{}/{}".format(row["mode"],row["rep"],row["worker"])
    exe = args.binary.resolve()
    model, _, _, _ = inputs("c990",False)
    summary = dict(source=args.source.name, worker=base, binary=digest(exe), model=digest(model),
                   static=[], nve=[])
    with tarfile.open(args.source/"logs.tar.gz") as tar:
        screen = tar.extractfile(base+"/screen").read().decode()
        pe = {int(l.split()[0]): float(l.split()[3]) for l in screen.splitlines()
              if re.match(r"^\s*\d+\s+990\s+",l)}
        names = sorted((n for n in tar.getnames() if n.startswith(base+"/frame.")),
                       key=lambda n: int(n.split(".")[-1]))
        if len(names) < 3:
            raise ValueError("Insufficient frames")
        for i,name in enumerate(names):
            step = int(name.split(".")[-1])
            raw = tar.extractfile(name).read()
            data, rmin, gpu = decode(raw.decode())
            force, energy = calculate(exe,model,args.out/str(step),data)
            item = dict(step=step, sha256=hashlib.sha256(raw).hexdigest(), rmin_A=rmin,
                        cpu_pe_eV=energy, cpu_max_force=max(map(abs,force)),
                        dE_per_atom=abs(energy-pe[step])/990,
                        dF=max(abs(x-y) for x,y in zip(force,gpu)))
            print("FRAME", item)
            summary["static"].append(item)
            if i in (0, len(names)-4):
                for dt in (1.,.5,.25,.1):
                    sub = args.out/f"{step}-{dt}"
                    test = dict(from_step=step, **calculate(exe,model,sub,data,dt,True))
                    print("NVE", test)
                    summary["nve"].append(test)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("RECHECK_COMPLETE")


if __name__ == "__main__":
    main()
