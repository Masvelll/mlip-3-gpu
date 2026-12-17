#!/usr/bin/env python3
"""Check ghost images, list reuse, atom migration and LAMMPS fallback."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess as sp

from campaign import compare, digest, inputs

STEPS = tuple(range(0, 73, 6))


def deck(model, case, gpu, precision):
    # Prescribed motion keeps positions the same on CPU and GPU despite
    # differences in arithmetic. Several atoms cross box and MPI boundaries.
    deform = case == "shear"
    extra = "change_box all triclinic\n" if deform else ""
    if case == "exclude":
        extra += "group subset id 1:12\nneigh_modify exclude group subset subset\n"
    if deform:
        extra += "fix shear all deform 1 xy erate 0.6 x erate 0.15 remap x units box\n"
    script = f"""units metal
atom_style atomic
atom_modify sort 3 0.0 map yes
boundary p p p
newton on
read_data ../cell.data
pair_style mlip load_from={model} gpu={'true' if gpu else 'false'} precision={precision}
pair_coeff * *
neighbor 0.55 bin
neigh_modify delay 0 every 1 check yes
{extra}variable v atom "35.0+0.006*id"
velocity all set v_v -23.1 16.7 units box
timestep 0.001
fix move all nve/noforce
compute site all pe/atom
compute sum all reduce sum c_site
compute pc all pressure NULL virial
thermo 6
thermo_style custom step pe c_sum c_pc[1] c_pc[2] c_pc[3] c_pc[4] c_pc[5] c_pc[6]
thermo_modify format float %.17g lost error
dump frames all custom 6 out.dump id xsu ysu zsu c_site fx fy fz
dump_modify frames sort id format float %.17g
run {STEPS[-1]}
print "MD_COMPLETE"
"""
    if case in ("forces", "raw"):
        # Intermediate dump steps request no energies or virial. Check
        # those forces directly, separately from the all-output test.
        script = script.replace("thermo 6\n", "thermo 72\n").replace("zsu c_site fx", "zsu fx")
    return script


def frames(folder, n, screen, only_forces=False):
    thermo = {}
    for line in screen.splitlines():
        terms = line.split()
        if len(terms) == 9 and terms[0].isdigit():
            thermo[int(terms[0])] = tuple(map(float, terms[1:]))
    if sorted(thermo) != ([0, STEPS[-1]] if only_forces else list(STEPS)):
        raise ValueError(f"Missing thermo output in {folder}")
    chunks = (folder/"out.dump").read_text().split("ITEM: TIMESTEP\n")[1:]
    if len(chunks) != len(STEPS):
        raise ValueError(f"Missing frames in {folder}")
    result = []
    for step, chunk in zip(STEPS, chunks):
        lines = chunk.splitlines()
        if int(lines[0]) != step or int(lines[2]) != n or len(lines) != 8+n:
            raise ValueError(f"Unexpected frame in {folder}")
        xyz, site, forces = [], [], []
        for i, line in enumerate(lines[8:], 1):
            idx, *v = line.split()
            if int(idx) != i or len(v) != (6 if only_forces else 7):
                raise ValueError(f"Bad atom records at step {step}")
            xyz.extend(map(float, v[:3]))
            if not only_forces:
                site.append(float(v[3]))
            forces.extend(map(float, v[-3:]))
        if only_forces:
            if not all(map(math.isfinite, xyz + forces)):
                raise ValueError(f"Bad coordinates or forces in {folder}")
            result.append(((xyz, forces, None), None))
            continue
        values = thermo[step]
        if (not all(math.isfinite(x) for seq in (xyz, site, forces, values) for x in seq)
                or max(abs(values[0]-math.fsum(site)), abs(values[0]-values[1])) > 1e-8):
            raise ValueError(f"Invalid energy or nonfinite data in {folder}")
        result.append(((xyz, forces, values[:1]+values[2:]), site))
    return result


def launch(binary, folder, script, ranks, env):
    folder.mkdir()
    (folder/"in").write_text(script)
    cmd = [str(binary), "-in", "in", "-log", "none"]
    if ranks > 1:
        cmd = ["mpiexec", "-bootstrap", "fork", "-n", str(ranks)] + cmd
    with (folder/"screen").open("w") as log:
        proc = sp.run(cmd, env=env, cwd=folder, timeout=90, stdout=log, stderr=sp.STDOUT)
    text = (folder/"screen").read_text()
    if proc.returncode or "MD_COMPLETE" not in text or re.search(
            r"^ERROR\b|\bnan\b|\binf\b|using the CPU|using auto|Dangerous builds = [1-9]", text, re.I | re.M):
        raise ValueError(f"Bad screen in {folder}\n{text[-1100:]}")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("--reference", "--candidate", "--out"):
        parser.add_argument(key, type=Path, required=True)
    args = parser.parse_args()
    base, candidate, root = args.reference.resolve(), args.candidate.resolve(), args.out.resolve()
    root.mkdir(parents=True)
    model, _, n, setup = inputs("al500", True)
    print(digest(model), " al.mtp")
    clean = {k:v for k,v in os.environ.items() if not k.startswith("MLIP_")}
    launch(base, root/"create", "units metal\natom_style atomic\n" + setup +
           '\ndisplace_atoms all random 0.035 0.035 0.035 92312 units box\n'
           'write_data ../cell.data nocoeff\nprint "MD_COMPLETE"\n', 1, clean)
    for case in ("periodic", "shear", "exclude", "site", "rebuild", "forces", "raw"):
        only_forces = case in ("forces", "raw")
        folder = root/(case+"-cpu")
        text = launch(base, folder, deck(model, case, False, "fp64"), 1, clean)
        reference = frames(folder, n, text, only_forces)
        for prec in ("fp64", "fp32"):
            for ranks in (1, 4):
                folder = root/f"{case}-{prec}-{ranks}"
                env = dict(clean, MLIP_GPU_DEVICE_LIST="0" if case == "raw" else "1", MLIP_GPU_INFER_FAST="1",
                           MLIP_GPU_LIST_REUSE="0" if case == "rebuild" else "1")
                if case == "site":
                    env["MLIP_GPU_KERNEL"] = "site"
                text = launch(candidate, folder, deck(model, case, True, prec), ranks, env)
                device = case not in ("exclude", "site", "raw")
                markers = text.count("mtpr_cuda: device neighbor list enabled")
                builds = int(re.search(r"Neighbor list builds = (\d+)", text)[1])
                mapping = set(re.findall(r"rank (\d+) -> [^\s:]+:GPU(\d+)/(\d+)", text))
                if (mapping != {(str(i), "0", "1") for i in range(ranks)} or builds < 3 or
                        markers != ranks * device or ("fallback" in text) != (case == "site")):
                    raise ValueError(f"Unexpected neighbor list or GPU in {folder}")
                worst = [0.] * (1 if only_forces else 4)
                for (test, site), (ref, sites) in zip(frames(folder, n, text, only_forces), reference):
                    if only_forces:
                        if max(abs(x-y) for x,y in zip(test[0], ref[0])) > 1e-10:
                            raise ValueError(f"Coordinate mismatch in {folder}")
                        peak = max(abs(x-y) for x,y in zip(test[1], ref[1]))
                        if peak > (1e-7 if prec == "fp64" else 1e-3):
                            raise ValueError(f"Force discrepancy {peak} in {folder}")
                        worst[0] = max(worst[0], peak)
                        continue
                    errors = compare("al500", prec, test, ref)["max_errors"]
                    errors.append(max(abs(a-b) for a,b in zip(site, sites)))
                    if errors[-1] > (1e-9 if prec == "fp64" else 1e-5):
                        raise ValueError(f"Site discrepancy {errors} in {folder}")
                    worst = list(map(max, worst, errors))
                print("LIST", json.dumps(dict(case=case, precision=prec, ranks=ranks, frames=len(reference),
                                               device=device, builds=builds, max_errors=worst)))
    print("LIST_COMPLETE")


if __name__ == "__main__":
    main()
