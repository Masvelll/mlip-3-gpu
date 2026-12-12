#!/usr/bin/env python3
"""Compare GPU site energies and forces at identical saved MD endpoints."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess as sp
import tarfile

from campaign import digest, inputs


def evaluate(exe, folder, model, atoms, prec, label, reference, tiled_fp64, small=False):
    path = folder / label
    path.mkdir()
    script = f"""units metal
atom_style atomic
atom_modify map yes
boundary p p p
newton on
read_data ../frame.data
pair_style mlip load_from={model} gpu=true precision={prec}
pair_coeff * *
neighbor 1 bin
neigh_modify delay 0 every 1 check yes
compute site all pe/atom
compute sum all reduce sum c_site
compute pc all pressure NULL virial
thermo_style custom step pe c_sum c_pc[1] c_pc[2] c_pc[3] c_pc[4] c_pc[5] c_pc[6]
thermo_modify format float %.17g lost error
run 0
write_dump all custom out.dump id type x y z c_site fx fy fz modify sort id format float %.17g
print "CHECK $(pe:%.17g) $(c_pc[1]:%.17g) $(c_pc[2]:%.17g) $(c_pc[3]:%.17g) $(c_pc[4]:%.17g) $(c_pc[5]:%.17g) $(c_pc[6]:%.17g)"
print "MD_COMPLETE"
"""
    (path / "in").write_text(script)
    env = {k:v for k,v in os.environ.items() if not k.startswith("MLIP_")}
    env.update(MLIP_GPU_CHUNKS="1", MLIP_GPU_VARIANT="global16f" if prec == "fp32" else "global8")
    if small:
        env["MLIP_GPU_VARIANT"] = "sharedtf" if prec == "fp32" else "shared"
    if label == "disabled":
        env["MLIP_GPU_CHAIN_TILE"] = "0"
        if small:
            env["MLIP_GPU_TAB_CAP"] = "1"  # force local powers with unchanged arithmetic
    with (path / "screen").open("w") as screen:
        sp.run([str(exe), "-in", "in", "-log", "none"], env=env, cwd=path, check=True,
               timeout=90, stdout=screen, stderr=sp.STDOUT)
    text = (path / "screen").read_text()
    if not re.search(r"rank 0 -> [^\s:]+:GPU0/1", text) or "MD_COMPLETE" not in text:
        raise ValueError(f"No single GPU run at {path}")
    if re.search(r"^ERROR\b|\bnan\b|\binf\b|fallback|using the CPU|using auto", text, re.I | re.M):
        raise ValueError(f"Bad screen in {path}")
    if label in ("candidate", "disabled"):
        stride = 16 if (prec == "fp32" or tiled_fp64) and label == "candidate" and not small else 1
        if not re.search(r"chain stride %d\b" % stride, text):
            raise ValueError(f"Unexpected layout in {path}")
    values = list(map(float, re.search(r"^CHECK (.+)$", text, re.M)[1].split()))
    coords, energies, forces = [], [], []
    for i, line in enumerate((path / "out.dump").read_text().splitlines()[9:], 1):
        atom, kind, x, y, z, energy, fx, fy, fz = line.split()
        if int(atom) != i:
            raise ValueError("Missing or unsorted atoms")
        coords.append((kind, x, y, z))
        energies.append(float(energy))
        forces.extend(map(float, (fx, fy, fz)))
    if len(energies) != atoms or not all(map(math.isfinite, energies + forces + values)):
        raise ValueError("Bad per-atom data")
    if not math.isclose(math.fsum(energies), values[0], rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError("Site energies do not sum to PE")
    if reference is None:
        return coords, energies, forces, values
    pos, energy, force, total = reference
    if pos != coords:
        raise ValueError("Unmatched input coordinates or species")
    def delta(a, b):
        return max(abs(x-y) for x,y in zip(a,b))
    return dict(max_site_eV=delta(energies, energy), total_eV=abs(total[0] - values[0]),
                max_force_eV_per_A=delta(forces, force), max_pressure_bar=delta(values[1:], total[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("baseline/build/lmp"))
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True, help="logs.tar.gz from --verify-end")
    parser.add_argument("--tiled-fp64", action="store_true", help="Expect FP64 tiles in the candidate")
    parser.add_argument("--small", action="store_true", help="Compare shared kernels on carbon, Al and Si-O L18")
    args = parser.parse_args()
    base, candidate = args.binary.resolve(), args.candidate.resolve()
    print("Binaries", digest(base), digest(candidate))
    with tarfile.open(args.archive) as logs, (args.out / "parity.jsonl").open("w") as out:
        cases = ("c990", "c26730", "al16", "si18") if args.small else ("si24", "si26", "tav28")
        for case in cases:
            model, _, n, _ = inputs(case, False)
            for prec in ("fp32", "fp64"):
                same = args.work / (case + "-" + prec)
                same.mkdir()
                frame = same / "frame.data"
                source = f"runs/{case}-{prec}-ne1.alt-1/0/cpu/frame.data"
                frame.write_bytes(logs.extractfile(source).read())
                ref = evaluate(base, same, model, n, prec, "original", None, args.tiled_fp64, args.small)
                for label in ("repeat", "disabled", "candidate"):
                    exe = base if label == "repeat" else candidate
                    errors = evaluate(exe, same, model, n, prec, label, ref, args.tiled_fp64, args.small)
                    print(case, prec, label, errors)
                    print(json.dumps(dict(case=case, precision=prec, mode=label, atoms=n,
                                          frame_sha256=digest(frame), **errors)), file=out, flush=True)
                    if (errors["max_site_eV"] != 0 or errors["total_eV"] != 0 or
                            errors["max_force_eV_per_A"] > 1e-9 or errors["max_pressure_bar"] > 1e-5):
                        raise ValueError("Discrepancy on identical GPU inputs")
    print("PARITY_COMPLETE")


if __name__ == "__main__":
    main()
