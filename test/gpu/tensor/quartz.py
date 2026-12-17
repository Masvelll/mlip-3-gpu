#!/usr/bin/env python3
"""Build a deterministic, displaced quartz workload from an orthogonal LAMMPS data file."""
import argparse
from pathlib import Path
import random


def generate(data, output):
    lines = data.read_text().splitlines()
    size = []
    for axis in "xyz":
        lo, hi, *_ = next(line.split() for line in lines if line.endswith(f"{axis}lo {axis}hi"))
        if float(lo) or float(hi) <= 0:
            raise ValueError("Expected 0-based orthogonal cell")
        size.append(float(hi))
    if any("xy xz yz" in line for line in lines):
        raise ValueError("Expected an orthogonal cell")
    start = lines.index("Atoms # atomic") + 2
    atoms = []
    for line in lines[start:start+72]:
        idx, species, x, y, z = line.split()
        if int(idx) != len(atoms)+1 or species not in ("1", "2"):
            raise ValueError("Check IDs and species")
        atoms.append((int(species)-1, float(x), float(y), float(z)))
    if len(atoms) != 72 or sum(r[0] for r in atoms) != 48:
        raise ValueError("Expected 24 Si and 48 O atoms")
    noise = random.Random(4242)
    for name, count, repeats in (("sub4", 1, 1), ("sub96", 96, 3)):
        with (output/(name+".in.cfg")).open("x") as f:
            for _ in range(count):
                print("BEGIN_CFG\n Size\n   ", len(atoms)*repeats, file=f)
                print(" Supercell", file=f)
                print("   ", size[0]*repeats, 0, 0, file=f)
                print("   ", 0, size[1], 0, file=f)
                print("   ", 0, 0, size[2], file=f)
                print(" AtomData: id type cartes_x cartes_y cartes_z", file=f)
                i = 0
                for cell in range(repeats):
                    for species, x, y, z in atoms:
                        i += 1
                        xyz = (x+cell*size[0], y, z)
                        jitter = (f"{v+noise.uniform(-.03,.03):.9f}" for v in xyz)
                        print("   ", i, species, *jitter, file=f)
                print("END_CFG\n", file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.data, args.output)
