#!/usr/bin/env python3
"""Compare grades and LAMMPS observables on identical frames in one MPI allocation."""

import argparse
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mlp", type=Path, help="MPI mlp binary")
parser.add_argument("lmp", type=Path, help="MPI LAMMPS binary with the matching MLIP pair")
parser.add_argument("--gpu", action="store_true", help="require actual CUDA execution")
parser.add_argument("--ranks", type=int, default=2)
parser.add_argument("--timeout", type=int, default=60)
args = parser.parse_args()
assert args.ranks >= 2
launch = shlex.split(os.environ.get("MPIEXEC", "mpiexec"))
example = Path(__file__).resolve().parents[1] / "examples/04.calculate_grade"
temp = tempfile.TemporaryDirectory(prefix="mlip-grade-check-")
work = Path(temp.name)


def run(n, exe, argv, direct=True, stop=False, standalone=False):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MLIP_GPU_TIMING="1",
               MLIP_ACTIVE_DIRECT=str(int(direct or standalone)), MLIP_GPU_DIRECT="1",
               MLIP_LAMMPS_DIRECT=str(int(not standalone)))
    proc = subprocess.run(launch + ["-n", str(n), str(exe.resolve())] + argv, cwd=str(work),
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True, timeout=args.timeout)
    if stop:
        assert proc.returncode and "Breaking threshold exceeded" in proc.stdout, proc.stdout[-2000:]
    elif proc.returncode:
        raise RuntimeError(proc.stdout[-2000:])
    return proc.stdout


shutil.copyfile(str(example / "pot.almtp"), str(work / "nbh.almtp"))
for mode, options in [
        ("cfg", ["--energy_weight=1", "--site_en_weight=0"]),
        ("scaled", ["--energy_weight=2.5", "--site_en_weight=0", "--weight_scaling=1"]),
        ("mixed", ["--energy_weight=1", "--site_en_weight=1"]),
        ("force", ["--energy_weight=0", "--force_weight=1"]),
        ("stress", ["--energy_weight=0", "--stress_weight=1"]),
        ("all", ["--energy_weight=1", "--site_en_weight=1",
                 "--force_weight=1", "--stress_weight=1"])]:
    run(1, args.mlp, ["select", "nbh.almtp", str(example / "train.cfg"),
                      "--save_to=" + mode + ".almtp"] + options)


# A three-species repulsive basis, a bond below its clamped radius, an
# isolated atom and a triclinic box exercise distinct derivative and list paths.
run(1, args.mlp, ["select", str(example.parents[1] / "self-test/PdAg_20g_str.mtp"),
                  str(example / "train.cfg"), "--save_to=repuls.almtp",
                  "--energy_weight=1", "--site_en_weight=1"])


def simulate(mode, ranks, direct=True, slab=False, steps="run 2", threshold=0, stop=0,
             log="stdout", standalone=False, whole=False):
    for path in work.glob("sample.cfg*"):
        path.unlink()
    create = "create_atoms 1 box"
    height = 4
    if slab == "upper":
        # A long vacuum gap leaves rank zero without even ghost atoms.
        height = 20
        create = "region upper block 0 4 0 4 14.1 15.8\ncreate_atoms 1 region upper"
    elif slab:
        create = "region lower block 0 4 0 4 0.1 1.8\ncreate_atoms 1 region lower"
    box = f"region box block 0 4 0 4 0 {height}\ncreate_box 1 box"
    if mode == "repuls":
        box = "region box prism 0 20 0 20 0 20 1.5 0.6 -1 units box\ncreate_box 3 box"
        create = """create_atoms 1 single 6 6 9.5 units box
create_atoms 2 single 7.7 6.1 9.7 units box
create_atoms 3 single 6.5 8.4 9.2 units box
create_atoms 1 single 5.7 5.3 11.8 units box
create_atoms 2 single 15 15 15 units box"""
    gpu = args.gpu and direct
    (work / "in.test").write_text(f"""units metal
atom_style atomic
boundary p p p
processors 1 1 {ranks}
lattice bcc 3.15
{box}
{create}
mass * 95.95
displace_atoms all random 0.02 0.02 0.02 89723
pair_style mlip load_from={mode}.almtp gpu={str(gpu).lower()} extrapolation_control=true log={log} threshold_save={threshold} threshold_break={stop} save_extrapolative_to=sample.cfg{' save_whole_frame=true' if whole else ''}
pair_coeff * *
thermo 1
thermo_style custom step pe pxx pyy pzz pxy pxz pyz
thermo_modify format float %.16g
compute per all pe/atom
dump d all custom 1 atoms.dump id x y z fx fy fz c_per
dump_modify d format float %.17g
fix integrate all nve
timestep 0.0001
{steps}
""")
    out = run(ranks, args.lmp, ["-in", "in.test", "-log", "none"], direct, bool(stop), standalone)
    fused = direct and mode in ("cfg", "scaled", "nbh", "mixed", "repuls")
    assert ("fused EFS and active grade" in out) == fused, out[-2500:]
    if gpu:
        assert ":CPU" not in out and "unavailable (" not in out and ":GPU" in out, out[-2000:]
        if fused:
            assert "MLMTPR_cuda lammps timing" in out, out[-2000:]
            if os.environ.get("MLIP_GPU_DEVICE_LIST") == "1" and not slab:
                assert "device neighbor list enabled" in out, out[-2000:]
    if log != "stdout":
        out = (work / (log + ".0")).read_text()
    grades = [float(g) for g in re.findall(r"Sampling: cfg# \d+\s+grade: (\S+)", out)]
    files = sorted(work.glob("sample.cfg*"))
    samples = [f for path in files for f in path.read_text().split("BEGIN_CFG")[1:]]
    if stop or log != "stdout" or steps != "run 2":
        return grades, samples
    assert len(grades) == 3, out[-2000:]
    thermo = [list(map(float, s.split()[1:])) for s in out.splitlines()
              if re.match(r"^\s*[012]\s+", s) and len(s.split()) == 8
              and all(re.fullmatch(r"[0-9eE+.-]+", v) for v in s.split())]
    assert len(thermo) == 3, thermo
    dumps = []
    for frame in (work / "atoms.dump").read_text().split("ITEM: TIMESTEP")[1:]:
        data = frame.split("ITEM: ATOMS")[1].splitlines()[1:]
        # LAMMPS assigns different IDs for different domain decompositions.
        dumps.append(sorted([float(v) for v in row.split()[1:]] for row in data))
    assert len(dumps) == 3
    sites = {}
    if mode in ("nbh", "mixed", "all", "repuls") and not threshold:
        for path in files:
            first = path.read_text().split("BEGIN_CFG")[1]
            header, *rows = first.split("AtomData:")[1].split(" Feature")[0].splitlines()
            assert "nbh_grades" in header
            for row in rows:
                fields = row.split()
                if fields and "true" not in fields:
                    sites[tuple(fields[2:5])] = float(fields[-1])
        assert len(sites) == len(dumps[0]), (len(sites), len(dumps[0]))
    if mode in ("cfg", "scaled", "mixed", "stress", "all", "repuls") and not threshold:
        assert len(samples) == 3
        for g, frame in zip(grades, samples):
            close(float(re.search(r"MV_grade\s+(\S+)", frame).group(1)), g, 6e-7)
            assert int(frame.split("Size")[1].split()[0]) == len(dumps[0])
    if mode == "nbh" and ranks > 1 and not whole:
        for frame in samples:
            assert "MV_grade_global" in frame
    if whole and ranks > 1 and not threshold:
        # One complete frame per evaluation, in the shared file only.
        assert [path.name for path in files] == ["sample.cfg"], files
        assert len(samples) == 3
        for g, frame in zip(grades, samples):
            close(float(re.search(r"MV_grade\s+(\S+)", frame).group(1)), g, 6e-7)
            assert int(frame.split("Size")[1].split()[0]) == len(dumps[0])
            assert "MV_grade_global" not in frame and "ghost" not in frame
    return grades, thermo, dumps, sites


def close(a, b, atol, rtol=2e-10):
    assert math.isclose(a, b, abs_tol=atol, rel_tol=rtol), (a, b, abs(a-b))


def compare(ref, test):
    for a, b in zip(ref[0], test[0]):
        close(a, b, 2e-9)
    for frame_a, frame_b in zip(ref[1], test[1]):
        for a, b in zip(frame_a, frame_b):
            close(a, b, 2e-7)
    for frame_a, frame_b in zip(ref[2], test[2]):
        assert len(frame_a) == len(frame_b)
        for atom_a, atom_b in zip(frame_a, frame_b):
            for a, b in zip(atom_a, atom_b):
                close(a, b, 2e-10)
    assert ref[3] == test[3]


for mode in ("cfg", "scaled", "nbh", "mixed", "repuls", "force", "stress", "all"):
    ref = simulate(mode, 1, False)
    compare(ref, simulate(mode, 1))
    compare(ref, simulate(mode, args.ranks))
    if mode in ("cfg", "scaled", "mixed"):
        # Also exercise distributed sampling without the combined MD path.
        compare(ref, simulate(mode, args.ranks, False))
    if not args.gpu and mode in ("cfg", "scaled", "nbh", "mixed", "repuls"):
        # Allow batched coefficient gradients, with EFS in a separate call.
        compare(ref, simulate(mode, args.ranks, False, standalone=True))
    print(mode, "PASS, first grade", ref[0][0], flush=True)

for mode in ("cfg", "nbh", "mixed", "force", "stress"):
    compare(simulate(mode, 1, False, slab=True), simulate(mode, args.ranks, slab=True))
    print(mode, "empty rank PASS", flush=True)

for mode in ("cfg", "mixed", "all"):
    ref = simulate(mode, 1, False, slab="upper")
    compare(ref, simulate(mode, args.ranks, slab="upper"))
    if not args.gpu and mode in ("cfg", "mixed"):
        compare(ref, simulate(mode, args.ranks, False, slab="upper", standalone=True))
    print(mode, "empty root PASS", flush=True)

# The last site was previously omitted in mixed grading. The global
# maximum of this fixture exceeds 0.97 on both decompositions.
for n in (1, args.ranks):
    grades, frames = simulate("mixed", n, threshold=0.97, steps="run 1")
    assert len(frames) == len(grades) == 2, (n, grades, len(frames))
    grades, frames = simulate("cfg", n, steps="run 1\nrun 1", log="grades.log")
    assert len(grades) == len(frames) == 4, (grades, len(frames))
    close(grades[1], grades[2], 2e-9)
# The energy projection is split across ranks. All must participate in
# saving the complete frame before stopping at the default thresholds.
for n in (1, args.ranks):
    grades, frames = simulate("cfg", n, threshold=2, stop=11, steps="run 0")
    assert len(grades) == len(frames) == 1 and grades[0] > 11
    assert int(frames[0].split("Size")[1].split()[0]) == 128
    if n == 1:
        expected = grades[0]
    close(grades[0], expected, 2e-9)
print("Configuration save and collective break PASS")

# Only one of the two domains crosses this threshold. All ranks must
# agree to break, after that fragment has been saved.
grades, frames = simulate("nbh", args.ranks, threshold=2.98, stop=3.0, steps="run 0")
assert len(grades) == 1 and frames
if args.ranks == 2:
    assert len(frames) == 1
print("Save, repeated initialization, file logging and collective break PASS")

# save_whole_frame replaces the rank fragments of a site or force state by
# one complete frame. Grades, observables and site grades must not change.
for mode in ("nbh", "force"):
    ref = simulate(mode, 1, False)
    compare(ref, simulate(mode, args.ranks, whole=True))
    compare(ref, simulate(mode, args.ranks, False, whole=True))
    compare(simulate(mode, 1, False, slab=True), simulate(mode, args.ranks, slab=True, whole=True))
    compare(simulate(mode, 1, False, slab="upper"),
            simulate(mode, args.ranks, slab="upper", whole=True))
# Only one domain crosses the threshold. Every rank still contributes its
# atoms to the saved frame, and all ranks stop after it has been written.
grades, frames = simulate("nbh", args.ranks, threshold=2.98, stop=3.0, steps="run 0", whole=True)
assert len(grades) == 1 and len(frames) == 1
assert int(frames[0].split("Size")[1].split()[0]) == 128
close(float(re.search(r"MV_grade\s+(\S+)", frames[0]).group(1)), grades[0], 6e-7)
assert not list(work.glob("sample.cfg.*"))
print("Whole-frame save for site and force states PASS")
