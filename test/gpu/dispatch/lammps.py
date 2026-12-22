"""Check moving atoms and force-only calls in the LAMMPS GPU pair style.

Run on one sm_80+ GPU with a CUDA-enabled LAMMPS executable. Optionally
pass --reference to check against a second, unmodified LAMMPS build.
"""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from check import potential


STEPS = (79, 80, 81, 99, 100, 101, 119, 120, 121)


def deck(style, mode):
    settings = "gpu=false" if mode == "cpu" else "gpu=true precision=fp32"
    text = f"""units metal
atom_style atomic
lattice fcc 4.05
region box block 0 5 0 5 0 5
create_box 1 box
create_atoms 1 box
mass 1 26.9815
pair_style {style} load_from=../model.mtp {settings}
pair_coeff * *
neighbor 2 bin
neigh_modify every 20 delay 0 check no
variable side atom "id%2"
group odd variable side
group even subtract all odd
fix first odd move wiggle 0.071 -0.033 0.046 0.053 units box
fix second even move wiggle -0.054 0.047 0.038 0.097 units box
timestep 0.001
thermo 1000
thermo_style custom step pe pxx pyy pzz pxy pxz pyz
thermo_modify norm no format float %.17g
"""
    # Dumping on the same step can request energies or virials. Save
    # per-atom values and write them after the run. Each period is
    # greater than half the run, so no stored sample is overwritten.
    for step in STEPS:
        text += f"fix s{step} all store/state {step} xu yu zu fx fy fz\n"
    text += "run 124\n"
    for step in STEPS:
        fields = " ".join(f"f_s{step}[{j}]" for j in range(1, 7))
        text += f"write_dump all custom frame-{step} id {fields} modify sort id format float %.17g\n"
    return text + "write_dump all custom frame-124 id xu yu zu fx fy fz modify sort id format float %.17g\n"


def read_frame(path):
    rows = path.read_text().split("ITEM: ATOMS ", 1)[1].splitlines()[1:]
    positions, forces = [], []
    for i, row in enumerate(rows, 1):
        atom, *values = map(float, row.split())
        if atom != i or len(values) != 6 or not all(map(math.isfinite, values)):
            raise ValueError(f"{path}: invalid atom {i}")
        positions.extend(values[:3])
        forces.extend(values[3:])
    if len(rows) != 500:
        raise ValueError(f"{path}: incomplete dump")
    return positions, forces


def run(args, root, mode):
    folder = root / mode
    folder.mkdir()
    (folder / "input").write_text(deck(args.style, mode))
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLIP_")}
    env.update(MLIP_CPU_BACKEND="native", MLIP_GPU_CHUNKS="1", MLIP_GPU_INFER_FAST="1",
               MLIP_GPU_LIST_REUSE="1", MLIP_GPU_DEVICE_LIST="1", OMP_NUM_THREADS="1")
    if mode == "disabled":
        env["MLIP_GPU_GRAPH"] = "0"
    binary = args.reference if mode in ("cpu", "release") and args.reference else args.lmp
    command = ["mpiexec", "-n", "1"] if args.mpi else []
    proc = subprocess.run(command + [str(binary.resolve()), "-in", "input"],
                          cwd=folder, env=env, text=True, timeout=180, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)
    log = proc.stdout
    if proc.returncode or re.findall(r"^Neighbor list builds = (\d+)$", log, re.M) != ["6"]:
        raise RuntimeError(f"{mode} failed\n{log}")
    if mode != "cpu":
        if "device neighbor list enabled" not in log or "normalized powers" not in log:
            raise RuntimeError(f"{mode} did not run the requested GPU path\n{log}")
        trials = re.findall(r"^mtpr_cuda: adaptive .*", log, re.M)
        if mode == "auto":
            if (len(trials) != 1 or "chosen," not in trials[0] or " forces," not in trials[0]
                    or "basic12tf+graph=" not in trials[0]):
                raise RuntimeError(f"Expected a force-only L12 trial\n{log}")
            print(trials[0])
        elif trials:
            raise RuntimeError(f"{mode} unexpectedly enabled extra trials\n{log}")
    return {i: read_frame(folder / f"frame-{i}") for i in (*STEPS, 124)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lmp", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--style", choices=("mlip", "mlip/gpu-test"), default="mlip")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        potential(12, root / "model.mtp")
        cpu = run(args, root, "cpu")
        if cpu[79][0] == cpu[80][0] or cpu[79][1] == cpu[80][1]:
            raise RuntimeError("The test requires changing coordinates and forces")
        for mode in (["release"] if args.reference else []) + ["disabled", "auto"]:
            gpu = run(args, root, mode)
            worst = 0.
            for step, (pos, forces) in gpu.items():
                if cpu[step][0] != pos:
                    raise ValueError(f"{mode}: positions differ on step {step}")
                worst = max(worst, max(abs(x-y) for x, y in zip(cpu[step][1], forces)))
            print(f"{mode} maximum force error {worst:.4g} eV/angstrom")
            if worst > 1e-4:
                raise ValueError(f"{mode} exceeds the FP32 test tolerance")


if __name__ == "__main__":
    main()
