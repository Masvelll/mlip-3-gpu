"""Exercise CUDA inference dispatch with bundled MTP templates and synthetic frames.

Run on an sm_80+ GPU with the serial parity driver, or pass --mpi for
an MPI-enabled driver. The tests check the presence of the right trials,
never a particular timing winner. The coefficients have no physical meaning.
"""
import argparse
import itertools
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[3]


def scratch(mpi):
    # Some Slurm installations clear TMPDIR after *each* MPI step. These
    # inputs and reference frames must survive several launches in one job.
    return tempfile.TemporaryDirectory(prefix=".mlip-dispatch-", dir=str(Path.cwd()) if mpi else None)


def potential(level, output):
    template = (ROOT / "MTP_templates" / f"{level}.almtp").read_text()
    rng = random.Random(8041 + level)

    def field(name):
        return int(re.search(rf"(?m)^\s*{name}\s*=\s*(\d+)", template)[1])

    def coefficients(count):
        return "{" + ", ".join(f"{rng.uniform(-0.2, 0.2):.12g}" for _ in range(count)) + "}"

    radial = "\tradial_coeffs\n\t\t0-0\n"
    radial += "".join("\t\t\t" + coefficients(field("radial_basis_size")) + "\n"
                      for _ in range(field("radial_funcs_count")))
    template = template.replace("species_count =", "scaling = 0.01\nspecies_count =", 1)
    template = re.sub(r"(?m)^[ \t]*(?=alpha_moments_count )", lambda _: radial, template, count=1)
    output.write_text(template.rstrip() + "\nspecies_coeffs = {0.01}\nmoment_coeffs = " +
                      coefficients(field("alpha_scalar_moments")) + "\n")


def frames(output):
    # 320 sites allow the 8-call tuning window to finish without requiring
    # large cells, and 16 frames leave >=8 CalcEFS calls even on smaller GPUs
    # (<=40 SMs, e.g. RTX 3060) where 320 sites also trigger first-stage tuning.
    # Vary all positions on subsequent evaluations as well.
    rng = random.Random(20018)
    cells = (4, 4, 5)
    basis = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
    with output.open("w") as f:
        for _ in range(16):
            print("BEGIN_CFG\n Size\n 320\n SuperCell", file=f)
            for i, size in enumerate(cells):
                print(" ", *(size*4.05 if i == j else 0 for j in range(3)), file=f)
            print(" AtomData: id type cartes_x cartes_y cartes_z", file=f)
            grid = itertools.product(*map(range, cells))
            for n, (xyz, delta) in enumerate(itertools.product(grid, basis), 1):
                print(n, 0, *(4.05*(x + dx) + rng.uniform(-.05, .05)
                              for x, dx in zip(xyz, delta)), file=f)
            print("END_CFG", file=f)


def check(args, base, label, level, fp32, trial, **settings):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLIP_")}
    env.update(MLIP_GPU_CHUNKS="1", MLIP_GPU_LIST_REUSE="1")
    env.update({"MLIP_GPU_" + key: value for key, value in settings.items()})
    cmd = ["mpiexec", "-n", "1"] if args.mpi else []
    cmd += [str(args.parity.resolve()), str(base / f"{level}.mtp"), str(base / "frames.cfg")]
    cmd += ["1e-4", "fp32"] if fp32 else ["1e-9"]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=180, env=env)
    out = result.stdout
    chosen = re.findall(r"mtpr_cuda: adaptive (\S+) chosen, .*? full, (.+)", out)
    # Each repeated input has both direct CalcEFS and raw LAMMPS lists.
    valid = (len(chosen) == 2 and all(trial in details for _, details in chosen)
             if trial else "mtpr_cuda: adaptive" not in out)
    if settings.get("VARIANT") == "basic12f":
        valid = valid and "basic12f requires the canonical" in out
    if (result.returncode or "GPU PARITY PASS" not in out or "using the CPU" in out or
            "adaptive validation failed" in out or not valid):
        raise RuntimeError(f"{label} failed, expected trial {trial!r}\n{out}")
    print(label, ",".join(path for path, _ in chosen) or "bypass",
          next(line for line in out.splitlines() if "GPU PARITY PASS" in line), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parity", type=Path)
    parser.add_argument("--mpi", action="store_true")
    hardware = parser.add_mutually_exclusive_group()
    hardware.add_argument("--legacy", action="store_true", help="require bypass on a pre-sm_80 GPU")
    hardware.add_argument("--sm90", action="store_true", help="also check the extra sm_90 launch shapes")
    hardware.add_argument("--sm80", action="store_true", help="also check the extra sm_80 launch shapes")
    hardware.add_argument("--sm89", action="store_true", help="also check the extra sm_89 launch shapes")
    args = parser.parse_args()
    with scratch(args.mpi) as tmp:
        base = Path(tmp)
        frames(base / "frames.cfg")
        for level in (12, 16, 20, 24):
            potential(level, base / f"{level}.mtp")
        graph = None if args.legacy else "graph="
        basic = None if args.legacy else ("basic12tf-64+graph=" if args.sm90 else "basic12tf+graph=")
        check(args, base, "basic", 12, True, basic)
        check(args, base, "hybrid", 20, False, graph)
        check(args, base, "warp", 24, True, graph, INFER_FAST="0")
        check(args, base, "no-long-rows", 16, False, None)
        check(args, base, "fp32-plain", 12, True, None, INFER_FAST="0")
        check(args, base, "layout-override", 20, False, None, CHAIN_SORT="1")
        check(args, base, "disabled", 20, False, None, GRAPH="0")
        check(args, base, "tiny-chunks", 20, False, None, CHUNKS="16")
        # A graph with unchanged dimensions but reordered basis tuples
        # must never enter a canonical specialization, even when requested.
        original = (base / "12.mtp").read_text()
        xy = "{0, 1, 0, 0}, {0, 0, 1, 0}"
        if original.count(xy) != 1:
            raise ValueError("Unexpected L12 basic moment layout")
        (base / "permuted.mtp").write_text(original.replace(xy, "{0, 0, 1, 0}, {0, 1, 0, 0}"))
        (base / "repulsive.mtp").write_text(original.replace("RBChebyshev", "RBChebyshev_repuls", 1))
        check(args, base, "permuted", "permuted", True, None, INFER_FAST="1")
        check(args, base, "forced-permuted", "permuted", True, None, INFER_FAST="1", VARIANT="basic12f")
        check(args, base, "repulsive", "repulsive", True, None, INFER_FAST="1")
        check(args, base, "release-fp32", 24, True, None, INFER_FAST="0", GRAPH="0")
        check(args, base, "block-override", 12, True, None, TPB="128", INFER_FAST="1")
        if args.sm90:
            for level in (22, 26, 28):
                potential(level, base / f"{level}.mtp")
            check(args, base, "small-tiled", 20, True, "shared-256=", INFER_FAST="1")
            check(args, base, "mid-tiled", 22, True, "shared-256=", INFER_FAST="1")
            check(args, base, "tiled-single", 24, True, "shared-256=", INFER_FAST="1")
            check(args, base, "tiled-double", 24, False, "shared-256=")
            check(args, base, "tiled-512-single", 26, True, "shared-512=", INFER_FAST="1")
            check(args, base, "tiled-512-double", 26, False, "shared-512=")
            check(args, base, "plain-mid", 22, True, "shared-256=", INFER_FAST="0")
            check(args, base, "plain-512", 26, True, "shared-512=", INFER_FAST="0")
            check(args, base, "plain-small", 20, True, "shared-256=", INFER_FAST="0")
            check(args, base, "wide-tiled", 28, True, "shared-1024=", INFER_FAST="1")
            check(args, base, "global-tiled", 28, False, "global-512=")
            check(args, base, "large-fp32", 28, True, None, INFER_FAST="0")
        if args.sm80 or args.sm89:
            for level in (22, 26):
                potential(level, base / f"{level}.mtp")
        if args.sm80:
            check(args, base, "plain-mid", 22, True, "shared-256=", INFER_FAST="0")
            check(args, base, "plain-wide", 24, True, "shared-512=", INFER_FAST="0")
            check(args, base, "plain-global", 26, True, "global-384=", INFER_FAST="0")
            check(args, base, "fast-unchanged", 26, True, None)
        if args.sm89:
            check(args, base, "plain-small", 20, True, "shared-384=", INFER_FAST="0")
            check(args, base, "plain-mid", 22, True, "shared-512=", INFER_FAST="0")
            check(args, base, "plain-global", 26, True, "global-384=", INFER_FAST="0")
            check(args, base, "fast-unchanged", 26, True, None)


if __name__ == "__main__":
    main()
