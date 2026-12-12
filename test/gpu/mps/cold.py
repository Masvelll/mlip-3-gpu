#!/usr/bin/env python3
"""Time the complete eight-seed carbon workload with the production launcher."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import sys

from campaign import digest, inputs, lammps
from replicas import run_batch, stop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("baseline/build/lmp"))
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--variant", help="Fixed variant (shared8tf for fp32, shared8 for fp64)")
    parser.add_argument("--controls", action="store_true",
                        help="Fix the kernel and include two clients and eight without MPS")
    args = parser.parse_args()
    if args.repeats < 1 or args.steps < 1:
        parser.error("Use positive repeat and step counts")
    if not args.variant:
        args.variant = "shared8tf" if args.precision == "fp32" else "shared8"
    if args.variant.endswith("f") != (args.precision == "fp32"):
        parser.error("Use a kernel variant of the requested precision")
    model, data, n, _ = inputs("c990", False)
    seeds = list(range(20261112, 20261120))
    modes = [("serial", 1, None), ("auto8", 8, None), ("fixed4", 4, args.variant),
             ("fixed8", 8, args.variant), ("fixed1", 1, args.variant)]
    if args.controls:
        modes = [(f"fixed{n}", n, args.variant) for n in (1, 2, 4, 8)]
        modes.append(("plain8", 8, args.variant))
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLIP_")}
    env.update(MLIP_GPU_LIST_REUSE="1", MLIP_GPU_CHUNKS="1")
    deck = args.out / "c990.in"
    script, _ = lammps("c990", args.precision, args.steps, 0)
    script = script[:script.index("run 1000\n")].replace("create 3000 20261112 ", "create 3000 ${seed} ")
    deck.write_text(script + f'run {args.steps}\nprint "MD_COMPLETE"\n')
    files = [args.binary.resolve(), model, data, deck]
    meta = dict(job=os.environ["SLURM_JOB_ID"], gpu=(args.out / "gpu.csv").read_text(),
                cmd=sys.argv, seeds=seeds, modes=modes, repeats=args.repeats, steps=args.steps,
                precision=args.precision,
                sha256={str(k): digest(k) for k in files})
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for rep in range(1, args.repeats + 1):
        for mode, jobs, variant in (modes if rep % 2 else modes[::-1]):
            runenv = dict(env)
            if variant:
                runenv["MLIP_GPU_VARIANT"] = variant
            folder = args.work / f"{mode}-{rep}"
            batch = run_batch(args.binary, deck, folder, seeds, jobs, jobs > 1 and mode != "plain8", runenv)
            for row in batch["runs"]:
                text = (folder / str(row["seed"]) / "screen").read_text()
                loops = re.findall(r"Loop time of ([\d.eE+-]+) on 1 procs for (\d+) steps with (\d+) atoms", text)
                if (len(loops) != 1 or list(map(int, loops[0][1:])) != [args.steps, n]
                        or "MD_COMPLETE" not in text or "Dangerous builds = 0" not in text
                        or "using auto" in text):
                    raise ValueError(f"Bad cold run in {folder}")
                row["loop_s"] = float(loops[0][0])
            throughput = len(seeds) * args.steps / batch["wall_s"]
            with (args.out / "batches.jsonl").open("a") as out:
                print(json.dumps(dict(batch, mode=mode, rep=rep, steps=args.steps,
                                      variant=variant, sps=throughput)), file=out)
            print(f"BATCH {rep} {mode} {batch['wall_s']:.3f} s {throughput:.2f} steps/s")
    print("CAMPAIGN_COMPLETE")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    main()
