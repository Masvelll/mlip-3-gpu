#!/usr/bin/env python3
"""Check campaign coverage, timings, MPS attachments and CPU errors before aggregating."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
from statistics import median
import tarfile

from campaign import CASES


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def option(cmd, key, default=""):
    return cmd[cmd.index(key)+1] if key in cmd else default


def decode(mode):
    label, *knobs = mode.split(".")
    match = re.fullmatch(r"(n?)([ep])([1248]|16)", label)
    require(match, mode)
    n = int(match[3])
    return not match[1], n if match[2] == "p" else 1, n if match[2] == "e" else 1, tuple(knobs)


def identity(folder):
    meta = json.loads((folder / "meta.json").read_text())
    job = meta["job"]
    require(folder.name.split("-")[0] == job, "Inconsistent job identity")
    root = folder.parent.parent
    log, = root.glob("*-" + job + ".out")
    require("CAMPAIGN_COMPLETE" in log.read_text().splitlines(), f"Incomplete job {job}")
    gpu, = list(csv.reader(meta["gpu"].splitlines()[1:], skipinitialspace=True))
    cmd = meta["cmd"]
    desc = dict(job=job, gpu=gpu[1], driver=gpu[3], args=" ".join(cmd[5:]))
    desc["runner"] = Path(cmd[0]).name
    if "seeds" in meta:
        desc["seeds"] = meta["seeds"]
        desc["modes"] = meta["modes"]
    for path in sorted(folder.glob("*.py")):
        desc[path.name] = checksum(path)
    for name in ("run.sbatch", "timings.jsonl", "checks.jsonl", "batches.jsonl", "logs.tar.gz"):
        if (folder / name).is_file():
            desc[name] = checksum(folder / name)
    inputs = {}
    for filename, sha in meta["sha256"].items():
        p = Path(filename)
        if p.name == "lmp":
            name = p.parents[1].name
            build = root / name / "build"
            ids = {line.split()[1]: line.split()[0]
                   for line in (build / "identities.sha256").read_text().splitlines()}
            require(ids["build/lmp"] == sha, f"Wrong executable in {job}")
            inputs[name + "/lmp"] = sha
            inputs[name + "/mtpr_cuda.cu"] = ids["src/gpu/mtpr_cuda.cu"]
            if "src/gpu/mtpr_chain.h" in ids:
                inputs[name + "/mtpr_chain.h"] = ids["src/gpu/mtpr_chain.h"]
            inputs[name + "/config.mk"] = ids["make/config.mk"]
            inputs[name + "/objects"] = checksum(build / "lammps_objects.sha256")
        else:
            inputs[p.name] = sha
    return meta, desc, inputs


def timing(stats, case, prec, mode, atoms, steps, count, mps, ranks, replicas,
           walls, loops, latency, build, memory=None, skew=None):
    total = steps * count
    rates = [total / w for w in walls]
    return dict(job=stats["job"], gpu=stats["gpu"], build=build, case=case, precision=prec, mode=mode, atoms=atoms,
                steps=steps, seeds=count, mps=int(mps), ranks=ranks, simultaneous=replicas,
                repeats=len(walls), median_wall_s=round(median(walls), 6),
                median_aggregate_sps=round(median(rates), 5),
                min_sps=round(min(rates), 5), max_sps=round(max(rates), 5),
                single_loop_sps=round(median(total / s for s in loops), 5) if loops else "",
                median_latency_s=round(median(latency), 6),
                max_snapshot_MiB=memory if memory is not None else "",
                max_skew_ms=round(skew, 3) if skew is not None else "",
                wall_s_by_repeat="|".join(f"{w:.6f}" for w in walls),
                loop_s_by_repeat="|".join(f"{t:.8f}" for t in loops))


def build_name(cmd, mode):
    alt = "alt" in mode.split(".")
    key = "--candidate" if alt else "--binary"
    default = "candidate/build/lmp" if alt else "baseline/build/lmp"
    exe = Path(option(cmd, key, default))
    return exe.parent.parent.name if exe.parent.name == "build" else exe.name


def check_wave(row, steps, verify):
    label = (row["case"], row["precision"], row["mode"], row["rep"])
    mps, ranks, replicas, _ = decode(row["mode"])
    require((row["mps"], row["ranks"], row["replicas"]) == (mps, ranks, replicas), label)
    require(len(row["pids"]) == len(set(row["pids"])) == replicas*ranks, label)
    require(row["clients"] == (row["pids"] if mps else []), label)
    runs = row["runs"]
    require(len(runs) == replicas and row["steps"] == steps, label)
    wall = (max(r["end_ns"] for r in runs) - min(r["start_ns"] for r in runs)) / 1e9
    require(math.isclose(wall, row["wall_s"]) and wall > 0, label)
    require(math.isclose(row["aggregate_sps"], steps*replicas / wall), label)
    require(math.isclose(row["loop_sps"], steps / max(r["seconds"] for r in runs)), label)
    for r in runs:
        require(0 < r["seconds"] <= (r["end_ns"] - r["start_ns"]) / 1e9 + .002, label)
        require(("end_check" in r) == verify, label)
        if verify:
            require(r["end_check"]["atoms"] == row["atoms"], label)


def warm(folder, meta, desc):
    cmd = meta["cmd"]
    cases = option(cmd, "--cases", "c990,al16").split(",")
    precs = option(cmd, "--precisions", "fp32").split(",")
    modes = option(cmd, "--modes", "ne1,ne2,np2,e1,e2,e4,e8,p2,p4,p8").split(",")
    repeats = int(option(cmd, "--repeats", "1"))
    seeds = int(option(cmd, "--seeds", "0"))
    scale = float(option(cmd, "--scale", "1"))
    rows = read_rows(folder / "timings.jsonl")
    checks = read_rows(folder / "checks.jsonl")
    key = lambda r: (r["case"], r["precision"], r["mode"])
    checked = {(c, p, decode(m)[:2], decode(m)[3]) for c,p,m in itertools.product(cases, precs, modes)}
    actual = {(c, p, decode(m)[:2], decode(m)[3]) for c,p,m in map(key, checks)}
    require(checked == actual and len(checks) == len(actual), "Static check coverage")
    errors = defaultdict(list)
    for check in checks:
        errors[check["case"], check["precision"], "static"].append(check)
    groups = defaultdict(dict)
    for row in rows:
        k = key(row)
        check_wave(row, max(10, round(CASES[k[0]][1] * scale)), "--verify-end" in cmd)
        index = row["rep"], row.get("first", 0)
        require(index not in groups[k], ("Duplicate", k, index))
        groups[k][index] = row
        for r in row["runs"]:
            if "end_check" in r:
                errors[k[0], k[1], "end"].append(r["end_check"])
    require(set(groups) == set(itertools.product(cases, precs, modes)), "Missing modes")
    summary = []
    for (c,p,m), group in groups.items():
        enabled, ranks, replicas, _ = decode(m)
        count = seeds or replicas
        starts = range(0, count, replicas)
        reps = range(1, repeats + 1)
        require(count % replicas == 0 and set(group) == set(itertools.product(reps, starts)), (c,p,m))
        walls = [sum(group[i, j]["wall_s"] for j in starts) for i in reps]
        loops = [sum(group[i, j]["runs"][0]["seconds"] for j in starts) for i in reps] if replicas == 1 else []
        samples = list(group.values())
        atoms, = {r["atoms"] for r in samples}
        steps, = {r["steps"] for r in samples}
        summary.append(timing(desc, c, p, m, atoms, steps, count, enabled, ranks, replicas,
                              walls, loops, [v["seconds"] for r in samples for v in r["runs"]],
                              build_name(cmd, m),
                              max(int(r["memory_mib"]) for r in samples),
                              max(r["skew_ms"] for r in samples)))
    desc.update(waves=len(rows), trajectories=sum(r["replicas"] for r in rows),
                attached_pids=sum(len(r["clients"]) for r in rows))
    return summary, errors, [pid for r in rows for pid in r["clients"]]


def cold(folder, meta, desc):
    rows = read_rows(folder / "batches.jsonl")
    reps = range(1, meta["repeats"] + 1)
    count = len(meta["seeds"])
    index = {(r["mode"], r["rep"]): r for r in rows}
    require(len(index) == len(rows) == len(meta["modes"]) * len(reps), "Incomplete cold batch")
    summary, clients = [], []
    for mode, jobs, variant in meta["modes"]:
        walls, latency = [], []
        enabled = jobs > 1 and mode != "plain8"
        for i in reps:
            row = index[mode, i]
            require((row["jobs"], row["mps"], row["variant"]) == (jobs, enabled, variant), mode)
            require([v["seed"] for v in row["runs"]] == meta["seeds"], mode)
            require(row["steps"] == meta["steps"]
                    and math.isclose(row["sps"], count * row["steps"] / row["wall_s"]), mode)
            walls.append(row["wall_s"])
            for v in row["runs"]:
                require(0 <= v["start_s"] < v["end_s"] <= row["wall_s"], mode)
                require(0 < v["loop_s"] <= v["end_s"] - v["start_s"], mode)
                latency.append(v["end_s"] - v["start_s"])
                if row["mps"]:
                    clients.append(v["pid"])
        summary.append(timing(desc, "c990", meta.get("precision", "fp32"), mode, 990, meta["steps"], count,
                              enabled, 1, jobs, walls, [], latency, build_name(meta["cmd"], mode)))
    desc.update(batches=len(rows), trajectories=len(rows)*count, attached_pids=len(clients))
    return summary, {}, clients


def audit_logs(folder, clients):
    attached = set()
    screens = 0
    with tarfile.open(folder / "logs.tar.gz", mode="r|gz") as logs:
        for member in logs:
            if member.isfile() and member.name.endswith("/server.log"):
                data = logs.extractfile(member).read()
                attached.update(map(int, re.findall(rb"Status of client \{PID: (\d+), [^}]*\} is ACTIVE", data)))
            if member.isfile() and member.name.endswith("/screen"):
                data = logs.extractfile(member).read()
                require(b"MD_COMPLETE" in data and b"using auto" not in data, member.name)
                require(not re.search(rb"^ERROR\b|\bnan\b|\binf\b|fallback|using the CPU", data, re.I | re.M),
                        member.name)
                require(not any(map(int, re.findall(rb"Dangerous builds = (\d+)", data))), member.name)
                screens += 1
    require(set(clients) <= attached, "MPS logs missing PIDs")
    return screens


def accuracy(job, errors):
    for (c,p,kind), checks in sorted(errors.items()):
        max_errors = [0.0]*3
        fraction = 0.
        for r in checks:
            require(len(r["max_errors"]) == len(r["limits"]) == 3, kind)
            for i,(v,lim) in enumerate(zip(r["max_errors"], r["limits"])):
                require(0 <= v <= lim and math.isfinite(lim) and lim > 0, (job,c,p,kind,v,lim))
                fraction = max(fraction, v / lim)
                max_errors[i] = max(max_errors[i], v)
        yield dict(job=job, case=c, precision=p, frame=kind, checks=len(checks),
                   atoms=checks[0]["atoms"], energy_eV_per_atom="%.8g" % max_errors[0],
                   force_eV_per_A="%.8g" % max_errors[1], pressure_bar="%.8g" % max_errors[2],
                   largest_fraction_of_limit="%.6g" % fraction)


def parity(folder, job, audit):
    log, = folder.parent.parent.glob("*-" + job + ".out")
    text = log.read_text()
    require("PARITY_COMPLETE" in text.splitlines(), "Unfinished parity check")
    base, candidate = re.search(r"^Binaries (\w+) (\w+)$", text, re.M).groups()
    gpu, = list(csv.reader((folder / "gpu.csv").read_text().splitlines()[1:], skipinitialspace=True))
    desc = dict(job=job, gpu=gpu[1], driver=gpu[3], original=base, candidate=candidate,
                site=folder.parent.parent.name, script=checksum(folder / "parity.py"),
                archive=checksum(folder / "logs.tar.gz"), comparison=checksum(folder / "parity.jsonl"))
    rows = read_rows(folder / "parity.jsonl")
    expected = set(itertools.product(("si24", "si26", "tav28"), ("fp32", "fp64"),
                                     ("repeat", "disabled", "candidate")))
    require(len(rows) == len(expected), "Wrong number of comparisons")
    frames = {}
    for r in rows:
        key = r["case"], r["precision"]
        expected.remove(key + (r["mode"],))
        require(frames.setdefault(key, r["frame_sha256"]) == r["frame_sha256"], "Frame mismatch")
        require(r["max_site_eV"] == r["total_eV"] == 0 and
                0 <= r["max_force_eV_per_A"] <= 1e-9 and 0 <= r["max_pressure_bar"] <= 1e-5, r)
    if audit:
        desc["screens"] = audit_logs(folder, [])
        require(desc["screens"] == 24, "Missing parity screens")
    return desc, [dict(job=job, **r) for r in rows]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", help="Completed results/<job>-0 folders")
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--audit-logs", action="store_true", help="Check all archived screens and MPS logs")
    args = parser.parse_args()
    performance, errors, jobs, inputs, same_frames = [], [], {}, {}, []
    for folder in sorted(args.folders, key=lambda x: int(x.name.split("-")[0])):
        try:
            if (folder / "parity.jsonl").is_file():
                job = folder.name.split("-")[0]
                require(job not in jobs, f"Duplicate job {job}")
                jobs[job], rows = parity(folder, job, args.audit_logs)
                same_frames.extend(rows)
                continue
            meta, desc, files = identity(folder)
            job = desc["job"]
            require(job not in jobs, f"Duplicate job {job}")
            summarize = cold if "seeds" in meta else warm
            data, checks, clients = summarize(folder, meta, desc)
            if args.audit_logs:
                screens = audit_logs(folder, clients)
                require(screens >= desc["trajectories"], "Too few archived LAMMPS screens")
                desc["screens"] = screens
            performance.extend(data)
            errors.extend(accuracy(job, checks))
            # Keep identifying hashes, omitting absolute paths and GPU UUIDs.
            for k, sha in files.items():
                stem = folder.parent.parent.name + "/" + k
                if k == "c990.in":
                    stem = job + "/" + k
                require(inputs.setdefault(stem, sha) == sha, f"Conflicting input {stem}")
            desc["files"] = sorted(files)
            desc["site"] = folder.parent.parent.name
            jobs[job] = desc
        except Exception as exc:
            raise ValueError(f"{folder} failed validation") from exc
    args.dest.mkdir(parents=True, exist_ok=True)
    if performance:
        write_csv(args.dest / "performance.csv", performance)
    if errors:
        write_csv(args.dest / "accuracy.csv", errors)
    if same_frames:
        write_csv(args.dest / "parity.csv", same_frames)
    manifest = dict(jobs=jobs, sha256=inputs)
    (args.dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    counts = Counter()
    for r in errors:
        counts[r["frame"]] += r["checks"]
    print(len(jobs), "jobs,", len(performance), "comparisons,", dict(counts), "CPU checks")


if __name__ == "__main__":
    main()
