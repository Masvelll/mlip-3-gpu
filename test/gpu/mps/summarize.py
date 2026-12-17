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

from campaign import CASES, inputs
from cold import energy_trace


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
            for source, value in ids.items():
                if source.endswith((".h", ".cpp")):
                    inputs[name + "/" + Path(source).name] = value
            inputs[name + "/config.mk"] = ids["make/config.mk"]
            inputs[name + "/objects"] = checksum(build / "lammps_objects.sha256")
        else:
            inputs[p.name] = sha
    return meta, desc, inputs


def timing(stats, case, prec, mode, atoms, steps, count, mps, ranks, replicas,
           walls, loops, latency, build, memory=None, skew=None, runs=None):
    total = steps * count
    rates = [total / w for w in walls]
    runs = runs or []
    kernels = Counter(name for v in runs for name in v["kernels"])
    def phase(key):
        samples = [v["phases"][key] for v in runs if key in v["phases"]]
        return round(median(samples), 3) if samples else ""

    return dict(job=stats["job"], gpu=stats["gpu"], build=build, case=case, precision=prec, mode=mode, atoms=atoms,
                steps=steps, dt_fs=float(option(stats["args"].split(), "--timestep-fs", "1")),
                seeds=count, mps=int(mps), ranks=ranks, simultaneous=replicas,
                repeats=len(walls), median_wall_s=round(median(walls), 6),
                median_aggregate_sps=round(median(rates), 5),
                min_sps=round(min(rates), 5), max_sps=round(max(rates), 5),
                single_loop_sps=round(median(total / s for s in loops), 5) if loops else "",
                median_latency_s=round(median(latency), 6),
                max_snapshot_MiB=memory if memory is not None else "",
                max_skew_ms=round(skew, 3) if skew is not None else "",
                pair_pct=phase("Pair"), neigh_pct=phase("Neigh"), comm_pct=phase("Comm"),
                neighbor_builds=median(v["neighbor_builds"] for v in runs) if runs else "",
                auto_selections="|".join(f"{k}={v}" for k,v in sorted(kernels.items())),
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
        require(check["atoms"] == inputs(check["case"], True)[2], "Incorrect static cell")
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
        base = CASES[c][0]
        cells = int(option(cmd, "--cells", str(base)))
        require(atoms*base**3 == inputs(c, False)[2]*cells**3, "Incorrect trajectory cell")
        steps, = {r["steps"] for r in samples}
        summary.append(timing(desc, c, p, m, atoms, steps, count, enabled, ranks, replicas,
                              walls, loops, [v["seconds"] for r in samples for v in r["runs"]],
                              build_name(cmd, m),
                              max(int(r["memory_mib"]) for r in samples),
                              max(r["skew_ms"] for r in samples),
                              runs=[v for r in samples for v in r["runs"]]))
    desc.update(waves=len(rows), trajectories=sum(r["replicas"] for r in rows),
                attached_pids=sum(len(r["clients"]) for r in rows),
                static_checks=len(checks), endpoint_checks=sum(len(v) for (c,p,k),v in errors.items() if k=="end"))
    return summary, errors, [pid for r in rows for pid in r["clients"]]


def power_row(row, job, gpu):
    s = row["gpu"]
    require(s["source"] in ("sampled", "counter") and s["samples"] >= 2, "GPU samples")
    require(0 < s["joules"] and math.isfinite(s["joules"]) and
            row["wall_s"] <= s["window_s"] and 0 <= s["gpu_pct"] <= 100.0001 and
            s["max_used_MiB"] > 0 and math.isfinite(s["max_used_MiB"]) and
            math.isclose(s["watts"]*s["window_s"], s["joules"]), "Invalid power measurement")
    return dict(job=job, gpu=gpu, mode=row["mode"], rep=row["rep"], wall_s=row["wall_s"],
                steps=len(row["runs"])*row["steps"], **s)


def cold(folder, meta, desc, telemetry, traces):
    rows = read_rows(folder / "batches.jsonl")
    reps = range(1, meta["repeats"] + 1)
    count = len(meta["seeds"])
    case = meta.get("case", "c990")
    atoms = inputs(case, False)[2]
    cmd = meta["cmd"]
    nve = option(cmd, "--nve-case")
    errors = defaultdict(list)
    if nve:
        require(nve == case and count == int(option(cmd, "--count", "4")), case)
        require(meta["seeds"] == list(range(4928459, 4928459 + count)), "Unexpected NVE seeds")
        if "--cells" in cmd:
            atoms = (72 if case.startswith("quartz") else 128 if case == "tav28" else 64) * int(option(cmd, "--cells"))**3
        dt = float(option(cmd, "--timestep-fs", "1"))
        period = int(option(cmd, "--sample-every", "20"))
        require(dt > 0 and math.isfinite(dt) and 0 < period < meta["steps"], case)
    require(meta.get("atoms", 990) == atoms, "Incorrect cold batch cell")
    index = {(r["mode"], r["rep"]): r for r in rows}
    require(len(index) == len(rows) == len(meta["modes"]) * len(reps), "Incomplete cold batch")
    summary, clients = [], []
    for mode, jobs, variant in meta["modes"]:
        walls, latency, loops = [], [], []
        if "--trajectory" in meta["cmd"]:
            enabled, ranks, _, _ = decode(mode)
            require(count == jobs == 1, "Expected one MPI calculation")
        else:
            enabled, ranks = jobs > 1 and not mode.startswith("plain"), 1
        for i in reps:
            row = index[mode, i]
            require(("gpu" in row) == ("--telemetry" in meta["cmd"]), "Missing GPU measurements")
            if "gpu" in row:
                telemetry.append(power_row(row, desc["job"], desc["gpu"]))
            require((row["jobs"], row["mps"], row["variant"]) == (jobs, enabled, variant), mode)
            require(row.get("ranks", 1) == ranks, mode)
            require([v["seed"] for v in row["runs"]] == meta["seeds"], mode)
            require(row["steps"] == meta["steps"]
                    and math.isclose(row["sps"], count * row["steps"] / row["wall_s"]), mode)
            walls.append(row["wall_s"])
            for v in row["runs"]:
                require(0 <= v["start_s"] < v["end_s"] <= row["wall_s"], mode)
                require(0 < v["loop_s"] <= v["end_s"] - v["start_s"], mode)
                latency.append(v["end_s"] - v["start_s"])
                if nve or "--verify-end" in cmd:
                    check = v["end_check"]
                    require(check["atoms"] == atoms, mode)
                    errors[case, meta["precision"], "end"].append(check)
                if nve:
                    e = v["energy"]
                    require(e["samples"] == (meta["steps"]-1)//period + 2 and
                            math.isclose(e["duration_ps"], meta["steps"]*dt/1000) and
                            all(map(math.isfinite, e.values())) and
                            e["range_eV_atom"] >= abs(e["delta_eV_atom"]), mode)
                    name = f"runs/{mode}-{i}/{v['seed']}/screen"
                    traces[name] = dict(job=desc["job"], gpu=desc["gpu"], case=case, precision=meta["precision"],
                                        mode=mode, atoms=atoms, rep=i, seed=v["seed"], steps=meta["steps"],
                                        dt_fs=dt, sample_every=period, loop_s=v["loop_s"], **e)
                if count == 1:
                    loops.append(v["loop_s"])
                pids = v["rank_pids"] if ranks > 1 else [v["pid"]]
                require(len(set(pids)) == len(pids) == ranks, mode)
                if row["mps"]:
                    clients.extend(pids)
        summary.append(timing(desc, case, meta.get("precision", "fp32"), mode, atoms, meta["steps"], count,
                              enabled, ranks, jobs, walls, loops, latency, build_name(meta["cmd"], mode)))
    desc.update(batches=len(rows), trajectories=len(rows)*count, attached_pids=len(clients))
    if nve:
        require(len(traces) == len(rows)*count, case)
        desc["endpoint_checks"] = len(traces)
    elif "--verify-end" in cmd:
        desc["endpoint_checks"] = len(rows)*count
    return summary, errors, clients


def audit_logs(folder, clients, traces=None):
    attached = set()
    screens = 0
    seen = set()
    with tarfile.open(folder / "logs.tar.gz", mode="r|gz") as logs:
        for member in logs:
            if member.isfile() and member.name.endswith("/server.log"):
                data = logs.extractfile(member).read()
                attached.update(map(int, re.findall(rb"Status of client \{PID: (\d+), [^}]*\} is ACTIVE", data)))
            if member.isfile() and member.name.endswith("/screen"):
                data = logs.extractfile(member).read()
                if traces and "/cpu/" not in member.name:
                    r = traces[member.name]
                    energy = energy_trace(data.decode(), r["atoms"], r["steps"], r["dt_fs"], r["sample_every"])
                    require(all(math.isclose(value, r[k], rel_tol=1e-12, abs_tol=1e-18)
                                for k, value in energy.items()), member.name)
                    seen.add(member.name)
                require(b"MD_COMPLETE" in data and b"using auto" not in data, member.name)
                require(not re.search(rb"^ERROR\b|\bnan\b|\binf\b|fallback|using the CPU", data, re.I | re.M),
                        member.name)
                require(not any(map(int, re.findall(rb"Dangerous builds = (\d+)", data))), member.name)
                # The CPU endpoint runs in a subdirectory of the same wave.
                fast = bool(re.search(r"\.f1[.-]", member.name)) and "/cpu/" not in member.name
                require((b"mtpr_cuda: normalized powers" in data) == fast, member.name)
                device = bool(re.search(r"\.d1[.-]", member.name)) and "/cpu/" not in member.name
                require((b"mtpr_cuda: device neighbor list enabled" in data) == device, member.name)
                if fast:
                    require((b"chain stride 16" in data) == (b"warp backward" in data), member.name)
                screens += 1
    require(set(clients) <= attached, "MPS logs missing PIDs")
    require(not traces or seen == set(traces), "Missing NVE screens")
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
    cases = ("c990", "c26730", "al16", "si18") if any(r["case"] == "c990" for r in rows) else ("si24", "si26", "tav28")
    expected = set(itertools.product(cases, ("fp32", "fp64"),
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
        require(desc["screens"] == 8 * len(cases), "Missing parity screens")
    return desc, [dict(job=job, **r) for r in rows]


def replay(folder, audit):
    """Include *every* worker in these diagnostic jobs, including aborted trajectories."""
    from stability import outcome
    meta = json.loads((folder / "replay.json").read_text())
    job = meta["job"]
    require(folder.name.split("-")[0] == job, "Inconsistent replay job")
    log, = folder.parent.glob("*-" + job + ".out")
    require("REPLAY_COMPLETE" in log.read_text().splitlines(), "Unfinished replay")
    steps = round(9760 / meta["dt_fs"])
    rows = read_rows(folder / "stability.jsonl")
    expected, clients = {}, set()
    for mode in meta["modes"]:
        mps, ranks, workers, flags = decode(mode)
        require(ranks == 1 and not flags, mode)
        for i, j in itertools.product(range(1, meta["repeats"]+1), range(workers)):
            expected[mode, i, j] = mps
    by_name = {}
    for r in rows:
        k = r["mode"], r["rep"], r["worker"]
        if expected.pop(k):
            clients.add(r["pid"])
        require((0 < r["lost"] <= 990 and r["exit_code"] and r["last_step"] < steps) or
                (r["lost"] == 0 and not r["exit_code"] and r["last_step"] == steps), k)
        require(0 < r["min_K"] <= r["final_K"] <= r["max_K"] < math.inf, k)
        require((r["max_force"] is not None) == meta["observe"], k)
        by_name["runs/%s-%s/%s" % k] = r
    require(not expected, "Missing replay workers")
    if audit:
        attached, decks = set(), set()
        with tarfile.open(folder / "logs.tar.gz", mode="r|gz") as logs:
            for entry in logs:
                root, _, name = entry.name.rpartition("/")
                if not entry.isfile() or name not in ("screen", "in", "server.log"):
                    continue
                data = logs.extractfile(entry).read().decode()
                if name == "server.log":
                    attached.update(map(int, re.findall(r"Status of client \{PID: (\d+), [^}]*\} is ACTIVE", data)))
                elif name == "screen":
                    r = by_name.pop(root)
                    result = outcome(data, r["exit_code"], steps, root)
                    require(all(r[k] == v for k,v in result.items()), root)
                else:
                    require(f"create 3000 {meta['seed']} " in data and
                            f"timestep {meta['dt_fs']/1000}\n" in data, root)
                    decks.add(root)
        require(not by_name and len(decks) == len(rows) and clients == attached, "Replay archive mismatch")
    desc = dict(meta, trajectories=len(rows), attached_pids=len(clients),
                lost_runs=sum(bool(r["lost"]) for r in rows))
    for filename in ("stability.py", "campaign.py", "stability.jsonl", "logs.tar.gz"):
        desc[filename] = checksum(folder / filename)
    result = []
    for mode in meta["modes"]:
        sample = [r for r in rows if r["mode"] == mode]
        failures = [r for r in sample if r["lost"]]
        result.append(dict(job=job, gpu=meta["gpu"], precision=meta["precision"], mode=mode,
                           dt_fs=meta["dt_fs"], steps=steps, seed=meta["seed"], variant=meta["variant"],
                           thermo_every=1 if meta.get("detail") else 10 if meta["observe"] else 1000000,
                           trajectories=len(sample), lost_runs=len(failures),
                           last_steps_before_loss="|".join(str(r["last_step"]) for r in failures),
                           max_K=max(r["max_K"] for r in sample),
                           max_force_eV_per_A=max(r["max_force"] for r in sample) if meta["observe"] else ""))
    return desc, result


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def device_checks(path):
    """Keep the per-test results and hashes without site paths or hardware IDs."""
    data = path.read_text()
    job = path.stem.rsplit("-", 1)[-1]
    require(job.isdigit() and data.count("SLURM_JOB_ID = " + job + "\n") == 1, path)
    gpu = re.search(r"^name, driver_version\n([^,\n]+), (\S+)$", data, re.M)
    require(gpu and "FAILED" not in data, path)
    hashes = {Path(p).name: digest for digest, p in
              re.findall(r"^([0-9a-f]{64})  (.+)$", data, re.M)}
    info = dict(gpu=gpu[1], driver=gpu[2], sha256=hashes, log_sha256=checksum(path))
    if "LIST_COMPLETE" in data:
        require({"lmp", "list_check.py", "al.mtp"} <= hashes.keys(), path)
        reference, = re.findall(r"^Reference ([0-9a-f]{64})$", data, re.M)
        hashes["reference"] = reference
        rows = [json.loads(s) for s in re.findall(r"^LIST (\{.*\})$", data, re.M)]
        keys = {(r["case"], r["precision"], r["ranks"]) for r in rows}
        cases = ["periodic", "shear", "exclude", "site", "rebuild"]
        if any(c in ("forces", "raw") for c, _, _ in keys):
            cases.extend(("forces", "raw"))
        expected = itertools.product(cases, ("fp32", "fp64"), (1, 4))
        require(keys == set(expected) and len(rows) == len(keys), path)
        for r in rows:
            require(r["frames"] == 13 and r["builds"] >= 3, path)
            require(r["device"] == (r["case"] not in ("exclude", "site", "raw")), path)
            limits = (1e-5, 1e-3, 5, 1e-5) if r["precision"] == "fp32" else (1e-9, 1e-7, 1e-4, 1e-9)
            if r["case"] in ("forces", "raw"):
                limits = limits[1:2]
            require(len(r["max_errors"]) == len(limits) and all(0 <= v <= cap for v, cap in
                    zip(r["max_errors"], limits)), path)
        info.update(neighbor_list=rows)
    elif "NATIVE_COMPLETE" in data:
        require({"lib_mlip_interface.a", "mtpr_cuda.cu", "mtpr_chain.h"} <= hashes.keys(), path)
        require(data.count("CUDA inference fallback: PASS") == 1, path)
        records = re.split(r"^Check ", data, flags=re.M)[1:]
        cases = {}
        for segment in records:
            case = segment.splitlines()[0]
            tests = re.findall(r"GPU PARITY PASS\s+\(worst (\S+), tol (\S+)\)", segment)
            require(len(tests) == 1 and case not in cases, path)
            worst, tol = map(float, tests[0])
            require(0 <= worst <= tol == (1e-8 if case.endswith("fp64") else .01), path)
            cases[case] = worst
        models = [a + str(b) for a in ("si", "quartz") for b in (20, 22, 24, 26)] + ["tav28"]
        require(cases.keys() == {c + " " + p for c in models for p in ("fp32", "fp64")}, path)
        info.update(fallback=True, parity_worst=cases)
    else:
        require("SANITIZER_COMPLETE" in data and "lmp" in hashes, path)
        tests = []
        for segment in re.split("^Checking ", data, flags=re.M)[1:]:
            label = segment.splitlines()[0]
            require(label not in tests and segment.count("MD_COMPLETE") == 1, path)
            require(re.findall(r"ERROR SUMMARY: (\d+) errors?", segment) == ["0"], path)
            tests.append(label)
        require(tests, path)
        info.update(sanitizer_passed=tests)
        enabled = data.count("mtpr_cuda: device neighbor list enabled")
        require(enabled in (0, len(tests)), path)
        if enabled:
            info.update(device_list=True)
    return job, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", help="Completed results/<job>-0 folders")
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--audit-logs", action="store_true", help="Check all archived screens and MPS logs")
    parser.add_argument("--replays", type=Path, nargs="+", help="Additional untimed stability folders")
    parser.add_argument("--checks", type=Path, nargs="+", help="Native and Compute Sanitizer job logs")
    args = parser.parse_args()
    performance, errors, jobs, hashes, same_frames, telemetry = [], [], {}, {}, [], []
    energy = []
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
            traces = {}
            if "seeds" in meta:
                data, checks, clients = cold(folder, meta, desc, telemetry, traces)
                energy.extend(traces.values())
            else:
                data, checks, clients = warm(folder, meta, desc)
            if args.audit_logs:
                screens = audit_logs(folder, clients, traces)
                expected = desc["trajectories"] + desc.get("endpoint_checks", 0)
                if "waves" in desc:
                    expected += desc["static_checks"] + len({r["case"] for r in data})
                require(screens == expected, f"Archived LAMMPS screens {screens} != {expected}")
                desc["screens"] = screens
            performance.extend(data)
            errors.extend(accuracy(job, checks))
            # Keep identifying hashes, omitting absolute paths and GPU UUIDs.
            for k, sha in files.items():
                stem = folder.parent.parent.name + "/" + k
                if k.endswith(".in"):
                    stem = job + "/" + k
                require(hashes.setdefault(stem, sha) == sha, f"Conflicting input {stem}")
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
    if telemetry:
        write_csv(args.dest / "telemetry.csv", telemetry)
    if energy:
        write_csv(args.dest / "energy.csv", energy)
    manifest = dict(jobs=jobs, sha256=hashes)
    if args.checks:
        manifest["checks"] = {}
        for path in args.checks:
            job, info = device_checks(path)
            require(job not in jobs and job not in manifest["checks"], job)
            manifest["checks"][job] = info
    if args.replays:
        replays = []
        manifest["replays"] = {}
        for folder in sorted(args.replays):
            desc, rows = replay(folder, args.audit_logs)
            job = desc["job"]
            require(job not in jobs and job not in manifest["replays"], job)
            manifest["replays"][job] = desc
            replays.extend(rows)
        write_csv(args.dest / "stability.csv", replays)
    (args.dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    counts = Counter()
    for r in errors:
        counts[r["frame"]] += r["checks"]
    print(len(jobs), "jobs,", len(performance), "comparisons,", dict(counts), "CPU checks")


if __name__ == "__main__":
    main()
